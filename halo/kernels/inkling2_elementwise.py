"""Fused Triton elementwise kernels for Inkling 2 attention output gating and per-head L2-clipped norms.
Eliminates per-layer fp32 casts, intermediate buffers, and multi-kernel launch chains across all 48 effective layers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.gradient_mode import run_kernel_function

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GATE_BLOCK = 1024
_L2_EPS = 1e-6
_L2_EPS_CONST = tl.constexpr(1e-6)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, a * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    n,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if NEED_DA:
        tl.store(da_ptr + idx, dout * s, mask=mask)
    if NEED_DG:
        tl.store(dg_ptr + idx, dout * a * s * (1.0 - s), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_mul_bwd_recompute_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    gated_ptr,
    n,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    NEED_GATED: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = tl.full((BLOCK,), True, tl.int1) if FULL else idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if NEED_GATED:
        tl.store(gated_ptr + idx, a * s, mask=mask)
    if NEED_DA or NEED_DG:
        dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if NEED_DA:
            tl.store(da_ptr + idx, dout * s, mask=mask)
        if NEED_DG:
            tl.store(dg_ptr + idx, dout * a * s * (1.0 - s), mask=mask)


@triton.jit
def _sigmoid_gate_mul_fp8_split_fwd_kernel(
    a_ptr,
    g_ptr,
    out_bf16_ptr,
    out_fp8_ptr,
    scale_ptr,
    cols: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Single-pass ``gated = a * sigmoid(g)`` emitting both BF16 (for LoRA-A) and rowwise FP8 + scale (for ``_scaled_mm``)."""
    r = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = c1 < cols
    base = r * cols
    a0 = tl.load(a_ptr + base + c0).to(tl.float32)
    g0 = tl.load(g_ptr + base + c0).to(tl.float32)
    a1 = tl.load(a_ptr + base + c1, mask=in1, other=0.0).to(tl.float32)
    g1 = tl.load(g_ptr + base + c1, mask=in1, other=0.0).to(tl.float32)
    y0 = a0 * tl.sigmoid(g0)
    y1 = a1 * tl.sigmoid(g1)
    tl.store(out_bf16_ptr + base + c0, y0.to(out_bf16_ptr.dtype.element_ty))
    tl.store(out_bf16_ptr + base + c1, y1.to(out_bf16_ptr.dtype.element_ty), mask=in1)
    amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=0), tl.max(tl.abs(y1), axis=0)), 1e-12)
    scale = amax / 448.0
    inv = 448.0 / amax
    tl.store(out_fp8_ptr + base + c0, tl.clamp(y0 * inv, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(out_fp8_ptr + base + c1, tl.clamp(y1 * inv, -448.0, 448.0).to(tl.float8e4nv), mask=in1)
    tl.store(scale_ptr + r, scale)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_gate_mul_fp8_fwd_kernel(
    a_ptr,
    g_ptr,
    out_bf16_ptr,
    out_fp8_ptr,
    scale_ptr,
    n_rows,
    cols,
    BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    if r >= n_rows:
        return
    c = tl.arange(0, BLOCK_C)
    in_c = c < cols
    base = r * cols
    a = tl.load(a_ptr + base + c, mask=in_c, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + base + c, mask=in_c, other=0.0).to(tl.float32)
    y = tl.where(in_c, a * tl.sigmoid(g), 0.0)
    tl.store(out_bf16_ptr + base + c, y.to(out_bf16_ptr.dtype.element_ty), mask=in_c)
    amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12)
    scale = amax / 448.0
    inv = 448.0 / amax
    tl.store(out_fp8_ptr + base + c, tl.clamp(y * inv, -448.0, 448.0).to(tl.float8e4nv), mask=in_c)
    tl.store(scale_ptr + r, scale)


def sigmoid_gate_mul_fwd_with_fp8_raw(a_c: torch.Tensor, g_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass ``a * sigmoid(g)`` emitting ``(gated_2d_bf16, gated_2d_fp8, row_scale_m1)`` (0 extra read of gated)."""
    cols = a_c.shape[-1]
    n_rows = a_c.numel() // cols
    out_bf16 = torch.empty((n_rows, cols), device=a_c.device, dtype=a_c.dtype)
    out_fp8 = torch.empty((n_rows, cols), device=a_c.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n_rows, 1), device=a_c.device, dtype=torch.float32)
    if n_rows == 0:
        return out_bf16, out_fp8, scale
    if 2048 < cols <= 4096:
        blk_hi = max(64, triton.next_power_of_2(cols - 2048))
        _sigmoid_gate_mul_fp8_split_fwd_kernel[(n_rows,)](
            a_c, g_c, out_bf16, out_fp8, scale, cols, BLOCK_LO=2048, BLOCK_HI=blk_hi, num_warps=4
        )
    elif cols <= 2048:
        blk_c = max(64, triton.next_power_of_2(cols))
        _sigmoid_gate_mul_fp8_fwd_kernel[(n_rows,)](
            a_c, g_c, out_bf16, out_fp8, scale, n_rows, cols, BLOCK_C=blk_c, num_warps=4 if blk_c >= 1024 else 2
        )
    else:
        y = sigmoid_gate_mul_fwd_raw(a_c, g_c).reshape(n_rows, cols)
        out_bf16.copy_(y)
        amax = y.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale.copy_(amax / 448.0)
        out_fp8.copy_((y.float() * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
    return out_bf16, out_fp8, scale


def sigmoid_gate_mul_fwd_raw(a_c: torch.Tensor, g_c: torch.Tensor) -> torch.Tensor:
    """Raw CUDA forward ``(a * sigmoid(g)).to(a.dtype)`` without autograd tape (for fused gated-output LoRA)."""
    out = torch.empty_like(a_c)
    n = a_c.numel()
    if n > 0:
        _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](a_c, g_c, out, n, BLOCK=_GATE_BLOCK)
    return out


def sigmoid_gate_mul_bwd_with_recompute_raw(
    a_c: torch.Tensor,
    g_c: torch.Tensor,
    dout_c: torch.Tensor | None,
    *,
    need_da: bool,
    need_dg: bool,
    need_gated: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass CUDA backward + transient ``gated`` rematerialization for fused gated-output LoRA."""
    da = torch.empty_like(a_c) if need_da else None
    dg = torch.empty_like(g_c) if need_dg else None
    gated = torch.empty_like(a_c) if need_gated else None
    n = a_c.numel()
    if n > 0 and (need_da or need_dg or need_gated):
        _sigmoid_gate_mul_bwd_recompute_kernel[(triton.cdiv(n, _GATE_BLOCK),)](
            a_c,
            g_c,
            dout_c if (need_da or need_dg) and dout_c is not None else a_c,
            da if need_da and da is not None else a_c,
            dg if need_dg and dg is not None else g_c,
            gated if need_gated and gated is not None else a_c,
            n,
            NEED_DA=need_da,
            NEED_DG=need_dg,
            NEED_GATED=need_gated,
            FULL=n % _GATE_BLOCK == 0,
            BLOCK=_GATE_BLOCK,
        )
    return da, dg, gated


def sigmoid_gate_mul_eager(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        a_c = attn_output.contiguous()
        g_c = gate_logits.contiguous()
        out = torch.empty_like(a_c)
        n = a_c.numel()
        if n > 0:
            _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](a_c, g_c, out, n, BLOCK=_GATE_BLOCK)
        if ctx is not None:
            ctx.save_for_backward(a_c, g_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        dout_c = grad_out.contiguous()
        need_da, need_dg = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        da = torch.empty_like(a_c) if need_da else None
        dg = torch.empty_like(g_c) if need_dg else None
        n = a_c.numel()
        if n > 0 and (need_da or need_dg):
            _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](
                a_c,
                g_c,
                dout_c,
                da if need_da else a_c,
                dg if need_dg else g_c,
                n,
                NEED_DA=need_da,
                NEED_DG=need_dg,
                BLOCK=_GATE_BLOCK,
            )
        return da, dg


def supports_fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> bool:
    return (
        attn_output.is_cuda
        and gate_logits.is_cuda
        and attn_output.shape == gate_logits.shape
        and attn_output.dtype in _FLOAT_DTYPES
        and gate_logits.dtype in _FLOAT_DTYPES
    )


def fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Fused ``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` on CUDA."""
    if not supports_fused_sigmoid_gate_mul(attn_output, gate_logits) or torch.compiler.is_compiling():
        return sigmoid_gate_mul_eager(attn_output, gate_logits)
    return run_kernel_function(_FusedSigmoidGateMul, attn_output, gate_logits)


_L2_ROWS_PER_CTA = 16


@triton.jit(do_not_specialize=["n_rows", "pos_stride_b", "seq_len"])
def _scaled_l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    seq_len,
    pos_stride_b,
    threshold,
    log_alpha,
    log_n_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    SAVE_NORM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = (rows[:, None] * H + head) * D + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(scale_ptr + head * D + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = x * s[None, :]
    else:
        y = x
    norm = tl.sqrt(tl.sum(y * y, axis=1))
    if SAVE_NORM:
        tl.store(norm_ptr + rows * H + head, norm, mask=row_mask)
    clip = tl.minimum(threshold / (norm + _L2_EPS_CONST), 1.0)
    out = y * clip[:, None]
    if HAS_LOG_SCALE:
        b = rows // seq_len
        t = rows % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t, mask=row_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        # Preserve intermediate output dtype rounding between l2_clip and log_scale for parity.
        out = out.to(out_ptr.dtype.element_ty).to(tl.float32) * tau[:, None]
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "pos_stride_b", "seq_len"])
def _scaled_l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dout_ptr,
    dx_ptr,
    dscale_partial_ptr,
    n_rows,
    seq_len,
    pos_stride_b,
    threshold,
    log_alpha,
    log_n_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
):
    r_block = tl.program_id(0).to(tl.int64)
    rows = r_block * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = (rows[:, None] * H + head) * D + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_LOG_SCALE:
        b = rows // seq_len
        t = rows % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t, mask=row_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        dout = dout * tau[:, None]
    if HAS_SCALE:
        s = tl.load(scale_ptr + head * D + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = x * s[None, :]
    else:
        y = x
    norm = tl.load(norm_ptr + rows * H + head, mask=row_mask, other=0.0)
    denom = norm + _L2_EPS_CONST
    ratio = threshold / denom
    clipped = ratio < 1.0
    dot = tl.sum(dout * y, axis=1)
    inv_dr = tl.where(norm > 0.0, 1.0 / (denom * norm), 0.0)
    dy_clip = ratio[:, None] * (dout - (dot * inv_dr)[:, None] * y)
    dy = tl.where(clipped[:, None], dy_clip, dout)
    if NEED_DX:
        dx = dy * s[None, :] if HAS_SCALE else dy
        tl.store(dx_ptr + offsets, dx, mask=mask)
    if NEED_DSCALE:
        ds = tl.sum(dy * x, axis=0)
        tl.store(dscale_partial_ptr + (r_block * H + head) * D + cols, ds, mask=col_mask)


def scaled_l2_clip_eager(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    y = hidden_states.float()
    if scale is not None:
        y = y * scale.float()
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    out = (y * (threshold / (norm + _L2_EPS)).clamp(max=1.0)).to(input_dtype)
    if position_ids is not None:
        tau = 1.0 + log_scaling_alpha * torch.log(((position_ids + 1).float() / log_scaling_n_floor).clamp(min=1.0))
        out = (out.float() * tau[..., None, None]).to(input_dtype)
    return out


class _FusedScaledL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
    ) -> torch.Tensor:
        x_c = hidden_states.contiguous()
        s_c = scale.contiguous() if scale is not None else None
        p_c = position_ids.contiguous() if position_ids is not None else None
        batch_size, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch_size * seq_len
        pos_stride_b = p_c.stride(0) if p_c is not None and p_c.ndim == 2 and p_c.shape[0] == batch_size else 0
        out = torch.empty_like(x_c)
        save_norm = ctx is not None
        norm = torch.empty((n_rows, num_heads), device=x_c.device, dtype=torch.float32) if save_norm else None
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_r = min(_L2_ROWS_PER_CTA, max(1, 2048 // block_d))
        if n_rows > 0:
            _scaled_l2_clip_fwd_kernel[(triton.cdiv(n_rows, block_r), num_heads)](
                x_c,
                s_c if s_c is not None else x_c,
                p_c if p_c is not None else x_c,
                out,
                norm if save_norm else x_c,
                n_rows,
                seq_len,
                pos_stride_b,
                threshold,
                log_alpha,
                log_n_floor,
                H=num_heads,
                D=head_dim,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
                HAS_SCALE=s_c is not None,
                HAS_LOG_SCALE=p_c is not None,
                SAVE_NORM=save_norm,
                num_warps=4,
            )
        if ctx is not None:
            ctx.save_for_backward(x_c, s_c, p_c, norm)
            ctx.threshold = threshold
            ctx.log_alpha = log_alpha
            ctx.log_n_floor = log_n_floor
            ctx.pos_stride_b = pos_stride_b
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, s_c, p_c, norm = ctx.saved_tensors
        dout_c = grad_out.contiguous()
        batch_size, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch_size * seq_len
        need_dx = ctx.needs_input_grad[0]
        need_dscale = s_c is not None and ctx.needs_input_grad[1]
        dx = torch.empty_like(x_c) if need_dx else None
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_r = min(_L2_ROWS_PER_CTA, max(1, 2048 // block_d))
        n_r_blocks = triton.cdiv(n_rows, block_r)
        dscale_partial = (
            torch.empty((n_r_blocks, num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            if need_dscale
            else None
        )
        if n_rows > 0 and (need_dx or need_dscale):
            _scaled_l2_clip_bwd_kernel[(n_r_blocks, num_heads)](
                x_c,
                s_c if s_c is not None else x_c,
                p_c if p_c is not None else x_c,
                norm,
                dout_c,
                dx if need_dx else x_c,
                dscale_partial if need_dscale else x_c,
                n_rows,
                seq_len,
                ctx.pos_stride_b,
                ctx.threshold,
                ctx.log_alpha,
                ctx.log_n_floor,
                H=num_heads,
                D=head_dim,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
                HAS_SCALE=s_c is not None,
                HAS_LOG_SCALE=p_c is not None,
                NEED_DX=need_dx,
                NEED_DSCALE=need_dscale,
                num_warps=4,
            )
        dscale = dscale_partial.sum(dim=0).to(s_c.dtype) if need_dscale else None
        return dx, dscale, None, None, None, None


def supports_fused_scaled_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
) -> bool:
    if (
        not hidden_states.is_cuda
        or hidden_states.ndim != 4
        or hidden_states.dtype not in _FLOAT_DTYPES
        or hidden_states.shape[-1] > 1024
    ):
        return False
    if scale is not None and (
        not scale.is_cuda or scale.dtype not in _FLOAT_DTYPES or scale.shape != hidden_states.shape[-2:]
    ):
        return False
    if position_ids is not None:
        if not position_ids.is_cuda or position_ids.ndim != 2:
            return False
        if position_ids.shape[1] != hidden_states.shape[1] or position_ids.shape[0] not in (1, hidden_states.shape[0]):
            return False
    return True


def fused_scaled_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Fused Triton per-head ``ScaledL2Clip`` / ``LogScaledL2Clip`` / ``L2Clip`` on CUDA."""
    if not supports_fused_scaled_l2_clip(hidden_states, scale, position_ids) or torch.compiler.is_compiling():
        return scaled_l2_clip_eager(
            hidden_states,
            scale,
            threshold,
            position_ids=position_ids,
            log_scaling_alpha=log_scaling_alpha,
            log_scaling_n_floor=log_scaling_n_floor,
        )
    return run_kernel_function(
        _FusedScaledL2Clip,
        hidden_states,
        scale,
        position_ids,
        float(threshold),
        float(log_scaling_alpha),
        float(log_scaling_n_floor),
    )


@triton.jit(do_not_specialize=["n"])
def _mixed_add_fwd_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, a + b, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _mixed_add_bwd_kernel(
    dout_ptr, da_ptr, db_ptr, n, NEED_DA: tl.constexpr, NEED_DB: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    g = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    if NEED_DA:
        tl.store(da_ptr + idx, g, mask=mask)
    if NEED_DB:
        tl.store(db_ptr + idx, g, mask=mask)


class _FusedMixedAdd(torch.autograd.Function):
    """Fused ``(a.float() + b.float()).to(out_dtype)`` with zero saved activations and single-kernel backward."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        out = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        n = a_c.numel()
        if n > 0:
            _mixed_add_fwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](a_c, b_c, out, n, BLOCK=_GATE_BLOCK)
        if ctx is not None:
            ctx.a_dtype = a_c.dtype
            ctx.b_dtype = b_c.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_da, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_da or need_db):
            return None, None, None
        dout_c = grad_out.contiguous()
        da = torch.empty(dout_c.shape, device=dout_c.device, dtype=ctx.a_dtype) if need_da else None
        db = torch.empty(dout_c.shape, device=dout_c.device, dtype=ctx.b_dtype) if need_db else None
        n = dout_c.numel()
        if n > 0:
            _mixed_add_bwd_kernel[(triton.cdiv(n, _GATE_BLOCK),)](
                dout_c,
                da if need_da else dout_c,
                db if need_db else dout_c,
                n,
                NEED_DA=need_da,
                NEED_DB=need_db,
                BLOCK=_GATE_BLOCK,
            )
        return da, db, None


def supports_fused_mixed_add(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        a.is_cuda
        and b.is_cuda
        and a.shape == b.shape
        and a.dtype in _FLOAT_DTYPES
        and b.dtype in _FLOAT_DTYPES
        and out_dtype in _FLOAT_DTYPES
    )


def fused_mixed_add(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused ``(a.float() + b.float()).to(out_dtype)`` on CUDA; eager fallback on CPU or compile."""
    if not supports_fused_mixed_add(a, b, out_dtype) or torch.compiler.is_compiling():
        return (a.float() + b.float()).to(out_dtype)
    return run_kernel_function(_FusedMixedAdd, a, b, out_dtype)


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _rms_norm_cast_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * H + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_cast_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    n_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dyw = dy * w
    c = tl.sum(dyw * x, axis=0) * (rstd * rstd / H)
    dx = (dyw - x * c) * rstd
    tl.store(dx_ptr + row * H + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedRMSNormCast(torch.autograd.Function):
    """Fused Gemma-mode RMSNorm + dtype cast ``(rms_norm(x.float()) * w.float()).to(out_dtype)`` for frozen ``w``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        w_c = weight.contiguous()
        n_rows = x_2d.shape[0]
        y = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
        save_rstd = ctx is not None
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32) if save_rstd else y
        block_h = triton.next_power_of_2(hidden)
        if n_rows > 0:
            _rms_norm_cast_fwd_kernel[(n_rows,)](
                x_2d,
                w_c,
                y,
                rstd,
                n_rows,
                eps,
                H=hidden,
                BLOCK_H=block_h,
                SAVE_RSTD=save_rstd,
                num_warps=8 if block_h >= 2048 else 4,
            )
        if ctx is not None:
            ctx.save_for_backward(x_2d, w_c, rstd)
            ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        x_2d, w_c, rstd = ctx.saved_tensors
        hidden = x_2d.shape[-1]
        n_rows = x_2d.shape[0]
        dy_2d = grad_out.contiguous().view(-1, hidden)
        dx = torch.empty_like(x_2d)
        block_h = triton.next_power_of_2(hidden)
        if n_rows > 0:
            _rms_norm_cast_bwd_dx_kernel[(n_rows,)](
                x_2d,
                w_c,
                rstd,
                dy_2d,
                dx,
                n_rows,
                H=hidden,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 2048 else 4,
            )
        return dx.view(ctx.orig_shape), None, None, None


def supports_fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        x.is_cuda
        and weight.is_cuda
        and not weight.requires_grad
        and x.ndim >= 2
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and 0 < x.shape[-1] <= 8192
        and x.dtype in _FLOAT_DTYPES
        and weight.dtype in _FLOAT_DTYPES
        and out_dtype in _FLOAT_DTYPES
    )


def fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused RMSNorm + cast ``F.rms_norm(x.float(), (H,), weight.float(), eps).to(out_dtype)`` for frozen ``weight``."""
    if not supports_fused_rms_norm_cast(x, weight, out_dtype) or torch.compiler.is_compiling():
        return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(out_dtype)
    return run_kernel_function(_FusedRMSNormCast, x, weight, float(eps), out_dtype)


def warm_inkling2_elementwise_kernels(
    device: torch.device,
    dtype: torch.dtype,
    scale_dtype: torch.dtype,
    head_shapes: set[tuple[int, int, bool, bool]],
    rms_widths: set[tuple[int, torch.dtype]] | None = None,
) -> None:
    """Pre-compile sigmoid gate mul, mixed add, RMSNorm+cast, and L2-clip kernels before step 1."""
    with torch.inference_mode(False), torch.enable_grad():
        a = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
        g = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
        out = fused_sigmoid_gate_mul(a, g)
        torch.autograd.grad(out.sum(), (a, g))
        for x in (a.detach(), torch.zeros(_GATE_BLOCK, device=device, dtype=dtype)):
            sigmoid_gate_mul_bwd_with_recompute_raw(x, x, x, need_da=True, need_dg=True, need_gated=True)

        for out_dt in dict.fromkeys((torch.float32, dtype)):
            ma = torch.zeros((1, 8, 64), device=device, dtype=dtype, requires_grad=True)
            mb = torch.zeros((1, 8, 64), device=device, dtype=torch.float32, requires_grad=True)
            torch.autograd.grad(fused_mixed_add(ma, mb, out_dt).sum(), (ma, mb))
            torch.autograd.grad(fused_mixed_add(ma, ma.clone().detach().requires_grad_(True), out_dt).sum(), (ma,))

        if rms_widths:
            for width, w_dtype in sorted(rms_widths, key=str):
                rx = torch.zeros((1, 8, width), device=device, dtype=torch.float32, requires_grad=True)
                rw = torch.ones((width,), device=device, dtype=w_dtype)
                torch.autograd.grad(fused_rms_norm_cast(rx, rw, 1e-6, dtype).sum(), rx)
                rx2 = torch.zeros((1, 8, width), device=device, dtype=dtype, requires_grad=True)
                torch.autograd.grad(fused_rms_norm_cast(rx2, rw, 1e-6, dtype).sum(), rx2)

        pos = torch.arange(8, device=device, dtype=torch.long).unsqueeze(0)
        for num_heads, head_dim, has_scale, has_log in sorted(head_shapes):
            x = torch.zeros((1, 8, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            s = torch.ones((num_heads, head_dim), device=device, dtype=scale_dtype) if has_scale else None
            y = fused_scaled_l2_clip(
                x,
                s,
                22.6274,
                position_ids=pos if has_log else None,
                log_scaling_alpha=0.1,
                log_scaling_n_floor=8192.0,
            )
            torch.autograd.grad(y.sum(), x)
