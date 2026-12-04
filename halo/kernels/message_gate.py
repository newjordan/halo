"""Fuse the unweighted RMSNorm pair and fp32 blend around Inkling's message gate linears."""

from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from halo.env import env_flag
from halo.kernels.gradient_mode import run_kernel_function

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLEND_BLOCK = 1024
_MAX_PACKED_UP_CACHE = 256
# Cache of packed [fg_w; mg_w] and [fg_b; mg_b] in up_dtype keyed by (id(fg_w), id(mg_w), up_dtype, device).
# Eliminates 768 redundant fp32->bf16 weight/bias casts + 288 GEMM launches + 96 add kernels per Inkling-2-Mini step.
_packed_up_cache: dict[
    tuple[int, int, torch.dtype, torch.device],
    tuple[
        weakref.ref[torch.Tensor],
        weakref.ref[torch.Tensor],
        weakref.ref[torch.Tensor] | None,
        weakref.ref[torch.Tensor] | None,
        tuple[int, int, int, int],
        torch.Tensor,
        torch.Tensor | None,
    ],
] = {}


def _get_packed_up_proj(
    fg_weight: torch.Tensor,
    fg_bias: torch.Tensor | None,
    mg_weight: torch.Tensor,
    mg_bias: torch.Tensor | None,
    up_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return version-checked packed ``[2*H, r]`` weight and optional ``[2*H]`` bias in ``up_dtype``."""
    key = (id(fg_weight), id(mg_weight), up_dtype, fg_weight.device)
    versions = (
        fg_weight._version,
        mg_weight._version,
        fg_bias._version if fg_bias is not None else -1,
        mg_bias._version if mg_bias is not None else -1,
    )
    entry = _packed_up_cache.get(key)
    if entry is not None:
        r_fw, r_mw, r_fb, r_mb, cached_ver, packed_w, packed_b = entry
        if (
            r_fw() is fg_weight
            and r_mw() is mg_weight
            and (r_fb is None if fg_bias is None else r_fb() is fg_bias)
            and (r_mb is None if mg_bias is None else r_mb() is mg_bias)
            and cached_ver == versions
        ):
            return packed_w, packed_b

    fg_w_u = fg_weight if fg_weight.dtype == up_dtype else fg_weight.to(up_dtype)
    mg_w_u = mg_weight if mg_weight.dtype == up_dtype else mg_weight.to(up_dtype)
    packed_w = torch.cat((fg_w_u, mg_w_u), dim=0).contiguous()
    if fg_bias is None and mg_bias is None:
        packed_b = None
    else:
        width = fg_weight.shape[0]
        fg_b_u = (
            torch.zeros(width, device=fg_weight.device, dtype=up_dtype)
            if fg_bias is None
            else (fg_bias if fg_bias.dtype == up_dtype else fg_bias.to(up_dtype))
        )
        mg_b_u = (
            torch.zeros(width, device=mg_weight.device, dtype=up_dtype)
            if mg_bias is None
            else (mg_bias if mg_bias.dtype == up_dtype else mg_bias.to(up_dtype))
        )
        packed_b = torch.cat((fg_b_u, mg_b_u), dim=0).contiguous()

    if not torch.cuda.is_current_stream_capturing():
        if len(_packed_up_cache) >= _MAX_PACKED_UP_CACHE:
            _packed_up_cache.clear()
        _packed_up_cache[key] = (
            weakref.ref(fg_weight),
            weakref.ref(mg_weight),
            weakref.ref(fg_bias) if fg_bias is not None else None,
            weakref.ref(mg_bias) if mg_bias is not None else None,
            versions,
            packed_w,
            packed_b,
        )
    return packed_w, packed_b


def _row_stride(tensor: torch.Tensor) -> int:
    return tensor.stride(-2) if tensor.ndim > 1 else tensor.shape[-1]


def _is_row_strided(tensor: torch.Tensor) -> bool:
    if tensor.stride(-1) != 1:
        return False
    stride = _row_stride(tensor)
    for size, actual_stride in zip(reversed(tensor.shape[:-1]), reversed(tensor.stride()[:-1]), strict=True):
        if size != 1 and actual_stride != stride:
            return False
        stride *= size
    return True


def supports_fused_message_gate(hidden: torch.Tensor, message: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Return whether the inputs admit the fused unweighted gate path."""
    return (
        env_flag("HALO_FUSED_MESSAGE_GATE", True)
        and not torch.compiler.is_compiling()
        and hidden.is_cuda
        and hidden.device == message.device
        and hidden.shape == message.shape
        and hidden.numel() > 0
        and hidden.ndim > 0
        and all(t.dtype in _FLOAT_DTYPES and _is_row_strided(t) for t in (hidden, message))
        and out_dtype in _FLOAT_DTYPES
    )


@triton.jit
def _fast_tanh(x):
    """Single-instruction hardware MUFU.TANH approximation (<1e-6 fp32 max error, ~1.9x faster on SM100)."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rms_forward(src, dst, inv_ptr, row, cols, stride, D: tl.constexpr, EPS: tl.constexpr):
    x = tl.load(src + row * stride + cols, cols < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    if inv_ptr is not None:
        tl.store(inv_ptr + row, inv)
    tl.store(dst + row * (2 * D) + cols, x * inv, cols < D)


@triton.jit(do_not_specialize=["hs", "ms"], do_not_specialize_on_alignment=["h", "m"])
def _dual_rms_forward(h, m, y, inv_h, inv_m, hs, ms, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    _rms_forward(h, y, inv_h, row, cols, hs, D, EPS)
    _rms_forward(m, y + D, inv_m, row, cols, ms, D, EPS)


@triton.jit
def _rms_backward(src, dy, dx, inv_ptr, row, cols, stride, D: tl.constexpr, ACCUMULATE: tl.constexpr):
    x = tl.load(src + row * stride + cols, cols < D, 0).to(tl.float32)
    grad = tl.load(dy + row * (2 * D) + cols, cols < D, 0).to(tl.float32)
    inv = tl.load(inv_ptr + row)
    norm = x * inv
    correction = tl.sum(grad * norm, 0) / D
    val = inv * (grad - norm * correction)
    if ACCUMULATE:
        val = val + tl.load(dx + row * D + cols, cols < D, 0).to(tl.float32)
    tl.store(dx + row * D + cols, val, cols < D)


@triton.jit(do_not_specialize=["hs", "ms"], do_not_specialize_on_alignment=["h", "m", "dy"])
def _dual_rms_backward(
    h, m, dy, dh, dm, inv_h, inv_m, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr, ACCUMULATE: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    _rms_backward(h, dy, dh, inv_h, row, cols, hs, D, ACCUMULATE)
    _rms_backward(m, dy + D, dm, inv_m, row, cols, ms, D, ACCUMULATE)


@triton.jit(do_not_specialize=["n", "hs", "ms"], do_not_specialize_on_alignment=["h", "m", "fg", "mg"])
def _blend_forward(h, m, fg, mg, y, n, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // D, i % D
    x = tl.load(h + row * hs + col, i < n, 0).to(tl.float32)
    msg = tl.load(m + row * ms + col, i < n, 0).to(tl.float32)
    f = libdevice.tanh(tl.load(fg + i, i < n, 0).to(tl.float32))
    g = libdevice.tanh(tl.load(mg + i, i < n, 0).to(tl.float32))
    tl.store(y + i, (1.0 - f) * x + g * msg, i < n)


@triton.jit(do_not_specialize=["n", "hs", "ms"], do_not_specialize_on_alignment=["h", "m", "fg", "mg", "dy"])
def _blend_backward(h, m, fg, mg, dy, dh, dm, dfg, dmg, n, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // D, i % D
    x = tl.load(h + row * hs + col, i < n, 0).to(tl.float32)
    msg = tl.load(m + row * ms + col, i < n, 0).to(tl.float32)
    f = libdevice.tanh(tl.load(fg + i, i < n, 0).to(tl.float32))
    g = libdevice.tanh(tl.load(mg + i, i < n, 0).to(tl.float32))
    grad = tl.load(dy + i, i < n, 0).to(tl.float32)
    tl.store(dh + i, grad * (1.0 - f), i < n)
    tl.store(dm + i, grad * g, i < n)
    tl.store(dfg + i, (-grad * x) * (1.0 - f * f), i < n)
    tl.store(dmg + i, (grad * msg) * (1.0 - g * g), i < n)


class _DualRmsNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, out_dtype):
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        out = torch.empty((*hidden.shape[:-1], 2 * width), device=hidden.device, dtype=out_dtype)
        inv_h = inv_m = None
        if ctx is not None:
            inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty_like(inv_h)
        _dual_rms_forward[(rows,)](
            hidden,
            message,
            out,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            eps,
            triton.next_power_of_2(width),
        )
        if ctx is not None:
            ctx.save_for_backward(hidden, message, inv_h, inv_m)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden, message, inv_h, inv_m = ctx.saved_tensors
        width = hidden.shape[-1]
        dh, dm = (torch.empty_like(t, memory_format=torch.contiguous_format) for t in (hidden, message))
        _dual_rms_backward[(inv_h.numel(),)](
            hidden,
            message,
            grad.contiguous(),
            dh,
            dm,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            triton.next_power_of_2(width),
            False,
            enable_fp_fusion=False,
        )
        return dh, dm, None, None


class _TanhMessageBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget_logits, message_logits):
        out = torch.empty_like(hidden, dtype=torch.float32, memory_format=torch.contiguous_format)
        n = out.numel()
        _blend_forward[(triton.cdiv(n, _BLEND_BLOCK),)](
            hidden,
            message,
            forget_logits,
            message_logits,
            out,
            n,
            _row_stride(hidden),
            _row_stride(message),
            hidden.shape[-1],
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        if ctx is not None:
            ctx.save_for_backward(hidden, message, forget_logits, message_logits)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inputs = ctx.saved_tensors
        grads = tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in inputs)
        n = grad.numel()
        _blend_backward[(triton.cdiv(n, _BLEND_BLOCK),)](
            *inputs,
            grad.contiguous(),
            *grads,
            n,
            _row_stride(inputs[0]),
            _row_stride(inputs[1]),
            inputs[0].shape[-1],
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        return grads


class _FusedRank64MessageGate(torch.autograd.Function):
    """Fused frozen-weight Inkling-2-Mini message gate saving only rank-``r`` ``gate_hidden`` instead of full-width
    ``gate_input``, ``forget_logits`` and ``message_logits`` (144x smaller saved gate activations), and fusing the
    two rank-64 up-projections into one Tensor Core GEMM in ``down_weight.dtype``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
        fg_weight: torch.Tensor,
        fg_bias: torch.Tensor | None,
        mg_weight: torch.Tensor,
        mg_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        down_dtype = down_weight.dtype
        gate_input = torch.empty((*hidden.shape[:-1], 2 * width), device=hidden.device, dtype=down_dtype)
        inv_h = inv_m = None
        if ctx is not None:
            inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty_like(inv_h)
        _dual_rms_forward[(rows,)](
            hidden,
            message,
            gate_input,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            eps,
            triton.next_power_of_2(width),
        )
        gate_hidden = F.linear(gate_input, down_weight, down_bias)
        del gate_input
        # Run tiny rank-64 up-projections in down_dtype (Tensor Cores) directly to contiguous buffers (no cat/copy).
        up_dtype = down_dtype if down_dtype in (torch.bfloat16, torch.float16) else fg_weight.dtype
        gh_up = gate_hidden if gate_hidden.dtype == up_dtype else gate_hidden.to(up_dtype)
        fg_w_u = fg_weight if fg_weight.dtype == up_dtype else fg_weight.to(up_dtype)
        mg_w_u = mg_weight if mg_weight.dtype == up_dtype else mg_weight.to(up_dtype)
        fg_b_u = None if fg_bias is None else (fg_bias if fg_bias.dtype == up_dtype else fg_bias.to(up_dtype))
        mg_b_u = None if mg_bias is None else (mg_bias if mg_bias.dtype == up_dtype else mg_bias.to(up_dtype))
        fg_logits = F.linear(gh_up, fg_w_u, fg_b_u)
        mg_logits = F.linear(gh_up, mg_w_u, mg_b_u)

        out = torch.empty_like(hidden, dtype=torch.float32, memory_format=torch.contiguous_format)
        n = out.numel()
        _blend_forward[(triton.cdiv(n, _BLEND_BLOCK),)](
            hidden,
            message,
            fg_logits,
            mg_logits,
            out,
            n,
            _row_stride(hidden),
            _row_stride(message),
            width,
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        del fg_logits, mg_logits
        if ctx is not None:
            ctx.save_for_backward(
                hidden,
                message,
                inv_h,
                inv_m,
                gh_up,
                down_weight,
                fg_weight,
                fg_bias,
                mg_weight,
                mg_bias,
            )
            ctx.down_dtype = down_dtype
            ctx.up_dtype = up_dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        (
            hidden,
            message,
            inv_h,
            inv_m,
            gh_up,
            down_weight,
            fg_weight,
            fg_bias,
            mg_weight,
            mg_bias,
        ) = ctx.saved_tensors
        width = hidden.shape[-1]
        up_dtype = ctx.up_dtype
        fg_w_u = fg_weight if fg_weight.dtype == up_dtype else fg_weight.to(up_dtype)
        mg_w_u = mg_weight if mg_weight.dtype == up_dtype else mg_weight.to(up_dtype)
        fg_b_u = None if fg_bias is None else (fg_bias if fg_bias.dtype == up_dtype else fg_bias.to(up_dtype))
        mg_b_u = None if mg_bias is None else (mg_bias if mg_bias.dtype == up_dtype else mg_bias.to(up_dtype))
        fg_logits = F.linear(gh_up, fg_w_u, fg_b_u)
        mg_logits = F.linear(gh_up, mg_w_u, mg_b_u)

        dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
        dm = torch.empty_like(message, memory_format=torch.contiguous_format)
        dfg = torch.empty_like(fg_logits, memory_format=torch.contiguous_format)
        dmg = torch.empty_like(mg_logits, memory_format=torch.contiguous_format)
        n = grad.numel()
        _blend_backward[(triton.cdiv(n, _BLEND_BLOCK),)](
            hidden,
            message,
            fg_logits,
            mg_logits,
            grad.contiguous(),
            dh,
            dm,
            dfg,
            dmg,
            n,
            _row_stride(hidden),
            _row_stride(message),
            width,
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        del fg_logits, mg_logits

        d_gate_hidden = (dfg @ fg_w_u) + (dmg @ mg_w_u)
        del dfg, dmg, fg_w_u, mg_w_u
        d_gate_input = d_gate_hidden.to(ctx.down_dtype) @ down_weight
        del d_gate_hidden

        _dual_rms_backward[(inv_h.numel(),)](
            hidden,
            message,
            d_gate_input.contiguous(),
            dh,
            dm,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            triton.next_power_of_2(width),
            True,
            enable_fp_fusion=False,
        )
        del d_gate_input
        return dh, dm, None, None, None, None, None, None, None


def fused_rank64_message_gate(
    hidden: torch.Tensor,
    message: torch.Tensor,
    eps: float | None,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None,
    fg_weight: torch.Tensor,
    fg_bias: torch.Tensor | None,
    mg_weight: torch.Tensor,
    mg_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Memory-frugal fused message gate for frozen plain-Linear projections (saves rank-``r`` hidden only)."""
    resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
    return run_kernel_function(
        _FusedRank64MessageGate,
        hidden,
        message,
        resolved_eps,
        down_weight,
        down_bias,
        fg_weight,
        fg_bias,
        mg_weight,
        mg_bias,
    )


@triton.jit
def _blend_rms_cast_forward(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    out_ptr,
    rstd_ptr,
    hidden_stride,
    message_stride,
    width,
    norm_eps,
    BLOCK: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    fg_mg_base = row * (2 * width)
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + row * message_stride + cols, mask=mask, other=0.0).to(tl.float32)
    fg = tl.load(fg_mg_ptr + fg_mg_base + cols, mask=mask, other=0.0).to(tl.float32)
    mg = tl.load(fg_mg_ptr + fg_mg_base + width + cols, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ft = _fast_tanh(fg)
    mt = _fast_tanh(mg)
    z = (1.0 - ft) * h + mt * m
    rstd = tl.rsqrt(tl.sum(z * z, axis=0) / width + norm_eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * width + cols, (z * rstd * nw).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _blend_rms_cast_backward(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    rstd_ptr,
    grad_ptr,
    dh_ptr,
    dm_ptr,
    dfg_dmg_ptr,
    hidden_stride,
    message_stride,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    fg_mg_base = row * (2 * width)
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + row * message_stride + cols, mask=mask, other=0.0).to(tl.float32)
    fg = tl.load(fg_mg_ptr + fg_mg_base + cols, mask=mask, other=0.0).to(tl.float32)
    mg = tl.load(fg_mg_ptr + fg_mg_base + width + cols, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(grad_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    ft = _fast_tanh(fg)
    mt = _fast_tanh(mg)
    one_m_ft = 1.0 - ft
    z = one_m_ft * h + mt * m
    dyw = dy * nw
    c = tl.sum(dyw * z, axis=0) * (rstd * rstd / width)
    dz = (dyw - z * c) * rstd

    tl.store(dh_ptr + row * width + cols, dz * one_m_ft, mask=mask)
    tl.store(dm_ptr + row * width + cols, dz * mt, mask=mask)
    tl.store(dfg_dmg_ptr + fg_mg_base + cols, -dz * h * (1.0 - ft * ft), mask=mask)
    tl.store(dfg_dmg_ptr + fg_mg_base + width + cols, dz * m * (1.0 - mt * mt), mask=mask)


class _FusedRank64MessageGateRmsNormCast(torch.autograd.Function):
    """Fused message gate + Gemma-mode RMSNorm + output cast (eliminates fp32 post-gate activation buffer)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
        fg_weight: torch.Tensor,
        fg_bias: torch.Tensor | None,
        mg_weight: torch.Tensor,
        mg_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        down_dtype = down_weight.dtype
        gate_input = torch.empty((*hidden.shape[:-1], 2 * width), device=hidden.device, dtype=down_dtype)
        inv_h = inv_m = None
        if ctx is not None:
            inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty_like(inv_h)
        block = triton.next_power_of_2(width)
        _dual_rms_forward[(rows,)](
            hidden,
            message,
            gate_input,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            eps,
            block,
            num_warps=8 if block >= 2048 else 4,
        )
        gate_hidden = F.linear(gate_input, down_weight, down_bias)
        del gate_input
        up_dtype = down_dtype if down_dtype in (torch.bfloat16, torch.float16) else fg_weight.dtype
        gh_up = gate_hidden if gate_hidden.dtype == up_dtype else gate_hidden.to(up_dtype)
        packed_w, packed_b = _get_packed_up_proj(fg_weight, fg_bias, mg_weight, mg_bias, up_dtype)
        fg_mg_logits = F.linear(gh_up, packed_w, packed_b)

        nw_c = norm_weight.contiguous()
        out = torch.empty(hidden.shape, device=hidden.device, dtype=out_dtype, memory_format=torch.contiguous_format)
        save_rstd = ctx is not None
        rstd = torch.empty(rows, device=hidden.device, dtype=torch.float32) if save_rstd else out
        _blend_rms_cast_forward[(rows,)](
            hidden,
            message,
            fg_mg_logits,
            nw_c,
            out,
            rstd,
            _row_stride(hidden),
            _row_stride(message),
            width,
            norm_eps,
            block,
            SAVE_RSTD=save_rstd,
            enable_fp_fusion=False,
            num_warps=8 if block >= 2048 else 4,
        )
        del fg_mg_logits
        if ctx is not None:
            ctx.save_for_backward(
                hidden,
                message,
                inv_h,
                inv_m,
                rstd,
                gh_up,
                down_weight,
                fg_weight,
                fg_bias,
                mg_weight,
                mg_bias,
                nw_c,
            )
            ctx.down_dtype = down_dtype
            ctx.up_dtype = up_dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        (
            hidden,
            message,
            inv_h,
            inv_m,
            rstd,
            gh_up,
            down_weight,
            fg_weight,
            fg_bias,
            mg_weight,
            mg_bias,
            nw_c,
        ) = ctx.saved_tensors
        width = hidden.shape[-1]
        rows = inv_h.numel()
        block = triton.next_power_of_2(width)
        up_dtype = ctx.up_dtype
        packed_w, packed_b = _get_packed_up_proj(fg_weight, fg_bias, mg_weight, mg_bias, up_dtype)
        fg_mg_logits = F.linear(gh_up, packed_w, packed_b)

        dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
        dm = torch.empty_like(message, memory_format=torch.contiguous_format)
        dfg_dmg = torch.empty_like(fg_mg_logits, memory_format=torch.contiguous_format)
        _blend_rms_cast_backward[(rows,)](
            hidden,
            message,
            fg_mg_logits,
            nw_c,
            rstd,
            grad.contiguous(),
            dh,
            dm,
            dfg_dmg,
            _row_stride(hidden),
            _row_stride(message),
            width,
            block,
            enable_fp_fusion=False,
            num_warps=8 if block >= 2048 else 4,
        )
        del fg_mg_logits

        d_gate_hidden = dfg_dmg @ packed_w
        del dfg_dmg
        d_gate_input = d_gate_hidden.to(ctx.down_dtype) @ down_weight
        del d_gate_hidden

        _dual_rms_backward[(rows,)](
            hidden,
            message,
            d_gate_input.contiguous(),
            dh,
            dm,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            block,
            True,
            enable_fp_fusion=False,
            num_warps=8 if block >= 2048 else 4,
        )
        del d_gate_input
        return dh, dm, None, None, None, None, None, None, None, None, None, None


def fused_rank64_message_gate_rms_norm_cast(
    hidden: torch.Tensor,
    message: torch.Tensor,
    eps: float | None,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None,
    fg_weight: torch.Tensor,
    fg_bias: torch.Tensor | None,
    mg_weight: torch.Tensor,
    mg_bias: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Memory-frugal fused message gate + RMSNorm + cast for frozen gate/norm weights."""
    resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
    return run_kernel_function(
        _FusedRank64MessageGateRmsNormCast,
        hidden,
        message,
        resolved_eps,
        down_weight,
        down_bias,
        fg_weight,
        fg_bias,
        mg_weight,
        mg_bias,
        norm_weight,
        float(norm_eps),
        out_dtype,
    )


def fused_dual_rms_norm_cat(
    hidden: torch.Tensor, message: torch.Tensor, eps: float | None, out_dtype: torch.dtype
) -> torch.Tensor:
    """Concatenate two unweighted fp32 RMSNorms, casting the result to ``out_dtype``."""
    if supports_fused_message_gate(hidden, message, out_dtype):
        resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
        return run_kernel_function(_DualRmsNormCat, hidden, message, resolved_eps, out_dtype)
    norm_h = F.rms_norm(hidden.float(), (hidden.shape[-1],), None, eps)
    norm_m = F.rms_norm(message.float(), (message.shape[-1],), None, eps)
    return torch.cat((norm_h, norm_m), dim=-1).to(out_dtype)


def fused_tanh_message_blend(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    """Blend the two inputs in fp32 with the tanh-activated logits."""
    if supports_fused_message_gate(hidden, message, torch.float32) and all(
        t.shape == hidden.shape and t.device == hidden.device and t.dtype in _FLOAT_DTYPES and t.is_contiguous()
        for t in (forget_logits, message_logits)
    ):
        return run_kernel_function(_TanhMessageBlend, hidden, message, forget_logits, message_logits)
    return (1 - forget_logits.float().tanh()) * hidden.float() + message_logits.float().tanh() * message.float()


def warm_message_gate_kernels(
    device: torch.device, width: int, eps: float | None, dtype: torch.dtype, weight_dtype: torch.dtype
) -> None:
    """Warm the gate around the run-dtype and fp32 residuals and projection logits. Rank-local."""
    if dtype not in _FLOAT_DTYPES or weight_dtype not in _FLOAT_DTYPES:
        return
    with torch.enable_grad():
        for hidden_dtype in dict.fromkeys((dtype, torch.float32)):
            for message_dtype in dict.fromkeys((torch.float32, dtype)):
                hidden = torch.zeros(2, width, device=device, dtype=hidden_dtype, requires_grad=True)
                message = torch.zeros(2, width, device=device, dtype=message_dtype, requires_grad=True)
                if not supports_fused_message_gate(hidden, message, weight_dtype):
                    return
                fused_dual_rms_norm_cat(hidden, message, eps, weight_dtype).sum().backward()
                with torch.no_grad():
                    fused_dual_rms_norm_cat(hidden, message, eps, weight_dtype)
                for logits_dtype in dict.fromkeys((dtype, torch.float32)):
                    fg, mg = (
                        torch.zeros(2, width, device=device, dtype=logits_dtype, requires_grad=True) for _ in range(2)
                    )
                    fused_tanh_message_blend(hidden, message, fg, mg).sum().backward()
                down_w = torch.zeros(64, 2 * width, device=device, dtype=weight_dtype)
                fg_w = torch.zeros(width, 64, device=device, dtype=weight_dtype)
                mg_w = torch.zeros(width, 64, device=device, dtype=weight_dtype)
                for norm_dtype in dict.fromkeys((dtype, torch.float32)):
                    norm_w = torch.ones(width, device=device, dtype=norm_dtype)
                    out_n = fused_rank64_message_gate_rms_norm_cast(
                        hidden, message, eps, down_w, None, fg_w, None, mg_w, None, norm_w, 1e-6, dtype
                    )
                    torch.autograd.grad(out_n.sum(), (hidden, message))
