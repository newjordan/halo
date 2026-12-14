"""Fused causal static depthwise short convolution for Inkling 2 with residual scaling and packed-document
restart isolation. Runs natively in ``[B, S, H]`` layout with zero transposes, zero fp32 intermediate buffers, and
skips weight/bias gradient reductions when the convolution parameters are frozen (e.g., LoRA SFT)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels import sm90_res_mg_cuda
from halo.kernels.dynamic_conv import _normalize_restarts
from halo.kernels.gradient_mode import run_kernel_function
from halo.kernels.inkling2_elementwise import fused_scaled_l2_clip

# Zero-spill SM90/SM100 tile for general fwd & bwd_dx (16x256 @ 8 warps = 0 stack spills).
_BLOCK_S = 16
_BLOCK_C = 256
_NUM_WARPS = 8
# Register shift-register tile for K=4 (1.09x reads vs 4.0x; 2.25-2.47x faster FWD, 1.92-2.11x faster BWD_DX, bit-exact).
_K4_SHIFT_BLOCK_S = 32
_K4_SHIFT_BLOCK_C = 256
_K4_SHIFT_NUM_WARPS = 4
_K4_HEAD_DIM = 128
_L2_CLIP_EPS = tl.constexpr(1e-6)
_DW_BLOCK_S = 32
_DW_BLOCK_C = 128
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _static_restarts(restarts, x):
    batch, seq_len = x.shape[:2]
    if restarts is not None and restarts.device != x.device:
        raise ValueError("restarts must be on the same device as x")
    # The decoder caches binary document flags. Reinterpret instead of launching two conversions per projection.
    if restarts is not None and restarts.dtype == torch.bool and restarts.shape in ((seq_len,), (batch, seq_len)):
        return restarts.contiguous().view(torch.uint8), 0 if restarts.ndim == 1 else seq_len
    return _normalize_restarts(restarts, batch, seq_len)


def _normalize_conv_mask(conv_mask: torch.Tensor | None, batch_size: int, seq_len: int) -> torch.Tensor | None:
    if conv_mask is None:
        return None
    if conv_mask.ndim == 2 and conv_mask.shape == (batch_size, seq_len):
        return conv_mask.ne(0).to(torch.uint8).contiguous()
    if conv_mask.ndim == 3 and conv_mask.shape == (batch_size, seq_len, 1):
        return conv_mask.squeeze(-1).ne(0).to(torch.uint8).contiguous()
    raise ValueError(f"conv_mask must have shape ({batch_size}, {seq_len})[, 1], got {tuple(conv_mask.shape)}")


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "restart_stride_b"])
def _static_conv_fwd_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    restarts_ptr,
    mask_ptr,
    add_residual_ptr,
    out_ptr,
    batch_size,
    seq_len,
    hidden,
    restart_stride_b,
    output_scale,
    KERNEL_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESTARTS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_ADD_RESIDUAL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_t = t_idx < seq_len
    in_c = c_idx < hidden
    in_tc = in_t[:, None] & in_c[None, :]
    restart_base = b * restart_stride_b

    # Residual is unmasked x[b, t, c]; convolution reads conv_mask-masked x[b, t - lag, c].
    x_self = tl.load(x_ptr + (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :], mask=in_tc, other=0.0).to(
        tl.float32
    )
    acc = x_self
    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + c_idx, mask=in_c, other=0.0).to(tl.float32)
        acc += bias_val[None, :]

    alive = in_t
    for lag in tl.static_range(0, KERNEL_SIZE):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        valid_tc = valid_t[:, None] & in_c[None, :]
        if lag == 0:
            x_val = x_self
        else:
            x_val = tl.load(
                x_ptr + (b * seq_len + src_t)[:, None] * hidden + c_idx[None, :],
                mask=valid_tc,
                other=0.0,
            ).to(tl.float32)
        if HAS_MASK:
            m_val = tl.load(mask_ptr + b * seq_len + src_t, mask=valid_t, other=0)
            x_val = tl.where((m_val != 0)[:, None], x_val, 0.0)
        # Conv1d causal weight[c, K - 1 - lag] multiplies x[t - lag].
        w_idx = c_idx * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag)
        w_val = tl.load(weight_ptr + w_idx, mask=in_c, other=0.0).to(tl.float32)
        acc += x_val * w_val[None, :]
        if HAS_RESTARTS and lag < KERNEL_SIZE - 1:
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=valid_t, other=0)
            alive = alive & (is_r == 0)

    out_off = (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :]
    if HAS_ADD_RESIDUAL:
        conv_out = (acc * output_scale).to(x_ptr.dtype.element_ty).to(tl.float32)
        res_val = tl.load(add_residual_ptr + out_off, mask=in_tc, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_off, conv_out + res_val, mask=in_tc)
    else:
        tl.store(out_ptr + out_off, acc * output_scale, mask=in_tc)


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "restart_stride_b"])
def _static_conv_bwd_dx_kernel(
    grad_out_ptr,
    weight_ptr,
    restarts_ptr,
    mask_ptr,
    dx_ptr,
    d_add_residual_ptr,
    batch_size,
    seq_len,
    hidden,
    restart_stride_b,
    output_scale,
    KERNEL_SIZE: tl.constexpr,
    HAS_RESTARTS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    WRITE_D_ADD_RESIDUAL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_s = s_idx < seq_len
    in_c = c_idx < hidden
    in_sc = in_s[:, None] & in_c[None, :]
    restart_base = b * restart_stride_b
    out_off = (b * seq_len + s_idx)[:, None] * hidden + c_idx[None, :]

    g_self = tl.load(grad_out_ptr + out_off, mask=in_sc, other=0.0).to(tl.float32)
    if WRITE_D_ADD_RESIDUAL:
        tl.store(d_add_residual_ptr + out_off, g_self, mask=in_sc)

    conv_grad = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
    alive = in_s
    for lag in tl.static_range(0, KERNEL_SIZE):
        dst_t = s_idx + lag
        in_dst = dst_t < seq_len
        if HAS_RESTARTS and lag > 0:
            is_r = tl.load(restarts_ptr + restart_base + dst_t, mask=in_dst & alive, other=0)
            alive = alive & (is_r == 0)
        valid_t = in_dst & alive
        valid_tc = valid_t[:, None] & in_c[None, :]
        if lag == 0:
            g_val = g_self
        else:
            g_val = tl.load(
                grad_out_ptr + (b * seq_len + dst_t)[:, None] * hidden + c_idx[None, :],
                mask=valid_tc,
                other=0.0,
            ).to(tl.float32)
        w_idx = c_idx * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag)
        w_val = tl.load(weight_ptr + w_idx, mask=in_c, other=0.0).to(tl.float32)
        conv_grad += g_val * w_val[None, :]

    if HAS_MASK:
        m_self = tl.load(mask_ptr + b * seq_len + s_idx, mask=in_s, other=0)
        conv_grad = tl.where((m_self != 0)[:, None], conv_grad, 0.0)

    dx = (g_self + conv_grad) * output_scale
    tl.store(dx_ptr + out_off, dx, mask=in_sc)


def _conv_rows(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    # Only the channel plane must be dense. A BSHD adjoint can have permuted heads.
    if x.stride(-1) != 1 or (x.ndim == 4 and x.stride(2) != x.shape[3]):
        x = x.contiguous()
    return x, x.stride(0), x.stride(1)


@triton.jit
def _conv_source(rows, b, seq_len, hidden):
    if isinstance(rows, tl.tuple):
        src, stride_b, stride_s = rows
        return src + b * stride_b, stride_s
    else:
        return rows + b * seq_len * hidden, hidden


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "restart_stride_b"])
def _static_conv_k4_shift_fwd_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    restarts_ptr,
    mask_ptr,
    add_residual_ptr,
    out_ptr,
    batch_size,
    seq_len,
    hidden,
    restart_stride_b,
    output_scale,
    HAS_BIAS: tl.constexpr,
    HAS_RESTARTS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_ADD_RESIDUAL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    _k4_shift_fwd(
        x_ptr, weight_ptr, bias_ptr, restarts_ptr, mask_ptr, add_residual_ptr, out_ptr, None,
        seq_len, hidden, restart_stride_b, output_scale, None, HAS_BIAS, HAS_RESTARTS, HAS_MASK,
        HAS_ADD_RESIDUAL, None, BLOCK_S, BLOCK_C,
    )


@triton.jit(do_not_specialize=["seq_len", "hidden", "restart_stride_b"])
def _k4_head_norm_fwd_kernel(
    x_ptr, weight_ptr, bias_ptr, restarts_ptr, out_ptr, scale_ptr,
    seq_len, hidden, restart_stride_b, output_scale, threshold_or_eps,
    HAS_BIAS: tl.constexpr, HAS_RESTARTS: tl.constexpr, NORM_MODE: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    _k4_shift_fwd(
        x_ptr, weight_ptr, bias_ptr, restarts_ptr, None, None, out_ptr, scale_ptr,
        seq_len, hidden, restart_stride_b, output_scale, threshold_or_eps, HAS_BIAS, HAS_RESTARTS,
        False, False, NORM_MODE, BLOCK_S, BLOCK_C,
    )


@triton.jit
def _k4_shift_fwd(
    x_ptr, weight_ptr, bias_ptr, restarts_ptr, mask_ptr, add_residual_ptr, out_ptr, scale_ptr,
    seq_len, hidden, restart_stride_b, output_scale, threshold_or_eps,
    HAS_BIAS: tl.constexpr, HAS_RESTARTS: tl.constexpr, HAS_MASK: tl.constexpr,
    HAS_ADD_RESIDUAL: tl.constexpr, NORM_MODE: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Load the four weights and three halo rows once per CTA; a normalized tile spans exactly one head."""
    b = tl.program_id(0).to(tl.int64)
    s0 = tl.program_id(1).to(tl.int64) * BLOCK_S
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_c = c_idx < hidden
    h64 = hidden.to(tl.int64)
    row_base = b * seq_len * h64 + c_idx
    src, stride_s = _conv_source(x_ptr, b, seq_len, hidden)

    w0 = tl.load(weight_ptr + c_idx * 4 + 3, mask=in_c, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + c_idx * 4 + 2, mask=in_c, other=0.0).to(tl.float32)
    w2 = tl.load(weight_ptr + c_idx * 4 + 1, mask=in_c, other=0.0).to(tl.float32)
    w3 = tl.load(weight_ptr + c_idx * 4 + 0, mask=in_c, other=0.0).to(tl.float32)
    bias_val = (
        tl.load(bias_ptr + c_idx, mask=in_c, other=0.0).to(tl.float32)
        if HAS_BIAS
        else tl.zeros((BLOCK_C,), dtype=tl.float32)
    )

    t_m3 = s0 - 3
    t_m2 = s0 - 2
    t_m1 = s0 - 1
    v_m3 = (t_m3 >= 0) & (t_m3 < seq_len)
    v_m2 = (t_m2 >= 0) & (t_m2 < seq_len)
    v_m1 = (t_m1 >= 0) & (t_m1 < seq_len)
    x_m3 = tl.load(src + t_m3 * stride_s + c_idx, mask=v_m3 & in_c, other=0.0).to(tl.float32)
    x_m2 = tl.load(src + t_m2 * stride_s + c_idx, mask=v_m2 & in_c, other=0.0).to(tl.float32)
    x_m1 = tl.load(src + t_m1 * stride_s + c_idx, mask=v_m1 & in_c, other=0.0).to(tl.float32)

    if HAS_MASK:
        m_base = mask_ptr + b * seq_len
        x_m3 = tl.where(tl.load(m_base + t_m3, mask=v_m3, other=0) != 0, x_m3, 0.0)
        x_m2 = tl.where(tl.load(m_base + t_m2, mask=v_m2, other=0) != 0, x_m2, 0.0)
        x_m1 = tl.where(tl.load(m_base + t_m1, mask=v_m1, other=0) != 0, x_m1, 0.0)

    r_m2 = tl.full((), 0, dtype=tl.int32)
    r_m1 = tl.full((), 0, dtype=tl.int32)
    if HAS_RESTARTS:
        r_base = restarts_ptr + b * restart_stride_b
        r_m2 = tl.load(r_base + t_m2, mask=v_m2, other=0).to(tl.int32)
        r_m1 = tl.load(r_base + t_m1, mask=v_m1, other=0).to(tl.int32)

    n_steps = tl.minimum(BLOCK_S, tl.maximum(seq_len - s0, 0)).to(tl.int32)
    for i in range(0, n_steps):
        t = s0 + i
        off = row_base + t * h64
        x_self = tl.load(src + t * stride_s + c_idx, mask=in_c, other=0.0).to(tl.float32)
        x_cur = x_self
        if HAS_MASK:
            m_cur = tl.load(mask_ptr + b * seq_len + t)
            x_cur = tl.where(m_cur != 0, x_self, 0.0)

        acc = x_self
        if HAS_BIAS:
            acc = acc + bias_val
        acc = acc + x_cur * w0

        if HAS_RESTARTS:
            r_cur = tl.load(restarts_ptr + b * restart_stride_b + t).to(tl.int32)
            a1 = r_cur == 0
            a2 = a1 & (r_m1 == 0)
            a3 = a2 & (r_m2 == 0)
            acc = acc + tl.where(a1, x_m1, 0.0) * w1
            acc = acc + tl.where(a2, x_m2, 0.0) * w2
            acc = acc + tl.where(a3, x_m3, 0.0) * w3
            r_m2 = r_m1
            r_m1 = r_cur
        else:
            acc = acc + x_m1 * w1
            acc = acc + x_m2 * w2
            acc = acc + x_m3 * w3

        if NORM_MODE is not None:
            # Match the activation cast between short convolution and normalization.
            y = (acc * output_scale).to(src.dtype.element_ty).to(tl.float32)
            sq = tl.sum(y * y, axis=0)
            if NORM_MODE == "l2_clip":
                scale = tl.minimum(threshold_or_eps / (tl.sqrt(sq) + _L2_CLIP_EPS), 1.0)
            else:
                scale = tl.rsqrt(sq / BLOCK_C + threshold_or_eps)
            tl.store(out_ptr + off, y * scale)
            tl.store(scale_ptr + (b * seq_len + t) * tl.num_programs(2) + tl.program_id(2), scale)
        elif HAS_ADD_RESIDUAL:
            conv_out = (acc * output_scale).to(src.dtype.element_ty).to(tl.float32)
            res_val = tl.load(add_residual_ptr + off, mask=in_c, other=0.0).to(tl.float32)
            tl.store(out_ptr + off, conv_out + res_val, mask=in_c)
        else:
            tl.store(out_ptr + off, acc * output_scale, mask=in_c)

        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_cur


@triton.jit
def _norm_bwd_step(
    g_ptr, y_ptr, s_ptr, row_off, s_off, valid, NORM_MODE: tl.constexpr, threshold, HEAD_DIM: tl.constexpr,
):
    g = tl.load(g_ptr, mask=valid, other=0.0).to(tl.float32)
    if NORM_MODE is not None:
        y_hat = tl.load(y_ptr + row_off, mask=valid, other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + s_off, mask=valid, other=0.0)
        dot = tl.sum(g * y_hat, axis=0)
        if NORM_MODE == "l2_clip":
            # Halo adds epsilon after sqrt: s = T / (r + eps), so s² r (r + eps) = T (T - eps s).
            denom = threshold * (threshold - _L2_CLIP_EPS * scale)
            proj = tl.where(denom > 0.0, dot / denom, 0.0)
            dy = tl.where(scale < 1.0, scale * (g - proj * y_hat), g)
        else:
            dy = scale * (g - (dot / HEAD_DIM) * y_hat)
        g = dy.to(g_ptr.dtype.element_ty).to(tl.float32)
    return g


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "restart_stride_b"])
def _static_conv_k4_shift_bwd_dx_kernel(
    grad_out_ptr,
    weight_ptr,
    restarts_ptr,
    mask_ptr,
    dx_ptr,
    d_add_residual_ptr,
    batch_size,
    seq_len,
    hidden,
    restart_stride_b,
    output_scale,
    HAS_RESTARTS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    WRITE_D_ADD_RESIDUAL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    _k4_shift_bwd_dx(
        grad_out_ptr, weight_ptr, restarts_ptr, mask_ptr, dx_ptr, d_add_residual_ptr, None, None,
        seq_len, hidden, restart_stride_b, output_scale, None, HAS_RESTARTS, HAS_MASK,
        WRITE_D_ADD_RESIDUAL, None, BLOCK_S, BLOCK_C,
    )


@triton.jit(do_not_specialize=["seq_len", "hidden", "restart_stride_b"])
def _k4_head_norm_bwd_kernel(
    grad_out_ptr, weight_ptr, restarts_ptr, dx_ptr, out_ptr, scale_ptr,
    seq_len, hidden, restart_stride_b, output_scale, threshold_or_eps,
    HAS_RESTARTS: tl.constexpr, NORM_MODE: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    _k4_shift_bwd_dx(
        grad_out_ptr, weight_ptr, restarts_ptr, None, dx_ptr, None, out_ptr, scale_ptr,
        seq_len, hidden, restart_stride_b, output_scale, threshold_or_eps, HAS_RESTARTS, False,
        False, NORM_MODE, BLOCK_S, BLOCK_C,
    )


@triton.jit
def _k4_shift_bwd_dx(
    grad_out_ptr, weight_ptr, restarts_ptr, mask_ptr, dx_ptr, d_add_residual_ptr, out_ptr, scale_ptr,
    seq_len, hidden, restart_stride_b, output_scale, threshold_or_eps,
    HAS_RESTARTS: tl.constexpr, HAS_MASK: tl.constexpr, WRITE_D_ADD_RESIDUAL: tl.constexpr,
    NORM_MODE: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Shift the normalized gradients, including the three initial rows, through the causal adjoint."""
    b = tl.program_id(0).to(tl.int64)
    s0 = tl.program_id(1).to(tl.int64) * BLOCK_S
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_c = c_idx < hidden
    h64 = hidden.to(tl.int64)
    row_base = b * seq_len * h64 + c_idx
    grad, stride_s = _conv_source(grad_out_ptr, b, seq_len, hidden)

    w0 = tl.load(weight_ptr + c_idx * 4 + 3, mask=in_c, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + c_idx * 4 + 2, mask=in_c, other=0.0).to(tl.float32)
    w2 = tl.load(weight_ptr + c_idx * 4 + 1, mask=in_c, other=0.0).to(tl.float32)
    w3 = tl.load(weight_ptr + c_idx * 4 + 0, mask=in_c, other=0.0).to(tl.float32)

    t0 = s0
    t1 = s0 + 1
    t2 = s0 + 2
    heads = tl.num_programs(2)
    scale_base = b * seq_len * heads + tl.program_id(2)
    valid_c = in_c if NORM_MODE is None else True
    g0 = _norm_bwd_step(
        grad + t0 * stride_s + c_idx, out_ptr, scale_ptr, row_base + t0 * h64, scale_base + t0 * heads,
        (t0 < seq_len) & valid_c, NORM_MODE, threshold_or_eps, BLOCK_C,
    )
    g1 = _norm_bwd_step(
        grad + t1 * stride_s + c_idx, out_ptr, scale_ptr, row_base + t1 * h64, scale_base + t1 * heads,
        (t1 < seq_len) & valid_c, NORM_MODE, threshold_or_eps, BLOCK_C,
    )
    g2 = _norm_bwd_step(
        grad + t2 * stride_s + c_idx, out_ptr, scale_ptr, row_base + t2 * h64, scale_base + t2 * heads,
        (t2 < seq_len) & valid_c, NORM_MODE, threshold_or_eps, BLOCK_C,
    )

    r1 = tl.full((), 0, dtype=tl.int32)
    r2 = tl.full((), 0, dtype=tl.int32)
    if HAS_RESTARTS:
        r_base = restarts_ptr + b * restart_stride_b
        r1 = tl.load(r_base + t1, mask=(t1 < seq_len), other=0).to(tl.int32)
        r2 = tl.load(r_base + t2, mask=(t2 < seq_len), other=0).to(tl.int32)

    n_steps = tl.minimum(BLOCK_S, tl.maximum(seq_len - s0, 0)).to(tl.int32)
    for i in range(0, n_steps):
        t = s0 + i
        t3 = t + 3
        v3 = t3 < seq_len
        g3 = _norm_bwd_step(
            grad + t3 * stride_s + c_idx, out_ptr, scale_ptr, row_base + t3 * h64, scale_base + t3 * heads,
            v3 & valid_c, NORM_MODE, threshold_or_eps, BLOCK_C,
        )
        off = row_base + t * h64
        if WRITE_D_ADD_RESIDUAL:
            tl.store(d_add_residual_ptr + off, g0, mask=in_c)

        conv_grad = tl.zeros((BLOCK_C,), dtype=tl.float32)
        conv_grad = tl.fma(g0, w0, conv_grad)
        if HAS_RESTARTS:
            r3 = tl.load(restarts_ptr + b * restart_stride_b + t3, mask=v3, other=0).to(tl.int32)
            a1 = r1 == 0
            a2 = a1 & (r2 == 0)
            a3 = a2 & (r3 == 0)
            conv_grad = tl.fma(tl.where(a1, g1, 0.0), w1, conv_grad)
            conv_grad = tl.fma(tl.where(a2, g2, 0.0), w2, conv_grad)
            conv_grad = tl.fma(tl.where(a3, g3, 0.0), w3, conv_grad)
            r1 = r2
            r2 = r3
        else:
            conv_grad = tl.fma(g1, w1, conv_grad)
            conv_grad = tl.fma(g2, w2, conv_grad)
            conv_grad = tl.fma(g3, w3, conv_grad)

        if HAS_MASK:
            m_self = tl.load(mask_ptr + b * seq_len + t)
            conv_grad = tl.where(m_self != 0, conv_grad, 0.0)

        dx = (g0 + conv_grad) * output_scale
        tl.store(dx_ptr + off, dx, mask=in_c)

        g0 = g1
        g1 = g2
        g2 = g3


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "kernel_size", "restart_stride_b"])
def _static_conv_bwd_dw_partial_kernel(
    x_ptr,
    grad_out_ptr,
    restarts_ptr,
    mask_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    batch_size,
    seq_len,
    hidden,
    kernel_size,
    restart_stride_b,
    output_scale,
    COMPUTE_BIAS: tl.constexpr,
    HAS_RESTARTS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s_block = tl.program_id(1).to(tl.int64)
    n_s_blocks = tl.num_programs(1).to(tl.int64)
    t_idx = s_block * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_t = t_idx < seq_len
    in_c = c_idx < hidden
    in_tc = in_t[:, None] & in_c[None, :]
    restart_base = b * restart_stride_b

    src, stride_s = _conv_source(x_ptr, b, seq_len, hidden)
    grad, grad_stride_s = _conv_source(grad_out_ptr, b, seq_len, hidden)
    g_val = (
        tl.load(grad + t_idx[:, None] * grad_stride_s + c_idx[None, :], mask=in_tc, other=0.0).to(
            tl.float32
        )
        * output_scale
    )
    partial_idx = b * n_s_blocks + s_block
    if COMPUTE_BIAS:
        db = tl.sum(g_val, axis=0)
        tl.store(db_partial_ptr + partial_idx * hidden + c_idx, db, mask=in_c)

    alive = in_t
    for lag in range(0, kernel_size):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        valid_tc = valid_t[:, None] & in_c[None, :]
        x_val = tl.load(
            src + src_t[:, None] * stride_s + c_idx[None, :],
            mask=valid_tc,
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            m_val = tl.load(mask_ptr + b * seq_len + src_t, mask=valid_t, other=0)
            x_val = tl.where((m_val != 0)[:, None], x_val, 0.0)
        dw = tl.sum(g_val * x_val, axis=0)
        w_slot = kernel_size - 1 - lag
        tl.store(dw_partial_ptr + (partial_idx * hidden + c_idx) * kernel_size + w_slot, dw, mask=in_c)
        if HAS_RESTARTS:
            check_r = (lag < kernel_size - 1) & valid_t
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)


def static_short_conv_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    restarts: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    output_scale: float = 1.0,
    output_dtype: torch.dtype | None = None,
    add_residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference fp32 causal depthwise short convolution with residual, optional bias, mask, and restarts."""
    out_dtype = x.dtype if output_dtype is None else output_dtype
    batch_size, seq_len, hidden = x.shape
    kernel_size = weight.shape[-1]
    x_f = x.float()
    w_f = weight.float().reshape(hidden, kernel_size)
    masked = x_f
    if conv_mask is not None:
        m = conv_mask.ne(0).float()
        if m.ndim == 2:
            m = m.unsqueeze(-1)
        masked = masked * m
    acc = x_f.clone()
    if bias is not None:
        acc = acc + bias.float().view(1, 1, hidden)

    restarts_b = None
    if restarts is not None:
        restarts_b = restarts.ne(0)
        if restarts_b.ndim == 1:
            restarts_b = restarts_b.unsqueeze(0).expand(batch_size, seq_len)

    alive = torch.ones((batch_size, seq_len), dtype=torch.bool, device=x.device)
    for lag in range(kernel_size):
        w_lag = w_f[:, kernel_size - 1 - lag].view(1, 1, hidden)
        if lag == 0:
            shifted = masked
            valid = alive
        else:
            shifted = torch.zeros_like(masked)
            shifted[:, lag:, :] = masked[:, :-lag, :]
            valid = alive.clone()
            valid[:, :lag] = False
        acc = acc + shifted * w_lag * valid.unsqueeze(-1).float()
        if restarts_b is not None and lag < kernel_size - 1:
            if lag == 0:
                alive = alive & (~restarts_b)
            else:
                r_shift = torch.zeros_like(restarts_b)
                r_shift[:, lag:] = restarts_b[:, :-lag]
                alive = alive & (~r_shift)
    if add_residual is not None:
        conv_out = (acc * output_scale).to(x.dtype)
        return (add_residual.float() + conv_out.float()).to(out_dtype)
    return (acc * output_scale).to(out_dtype)


def _launch_static_conv_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    restarts_u8: torch.Tensor | None,
    restart_stride_b: int,
    mask_u8: torch.Tensor | None,
    add_residual: torch.Tensor | None,
    output_scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    batch_size, seq_len, hidden = x.shape
    kernel_size = weight.shape[-1]
    out = torch.empty((batch_size, seq_len, hidden), device=x.device, dtype=out_dtype)
    if x.numel() == 0:
        return out
    if kernel_size == 4 and mask_u8 is None and sm90_res_mg_cuda.try_conv4(
        x, weight, restarts_u8, restart_stride_b, out, output_scale, bias=bias, residual=add_residual
    ):
        return out
    if kernel_size == 4:
        grid = (batch_size, triton.cdiv(seq_len, _K4_SHIFT_BLOCK_S), triton.cdiv(hidden, _K4_SHIFT_BLOCK_C))
        _static_conv_k4_shift_fwd_kernel[grid](
            _conv_rows(x),
            weight,
            bias if bias is not None else weight,
            restarts_u8 if restarts_u8 is not None else x,
            mask_u8 if mask_u8 is not None else x,
            add_residual if add_residual is not None else x,
            out,
            batch_size,
            seq_len,
            hidden,
            restart_stride_b,
            output_scale,
            HAS_BIAS=bias is not None,
            HAS_RESTARTS=restarts_u8 is not None,
            HAS_MASK=mask_u8 is not None,
            HAS_ADD_RESIDUAL=add_residual is not None,
            BLOCK_S=_K4_SHIFT_BLOCK_S,
            BLOCK_C=_K4_SHIFT_BLOCK_C,
            num_warps=_K4_SHIFT_NUM_WARPS,
        )
        return out
    grid = (batch_size, triton.cdiv(seq_len, _BLOCK_S), triton.cdiv(hidden, _BLOCK_C))
    _static_conv_fwd_kernel[grid](
        x.contiguous(),
        weight,
        bias if bias is not None else weight,
        restarts_u8 if restarts_u8 is not None else x,
        mask_u8 if mask_u8 is not None else x,
        add_residual if add_residual is not None else x,
        out,
        batch_size,
        seq_len,
        hidden,
        restart_stride_b,
        output_scale,
        KERNEL_SIZE=kernel_size,
        HAS_BIAS=bias is not None,
        HAS_RESTARTS=restarts_u8 is not None,
        HAS_MASK=mask_u8 is not None,
        HAS_ADD_RESIDUAL=add_residual is not None,
        BLOCK_S=_BLOCK_S,
        BLOCK_C=_BLOCK_C,
        num_warps=_NUM_WARPS,
    )
    return out


class _FusedStaticShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        add_residual: torch.Tensor | None,
        restarts_u8: torch.Tensor | None,
        restart_stride_b: int,
        mask_u8: torch.Tensor | None,
        output_scale: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        w_c = weight.reshape(weight.shape[0], weight.shape[-1]).contiguous()
        b_c = bias.contiguous() if bias is not None else None
        res_c = add_residual.contiguous() if add_residual is not None else None
        out = _launch_static_conv_fwd(
            x, w_c, b_c, restarts_u8, restart_stride_b, mask_u8, res_c, output_scale, out_dtype
        )
        if ctx is not None:
            needs_w = weight.requires_grad
            needs_b = bias is not None and bias.requires_grad
            ctx.save_for_backward(
                x if needs_w else None,
                w_c,
                restarts_u8,
                mask_u8,
            )
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None
            ctx.x_dtype = x.dtype
            ctx.add_res_dtype = res_c.dtype if res_c is not None else None
            ctx.has_bias = bias is not None
            ctx.needs_w = needs_w
            ctx.needs_b = needs_b
            ctx.restart_stride_b = restart_stride_b
            ctx.output_scale = output_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, w_c, restarts_u8, mask_u8 = ctx.saved_tensors
        grad_c = grad_out
        batch_size, seq_len, hidden = grad_c.shape
        kernel_size = w_c.shape[-1]

        need_dx = ctx.needs_input_grad[0]
        need_dres = ctx.add_res_dtype is not None and ctx.needs_input_grad[3]
        d_res = None
        write_dres_in_kernel = False
        if need_dres:
            if ctx.add_res_dtype == grad_c.dtype:
                d_res = grad_c
            elif need_dx:
                d_res = torch.empty((batch_size, seq_len, hidden), device=grad_c.device, dtype=ctx.add_res_dtype)
                write_dres_in_kernel = True
            else:
                d_res = grad_c.to(ctx.add_res_dtype)

        dx = None
        if need_dx:
            dx = torch.empty((batch_size, seq_len, hidden), device=grad_c.device, dtype=ctx.x_dtype)
            if grad_c.numel() and not (
                kernel_size == 4 and mask_u8 is None and sm90_res_mg_cuda.try_conv4(
                    grad_c, w_c, restarts_u8, ctx.restart_stride_b, dx, ctx.output_scale,
                    residual=d_res if write_dres_in_kernel else None, back=True,
                )
            ):
                if kernel_size == 4:
                    grid = (
                        batch_size,
                        triton.cdiv(seq_len, _K4_SHIFT_BLOCK_S),
                        triton.cdiv(hidden, _K4_SHIFT_BLOCK_C),
                    )
                    _static_conv_k4_shift_bwd_dx_kernel[grid](
                        _conv_rows(grad_c),
                        w_c,
                        restarts_u8 if restarts_u8 is not None else grad_c,
                        mask_u8 if mask_u8 is not None else grad_c,
                        dx,
                        d_res if write_dres_in_kernel else dx,
                        batch_size,
                        seq_len,
                        hidden,
                        ctx.restart_stride_b,
                        ctx.output_scale,
                        HAS_RESTARTS=restarts_u8 is not None,
                        HAS_MASK=mask_u8 is not None,
                        WRITE_D_ADD_RESIDUAL=write_dres_in_kernel,
                        BLOCK_S=_K4_SHIFT_BLOCK_S,
                        BLOCK_C=_K4_SHIFT_BLOCK_C,
                        num_warps=_K4_SHIFT_NUM_WARPS,
                    )
                else:
                    grid = (batch_size, triton.cdiv(seq_len, _BLOCK_S), triton.cdiv(hidden, _BLOCK_C))
                    _static_conv_bwd_dx_kernel[grid](
                        grad_c.contiguous(),
                        w_c,
                        restarts_u8 if restarts_u8 is not None else grad_c,
                        mask_u8 if mask_u8 is not None else grad_c,
                        dx,
                        d_res if write_dres_in_kernel else dx,
                        batch_size,
                        seq_len,
                        hidden,
                        ctx.restart_stride_b,
                        ctx.output_scale,
                        KERNEL_SIZE=kernel_size,
                        HAS_RESTARTS=restarts_u8 is not None,
                        HAS_MASK=mask_u8 is not None,
                        WRITE_D_ADD_RESIDUAL=write_dres_in_kernel,
                        BLOCK_S=_BLOCK_S,
                        BLOCK_C=_BLOCK_C,
                        num_warps=_NUM_WARPS,
                    )

        dw = None
        db = None
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]
        if (need_w or need_b) and grad_c.numel() > 0:
            n_s_blocks = triton.cdiv(seq_len, _DW_BLOCK_S)
            n_partials = batch_size * n_s_blocks
            if need_w:
                dw_partial = torch.empty((n_partials, hidden, kernel_size), device=grad_c.device, dtype=torch.float32)
                db_partial = (
                    torch.empty((n_partials, hidden), device=grad_c.device, dtype=torch.float32)
                    if need_b
                    else dw_partial
                )
                grid = (batch_size, n_s_blocks, triton.cdiv(hidden, _DW_BLOCK_C))
                _static_conv_bwd_dw_partial_kernel[grid](
                    _conv_rows(x),
                    _conv_rows(grad_c),
                    restarts_u8 if restarts_u8 is not None else grad_c,
                    mask_u8 if mask_u8 is not None else grad_c,
                    dw_partial,
                    db_partial,
                    batch_size,
                    seq_len,
                    hidden,
                    kernel_size,
                    ctx.restart_stride_b,
                    ctx.output_scale,
                    COMPUTE_BIAS=need_b,
                    HAS_RESTARTS=restarts_u8 is not None,
                    HAS_MASK=mask_u8 is not None,
                    BLOCK_S=_DW_BLOCK_S,
                    BLOCK_C=_DW_BLOCK_C,
                )
                dw = dw_partial.sum(dim=0).reshape(ctx.weight_shape).to(ctx.weight_dtype)
                if need_b:
                    db = db_partial.sum(dim=0).to(ctx.bias_dtype)
            elif need_b:
                db = (grad_c.float().sum(dim=(0, 1)) * ctx.output_scale).to(ctx.bias_dtype)
        elif need_w or need_b:
            if need_w:
                dw = torch.zeros(ctx.weight_shape, device=grad_c.device, dtype=ctx.weight_dtype)
            if need_b:
                db = torch.zeros((hidden,), device=grad_c.device, dtype=ctx.bias_dtype)

        return dx, dw, db, d_res, None, None, None, None, None


def supports_fused_static_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    add_residual: torch.Tensor | None = None,
) -> bool:
    return (
        x.is_cuda
        and weight.is_cuda
        and x.ndim in (2, 3)
        and x.dtype in _FLOAT_DTYPES
        and weight.dtype in _FLOAT_DTYPES
        and (bias is None or (bias.is_cuda and bias.dtype in _FLOAT_DTYPES))
        and (
            add_residual is None
            or (add_residual.is_cuda and add_residual.shape == x.shape and add_residual.dtype in _FLOAT_DTYPES)
        )
    )


def fused_static_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    restarts: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    output_scale: float = 1.0,
    output_dtype: torch.dtype | None = None,
    add_residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused static causal depthwise short convolution on [S,H] or [B,S,H], with optional residual add/cast."""
    out_dtype = x.dtype if output_dtype is None else output_dtype
    unbatched = x.ndim == 2
    if unbatched:
        x = x.unsqueeze(0)
        if add_residual is not None:
            add_residual = add_residual.unsqueeze(0)
        if conv_mask is not None:
            conv_mask = conv_mask.unsqueeze(0)
    if not supports_fused_static_short_conv(x, weight, bias, add_residual) or torch.compiler.is_compiling():
        out = static_short_conv_eager(
            x,
            weight,
            bias,
            restarts=restarts,
            conv_mask=conv_mask,
            output_scale=output_scale,
            output_dtype=out_dtype,
            add_residual=add_residual,
        )
    else:
        batch_size, seq_len, _ = x.shape
        restarts_u8, restart_stride_b = _static_restarts(restarts, x)
        mask_u8 = _normalize_conv_mask(conv_mask, batch_size, seq_len)
        out = run_kernel_function(
            _FusedStaticShortConv,
            x,
            weight,
            bias,
            add_residual,
            restarts_u8,
            restart_stride_b,
            mask_u8,
            float(output_scale),
            out_dtype,
        )
    return out.squeeze(0) if unbatched else out


class _FusedStaticShortConvK4HeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, restarts, restart_stride_b, output_scale, norm_mode, threshold_or_eps):
        batch, seq_len, hidden = x.shape
        heads = hidden // _K4_HEAD_DIM
        out = x.new_empty((batch, seq_len, heads, _K4_HEAD_DIM))
        scale = x.new_empty((batch, seq_len, heads), dtype=torch.float32)
        weight = weight.contiguous()
        if x.numel() and not sm90_res_mg_cuda.try_conv4(
            x, weight, restarts, restart_stride_b, out, output_scale, bias=bias,
            norm_mode=norm_mode, param=threshold_or_eps, scale=scale,
        ):
            grid = (batch, triton.cdiv(seq_len, _K4_SHIFT_BLOCK_S), heads)
            _k4_head_norm_fwd_kernel[grid](
                _conv_rows(x),
                weight,
                bias.contiguous() if bias is not None else None,
                restarts,
                out,
                scale,
                seq_len,
                hidden,
                restart_stride_b,
                output_scale,
                threshold_or_eps,
                HAS_BIAS=bias is not None,
                HAS_RESTARTS=restarts is not None,
                NORM_MODE=norm_mode,
                BLOCK_S=_K4_SHIFT_BLOCK_S,
                BLOCK_C=_K4_HEAD_DIM,
                num_warps=_K4_SHIFT_NUM_WARPS,
            )
        if ctx is not None:
            # Reuse attention's rounded BSHD output; neither the convolution input nor its output is retained.
            ctx.save_for_backward(out, scale, weight, restarts)
            ctx.restart_stride_b = restart_stride_b
            ctx.output_scale = output_scale
            ctx.norm_mode = norm_mode
            ctx.threshold_or_eps = threshold_or_eps
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        out, scale, weight, restarts = ctx.saved_tensors
        batch, seq_len, heads, head_dim = out.shape
        hidden = heads * head_dim
        dx = out.new_empty((batch, seq_len, hidden))
        if dx.numel() and not sm90_res_mg_cuda.try_conv4(
            grad_out, weight, restarts, ctx.restart_stride_b, dx, ctx.output_scale, back=True,
            norm_mode=ctx.norm_mode, param=ctx.threshold_or_eps, y=out, scale=scale,
        ):
            grid = (batch, triton.cdiv(seq_len, _K4_SHIFT_BLOCK_S), heads)
            _k4_head_norm_bwd_kernel[grid](
                _conv_rows(grad_out),
                weight,
                restarts,
                dx,
                out,
                scale,
                seq_len,
                hidden,
                ctx.restart_stride_b,
                ctx.output_scale,
                ctx.threshold_or_eps,
                HAS_RESTARTS=restarts is not None,
                NORM_MODE=ctx.norm_mode,
                BLOCK_S=_K4_SHIFT_BLOCK_S,
                BLOCK_C=_K4_HEAD_DIM,
                num_warps=_K4_SHIFT_NUM_WARPS,
            )
        return dx, None, None, None, None, None, None, None


def supports_fused_static_short_conv_k4_head_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    head_dim: int,
    conv_mask: torch.Tensor | None,
) -> bool:
    return (
        conv_mask is None
        and head_dim == _K4_HEAD_DIM
        and not torch.compiler.is_compiling()
        and supports_fused_static_short_conv(x, weight, bias)
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] % head_dim == 0
        and weight.shape == (x.shape[-1], 1, 4)
        and weight.device == x.device
        and not weight.requires_grad
        and (bias is None or (not bias.requires_grad and bias.shape == (x.shape[-1],) and bias.device == x.device))
    )


def fused_static_short_conv_k4_head_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    restarts: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    output_scale: float = 1.0,
    head_dim: int,
    norm_mode: str,
    threshold_or_eps: float,
) -> torch.Tensor:
    """Return contiguous BSHD keys or values, fusing frozen K=4 convolution and 128-wide head normalization."""
    if norm_mode not in ("l2_clip", "rms_norm"):
        raise ValueError(f"norm_mode must be 'l2_clip' or 'rms_norm', got {norm_mode!r}")
    if not supports_fused_static_short_conv_k4_head_norm(x, weight, bias, head_dim, conv_mask):
        y = fused_static_short_conv(x, weight, bias, restarts=restarts, conv_mask=conv_mask, output_scale=output_scale)
        y = y.unflatten(-1, (-1, head_dim))
        if norm_mode == "l2_clip":
            return fused_scaled_l2_clip(y, None, threshold_or_eps)
        return F.rms_norm(y, (head_dim,), None, threshold_or_eps)

    unbatched = x.ndim == 2
    if unbatched:
        x = x.unsqueeze(0)
    restarts, restart_stride_b = _static_restarts(restarts, x)
    out = run_kernel_function(
        _FusedStaticShortConvK4HeadNorm,
        x,
        weight,
        bias,
        restarts,
        restart_stride_b,
        float(output_scale),
        norm_mode,
        float(threshold_or_eps),
    )
    return out.squeeze(0) if unbatched else out


def warm_static_short_conv_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden: int,
    kernel_size: int,
    *,
    has_bias: bool = False,
    head_norm: bool = False,
) -> None:
    """Warm forward and dx kernels including residual adds and eligible K/V head norms before step 1."""
    # The single-tile inputs below warm Triton for long sequences and non-aligned views.
    if kernel_size == 4 and dtype == torch.bfloat16:
        sm90_res_mg_cuda.warm_kernels(device)
    x = torch.zeros((1, _BLOCK_S, hidden), device=device, dtype=dtype, requires_grad=True)
    w = torch.zeros((hidden, 1, kernel_size), device=device, dtype=weight_dtype)
    b = torch.zeros((hidden,), device=device, dtype=weight_dtype) if has_bias else None
    restarts = torch.zeros((_BLOCK_S,), device=device, dtype=torch.bool)
    res_same = torch.zeros((1, _BLOCK_S, hidden), device=device, dtype=dtype, requires_grad=True)
    res_fp32 = torch.zeros((1, _BLOCK_S, hidden), device=device, dtype=torch.float32, requires_grad=True)
    with torch.inference_mode(False), torch.enable_grad():
        for r in (None, restarts):
            out = fused_static_short_conv(x, w, b, restarts=r, output_scale=1.0)
            torch.autograd.grad(out, x, torch.ones_like(out))
            out_f32 = fused_static_short_conv(x, w, b, restarts=r, output_scale=1.0, output_dtype=torch.float32)
            torch.autograd.grad(out_f32, x, torch.ones_like(out_f32))
            out_pa = fused_static_short_conv(
                x, w, b, restarts=r, output_scale=1.0, output_dtype=torch.float32, add_residual=res_same
            )
            torch.autograd.grad(out_pa, (x, res_same), torch.ones_like(out_pa))
            out_pm = fused_static_short_conv(
                x, w, b, restarts=r, output_scale=1.0, output_dtype=dtype, add_residual=res_fp32
            )
            torch.autograd.grad(out_pm, (x, res_fp32), torch.ones_like(out_pm))
            if head_norm and supports_fused_static_short_conv_k4_head_norm(x, w, b, _K4_HEAD_DIM, None):
                for mode, param in (("l2_clip", 1.0), ("rms_norm", 1e-6)):
                    normalized = fused_static_short_conv_k4_head_norm(
                        x, w, b, restarts=r, head_dim=_K4_HEAD_DIM, norm_mode=mode, threshold_or_eps=param
                    )
                    torch.autograd.grad(normalized, x, torch.ones_like(normalized))
