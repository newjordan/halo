"""Fused Triton causal dynamic-tap depthwise short convolutions for Inkling 2 with packed-document restart isolation.
Reads the ``K`` causal taps directly in registers with zero ``unfold``/``flip``/``pad`` expansion; the decomposed entry
point also keeps ``static_weight[K, H]`` and ``dynamic_weights[B, S, num_heads, K]`` unexpanded across ``head_dim``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.gradient_mode import run_kernel_function

_BLOCK_S = 64
_BLOCK_C = 64
# Zero-spill SM90/SM100 tiles for Inkling-2 decomposed dynamic short conv (eliminates 296-672B local stack spills).
_DECOMP_FWD_BLOCK_S = 16
_DECOMP_BWD_DX_BLOCK_S = 8
_DECOMP_BWD_DW_BLOCK_S = 16
_MAX_BLOCK_D = 128


def _block_d(head_dim: int) -> int:
    return min(_MAX_BLOCK_D, max(16, triton.next_power_of_2(head_dim)))


def _normalize_restarts(
    restarts: torch.Tensor | None, batch_size: int, seq_len: int
) -> tuple[torch.Tensor | None, int]:
    """Validate optional document-restart flags ``[S]`` or ``[B, S]`` and return ``(uint8_contig, batch_stride)``."""
    if restarts is None:
        return None, 0
    if restarts.ndim == 1:
        if restarts.shape != (seq_len,):
            raise ValueError(f"1D restarts must have shape ({seq_len},), got {tuple(restarts.shape)}")
        return restarts.ne(0).to(torch.uint8).contiguous(), 0
    if restarts.ndim == 2:
        if restarts.shape != (batch_size, seq_len):
            raise ValueError(f"2D restarts must have shape ({batch_size}, {seq_len}), got {tuple(restarts.shape)}")
        return restarts.ne(0).to(torch.uint8).contiguous(), seq_len
    raise ValueError(f"restarts must be 1D [S] or 2D [B, S], got shape {tuple(restarts.shape)}")


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "kernel_size", "restart_stride_b"])
def _dynamic_conv_fwd_kernel(
    x_ptr,
    weights_ptr,
    restarts_ptr,
    out_ptr,
    batch_size,
    seq_len,
    hidden,
    kernel_size,
    restart_stride_b,
    HAS_RESTARTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_t = t_idx < seq_len
    in_c = c_idx < hidden
    alive = in_t
    restart_base = b * restart_stride_b
    acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

    for lag in range(0, kernel_size):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        valid_tc = valid_t[:, None] & in_c[None, :]
        x_val = tl.load(x_ptr + (b * seq_len + src_t)[:, None] * hidden + c_idx[None, :], mask=valid_tc, other=0.0).to(
            tl.float32
        )
        w_off = ((b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :]) * kernel_size + lag
        w_val = tl.load(weights_ptr + w_off, mask=valid_tc, other=0.0).to(tl.float32)
        acc += w_val * x_val
        if HAS_RESTARTS:
            check_r = (lag < kernel_size - 1) & valid_t
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)

    out_off = (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :]
    tl.store(out_ptr + out_off, acc, mask=in_t[:, None] & in_c[None, :])


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "kernel_size", "restart_stride_b"])
def _dynamic_conv_bwd_dx_kernel(
    grad_out_ptr,
    weights_ptr,
    restarts_ptr,
    dx_ptr,
    batch_size,
    seq_len,
    hidden,
    kernel_size,
    restart_stride_b,
    HAS_RESTARTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_s = s_idx < seq_len
    in_c = c_idx < hidden
    alive = in_s
    restart_base = b * restart_stride_b
    acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

    for lag in range(0, kernel_size):
        dst_t = s_idx + lag
        if HAS_RESTARTS:
            check_r = (lag > 0) & (dst_t < seq_len) & alive
            is_r = tl.load(restarts_ptr + restart_base + dst_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)
        valid_t = (dst_t < seq_len) & alive
        valid_tc = valid_t[:, None] & in_c[None, :]
        g_val = tl.load(
            grad_out_ptr + (b * seq_len + dst_t)[:, None] * hidden + c_idx[None, :], mask=valid_tc, other=0.0
        ).to(tl.float32)
        w_off = ((b * seq_len + dst_t)[:, None] * hidden + c_idx[None, :]) * kernel_size + lag
        w_val = tl.load(weights_ptr + w_off, mask=valid_tc, other=0.0).to(tl.float32)
        acc += w_val * g_val

    dx_off = (b * seq_len + s_idx)[:, None] * hidden + c_idx[None, :]
    tl.store(dx_ptr + dx_off, acc.to(dx_ptr.dtype.element_ty), mask=in_s[:, None] & in_c[None, :])


@triton.jit(do_not_specialize=["batch_size", "seq_len", "hidden", "kernel_size", "restart_stride_b"])
def _dynamic_conv_bwd_dw_kernel(
    grad_out_ptr,
    x_ptr,
    restarts_ptr,
    dw_ptr,
    batch_size,
    seq_len,
    hidden,
    kernel_size,
    restart_stride_b,
    HAS_RESTARTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    c_idx = (tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    in_t = t_idx < seq_len
    in_c = c_idx < hidden
    in_tc = in_t[:, None] & in_c[None, :]
    alive = in_t
    restart_base = b * restart_stride_b
    g_val = tl.load(grad_out_ptr + (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :], mask=in_tc, other=0.0).to(
        tl.float32
    )

    for lag in range(0, kernel_size):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        x_val = tl.load(
            x_ptr + (b * seq_len + src_t)[:, None] * hidden + c_idx[None, :],
            mask=valid_t[:, None] & in_c[None, :],
            other=0.0,
        ).to(tl.float32)
        dw = g_val * x_val
        dw_off = ((b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :]) * kernel_size + lag
        tl.store(dw_ptr + dw_off, dw.to(dw_ptr.dtype.element_ty), mask=in_tc)
        if HAS_RESTARTS:
            check_r = (lag < kernel_size - 1) & valid_t
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)


@triton.jit(do_not_specialize=["batch_size", "seq_len", "num_heads", "head_dim", "hidden", "restart_stride_b"])
def _decomposed_conv_fwd_kernel(
    x_ptr,
    static_w_ptr,
    dyn_w_ptr,
    restarts_ptr,
    residual_ptr,
    out_ptr,
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    hidden,
    restart_stride_b,
    output_scale,
    KERNEL_SIZE: tl.constexpr,
    HAS_RESTARTS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ADD_SELF_RESIDUAL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    t_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    d_idx = (tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
    in_t = t_idx < seq_len
    in_d = d_idx < head_dim
    in_td = in_t[:, None] & in_d[None, :]
    c_idx = h * head_dim + d_idx
    alive = in_t
    restart_base = b * restart_stride_b
    out_off = (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :]
    x_self = tl.load(x_ptr + out_off, mask=in_td, other=0.0).to(tl.float32)
    acc = x_self if ADD_SELF_RESIDUAL else tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for lag in tl.static_range(0, KERNEL_SIZE):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        if lag == 0:
            x_val = x_self
        else:
            x_val = tl.load(
                x_ptr + (b * seq_len + src_t)[:, None] * hidden + c_idx[None, :],
                mask=valid_t[:, None] & in_d[None, :],
                other=0.0,
            ).to(tl.float32)
        w_stat = tl.load(static_w_ptr + lag * hidden + c_idx, mask=in_d, other=0.0).to(tl.float32)
        w_dyn = tl.load(
            dyn_w_ptr + ((b * seq_len + t_idx) * num_heads + h) * KERNEL_SIZE + lag, mask=valid_t, other=0.0
        ).to(tl.float32)
        acc += (w_stat[None, :] + w_dyn[:, None]) * x_val
        if HAS_RESTARTS and lag < KERNEL_SIZE - 1:
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=valid_t, other=0)
            alive = alive & (is_r == 0)

    if HAS_RESIDUAL:
        res = tl.load(residual_ptr + out_off, mask=in_td, other=0.0).to(tl.float32)
        acc = (acc + res) * output_scale
    else:
        acc = acc * output_scale
    tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty), mask=in_td)


@triton.jit(do_not_specialize=["batch_size", "seq_len", "num_heads", "head_dim", "hidden", "restart_stride_b"])
def _decomposed_conv_bwd_dx_kernel(
    grad_out_ptr,
    static_w_ptr,
    dyn_w_ptr,
    restarts_ptr,
    dx_ptr,
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    hidden,
    restart_stride_b,
    output_scale,
    KERNEL_SIZE: tl.constexpr,
    HAS_RESTARTS: tl.constexpr,
    ADD_SELF_RESIDUAL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    s_idx = (tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    d_idx = (tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
    in_s = s_idx < seq_len
    in_d = d_idx < head_dim
    in_sd = in_s[:, None] & in_d[None, :]
    c_idx = h * head_dim + d_idx
    alive = in_s
    restart_base = b * restart_stride_b
    dx_off = (b * seq_len + s_idx)[:, None] * hidden + c_idx[None, :]
    g_self = tl.load(grad_out_ptr + dx_off, mask=in_sd, other=0.0).to(tl.float32) * output_scale
    acc = g_self if ADD_SELF_RESIDUAL else tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    for lag in tl.static_range(0, KERNEL_SIZE):
        dst_t = s_idx + lag
        if HAS_RESTARTS and lag > 0:
            check_r = (dst_t < seq_len) & alive
            is_r = tl.load(restarts_ptr + restart_base + dst_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)
        valid_t = (dst_t < seq_len) & alive
        if lag == 0:
            g_val = g_self
        else:
            g_val = (
                tl.load(
                    grad_out_ptr + (b * seq_len + dst_t)[:, None] * hidden + c_idx[None, :],
                    mask=valid_t[:, None] & in_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                * output_scale
            )
        w_stat = tl.load(static_w_ptr + lag * hidden + c_idx, mask=in_d, other=0.0).to(tl.float32)
        w_dyn = tl.load(
            dyn_w_ptr + ((b * seq_len + dst_t) * num_heads + h) * KERNEL_SIZE + lag, mask=valid_t, other=0.0
        ).to(tl.float32)
        acc += (w_stat[None, :] + w_dyn[:, None]) * g_val

    tl.store(dx_ptr + dx_off, acc.to(dx_ptr.dtype.element_ty), mask=in_sd)


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "seq_len",
        "num_heads",
        "head_dim",
        "hidden",
        "kernel_size",
        "num_t_groups",
        "restart_stride_b",
    ]
)
def _decomposed_conv_bwd_dw_kernel(
    grad_out_ptr,
    x_ptr,
    restarts_ptr,
    dstatic_partial_ptr,
    ddyn_ptr,
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    hidden,
    kernel_size,
    num_t_groups,
    restart_stride_b,
    output_scale,
    HAS_RESTARTS: tl.constexpr,
    COMPUTE_DSTATIC: tl.constexpr,
    COMPUTE_DDYN: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    t_group = tl.program_id(1).to(tl.int64)
    t_idx = t_group * BLOCK_S + tl.arange(0, BLOCK_S)
    in_t = t_idx < seq_len
    alive = in_t
    restart_base = b * restart_stride_b

    for lag in range(0, kernel_size):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        dw_dyn_acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for d_start in range(0, head_dim, BLOCK_D):
            d_idx = (d_start + tl.arange(0, BLOCK_D)).to(tl.int64)
            in_d = d_idx < head_dim
            c_idx = h * head_dim + d_idx
            valid_td = valid_t[:, None] & in_d[None, :]
            g_val = (
                tl.load(
                    grad_out_ptr + (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :],
                    mask=valid_td,
                    other=0.0,
                ).to(tl.float32)
                * output_scale
            )
            x_val = tl.load(
                x_ptr + (b * seq_len + src_t)[:, None] * hidden + c_idx[None, :],
                mask=valid_td,
                other=0.0,
            ).to(tl.float32)
            prod = g_val * x_val
            if COMPUTE_DDYN:
                dw_dyn_acc += tl.sum(prod, axis=1)
            if COMPUTE_DSTATIC:
                dw_stat = tl.sum(prod, axis=0)
                dstat_off = ((b * num_t_groups + t_group) * kernel_size + lag) * hidden + c_idx
                tl.store(dstatic_partial_ptr + dstat_off, dw_stat, mask=in_d)
        if COMPUTE_DDYN:
            ddyn_off = ((b * seq_len + t_idx) * num_heads + h) * kernel_size + lag
            tl.store(ddyn_ptr + ddyn_off, dw_dyn_acc.to(ddyn_ptr.dtype.element_ty), mask=in_t)
        if HAS_RESTARTS:
            check_r = (lag < kernel_size - 1) & valid_t
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "seq_len",
        "num_heads",
        "head_dim",
        "hidden",
        "kernel_size",
        "num_t_groups",
        "restart_stride_b",
    ]
)
def _decomposed_conv_bwd_dw_hoisted_kernel(
    grad_out_ptr,
    x_ptr,
    restarts_ptr,
    dstatic_partial_ptr,
    ddyn_ptr,
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    hidden,
    kernel_size,
    num_t_groups,
    restart_stride_b,
    output_scale,
    HAS_RESTARTS: tl.constexpr,
    COMPUTE_DSTATIC: tl.constexpr,
    COMPUTE_DDYN: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-load hoisted ``g_val`` backward for ``head_dim <= BLOCK_D`` (SM100 REG:80 STACK:0, ~5.3x faster)."""
    bh = tl.program_id(0).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    t_group = tl.program_id(1).to(tl.int64)
    t_idx = t_group * BLOCK_S + tl.arange(0, BLOCK_S)
    in_t = t_idx < seq_len
    d_idx = tl.arange(0, BLOCK_D).to(tl.int64)
    in_d = d_idx < head_dim
    c_idx = h * head_dim + d_idx
    in_td = in_t[:, None] & in_d[None, :]
    restart_base = b * restart_stride_b

    g_val = (
        tl.load(grad_out_ptr + (b * seq_len + t_idx)[:, None] * hidden + c_idx[None, :], mask=in_td, other=0.0).to(
            tl.float32
        )
        * output_scale
    )
    alive = in_t
    for lag in range(0, kernel_size):
        src_t = t_idx - lag
        valid_t = (src_t >= 0) & alive
        valid_td = valid_t[:, None] & in_d[None, :]
        x_val = tl.load(
            x_ptr + (b * seq_len + src_t)[:, None] * hidden + c_idx[None, :],
            mask=valid_td,
            other=0.0,
        ).to(tl.float32)
        prod = g_val * x_val
        if COMPUTE_DDYN:
            ddyn_off = ((b * seq_len + t_idx) * num_heads + h) * kernel_size + lag
            tl.store(ddyn_ptr + ddyn_off, tl.sum(prod, axis=1).to(ddyn_ptr.dtype.element_ty), mask=in_t)
        if COMPUTE_DSTATIC:
            dstat_off = ((b * num_t_groups + t_group) * kernel_size + lag) * hidden + c_idx
            tl.store(dstatic_partial_ptr + dstat_off, tl.sum(prod, axis=0), mask=in_d)
        if HAS_RESTARTS:
            check_r = (lag < kernel_size - 1) & valid_t
            is_r = tl.load(restarts_ptr + restart_base + src_t, mask=check_r, other=0)
            alive = alive & (is_r == 0)


class _DynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weights: torch.Tensor, restarts: torch.Tensor | None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"x must have shape (batch, seq_len, hidden), got {tuple(x.shape)}")
        batch_size, seq_len, hidden = x.shape
        orig_weights_shape = tuple(weights.shape)
        if weights.ndim == 5:
            if weights.shape[:2] != (batch_size, seq_len) or weights.shape[2] * weights.shape[3] != hidden:
                raise ValueError(
                    f"5D weights shape {orig_weights_shape} does not match x shape {(batch_size, seq_len, hidden)}"
                )
            kernel_size = weights.shape[4]
        elif weights.ndim == 4:
            if weights.shape[:3] != (batch_size, seq_len, hidden):
                raise ValueError(
                    f"4D weights shape {orig_weights_shape} does not match x shape {(batch_size, seq_len, hidden)}"
                )
            kernel_size = weights.shape[3]
        else:
            raise ValueError(f"weights must be 4D [B, S, H, K] or 5D [B, S, H_kv, D, K], got {orig_weights_shape}")
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}")

        restarts_u8, restart_stride_b = _normalize_restarts(restarts, batch_size, seq_len)
        x_contig = x.contiguous()
        w_flat = weights.contiguous().view(batch_size, seq_len, hidden, kernel_size)
        out = torch.empty(batch_size, seq_len, hidden, device=x.device, dtype=torch.float32)
        if batch_size > 0 and seq_len > 0 and hidden > 0:
            grid = (batch_size, triton.cdiv(seq_len, _BLOCK_S), triton.cdiv(hidden, _BLOCK_C))
            _dynamic_conv_fwd_kernel[grid](
                x_contig,
                w_flat,
                restarts_u8 if restarts_u8 is not None else x_contig,
                out,
                batch_size,
                seq_len,
                hidden,
                kernel_size,
                restart_stride_b,
                HAS_RESTARTS=restarts_u8 is not None,
                BLOCK_S=_BLOCK_S,
                BLOCK_C=_BLOCK_C,
            )
        if ctx is not None:
            ctx.save_for_backward(x_contig, w_flat, restarts_u8)
            ctx.orig_weights_shape = orig_weights_shape
            ctx.restart_stride_b = restart_stride_b
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_contig, w_flat, restarts_u8 = ctx.saved_tensors
        batch_size, seq_len, hidden, kernel_size = w_flat.shape
        needs_dx, needs_dw = ctx.needs_input_grad[:2]
        dx = torch.empty_like(x_contig) if needs_dx else None
        dw = torch.empty_like(w_flat) if needs_dw else None
        if batch_size == 0 or seq_len == 0 or hidden == 0:
            return dx, None if dw is None else dw.view(ctx.orig_weights_shape), None

        grad_contig = grad_out.contiguous()
        has_restarts = restarts_u8 is not None
        restarts_arg = restarts_u8 if has_restarts else x_contig
        grid = (batch_size, triton.cdiv(seq_len, _BLOCK_S), triton.cdiv(hidden, _BLOCK_C))
        if needs_dx:
            _dynamic_conv_bwd_dx_kernel[grid](
                grad_contig,
                w_flat,
                restarts_arg,
                dx,
                batch_size,
                seq_len,
                hidden,
                kernel_size,
                ctx.restart_stride_b,
                HAS_RESTARTS=has_restarts,
                BLOCK_S=_BLOCK_S,
                BLOCK_C=_BLOCK_C,
            )
        if needs_dw:
            _dynamic_conv_bwd_dw_kernel[grid](
                grad_contig,
                x_contig,
                restarts_arg,
                dw,
                batch_size,
                seq_len,
                hidden,
                kernel_size,
                ctx.restart_stride_b,
                HAS_RESTARTS=has_restarts,
                BLOCK_S=_BLOCK_S,
                BLOCK_C=_BLOCK_C,
            )
        return dx, None if dw is None else dw.view(ctx.orig_weights_shape), None


class _DecomposedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        restarts: torch.Tensor | None,
        residual: torch.Tensor | None,
        add_self_residual: bool,
        output_scale: float,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"x must have shape (batch, seq_len, hidden), got {tuple(x.shape)}")
        batch_size, seq_len, hidden = x.shape
        if static_weight.ndim != 2 or static_weight.shape[1] != hidden:
            raise ValueError(
                f"static_weight must have shape (kernel_size, {hidden}), got {tuple(static_weight.shape)}"
            )
        kernel_size = static_weight.shape[0]
        if dynamic_weights.ndim != 4 or dynamic_weights.shape[:2] != (batch_size, seq_len):
            raise ValueError(
                f"dynamic_weights must have shape ({batch_size}, {seq_len}, num_heads, {kernel_size}), "
                f"got {tuple(dynamic_weights.shape)}"
            )
        num_heads = dynamic_weights.shape[2]
        if dynamic_weights.shape[3] != kernel_size or kernel_size < 1:
            raise ValueError(
                f"dynamic_weights kernel_size {dynamic_weights.shape[3]} does not match static_weight {kernel_size}"
            )
        if num_heads < 1 or hidden % num_heads != 0:
            raise ValueError(f"hidden ({hidden}) is not divisible by num_heads ({num_heads})")
        if add_self_residual and residual is not None:
            raise ValueError("add_self_residual and an explicit residual tensor cannot both be set")
        if residual is not None and residual.shape != x.shape:
            raise ValueError(f"residual shape {tuple(residual.shape)} does not match x shape {tuple(x.shape)}")

        head_dim = hidden // num_heads
        restarts_u8, restart_stride_b = _normalize_restarts(restarts, batch_size, seq_len)
        x_contig = x.contiguous()
        static_contig = static_weight.contiguous()
        dyn_contig = dynamic_weights.contiguous()
        res_contig = None if residual is None else residual.contiguous()
        out = torch.empty(batch_size, seq_len, hidden, device=x.device, dtype=output_dtype)

        if batch_size > 0 and seq_len > 0 and hidden > 0:
            block_d = _block_d(head_dim)
            grid = (batch_size * num_heads, triton.cdiv(seq_len, _DECOMP_FWD_BLOCK_S), triton.cdiv(head_dim, block_d))
            _decomposed_conv_fwd_kernel[grid](
                x_contig,
                static_contig,
                dyn_contig,
                restarts_u8 if restarts_u8 is not None else x_contig,
                res_contig if res_contig is not None else x_contig,
                out,
                batch_size,
                seq_len,
                num_heads,
                head_dim,
                hidden,
                restart_stride_b,
                output_scale,
                KERNEL_SIZE=kernel_size,
                HAS_RESTARTS=restarts_u8 is not None,
                HAS_RESIDUAL=res_contig is not None,
                ADD_SELF_RESIDUAL=add_self_residual,
                BLOCK_S=_DECOMP_FWD_BLOCK_S,
                BLOCK_D=block_d,
                num_warps=4,
            )

        if ctx is not None:
            ctx.save_for_backward(x_contig, static_contig, dyn_contig, restarts_u8)
            ctx.restart_stride_b = restart_stride_b
            ctx.add_self_residual = add_self_residual
            ctx.output_scale = output_scale
            ctx.residual_dtype = None if res_contig is None else res_contig.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_contig, static_contig, dyn_contig, restarts_u8 = ctx.saved_tensors
        batch_size, seq_len, hidden = x_contig.shape
        kernel_size = static_contig.shape[0]
        num_heads = dyn_contig.shape[2]
        head_dim = hidden // num_heads
        needs_dx, needs_dstatic, needs_ddyn = ctx.needs_input_grad[:3]
        needs_dres = bool(ctx.needs_input_grad[4] and ctx.residual_dtype is not None)

        dx = torch.empty_like(x_contig) if needs_dx else None
        dstatic = (
            torch.zeros(kernel_size, hidden, device=x_contig.device, dtype=static_contig.dtype)
            if needs_dstatic
            else None
        )
        ddyn = torch.empty_like(dyn_contig) if needs_ddyn else None
        dres = None

        if batch_size == 0 or seq_len == 0 or hidden == 0:
            if needs_dres:
                dres = torch.empty(batch_size, seq_len, hidden, device=x_contig.device, dtype=ctx.residual_dtype)
            return dx, dstatic, ddyn, None, dres, None, None, None

        grad_contig = grad_out.contiguous()
        has_restarts = restarts_u8 is not None
        restarts_arg = restarts_u8 if has_restarts else x_contig
        block_d = _block_d(head_dim)

        if needs_dx:
            grid_dx = (
                batch_size * num_heads,
                triton.cdiv(seq_len, _DECOMP_BWD_DX_BLOCK_S),
                triton.cdiv(head_dim, block_d),
            )
            _decomposed_conv_bwd_dx_kernel[grid_dx](
                grad_contig,
                static_contig,
                dyn_contig,
                restarts_arg,
                dx,
                batch_size,
                seq_len,
                num_heads,
                head_dim,
                hidden,
                ctx.restart_stride_b,
                ctx.output_scale,
                KERNEL_SIZE=kernel_size,
                HAS_RESTARTS=has_restarts,
                ADD_SELF_RESIDUAL=ctx.add_self_residual,
                BLOCK_S=_DECOMP_BWD_DX_BLOCK_S,
                BLOCK_D=block_d,
                num_warps=4,
            )

        if needs_dstatic or needs_ddyn:
            use_hoisted = head_dim <= block_d
            dw_block_s = _DECOMP_BWD_DW_BLOCK_S if use_hoisted else _BLOCK_S
            num_t_groups = triton.cdiv(seq_len, dw_block_s)
            dstatic_partial = (
                torch.empty(
                    batch_size * num_t_groups, kernel_size, hidden, device=x_contig.device, dtype=torch.float32
                )
                if needs_dstatic
                else grad_contig
            )
            grid_dw = (batch_size * num_heads, num_t_groups)
            dw_kernel = _decomposed_conv_bwd_dw_hoisted_kernel if use_hoisted else _decomposed_conv_bwd_dw_kernel
            dw_kernel[grid_dw](
                grad_contig,
                x_contig,
                restarts_arg,
                dstatic_partial,
                ddyn if needs_ddyn else dyn_contig,
                batch_size,
                seq_len,
                num_heads,
                head_dim,
                hidden,
                kernel_size,
                num_t_groups,
                ctx.restart_stride_b,
                ctx.output_scale,
                HAS_RESTARTS=has_restarts,
                COMPUTE_DSTATIC=bool(needs_dstatic),
                COMPUTE_DDYN=bool(needs_ddyn),
                BLOCK_S=dw_block_s,
                BLOCK_D=block_d,
                num_warps=4,
            )
            if needs_dstatic:
                dstatic = dstatic_partial.sum(dim=0).to(static_contig.dtype)

        if needs_dres:
            dres = (grad_contig.float() * ctx.output_scale).to(ctx.residual_dtype)

        return dx, dstatic, ddyn, None, dres, None, None, None


def fused_dynamic_short_conv(
    x: torch.Tensor,
    weights: torch.Tensor,
    restarts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal dynamic-tap depthwise convolution on CUDA without ``unfold``/``flip`` expansion: returns fp32
    ``[B, S, H]`` for ``x`` ``[B, S, H]``, ``weights`` ``[B, S, H, K]`` or ``[B, S, num_heads, head_dim, K]``, and
    optional document-start flags ``restarts`` ``[S]`` or ``[B, S]``."""
    return run_kernel_function(_DynamicShortConv, x, weights, restarts)


def fused_decomposed_dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    restarts: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    *,
    add_self_residual: bool = False,
    output_scale: float = 1.0,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Inkling 2 decomposed dynamic short convolution on CUDA: fuses ``static_weight[K, H] + dynamic_weights[B, S,
    num_heads, K]``, document-restart masking, residual addition and scaling without expanding ``weights`` or ``x``."""
    resolved_dtype = (
        output_dtype
        if output_dtype is not None
        else (x.dtype if (residual is not None or add_self_residual) else torch.float32)
    )
    return run_kernel_function(
        _DecomposedDynamicShortConv,
        x,
        static_weight,
        dynamic_weights,
        restarts,
        residual,
        add_self_residual,
        float(output_scale),
        resolved_dtype,
    )


def warm_dynamic_conv_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    kernel_size: int = 4,
    *,
    has_restarts: bool = True,
    train_weights: bool = True,
) -> None:
    """Compile the decomposed dynamic short convolution forward and backward kernels for one row. Rank-local."""
    hidden = num_heads * head_dim
    x = torch.zeros(1, kernel_size, hidden, device=device, dtype=dtype, requires_grad=True)
    static_w = torch.zeros(kernel_size, hidden, device=device, dtype=dtype, requires_grad=train_weights)
    dyn_w = torch.zeros(
        1, kernel_size, num_heads, kernel_size, device=device, dtype=dtype, requires_grad=train_weights
    )
    restarts = torch.zeros(kernel_size, device=device, dtype=torch.bool) if has_restarts else None
    out = fused_decomposed_dynamic_short_conv(
        x, static_w, dyn_w, restarts=restarts, add_self_residual=True, output_scale=1.0, output_dtype=dtype
    )
    targets = (x, static_w, dyn_w) if train_weights else (x,)
    torch.autograd.grad(out, targets, torch.ones_like(out))
