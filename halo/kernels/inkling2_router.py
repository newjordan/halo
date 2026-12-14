"""Fused single-kernel Triton Inkling 2 / Inkling-2-Mini top-k sigmoid router with sparse-K backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.gradient_mode import run_kernel_function

_TOPK_WEIGHT_NORM_EPS = 1e-20
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# BF16 (7-bit mantissa) and FP16 (10-bit mantissa) fit inside TF32's 10-bit Tensor Core dot with zero mantissa loss;
# FP32 router weights stay on the IEEE FP32 eager path so ``fp32_router=True`` keeps full 23-bit logit precision.
_LOWP_EXACT_DTYPES = (torch.bfloat16, torch.float16)


def fused_inkling2_router_enabled() -> bool:
    """Whether the single-kernel Triton Inkling 2 router fast path is enabled (default on)."""
    return env_flag("HALO_FUSED_INKLING2_ROUTER", True)


@triton.jit
def _router_winner(a, i, s, b, j, t):
    # Carry the unbiased score through the argmax. Ties go to the lowest expert id.
    take = (a > b) | ((a == b) & (i < j))
    return tl.where(take, a, b), tl.where(take, i, j), tl.where(take, s, t)


@triton.jit
def _router_topk(
    acc, bias_ptr, weights_ptr, indices_ptr, sel_scores_ptr, rows, row_mask, route_scale,
    BLOCK_M: tl.constexpr, E: tl.constexpr, TOP_K: tl.constexpr,
):
    # Keep the selected scores in registers until the denominator is known, not a store/load round trip.
    e = tl.arange(0, E)
    bias = tl.load(bias_ptr + e).to(tl.float32)
    scores = tl.sigmoid(acc)
    cur = scores + bias[None, :]
    ids = tl.broadcast_to(e[None, :], BLOCK_M, E)
    w_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    selected = ()

    for k in tl.static_range(TOP_K):
        _, idx, val = tl.reduce((cur, ids, scores), axis=1, combine_fn=_router_winner)
        selected += (val,)
        w_sum += val
        tl.store(indices_ptr + rows * TOP_K + k, idx.to(tl.int64), mask=row_mask)
        if sel_scores_ptr is not None:
            tl.store(sel_scores_ptr + rows * TOP_K + k, val, mask=row_mask)
        cur = tl.where(ids == idx[:, None], -1e38, cur)

    inv = route_scale / (w_sum + 1e-20)
    for k in tl.static_range(TOP_K):
        tl.store(weights_ptr + rows * TOP_K + k, selected[k] * inv, mask=row_mask)


@triton.jit(do_not_specialize=["n_rows", "route_scale"])
def _fused_router_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    weights_ptr,
    indices_ptr,
    sel_scores_ptr,
    n_rows,
    route_scale,
    H: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    e = tl.arange(0, E)

    acc = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        k_mask = ks < H
        x_tile = tl.load(
            x_ptr + rows[:, None] * H + ks[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(w_ptr + e[None, :] * H + ks[:, None], mask=k_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(x_tile, w_tile, input_precision="tf32")

    _router_topk(acc, bias_ptr, weights_ptr, indices_ptr, sel_scores_ptr, rows, row_mask, route_scale, BLOCK_M, E, TOP_K)


@triton.jit(do_not_specialize=["n_rows", "route_scale"])
def _fused_router_bwd_dx_kernel(
    dw_ptr,
    sel_scores_ptr,
    indices_ptr,
    w_ptr,
    dx_ptr,
    n_rows,
    route_scale,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Sparse-K backward: ``dx[row, :] = sum_{k=0..TOP_K-1} dlogits[row, idx_k] * W[idx_k, :]`` (16x fewer FLOPs)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < H

    k_offs = tl.arange(0, TOP_K)
    s = tl.load(sel_scores_ptr + row * TOP_K + k_offs).to(tl.float32)
    dw = tl.load(dw_ptr + row * TOP_K + k_offs).to(tl.float32)
    denom = tl.sum(s, axis=0) + 1e-20
    dot = tl.sum(dw * s, axis=0) / denom
    ds = (route_scale / denom) * (dw - dot)
    dl = ds * s * (1.0 - s)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(indices_ptr + row * TOP_K + k).to(tl.int64)
        dl_k = tl.sum(tl.where(k_offs == k, dl, 0.0), axis=0)
        w_row = tl.load(w_ptr + idx_k * H + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += dl_k * w_row
    tl.store(dx_ptr + row * H + cols, acc.to(dx_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_rows", "route_scale"])
def _fused_router_fwd_native_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    weights_ptr,
    indices_ptr,
    sel_scores_ptr,
    n_rows,
    route_scale,
    H: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Native bf16/fp16 Tensor Core router forward with L1-resident direct ``sel_scores`` stores (SM90/SM100 STACK:0)."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    e = tl.arange(0, E)

    acc = tl.zeros((BLOCK_M, E), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        k_mask = ks < H
        x_tile = tl.load(
            x_ptr + rows[:, None] * H + ks[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_tile = tl.load(w_ptr + e[None, :] * H + ks[:, None], mask=k_mask[:, None], other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)

    _router_topk(acc, bias_ptr, weights_ptr, indices_ptr, sel_scores_ptr, rows, row_mask, route_scale, BLOCK_M, E, TOP_K)


@triton.jit
def _split_top8(x, M: tl.constexpr):
    # Keep one vector per route in registers instead of eight masked cross-warp reductions.
    even, odd = tl.split(tl.reshape(x, (M, 4, 2)))
    a, b = tl.split(tl.reshape(even, (M, 2, 2)))
    c, d = tl.split(tl.reshape(odd, (M, 2, 2)))
    x0, x4 = tl.split(a)
    x2, x6 = tl.split(b)
    x1, x5 = tl.split(c)
    x3, x7 = tl.split(d)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit(do_not_specialize=["n_rows", "route_scale"])
def _fused_router_bwd_dx_tile_kernel(
    dw_ptr,
    sel_scores_ptr,
    indices_ptr,
    w_ptr,
    dx_ptr,
    n_rows,
    route_scale,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """2D ``(BLOCK_M, BLOCK_H)`` tiled sparse-K backward for high L2 weight reuse & zero spills on SM90/SM100."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < H

    k_offs = tl.arange(0, TOP_K)
    s = tl.load(
        sel_scores_ptr + rows[:, None] * TOP_K + k_offs[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    dw = tl.load(
        dw_ptr + rows[:, None] * TOP_K + k_offs[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    denom = tl.sum(s, axis=1) + 1e-20
    dot = tl.sum(dw * s, axis=1) / denom
    ds = (route_scale / denom)[:, None] * (dw - dot[:, None])
    dl = ds * s * (1.0 - s)
    if TOP_K == 8:
        routes = _split_top8(dl, BLOCK_M)

    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(indices_ptr + rows * TOP_K + k, mask=row_mask, other=0).to(tl.int64)
        dl_k = routes[k] if TOP_K == 8 else tl.sum(tl.where(k_offs[None, :] == k, dl, 0.0), axis=1)
        w_row = tl.load(
            w_ptr + idx_k[:, None] * H + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += dl_k[:, None] * w_row
    tl.store(
        dx_ptr + rows[:, None] * H + cols[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


class _FusedInkling2TopKRouter(torch.autograd.Function):
    """Fused sigmoid + bias + top-k + renorm router with frozen ``weight`` and zero-logits-buffer backward."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = flat.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        n_rows, hidden = x_c.shape
        num_experts = w_c.shape[0]
        weights = torch.empty((n_rows, top_k), device=x_c.device, dtype=torch.float32)
        indices = torch.empty((n_rows, top_k), device=x_c.device, dtype=torch.int64)
        sel_scores = torch.empty_like(weights) if ctx is not None else None
        if n_rows > 0:
            if x_c.dtype == w_c.dtype and x_c.dtype in _LOWP_EXACT_DTYPES:
                block_m = 64 if num_experts <= 128 else 32
                num_stages = 3 if num_experts <= 128 else 2
                _fused_router_fwd_native_kernel[(triton.cdiv(n_rows, block_m),)](
                    x_c,
                    w_c,
                    b_c,
                    weights,
                    indices,
                    sel_scores,
                    n_rows,
                    route_scale,
                    H=hidden,
                    E=num_experts,
                    TOP_K=top_k,
                    BLOCK_M=block_m,
                    BLOCK_K=64,
                    num_warps=8,
                    num_stages=num_stages,
                )
            else:
                block_m = 32
                _fused_router_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
                    x_c,
                    w_c,
                    b_c,
                    weights,
                    indices,
                    sel_scores,
                    n_rows,
                    route_scale,
                    H=hidden,
                    E=num_experts,
                    TOP_K=top_k,
                    BLOCK_M=block_m,
                    BLOCK_K=32,
                    num_warps=4,
                )
        if ctx is not None:
            ctx.mark_non_differentiable(indices)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(w_c, indices, sel_scores)
            ctx.in_dtype = x_c.dtype
            ctx.hidden = hidden
            ctx.top_k = top_k
            ctx.route_scale = route_scale
        return indices, weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_indices, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        w_c, indices, sel_scores = ctx.saved_tensors
        dw_c = grad_weights.contiguous()
        n_rows = dw_c.shape[0]
        hidden = ctx.hidden
        dx = torch.empty((n_rows, hidden), device=dw_c.device, dtype=ctx.in_dtype)
        if n_rows > 0:
            if hidden >= 256 and n_rows >= 8:
                block_m = 4 if ctx.top_k == 8 else 8
                block_h = 256
                _fused_router_bwd_dx_tile_kernel[(triton.cdiv(n_rows, block_m), triton.cdiv(hidden, block_h))](
                    dw_c,
                    sel_scores,
                    indices,
                    w_c,
                    dx,
                    n_rows,
                    ctx.route_scale,
                    H=hidden,
                    TOP_K=ctx.top_k,
                    BLOCK_M=block_m,
                    BLOCK_H=block_h,
                    num_warps=4,
                )
            else:
                block_h = 1024
                _fused_router_bwd_dx_kernel[(n_rows, triton.cdiv(hidden, block_h))](
                    dw_c,
                    sel_scores,
                    indices,
                    w_c,
                    dx,
                    n_rows,
                    ctx.route_scale,
                    H=hidden,
                    TOP_K=ctx.top_k,
                    BLOCK_H=block_h,
                    num_warps=4,
                )
        return dx, None, None, None, None


def supports_fused_inkling2_router(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    n_group: int,
    norm_topk_prob: bool,
) -> bool:
    """Whether ``flat`` and frozen ``weight``/``bias`` can run the single-kernel Triton router."""
    if not fused_inkling2_router_enabled() or torch.compiler.is_compiling():
        return False
    if bias is None or not (flat.is_cuda and weight.is_cuda and bias.is_cuda):
        return False
    if weight.requires_grad or n_group != 1 or not norm_topk_prob:
        return False
    if flat.ndim != 2 or weight.ndim != 2 or bias.ndim != 1:
        return False
    if (
        flat.dtype not in _LOWP_EXACT_DTYPES
        or weight.dtype not in _LOWP_EXACT_DTYPES
        or bias.dtype not in _FLOAT_DTYPES
    ):
        return False
    num_experts, hidden = weight.shape
    if flat.shape[1] != hidden or bias.shape[0] != num_experts:
        return False
    if num_experts < 16 or num_experts > 256 or (num_experts & (num_experts - 1)) != 0:
        return False
    return 1 <= top_k <= 16 and (top_k & (top_k - 1)) == 0


def fused_inkling2_topk_router(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(topk_indices [N, top_k] int64, topk_weights [N, top_k] fp32)`` via fused Triton forward & backward."""
    return run_kernel_function(_FusedInkling2TopKRouter, flat, weight, bias, int(top_k), float(route_scale))


def warm_inkling2_router_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Pre-compile fused router forward and backward kernels before step 1."""
    if not fused_inkling2_router_enabled() or not torch.cuda.is_available():
        return
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros((32, hidden), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((num_experts, hidden), device=device, dtype=weight_dtype)
        b = torch.zeros((num_experts,), device=device, dtype=torch.float32)
        if supports_fused_inkling2_router(x, w, b, top_k=top_k, n_group=1, norm_topk_prob=True):
            _, weights = fused_inkling2_topk_router(x, w, b, top_k=top_k, route_scale=1.0)
            torch.autograd.grad(weights.sum(), x)
            with torch.no_grad():
                fused_inkling2_topk_router(x, w, b, top_k=top_k, route_scale=1.0)
