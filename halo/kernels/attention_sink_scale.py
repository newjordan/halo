"""Apply Inkling's attention sink share directly into the transposed output layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.gradient_mode import run_kernel_function

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_ROWS = 16
_REDUCE_BLOCK = 256


@triton.jit
def _tile(length, batch, heads, BLOCK: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    row = tile * BLOCK + tl.arange(0, BLOCK)
    b, pos = row // length, row % length
    return b, h, pos, b < batch, row * heads + h


@triton.jit
def _share(lse, sinks, b, h, pos, mask, lb, lh, ll, sb, sh, sl):
    log_normalizer = tl.load(lse + b * lb + h * lh + pos * ll, mask, 0)
    sink = tl.load(sinks + b * sb + h * sh + pos * sl, mask, 0).to(tl.float32)
    return tl.sigmoid(log_normalizer - sink)


@triton.jit(
    do_not_specialize=["batch", "length", "ob", "oh", "ol", "od", "lb", "lh", "ll", "sb", "sh", "sl"],
    do_not_specialize_on_alignment=["out", "lse", "sinks"],
)
def _scale_forward(
    out,
    lse,
    sinks,
    y,
    batch,
    length,
    ob,
    oh,
    ol,
    od,
    lb,
    lh,
    ll,
    sb,
    sh,
    sl,
    H: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    b, h, pos, valid, row = _tile(length, batch, H, ROWS)
    col = tl.arange(0, COLS)
    mask = valid[:, None] & (col[None, :] < D)
    share = _share(lse, sinks, b, h, pos, valid, lb, lh, ll, sb, sh, sl)
    x = tl.load(out + (b * ob + h * oh + pos * ol)[:, None] + col[None, :] * od, mask, 0).to(tl.float32)
    tl.store(y + row[:, None] * D + col[None, :], x * share[:, None], mask)


@triton.jit(
    do_not_specialize=[
        "batch",
        "length",
        "ob",
        "oh",
        "ol",
        "od",
        "lb",
        "lh",
        "ll",
        "sb",
        "sh",
        "sl",
        "gb",
        "gl",
        "gh",
        "gd",
    ],
    do_not_specialize_on_alignment=["out", "lse", "sinks", "dy"],
)
def _scale_backward(
    out,
    lse,
    sinks,
    dy,
    dx,
    dlse,
    dsinks,
    batch,
    length,
    ob,
    oh,
    ol,
    od,
    lb,
    lh,
    ll,
    sb,
    sh,
    sl,
    gb,
    gl,
    gh,
    gd,
    H: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    NEED_SINK: tl.constexpr,
    SHARED: tl.constexpr,
):
    b, h, pos, valid, _ = _tile(length, batch, H, ROWS)
    col = tl.arange(0, COLS)
    mask = valid[:, None] & (col[None, :] < D)
    share = _share(lse, sinks, b, h, pos, valid, lb, lh, ll, sb, sh, sl)
    grad = tl.load(dy + (b * gb + pos * gl + h * gh)[:, None] + col[None, :] * gd, mask, 0).to(tl.float32)
    row = (b * H + h) * length + pos
    tl.store(dx + row[:, None] * D + col[None, :], grad * share[:, None], mask)
    x = tl.load(out + (b * ob + h * oh + pos * ol)[:, None] + col[None, :] * od, mask, 0).to(tl.float32)
    dshare = tl.sum(grad * x, 1)
    delta = dshare * ((1.0 - share) * share)
    tl.store(dlse + row, delta, valid)
    if NEED_SINK:
        if SHARED:
            tl.store(dsinks + h * tl.num_programs(0).to(tl.int64) + tl.program_id(0), -tl.sum(delta, 0))
        else:
            tl.store(dsinks + row, -delta, valid)


@triton.jit(do_not_specialize=["tiles"])
def _sum_sink_partials(partials, dsinks, tiles, BLOCK: tl.constexpr):
    h = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for start in range(tl.cdiv(tiles, BLOCK)):
        i = start * BLOCK + col
        acc += tl.load(partials + h * tiles + i, i < tiles, 0)
    tl.store(dsinks + h, tl.sum(acc, 0))


@triton.jit(do_not_specialize=["batch", "length", "lb", "lh", "ll", "sb", "sh", "sl"])
def _scale_bshd_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    y_ptr,
    batch,
    length,
    lb,
    lh,
    ll,
    sb,
    sh,
    sl,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COLS: tl.constexpr,
):
    """Linear coalesced ``[B*L, H, D]`` forward when ``out`` is a ``.transpose(1, 2)`` view of contiguous ``[B,L,H,D]``."""
    tok = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H
    b = tok // length
    pos = tok % length

    log_norm = tl.load(lse_ptr + b * lb + hs * lh + pos * ll, mask=h_mask, other=0.0)
    sink = tl.load(sinks_ptr + b * sb + hs * sh + pos * sl, mask=h_mask, other=0.0).to(tl.float32)
    share = tl.sigmoid(log_norm - sink)

    cols = tl.arange(0, COLS)
    mask = h_mask[:, None] & (cols[None, :] < D)
    offs = (tok * H + hs[:, None]) * D + cols[None, :]
    x = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, x * share[:, None], mask=mask)


@triton.jit(do_not_specialize=["batch", "length", "lb", "lh", "ll", "sb", "sh", "sl"])
def _scale_bshd_bwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    dy_ptr,
    dx_ptr,
    dlse_ptr,
    dsinks_ptr,
    batch,
    length,
    lb,
    lh,
    ll,
    sb,
    sh,
    sl,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COLS: tl.constexpr,
    NEED_SINK: tl.constexpr,
    SHARED: tl.constexpr,
):
    """Linear coalesced ``[B*L, H, D]`` backward: writes contiguous ``[B,L,H,D]`` so FA4 backward avoids transpose copy."""
    tok = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H
    b = tok // length
    pos = tok % length

    log_norm = tl.load(lse_ptr + b * lb + hs * lh + pos * ll, mask=h_mask, other=0.0)
    sink = tl.load(sinks_ptr + b * sb + hs * sh + pos * sl, mask=h_mask, other=0.0).to(tl.float32)
    share = tl.sigmoid(log_norm - sink)

    cols = tl.arange(0, COLS)
    mask = h_mask[:, None] & (cols[None, :] < D)
    offs = (tok * H + hs[:, None]) * D + cols[None, :]
    grad = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dx_ptr + offs, grad * share[:, None], mask=mask)
    x = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dshare = tl.sum(grad * x, axis=1)
    delta = dshare * ((1.0 - share) * share)

    lse_offs = (b * H + hs) * length + pos
    tl.store(dlse_ptr + lse_offs, delta, mask=h_mask)
    if NEED_SINK:
        if SHARED:
            n_toks = batch.to(tl.int64) * length.to(tl.int64)
            tl.store(dsinks_ptr + hs * n_toks + tok, -delta, mask=h_mask)
        else:
            tl.store(dsinks_ptr + lse_offs, -delta, mask=h_mask)


def _bshd_linear_params(heads: int, width: int) -> tuple[int, int, int]:
    cols = triton.next_power_of_2(width)
    block_h = min(32, triton.next_power_of_2(heads))
    while block_h > 4 and block_h * cols > 4096:
        block_h //= 2
    num_warps = 8 if block_h * cols >= 2048 else 4
    return block_h, cols, num_warps


class _AttentionSinkScaleTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, lse, sinks, shared):
        batch, heads, length, width = out.shape
        result = torch.empty((batch, length, heads, width), device=out.device, dtype=out.dtype)
        sink_strides = (0, sinks.stride(0), 0) if shared else sinks.stride()
        out_bshd = out.transpose(1, 2)
        bshd_linear = out_bshd.is_contiguous() and width <= 256
        if bshd_linear:
            block_h, cols, num_warps = _bshd_linear_params(heads, width)
            _scale_bshd_fwd_kernel[(batch * length, triton.cdiv(heads, block_h))](
                out_bshd,
                lse,
                sinks,
                result,
                batch,
                length,
                *lse.stride(),
                *sink_strides,
                heads,
                width,
                block_h,
                cols,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
        else:
            _scale_forward[(triton.cdiv(batch * length, _ROWS), heads)](
                out,
                lse,
                sinks,
                result,
                batch,
                length,
                *out.stride(),
                *lse.stride(),
                *sink_strides,
                heads,
                width,
                _ROWS,
                triton.next_power_of_2(width),
                enable_fp_fusion=False,
            )
        if ctx is not None:
            ctx.save_for_backward(out, lse, sinks)
            ctx.shared = shared
            ctx.bshd_linear = bshd_linear
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        out, lse, sinks = ctx.saved_tensors
        batch, heads, length, width = out.shape
        dlse = torch.empty_like(lse, memory_format=torch.contiguous_format)
        dsinks = None
        sink_grad = dlse  # Not accessed when the sink is frozen.
        sink_strides = (0, sinks.stride(0), 0) if ctx.shared else sinks.stride()
        if ctx.bshd_linear and grad.is_contiguous():
            n_toks = batch * length
            dx_bshd = torch.empty((batch, length, heads, width), device=out.device, dtype=out.dtype)
            dx = dx_bshd.transpose(1, 2)
            if ctx.needs_input_grad[2]:
                dsinks = torch.empty_like(sinks, memory_format=torch.contiguous_format)
                sink_grad = (
                    torch.empty((heads, n_toks), device=out.device, dtype=torch.float32) if ctx.shared else dsinks
                )
            block_h, cols, num_warps = _bshd_linear_params(heads, width)
            _scale_bshd_bwd_kernel[(n_toks, triton.cdiv(heads, block_h))](
                out.transpose(1, 2),
                lse,
                sinks,
                grad,
                dx_bshd,
                dlse,
                sink_grad,
                batch,
                length,
                *lse.stride(),
                *sink_strides,
                heads,
                width,
                block_h,
                cols,
                dsinks is not None,
                ctx.shared,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
            if dsinks is not None and ctx.shared:
                _sum_sink_partials[(heads,)](sink_grad, dsinks, n_toks, _REDUCE_BLOCK)
            return dx, dlse, dsinks, None

        tiles = triton.cdiv(batch * length, _ROWS)
        dx = torch.empty_like(out, memory_format=torch.contiguous_format)
        if ctx.needs_input_grad[2]:
            dsinks = torch.empty_like(sinks, memory_format=torch.contiguous_format)
            sink_grad = torch.empty((heads, tiles), device=out.device, dtype=torch.float32) if ctx.shared else dsinks
        _scale_backward[(tiles, heads)](
            out,
            lse,
            sinks,
            grad,
            dx,
            dlse,
            sink_grad,
            batch,
            length,
            *out.stride(),
            *lse.stride(),
            *sink_strides,
            *grad.stride(),
            heads,
            width,
            _ROWS,
            triton.next_power_of_2(width),
            dsinks is not None,
            ctx.shared,
            enable_fp_fusion=False,
        )
        if dsinks is not None and ctx.shared:
            _sum_sink_partials[(heads,)](sink_grad, dsinks, tiles, _REDUCE_BLOCK)
        return dx, dlse, dsinks, None


def fused_attention_sink_scale_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Scale ``[B,H,L,D]`` by the sink share and return contiguous ``[B,L,H,D]``.

    Sinks can be per head (``[H]``, ``[H,1]``, ``[1,H,1]``) or per query (``[B,H,L]`` / ``[B,H,L,1]``).
    """
    _, heads, _, _ = out.shape
    shared = sinks.shape in ((heads,), (heads, 1), (1, heads, 1))
    if shared:
        sinks = sinks.reshape(heads)
    elif sinks.ndim == 4:
        sinks = sinks.squeeze(-1)
    if (
        env_flag("HALO_FUSED_SINK_SCALE", True)
        and not torch.compiler.is_compiling()
        and out.is_cuda
        and out.device == lse.device == sinks.device
        and out.numel() > 0
        and out.dtype in _FLOAT_DTYPES
        and lse.dtype == torch.float32
        and sinks.dtype in _FLOAT_DTYPES
        and lse.shape == out.shape[:-1]
        and (shared or sinks.shape == lse.shape)
    ):
        return run_kernel_function(_AttentionSinkScaleTranspose, out, lse, sinks, shared)
    sink_logits = sinks.view(1, heads, 1) if shared else sinks
    share = torch.sigmoid(lse - sink_logits.float())
    return (out.float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()
