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


class _AttentionSinkScaleTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, lse, sinks, shared):
        batch, heads, length, width = out.shape
        result = torch.empty((batch, length, heads, width), device=out.device, dtype=out.dtype)
        sink_strides = (0, sinks.stride(0), 0) if shared else sinks.stride()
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
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        out, lse, sinks = ctx.saved_tensors
        batch, heads, length, width = out.shape
        tiles = triton.cdiv(batch * length, _ROWS)
        dx = torch.empty_like(out, memory_format=torch.contiguous_format)
        dlse = torch.empty_like(lse, memory_format=torch.contiguous_format)
        dsinks = None
        sink_grad = dlse  # Not accessed when the sink is frozen.
        if ctx.needs_input_grad[2]:
            dsinks = torch.empty_like(sinks, memory_format=torch.contiguous_format)
            sink_grad = torch.empty((heads, tiles), device=out.device, dtype=torch.float32) if ctx.shared else dsinks
        sink_strides = (0, sinks.stride(0), 0) if ctx.shared else sinks.stride()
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
