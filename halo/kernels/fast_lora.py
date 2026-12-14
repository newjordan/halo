"""Low-precision-compute LoRA linear fast path keeping fp32 adapter masters intact.

PEFT casts the full ``[B, S, H]`` input to fp32 whenever ``lora_A``/``lora_B`` are fp32, forcing slow FP32 SIMT SGEMMs
and doubling saved activation memory. Casting only the tiny ``[r, H]`` adapter weights to ``x.dtype`` uses Tensor Cores
and ``addmm_`` epilogue fusion with zero fp32 activation copies."""

from __future__ import annotations

import contextlib
import functools
import threading
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_int
from halo.kernels.gradient_mode import run_kernel_function
from halo.kernels.inkling2_elementwise import (
    projection_save_buffer,
    sigmoid_gate_mul_bwd_with_recompute_raw,
    sigmoid_gate_mul_fwd_raw,
    sigmoid_gate_mul_fwd_with_fp8_raw,
    supports_fused_sigmoid_gate_mul,
)

_FAST_DTYPES = (torch.bfloat16, torch.float16)
_peft_patched = False

# Per-step parameter-version-checked cast cache: avoids 480+ redundant fp32->bf16 adapter casts across 3x loop passes
# and selective-GC recomputations. Inside capture_cast_scope() (used during CUDA Graph capture), each physical adapter
# weight is cast once per graph forward pass (reading the live AdamW master weight!) and reused across looped passes.
_lora_cast_cache: dict[tuple[int, torch.dtype], tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}
_capture_cast_local = threading.local()

# Cache of Hopper SM90 rowwise-FP8 frozen attention base weights: (id(w)) -> (weakref, version, (wf_t, sf_t), (wb_t, sb_t)).
_fp8_linear_weight_cache: dict[
    int,
    tuple[
        weakref.ref[torch.Tensor],
        int,
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ],
] = {}


@dataclass(slots=True)
class _AttentionPack:
    key: tuple[tuple[int, int], ...]
    refs: tuple[weakref.ref[torch.Tensor], ...]
    weight: torch.Tensor
    scale: torch.Tensor | None
    backward: tuple[torch.Tensor, torch.Tensor] | None


# Index by the shared prefix; check the requested (identity, version) tuple on every hit.
_attention_packs: dict[tuple[int, int, bool], _AttentionPack] = {}


@contextlib.contextmanager
def capture_cast_scope():
    """Deduplicate ``fp32 -> bf16`` adapter casts & shared-input FP8 quantizes across a single CUDA Graph forward."""
    prev = getattr(_capture_cast_local, "memo", None)
    prev_q = getattr(_capture_cast_local, "quant_memo", None)
    # Neither the previous eager batch nor a warmup may pin quantized activations through capture.
    _eager_quant_local.cache = {}
    _capture_cast_local.memo = {}
    _capture_cast_local.quant_memo = {}
    try:
        yield
    finally:
        _capture_cast_local.memo = prev
        _capture_cast_local.quant_memo = prev_q


# Tiny thread-local 2-slot shared-input FP8 quantize cache for eager forward: shares quantized q_in across
# q_proj, k_proj/v_proj (when k_in is q_in), and o_proj.gate_proj (-80 quantize launches/step!).
_eager_quant_local = threading.local()


def _quant_rowwise_fp8_cached(x_2d: torch.Tensor, *, evict_after: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Rowwise-FP8 quantize with safe owner+version sharing across consecutive projections on the same input."""
    key_ptr = int(x_2d.data_ptr())
    key_shape = tuple(x_2d.shape)
    owner = x_2d._base if x_2d._base is not None else x_2d
    qmemo = getattr(_capture_cast_local, "quant_memo", None)
    if qmemo is not None or (x_2d.is_cuda and torch.cuda.is_current_stream_capturing()):
        if qmemo is not None:
            k = (key_ptr, key_shape, x_2d.stride())
            hit = qmemo.get(k)
            if hit is not None:
                orig_owner, orig_ver, q_fp8, q_sc = hit
                if orig_owner is owner and orig_ver == owner._version:
                    if evict_after:
                        qmemo.pop(k, None)
                    return q_fp8, q_sc
            q_fp8, q_sc = quant_rowwise_fp8_2d(x_2d)
            if not evict_after:
                if len(qmemo) >= 4:
                    qmemo.clear()
                qmemo[k] = (owner, owner._version, q_fp8, q_sc)
            return q_fp8, q_sc
        return quant_rowwise_fp8_2d(x_2d)

    ver = owner._version
    cache = getattr(_eager_quant_local, "cache", None)
    if cache is None:
        cache = {}
        _eager_quant_local.cache = cache
    k = (key_ptr, key_shape, x_2d.stride())
    hit = cache.get(k)
    if hit is not None:
        ref_owner, cached_ver, q_fp8, q_sc = hit
        if ref_owner() is owner and cached_ver == ver and q_fp8.device == x_2d.device:
            if evict_after:
                cache.pop(k, None)
            return q_fp8, q_sc
        cache.pop(k, None)
    q_fp8, q_sc = quant_rowwise_fp8_2d(x_2d)
    if not evict_after:
        if len(cache) >= 2:
            cache.clear()
        cache[k] = (weakref.ref(owner), ver, q_fp8, q_sc)
    return q_fp8, q_sc


def _get_cast_lora_weight(w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if w.dtype == dtype:
        return w
    memo = getattr(_capture_cast_local, "memo", None)
    if memo is not None or (w.is_cuda and torch.cuda.is_current_stream_capturing()):
        if memo is not None:
            key = (id(w), dtype)
            hit_c = memo.get(key)
            if hit_c is not None:
                return hit_c
            cast_w = w.to(dtype)
            memo[key] = cast_w
            return cast_w
        return w.to(dtype)
    key = (id(w), dtype)
    ver = w._version
    hit = _lora_cast_cache.get(key)
    if hit is not None:
        ref, cached_ver, cached_w = hit
        if ref() is w and cached_ver == ver and cached_w.device == w.device:
            return cached_w
    cast_w = w.to(dtype)
    if len(_lora_cast_cache) >= 1024:
        _lora_cast_cache.clear()
    _lora_cast_cache[key] = (weakref.ref(w), ver, cast_w)
    return cast_w


@triton.jit(do_not_specialize=["sizes"])
def _adapter_cast_kernel(src, dest, sizes, BLOCK: tl.constexpr):
    # Each small matrix needs many CTAs. A foreach copy's single 64K-element chunk underfills the GPU.
    pid = tl.program_id(0)
    for i in tl.static_range(len(src)):
        tiles = tl.cdiv(sizes[i], BLOCK)
        if (pid >= 0) & (pid < tiles):
            offset = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offset < sizes[i]
            tl.store(dest[i] + offset, tl.load(src[i] + offset, mask, 0), mask)
        pid -= tiles


def _cast_group(src, dest):
    sizes = tuple(w.numel() for w in src)
    grid = (sum(triton.cdiv(n, 1024) for n in sizes),)
    _adapter_cast_kernel[grid](tuple(src), tuple(dest), sizes, BLOCK=1024)


def _cast_adapters(weights, dtype):
    """Cast one projection group per launch, writing shared Q/K/V A matrices directly into GEMM order."""
    memo = getattr(_capture_cast_local, "memo", None)
    # A later loop pass can request just the Q/relative prefix of a previous Q/relative/K/V pack.
    group = (tuple(map(id, weights)), dtype) if memo is not None and len(weights) > 2 else None
    if group is not None and group in memo:
        return memo[group]
    if memo is not None and dtype == torch.bfloat16 and all(
        w.is_cuda and w.dtype == torch.float32 and w.is_contiguous() and (id(w), dtype) not in memo for w in weights
    ):
        a = weights[0].new_empty((len(weights) // 2 * weights[0].shape[0], weights[0].shape[1]), dtype=dtype)
        bs = tuple(torch.empty_like(w, dtype=dtype) for w in weights[1::2])
        dest = (*a.chunk(len(bs)), *bs)
        src = (*weights[::2], *weights[1::2])
        _cast_group(src, dest)
        for w, view in zip(src, dest, strict=True):
            memo[id(w), dtype] = view
        if group is not None:
            # Later passes can project K/V separately. Keep the packed A prefix as a view, not another cat.
            for count in range(2, len(bs)):
                memo[group[0][: 2 * count], dtype] = (a[: count * weights[0].shape[0]], *bs[:count])
    else:
        cast = tuple(_get_cast_lora_weight(w, dtype) for w in weights)
        a, bs = cast[::2], cast[1::2]
        a = a[0] if len(a) == 1 else torch.cat(a)
    packed = (a, *bs)
    if group is not None:
        memo[group] = packed
    return packed


def _cast_adapter_grads(ctx, grads, dtypes):
    """Promote each rounded adapter gradient before FP32 accumulation across loop passes."""
    if ctx.group_casts and all(dtype == torch.float32 for dtype in dtypes) and all(
        g is not None and g.is_cuda and g.dtype == torch.bfloat16 and g.is_contiguous() for g in grads
    ):
        out = tuple(torch.empty_like(g, dtype=torch.float32) for g in grads)
        _cast_group(grads, out)
        return out
    return tuple(g.to(dtype) if g is not None else None for g, dtype in zip(grads, dtypes, strict=True))


@triton.jit
def _rowwise_fp8_quant_split_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    stride,
    cols: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Zero-waste split-vector rowwise FP8 quantize (``2048 + 256`` for ``2304``, ``2048 + 1024`` for ``3072``)."""
    r = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = c1 < cols
    base = r * cols
    x0 = tl.load(x_ptr + r * stride + c0).to(tl.float32)
    x1 = tl.load(x_ptr + r * stride + c1, mask=in1, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.maximum(tl.max(tl.abs(x0), axis=0), tl.max(tl.abs(x1), axis=0)), 1e-12)
    scale = amax / 448.0
    inv = 448.0 / amax
    tl.store(out_ptr + base + c0, tl.clamp(x0 * inv, -448.0, 448.0).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + base + c1, tl.clamp(x1 * inv, -448.0, 448.0).to(out_ptr.dtype.element_ty), mask=in1)
    tl.store(scale_ptr + r, scale)


@triton.jit(do_not_specialize=["n_rows"])
def _rowwise_fp8_quant_kernel(x_ptr, out_ptr, scale_ptr, n_rows, cols, stride, BLOCK_C: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    if r >= n_rows:
        return
    c = tl.arange(0, BLOCK_C)
    in_c = c < cols
    base = r * cols
    x = tl.load(x_ptr + r * stride + c, mask=in_c, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.where(in_c, tl.abs(x), 0.0), axis=0), 1e-12)
    scale = amax / 448.0
    inv = 448.0 / amax
    tl.store(out_ptr + base + c, tl.clamp(x * inv, -448.0, 448.0).to(out_ptr.dtype.element_ty), mask=in_c)
    tl.store(scale_ptr + r, scale)


def quant_rowwise_fp8_2d(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 rows (including pitched slices) to contiguous E4M3 with FP32 scales."""
    x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    m, k = x_c.shape
    out = torch.empty((m, k), device=x_c.device, dtype=torch.float8_e4m3fn)
    sc = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
    if m == 0:
        return out, sc
    if 2048 < k <= 4096:
        blk_hi = max(64, triton.next_power_of_2(k - 2048))
        _rowwise_fp8_quant_split_kernel[(m,)](
            x_c, out, sc, x_c.stride(0), k, BLOCK_LO=2048, BLOCK_HI=blk_hi, num_warps=4
        )
    elif k <= 8192:
        blk_c = max(64, triton.next_power_of_2(k))
        _rowwise_fp8_quant_kernel[(m,)](
            x_c, out, sc, m, k, x_c.stride(0), BLOCK_C=blk_c, num_warps=4 if blk_c >= 1024 else 2
        )
    else:
        amax = x_c.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc.copy_(amax / 448.0)
        out.copy_((x_c.float() * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
    return out, sc


def sm90_fp8_attn_linear_enabled() -> bool:
    """Whether Hopper SM90 rowwise-FP8 frozen-base attention projections are enabled."""
    return env_flag("HALO_SM90_FP8_ATTN_LINEAR", True)


@triton.jit
def _rms_cast_quant_kernel(x, w, y, q, scale, rstd, stride, eps, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < H
    value = tl.load(x + row * stride + col, mask, 0.0).to(tl.float32)
    weight = tl.load(w + col, mask, 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(value * value, 0) / H + eps)
    tl.store(rstd + row, inv)
    # Quantize the same rounded BF16 value the LoRA-A and relative projections see.
    rounded = (value * inv * weight).to(tl.bfloat16)
    tl.store(y + row * H + col, rounded, mask)
    val = rounded.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(val), 0), 1e-12)
    tl.store(scale + row, amax / 448.0)
    tl.store(q + row * H + col, tl.clamp(val * (448.0 / amax), -448.0, 448.0).to(q.dtype.element_ty), mask)


@triton.jit
def _rms_cast_dx_kernel(
    x, w, dy, drel, dsink, rstd, dx, stride, dy_stride, rel_stride, sink_stride, H: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < H
    value = tl.load(x + row * stride + col, mask, 0.0).to(tl.float32)
    weight = tl.load(w + col, mask, 0.0).to(tl.float32)
    grad = tl.load(dy + row * dy_stride + col, mask, 0.0).to(tl.float32)
    if dsink is not None:
        sink = tl.load(dsink + row * sink_stride + col, mask, 0.0).to(tl.float32)
        if drel is not None:
            rel = tl.load(drel + row * rel_stride + col, mask, 0.0).to(tl.float32)
            sink = (sink + rel).to(tl.bfloat16).to(tl.float32)
        grad = (sink + grad).to(tl.bfloat16).to(tl.float32)
    grad *= weight
    inv = tl.load(rstd + row)
    dot = tl.sum(grad * value, 0) * (inv * inv / H)
    tl.store(dx + row * H + col, (grad - value * dot) * inv, mask)


class _AttentionRMSQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, split):
        width = x.shape[-1]
        rows = x.numel() // width
        flat = x.reshape(rows, width)
        y = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
        q = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        rstd = torch.empty_like(scale)
        _rms_cast_quant_kernel[(rows,)](
            flat, weight, y, q, scale, rstd, flat.stride(0), eps, width, triton.next_power_of_2(width), num_warps=8
        )
        if ctx is not None:
            ctx.mark_non_differentiable(q, scale)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(flat, weight, rstd)
        return y, y.view_as(y) if split else None, y.view_as(y) if split else None, q, scale

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, drel, dsink, _dq, _ds):
        x, weight, rstd = ctx.saved_tensors
        rows, width = x.shape
        if dy is None or dsink is None:
            grads = [g for g in (dsink, drel, dy) if g is not None]
            dy = sum(grads[1:], grads[0])
            drel = dsink = None
        dx = torch.empty(dy.shape, device=x.device, dtype=x.dtype)
        grad, drel, dsink = (
            None if g is None else (g if g.stride(-1) == 1 else g.contiguous()).reshape(rows, width)
            for g in (dy, drel, dsink)
        )
        _rms_cast_dx_kernel[(rows,)](
            x, weight, grad, drel, dsink, rstd, dx, x.stride(0), grad.stride(0),
            drel.stride(0) if drel is not None else width, dsink.stride(0) if dsink is not None else width, width,
            triton.next_power_of_2(width), num_warps=8
        )
        return dx, None, None, None


def attention_rms_norm_fp8(x: torch.Tensor, weight: torch.Tensor, eps: float, *, split: bool = False):
    """Return BF16 normalized inputs and their E4M3 operand. Split merges Q, relative and sink grads in RMS backward."""
    y, relative, sink, q, scale = run_kernel_function(_AttentionRMSQuant, x, weight, eps, split)
    return ((y, relative, sink) if split else y), q, scale


def fused_attn_qkv_ogate_enabled() -> bool:
    return env_flag("HALO_FUSED_ATTN_QKV_OGATE", True)


def _supports_sm90_weight(w: torch.Tensor) -> bool:
    return (
        w.is_cuda
        and w.dtype == torch.bfloat16
        and not w.requires_grad
        and min(w.shape) >= 1024
        and w.shape[0] % 16 == w.shape[1] % 16 == 0
        and torch.cuda.get_device_capability(w.device)[0] == 9
    )


def supports_sm90_fp8_frozen_linear(
    x_2d: torch.Tensor, base_w: torch.Tensor, *, input_dtype: torch.dtype | None = None
) -> bool:
    """True on Hopper SM90 for large frozen-base BF16 attention projections."""
    return (
        sm90_fp8_attn_linear_enabled()
        and x_2d.is_cuda
        and (input_dtype or x_2d.dtype) == torch.bfloat16
        and x_2d.shape[-1] > 0
        and x_2d.shape[-1] == base_w.shape[1]
        and x_2d.numel() // x_2d.shape[-1] >= env_int("HALO_SM90_FP8_ATTN_MIN_M", 1024)
        and x_2d.numel() // x_2d.shape[-1] % 16 == 0
        and _supports_sm90_weight(base_w)
    )


def _quantize_fp8_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = w.contiguous().float()
    scale = rows.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
    quantized = (rows / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quantized.t(), scale.t().contiguous()


def _quantize_fp8_linear_pair(
    base_w: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    with torch.no_grad():
        return _quantize_fp8_weight(base_w), _quantize_fp8_weight(base_w.t())


def _cache_fp8_weight(w, fwd_pair, bwd_pair):
    key = id(w)

    def release(ref, cache=_fp8_linear_weight_cache):
        entry = cache.get(key)
        if entry is not None and entry[0] is ref:
            cache.pop(key)

    _fp8_linear_weight_cache[key] = (weakref.ref(w, release), w._version, fwd_pair, bwd_pair)


def _get_fp8_frozen_linear_weights(
    base_w: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    key = id(base_w)
    ver = base_w._version
    hit = _fp8_linear_weight_cache.get(key)
    if hit is not None:
        ref, cached_ver, fwd_pair, bwd_pair = hit
        if ref() is base_w and cached_ver == ver and fwd_pair[0].device == base_w.device:
            return fwd_pair, bwd_pair
    fwd_pair, bwd_pair = _quantize_fp8_linear_pair(base_w)
    if not base_w.is_cuda or not torch.cuda.is_current_stream_capturing():
        _cache_fp8_weight(base_w, fwd_pair, bwd_pair)
    return fwd_pair, bwd_pair


def _get_attention_pack(weights: tuple[torch.Tensor, ...], fp8: bool) -> _AttentionPack:
    """Cache [Q, gate, optional relative, K, V]. Message-conditioned passes reuse the prefix before K/V."""
    index = (id(weights[0]), id(weights[1]), fp8)
    key = tuple((id(w), w._version) for w in weights)
    fused_bwd = fp8 and env_flag("HALO_SM90_FUSED_QKV_BWD_FP8", True)
    hit = _attention_packs.get(index)
    if (
        hit is not None
        and hit.key[: len(weights)] == key
        and all(ref() is w for ref, w in zip(hit.refs, weights, strict=False))
        and hit.weight.device == weights[0].device
        and (hit.backward is not None) == fused_bwd
    ):
        return hit
    if weights[0].is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Cold fused attention weights: warm up the same projection shapes before CUDA graph capture"
        )

    def release(ref, cache=_attention_packs):
        entry = cache.get(index)
        if entry is not None and any(r is ref for r in entry.refs):
            cache.pop(index)

    refs = tuple(weakref.ref(w, release) for w in weights)
    scale = backward = None
    if fp8:
        # Relative rows never run as an independent FP8 linear. In the fused backward they need no
        # separate transpose or cache alias that could pin the entire pack after a layout change.
        pairs = [
            (_quantize_fp8_weight(w), None) if fused_bwd and _supports_packed_relative(w, weights[1])
            else _get_fp8_frozen_linear_weights(w)
            for w in weights
        ]
        packed = torch.cat([fwd[0].t() for fwd, _ in pairs]).t()
        scale = torch.cat([fwd[1] for fwd, _ in pairs], dim=1)
        # Standalone K/V and fallback calls must alias the pack, not retain four more forward matrices.
        start = 0
        for w, (_, bwd) in zip(weights, pairs, strict=True):
            end = start + w.shape[0]
            if bwd is not None:
                _cache_fp8_weight(w, (packed[:, start:end], scale[:, start:end]), bwd)
            start = end
        if fused_bwd:
            backward = _quantize_fp8_weight(torch.cat(weights).t())
    else:
        packed = torch.cat(weights)
    pack = _AttentionPack(key, refs, packed, scale, backward)
    _attention_packs[index] = pack
    return pack


def _supports_packed_relative(w, gate):
    # This narrow matrix is only profitable as part of a Hopper GEMM, never as a standalone FP8 linear.
    return (
        w.shape == (384, 2304) and gate.shape == (3072, 2304) and not w.requires_grad
        and w.device == gate.device and w.dtype == gate.dtype
    )


def prepare_sm90_fp8_frozen_attn_weights(text_model: nn.Module, *, pack_relative: bool = False) -> int:
    """Pre-quantize Hopper frozen attention weights before GC planning and graph capture."""
    if not sm90_fp8_attn_linear_enabled():
        return 0
    layers = getattr(text_model, "layers", None)
    if layers is None:
        return 0
    prepared = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for mod in attn.modules():
            if type(mod) is nn.Linear and _supports_sm90_weight(mod.weight):
                key = id(mod.weight)
                ver = mod.weight._version
                hit = _fp8_linear_weight_cache.get(key)
                if hit is None or hit[0]() is not mod.weight or hit[1] != ver:
                    _get_fp8_frozen_linear_weights(mod.weight)
                    prepared += 1
        if fused_attn_qkv_ogate_enabled() and fast_lora_enabled():
            gate = getattr(getattr(attn, "o_proj", None), "gate_proj", None)
            if type(gate) is nn.Linear and _supports_sm90_weight(gate.weight):
                projections = (attn.q_proj.linear, gate, attn.k_proj.linear, attn.v_proj.linear)
                weights = tuple(p.weight for p in projections)
                if not _supports_sm90_weight(weights[0]) or weights[0].shape[1] != gate.weight.shape[1]:
                    continue
                if not all(_supports_sm90_weight(w) and w.shape[1] == gate.weight.shape[1] for w in weights[2:]):
                    weights = weights[:2]
                rel = getattr(attn, "relative_position_bias", None)
                if pack_relative and rel is not None and not _has_hooks(rel) and hasattr(rel.linear, "base_layer"):
                    w = rel.linear.weight
                    if _supports_packed_relative(w, gate.weight):
                        weights = (*weights[:2], w, *weights[2:])
                _get_attention_pack(weights, fp8=True)
    return prepared


@triton.jit
def _grad_row(g, row, width: tl.constexpr):
    if isinstance(g, tl.tuple):
        return g[0] + row * g[1]
    else:
        return g + row * width


@triton.jit
def _packed_grad_quant_kernel(
    dq, dg, dk, dv, out, scale, dr, Q: tl.constexpr, KV: tl.constexpr, REL: tl.constexpr, REL_FIRST: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, triton.next_power_of_2(Q))
    q = tl.load(_grad_row(dq, row, Q) + col, col < Q, 0.0).to(tl.float32)
    g = tl.load(_grad_row(dg, row, Q) + col, col < Q, 0.0).to(tl.float32)
    peak = tl.max(tl.maximum(tl.abs(q), tl.abs(g)), 0)
    if KV:
        j = tl.arange(0, KV)
        k = tl.load(_grad_row(dk, row, KV) + j).to(tl.float32)
        v = tl.load(_grad_row(dv, row, KV) + j).to(tl.float32)
        peak = tl.maximum(peak, tl.max(tl.maximum(tl.abs(k), tl.abs(v)), 0))
    if REL:
        r = tl.arange(0, triton.next_power_of_2(REL))
        rel = tl.load(_grad_row(dr, row, REL) + r, r < REL, 0.0).to(tl.float32)
        peak = tl.maximum(peak, tl.max(tl.abs(rel), 0))
    peak = tl.maximum(peak, 1e-12)
    tl.store(scale + row, peak / 448.0)
    inv = 448.0 / peak
    dst = out + row * (2 * Q + 2 * KV + REL)
    tl.store(dst + col, tl.clamp(q * inv, -448.0, 448.0).to(out.dtype.element_ty), col < Q)
    tl.store(dst + Q + col, tl.clamp(g * inv, -448.0, 448.0).to(out.dtype.element_ty), col < Q)
    if KV:
        kv_dst = dst + 2 * Q + (REL if REL_FIRST else 0)
        tl.store(kv_dst + j, tl.clamp(k * inv, -448.0, 448.0).to(out.dtype.element_ty))
        tl.store(kv_dst + KV + j, tl.clamp(v * inv, -448.0, 448.0).to(out.dtype.element_ty))
    if REL:
        rel_dst = dst + 2 * Q + (0 if REL_FIRST else 2 * KV)
        tl.store(rel_dst + r, tl.clamp(rel * inv, -448.0, 448.0).to(out.dtype.element_ty), r < REL)


def _quant_attention_grads(douts):
    """Cast directly from the separate gradients, sharing one row scale across the whole GEMM K dimension."""
    widths = tuple(g.shape[1] for g in douts)
    if widths[:2] != (3072, 3072) or widths[2:] not in (
        (), (1024, 1024), (384,), (384, 1024, 1024), (1024, 1024, 384)
    ) or not all(g.stride(1) == 1 for g in douts):
        return quant_rowwise_fp8_2d(torch.cat(douts, dim=1))
    q, g, *kv = ((grad, grad.stride(0)) for grad in douts)
    rel_first = widths[2:3] == (384,)
    rel = kv.pop(0 if rel_first else -1) if len(kv) % 2 else None
    rows = douts[0].shape[0]
    out = torch.empty((rows, sum(widths)), device=douts[0].device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), device=douts[0].device, dtype=torch.float32)
    _packed_grad_quant_kernel[(rows,)](
        q, g, *(kv or (None, None)), out, scale, rel, widths[0], 1024 if kv else 0,
        384 if rel is not None else 0, rel_first, num_warps=8
    )
    return out, scale


def warm_sm90_fp8_attn_kernels(device: torch.device, hidden: int = 2304, attn_dim: int = 3072) -> None:
    """Pre-compile Hopper SM90 rowwise-FP8 quantize & fused sigmoid-gate+FP8 kernels before step 1."""
    if not sm90_fp8_attn_linear_enabled() or device.type != "cuda":
        return
    if torch.cuda.get_device_capability(device)[0] != 9:
        return
    with torch.inference_mode(False), torch.no_grad():
        for count in (2, 4, 6, 8):
            masters = tuple(torch.zeros(16, hidden, device=device) for _ in range(count))
            casts = tuple(torch.empty_like(w, dtype=torch.bfloat16) for w in masters)
            _cast_group(masters, casts)
            _cast_group(casts, masters)
        widths = [1024, hidden, attn_dim]
        if env_flag("HALO_SM90_FUSED_QKV_BWD_FP8", True):
            widths.extend((2 * attn_dim, 2 * attn_dim + 2 * 1024))
            if attn_dim == 3072:
                dq = torch.zeros((16, attn_dim), device=device, dtype=torch.bfloat16)
                dk = torch.zeros((16, 1024), device=device, dtype=torch.bfloat16)
                _quant_attention_grads((dq, dq))
                _quant_attention_grads((dq, dq, dk, dk))
                dr = torch.zeros((16, 384), device=device, dtype=torch.bfloat16)
                _quant_attention_grads((dq, dq, dr))
                _quant_attention_grads((dq, dq, dr, dk, dk))
                _quant_attention_grads((dq, dq, dk, dk, dr))
        elif hidden == 2304 and attn_dim == 3072:
            quant_rowwise_fp8_2d(torch.zeros((16, 384), device=device, dtype=torch.bfloat16))
        for k in widths:
            if k >= 1024 and (k % 16) == 0:
                x = torch.zeros((16, k), device=device, dtype=torch.bfloat16)
                quant_rowwise_fp8_2d(x)
        if hidden == 2304:
            with torch.enable_grad():
                for dtype in (torch.bfloat16, torch.float32):
                    x = torch.zeros((16, hidden), device=device, dtype=dtype, requires_grad=True)
                    for weight_dtype in (torch.bfloat16, torch.float32):
                        w = torch.ones(hidden, device=device, dtype=weight_dtype)
                        y, _, _ = attention_rms_norm_fp8(x, w, 1e-6)
                        torch.autograd.grad(y, x, torch.ones_like(y))
                        branches, _, _ = attention_rms_norm_fp8(x, w, 1e-6, split=True)
                        torch.autograd.grad(branches, x, (torch.ones_like(y),) * 3)
                        branches, _, _ = attention_rms_norm_fp8(x, w, 1e-6, split=True)
                        torch.autograd.grad(branches[::2], x, (torch.ones_like(y),) * 2)
        if attn_dim >= 1024 and (attn_dim % 16) == 0:
            a = torch.zeros((1, 16, attn_dim), device=device, dtype=torch.bfloat16)
            sigmoid_gate_mul_fwd_with_fp8_raw(a, a)
            sigmoid_gate_mul_fwd_with_fp8_raw(a, a, torch.empty_like(a))


def _sm90_fp8_linear_fwd_quantized(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
) -> torch.Tensor:
    (wf_t, sf_t), _ = _get_fp8_frozen_linear_weights(base_w)
    out = torch._scaled_mm(x_fp8, wf_t, scale_a=x_scale, scale_b=sf_t, out_dtype=torch.bfloat16, use_fast_accum=True)
    if base_b is not None:
        out.add_(base_b)
    return out


def _sm90_fp8_linear_fwd(
    x_2d: torch.Tensor, base_w: torch.Tensor, base_b: torch.Tensor | None, *, evict_quant: bool = False
) -> torch.Tensor:
    x_fp8, x_scale = _quant_rowwise_fp8_cached(x_2d, evict_after=evict_quant)
    return _sm90_fp8_linear_fwd_quantized(x_fp8, x_scale, base_w, base_b)


def _sm90_fp8_linear_bwd_dx(dout_2d: torch.Tensor, base_w: torch.Tensor) -> torch.Tensor:
    _, (wb_t, sb_t) = _get_fp8_frozen_linear_weights(base_w)
    d_fp8, d_scale = quant_rowwise_fp8_2d(dout_2d)
    return torch._scaled_mm(d_fp8, wb_t, scale_a=d_scale, scale_b=sb_t, out_dtype=torch.bfloat16, use_fast_accum=True)


class _SM90FP8FrozenLinearFunction(torch.autograd.Function):
    """Hopper SM90 rowwise-FP8 frozen ``nn.Linear`` (e.g. ``o_proj.gate_proj``) with ``use_fast_accum=True``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, base_w: torch.Tensor, base_b: torch.Tensor | None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        # o_proj.gate_proj is the final consumer of shared q_in in each layer, so evict after reading to keep HBM flat.
        out = _sm90_fp8_linear_fwd(x_2d, base_w, base_b, evict_quant=True)
        if ctx is not None:
            ctx.save_for_backward(base_w)
            ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (base_w,) = ctx.saved_tensors
        dx_2d = _sm90_fp8_linear_bwd_dx(grad_out.reshape(-1, grad_out.shape[-1]), base_w)
        return dx_2d.view(ctx.orig_shape), None, None


def try_sm90_fp8_frozen_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Execute plain frozen ``nn.Linear`` via Hopper SM90 rowwise FP8 when eligible; else return ``None``."""
    if (
        type(module) is not nn.Linear
        or _has_hooks(module)
        or torch.compiler.is_compiling()
        or module.weight.requires_grad
        or (module.bias is not None and module.bias.requires_grad)
    ):
        return None
    if not supports_sm90_fp8_frozen_linear(x, module.weight):
        return None
    return run_kernel_function(_SM90FP8FrozenLinearFunction, x, module.weight, module.bias)


def fast_lora_enabled() -> bool:
    """Whether BF16/FP16-compute frozen-base LoRA linear fusion is enabled (default on)."""
    return env_flag("HALO_FAST_LORA", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _use_short_seq_fp32_lora(t_rows: int, device: torch.device, target_dtype: torch.dtype) -> bool:
    if t_rows > 2048 or target_dtype != torch.float32:
        return False
    # On Hopper SM90, BF16 Tensor Cores accumulate internally in FP32, avoiding 960 direct_copy + 240 slow f32 SGEMMs.
    default_fp32 = not (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9)
    return env_flag("HALO_SHORT_SEQ_FP32_LORA", default_fp32)


class _FastFrozenBaseLoRAFunction(torch.autograd.Function):
    """``F.linear(x, base_w, base_b) + scaling * F.linear(F.linear(x, A), B)`` in ``x.dtype`` with fp32 A/B masters."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        a_t, b_t = _cast_adapters((lora_a_w, lora_b_w), dtype)

        use_fp8_base = supports_sm90_fp8_frozen_linear(x_2d, base_w)
        out = _sm90_fp8_linear_fwd(x_2d, base_w, base_b) if use_fp8_base else F.linear(x_2d, base_w, base_b)
        h = F.linear(x_2d, a_t)
        if scaling != 0.0:
            out.addmm_(h, b_t.t(), beta=1.0, alpha=scaling)
        if ctx is not None:
            ctx.save_for_backward(x_2d, h, base_w, a_t, b_t)
            ctx.orig_shape = orig_shape
            ctx.scaling = scaling
            ctx.group_casts = getattr(_capture_cast_local, "memo", None) is not None
            ctx.lora_a_dtype = lora_a_w.dtype
            ctx.lora_b_dtype = lora_b_w.dtype
            ctx.use_fp8_base = use_fp8_base
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_w, a_t, b_t = ctx.saved_tensors
        dout_2d = grad_out.reshape(-1, grad_out.shape[-1])
        scaling = ctx.scaling

        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]

        use_epilogue_scale = scaling != 1.0 and dout_2d.is_cuda

        d_lora_b = None
        if need_db:
            if _use_short_seq_fp32_lora(dout_2d.shape[0], dout_2d.device, ctx.lora_b_dtype):
                d_lora_b = torch.mm(dout_2d.float().t(), h.float())
                if scaling != 1.0:
                    d_lora_b.mul_(scaling)
            elif use_epilogue_scale:
                d_lora_b = dout_2d.new_empty((dout_2d.shape[1], h.shape[1]))
                d_lora_b.addmm_(dout_2d.t(), h, beta=0.0, alpha=scaling)
            else:
                d_lora_b = torch.mm(dout_2d.t(), h)
                if scaling != 1.0:
                    d_lora_b.mul_(scaling)

        d_h = None
        if need_dx or need_da:
            if use_epilogue_scale:
                d_h = torch.empty((dout_2d.shape[0], b_t.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                d_h.addmm_(dout_2d, b_t, beta=0.0, alpha=scaling)
            else:
                d_h = torch.mm(dout_2d, b_t)
                if scaling != 1.0:
                    d_h.mul_(scaling)

        d_lora_a = None
        if need_da:
            assert d_h is not None
            if _use_short_seq_fp32_lora(dout_2d.shape[0], dout_2d.device, ctx.lora_a_dtype):
                d_lora_a = torch.mm(d_h.float().t(), x_2d.float())
            else:
                d_lora_a = torch.mm(d_h.t(), x_2d)

        dx = None
        if need_dx:
            assert d_h is not None
            dx_2d = _sm90_fp8_linear_bwd_dx(dout_2d, base_w) if ctx.use_fp8_base else torch.mm(dout_2d, base_w)
            dx_2d.addmm_(d_h, a_t, beta=1.0, alpha=1.0)
            dx = dx_2d.view(ctx.orig_shape)

        grads = _cast_adapter_grads(ctx, (d_lora_a, d_lora_b), (ctx.lora_a_dtype, ctx.lora_b_dtype))
        return dx, None, None, *grads, None


class _FusedGatedOutputLoRAFunction(torch.autograd.Function):
    """Recompute the sigmoid product, and optionally the frozen gate, during backward."""

    @staticmethod
    def forward(
        ctx,
        attn_output: torch.Tensor,
        gate_logits: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        gate_source=None,
    ) -> torch.Tensor:
        orig_shape = attn_output.shape
        a_c = attn_output.contiguous()
        saved_gate = projection_save_buffer(gate_logits) if ctx is not None and gate_source is None else None
        dtype = a_c.dtype
        a_t, b_t = _cast_adapters((lora_a_w, lora_b_w), dtype)

        use_fp8_base = supports_sm90_fp8_frozen_linear(a_c.view(-1, orig_shape[-1]), base_w)
        if use_fp8_base:
            if saved_gate is None:
                gated_2d, gated_fp8, gated_sc = sigmoid_gate_mul_fwd_with_fp8_raw(a_c, gate_logits)
            else:
                gated_2d, gated_fp8, gated_sc = sigmoid_gate_mul_fwd_with_fp8_raw(a_c, gate_logits, saved_gate)
            out = _sm90_fp8_linear_fwd_quantized(gated_fp8, gated_sc, base_w, base_b)
            del gated_fp8, gated_sc
        else:
            gated_2d = sigmoid_gate_mul_fwd_raw(a_c, gate_logits, saved_gate).reshape(-1, orig_shape[-1])
            out = F.linear(gated_2d, base_w, base_b)
        h = F.linear(gated_2d, a_t)
        if scaling != 0.0:
            out.addmm_(h, b_t.t(), beta=1.0, alpha=scaling)
        del gated_2d
        if ctx is not None:
            # Q's LoRA already saves the normalized input. Reuse it rather than retaining another gate plane.
            source, weight = (saved_gate if saved_gate is not None else gate_logits, None) if gate_source is None else gate_source
            ctx.save_for_backward(a_c, source, h, base_w, a_t, b_t, weight)
            ctx.orig_shape = orig_shape
            ctx.scaling = scaling
            ctx.group_casts = getattr(_capture_cast_local, "memo", None) is not None
            ctx.lora_a_dtype = lora_a_w.dtype
            ctx.lora_b_dtype = lora_b_w.dtype
            ctx.use_fp8_base = use_fp8_base
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_c, g_c, h, base_w, a_t, b_t, gate_weight = ctx.saved_tensors
        dout_2d = grad_out.reshape(-1, grad_out.shape[-1])
        scaling = ctx.scaling

        need_d_attn = ctx.needs_input_grad[0]
        need_d_gate = ctx.needs_input_grad[1]
        need_dgated = need_d_attn or need_d_gate
        need_da = ctx.needs_input_grad[4]
        need_db = ctx.needs_input_grad[5]

        use_epilogue_scale = scaling != 1.0 and dout_2d.is_cuda

        d_lora_b = None
        if need_db:
            if _use_short_seq_fp32_lora(dout_2d.shape[0], dout_2d.device, ctx.lora_b_dtype):
                d_lora_b = torch.mm(dout_2d.float().t(), h.float())
                if scaling != 1.0:
                    d_lora_b.mul_(scaling)
            elif use_epilogue_scale:
                d_lora_b = dout_2d.new_empty((dout_2d.shape[1], h.shape[1]))
                d_lora_b.addmm_(dout_2d.t(), h, beta=0.0, alpha=scaling)
            else:
                d_lora_b = torch.mm(dout_2d.t(), h)
                if scaling != 1.0:
                    d_lora_b.mul_(scaling)

        d_h = None
        if need_dgated or need_da:
            if use_epilogue_scale:
                d_h = torch.empty((dout_2d.shape[0], b_t.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                d_h.addmm_(dout_2d, b_t, beta=0.0, alpha=scaling)
            else:
                d_h = torch.mm(dout_2d, b_t)
                if scaling != 1.0:
                    d_h.mul_(scaling)

        d_gated_view = None
        if need_dgated:
            assert d_h is not None
            d_gated_2d = _sm90_fp8_linear_bwd_dx(dout_2d, base_w) if ctx.use_fp8_base else torch.mm(dout_2d, base_w)
            d_gated_2d.addmm_(d_h, a_t, beta=1.0, alpha=1.0)
            d_gated_view = d_gated_2d.view(ctx.orig_shape)

        if gate_weight is not None:
            q, scale = quant_rowwise_fp8_2d(g_c.reshape(-1, g_c.shape[-1]))
            g_c = _sm90_fp8_linear_fwd_quantized(q, scale, gate_weight, None).view(ctx.orig_shape)
            del q, scale
        d_attn, d_gate, gated_re = sigmoid_gate_mul_bwd_with_recompute_raw(
            a_c,
            g_c,
            d_gated_view,
            need_da=need_d_attn,
            need_dg=need_d_gate,
            need_gated=need_da,
        )
        del d_gated_view

        d_lora_a = None
        if need_da:
            assert d_h is not None and gated_re is not None
            if _use_short_seq_fp32_lora(dout_2d.shape[0], dout_2d.device, ctx.lora_a_dtype):
                d_lora_a = torch.mm(d_h.float().t(), gated_re.reshape(-1, ctx.orig_shape[-1]).float())
            else:
                d_lora_a = torch.mm(d_h.t(), gated_re.reshape(-1, ctx.orig_shape[-1]))
        del gated_re

        grads = _cast_adapter_grads(ctx, (d_lora_a, d_lora_b), (ctx.lora_a_dtype, ctx.lora_b_dtype))
        return d_attn, d_gate, None, None, *grads, None, None


def try_fused_gated_output_lora(
    module: nn.Module, attn_output: torch.Tensor, gate_logits: torch.Tensor, *, gate_source=None
) -> torch.Tensor | None:
    """Execute ``module(attn_output * sigmoid(gate_logits))`` without saving ``gated`` when ``module`` is an eligible
    frozen-base PEFT ``lora.Linear``; return ``None`` otherwise so caller falls back seamlessly."""
    if _has_hooks(module) or not supports_fused_sigmoid_gate_mul(attn_output, gate_logits):
        return None
    if attn_output.dtype != gate_logits.dtype or attn_output.dtype not in _FAST_DTYPES:
        return None
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415
    except Exception:
        return None
    if not isinstance(module, LoraLinear):
        return None
    ok, active = _can_use_fast_lora(module, attn_output, None, {})
    if not ok or active is None:
        return None
    base = module.base_layer
    lora_a = module.lora_A[active]
    lora_b = module.lora_B[active]
    scaling = float(module.scaling[active])
    return run_kernel_function(
        _FusedGatedOutputLoRAFunction,
        attn_output,
        gate_logits,
        base.weight,
        base.bias,
        lora_a.weight,
        lora_b.weight,
        scaling,
        gate_source,
    )


def _can_use_fast_lora(module, x: torch.Tensor, adapter_names: Any, variant_kwargs: dict) -> tuple[bool, str | None]:
    if (
        not fast_lora_enabled()
        or not x.is_cuda
        or x.dtype not in _FAST_DTYPES
        or torch.compiler.is_compiling()
        or module.disable_adapters
        or module.merged
        or adapter_names is not None
        or variant_kwargs
        or len(module.active_adapters) != 1
    ):
        return False, None
    active = module.active_adapters[0]
    if active not in module.lora_A or active in module.lora_variant:
        return False, None
    if getattr(module, "use_dora", {}).get(active, False):
        return False, None
    base = module.base_layer
    lora_a = module.lora_A[active]
    lora_b = module.lora_B[active]
    dropout = module.lora_dropout[active]
    if not (isinstance(dropout, nn.Identity) or getattr(dropout, "p", 1.0) == 0.0):
        return False, None
    if (
        type(base) is not nn.Linear
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or base.weight.requires_grad
        or (base.bias is not None and base.bias.requires_grad)
        or base.weight.dtype != x.dtype
        or lora_a.bias is not None
        or lora_b.bias is not None
        or _has_hooks(base)
        or _has_hooks(lora_a)
        or _has_hooks(lora_b)
    ):
        return False, None
    return True, active


def supports_gate_remat(projection: nn.Module, x: torch.Tensor) -> bool:
    """Only a frozen, bias-free Hopper gate feeding fast output LoRA can be regenerated from x."""
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415

    gate = projection.gate_proj
    linear = projection.linear
    return (
        type(gate) is nn.Linear
        and gate.bias is None
        and not any(_has_hooks(m) for m in (projection, linear, gate))
        and supports_sm90_fp8_frozen_linear(x, gate.weight)
        and type(linear) is LoraLinear
        and _can_use_fast_lora(linear, x, None, {})[0]
    )


def _attention_dx(douts, weights, pack: _AttentionPack):
    if pack.scale is not None and pack.backward is None:
        # Preserve each projection's own activation and weight scales by default.
        dx = _sm90_fp8_linear_bwd_dx(douts[0], weights[0])
        for dout, w in zip(douts[1:], weights[1:], strict=True):
            dx.add_(_sm90_fp8_linear_bwd_dx(dout, w))
        return dx
    if pack.backward is None:
        dout = torch.cat(douts, dim=1)
        return torch.mm(dout, pack.weight[: dout.shape[1]])
    wb, sb = pack.backward
    d_fp8, d_scale = _quant_attention_grads(douts)
    return torch._scaled_mm(
        d_fp8, wb[: d_fp8.shape[1]], scale_a=d_scale, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True
    )


class _FusedAttentionLoRAFunction(torch.autograd.Function):
    """Project Q, gate, optional relative and optional K/V with one shared LoRA-A GEMM."""

    @staticmethod
    def forward(ctx, x, weights, biases, pack, scaling, quantized, return_views, *adapters):
        x_2d = x.reshape(-1, x.shape[-1])
        widths = [w.shape[0] for w in weights]
        width = sum(widths)
        if pack.scale is None:
            out = F.linear(x_2d, pack.weight[:width])
        else:
            x_fp8, x_scale = quantized if quantized is not None else quant_rowwise_fp8_2d(x_2d)
            out = torch._scaled_mm(
                x_fp8,
                pack.weight[:, :width],
                scale_a=x_scale,
                scale_b=pack.scale[:, :width],
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            del x_fp8, x_scale
        parts = out.split(widths, dim=1)
        for part, bias in zip(parts, biases, strict=True):
            if bias is not None:
                part.add_(bias)

        a, *b = _cast_adapters(adapters, x.dtype)
        h = F.linear(x_2d, a)
        if scaling != 0.0:
            for y, hi, bi in zip((parts[0], *parts[2:]), h.chunk(len(b), dim=1), b, strict=True):
                y.addmm_(hi, bi.t(), alpha=scaling)
        if ctx is not None:
            ctx.save_for_backward(x_2d, h, a, *b, *weights)
            ctx.group_casts = getattr(_capture_cast_local, "memo", None) is not None
            ctx.shape = x.shape
            ctx.pack = pack
            ctx.scaling = scaling
            ctx.dtypes = tuple(w.dtype for w in adapters)
        if return_views:
            return tuple(part.view(*x.shape[:-1], part.shape[-1]) for part in parts)
        return torch.split_with_sizes_copy(out.view(*x.shape[:-1], width), widths, dim=-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        x, h, a, *saved = ctx.saved_tensors
        n = len(ctx.dtypes)
        b, weights = saved[: n // 2], saved[n // 2 :]
        douts = [g.reshape(-1, g.shape[-1]) for g in grad_outputs]
        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[7::2]
        need_db = ctx.needs_input_grad[8::2]
        grads = [None] * n
        dh = torch.empty_like(h) if need_dx or any(need_da) else None
        for i, (dy, hi, bi) in enumerate(zip((douts[0], *douts[2:]), h.chunk(len(b), dim=1), b, strict=True)):
            if need_db[i]:
                dtype = ctx.dtypes[2 * i + 1]
                if _use_short_seq_fp32_lora(x.shape[0], x.device, dtype):
                    db = torch.mm(dy.float().t(), hi.float()).mul_(ctx.scaling)
                else:
                    db = torch.empty_like(bi).addmm_(dy.t(), hi, beta=0, alpha=ctx.scaling)
                grads[2 * i + 1] = db
            if dh is not None:
                dh.narrow(1, i * hi.shape[1], hi.shape[1]).addmm_(dy, bi, beta=0, alpha=ctx.scaling)

        if any(need_da):
            if _use_short_seq_fp32_lora(x.shape[0], x.device, ctx.dtypes[0]):
                da = torch.mm(dh.float().t(), x.float())
            else:
                da = torch.mm(dh.t(), x)
            for i, dai in enumerate(da.chunk(len(b))):
                if need_da[i]:
                    grads[2 * i] = dai
        dx = None
        if need_dx:
            dx = _attention_dx(douts, weights, ctx.pack)
            dx.addmm_(dh, a)
            dx = dx.view(ctx.shape)
        return dx, None, None, None, None, None, None, *_cast_adapter_grads(ctx, grads, ctx.dtypes)


def _fused_attention_lora(
    x: torch.Tensor, gate: nn.Module, projections: tuple[nn.Module, ...], quantized, return_views, relative
):
    if (
        torch.compiler.is_compiling()
        or not fused_attn_qkv_ogate_enabled()
        or not x.is_cuda
        or type(gate) is not nn.Linear
        or _has_hooks(gate)
        or gate.weight.requires_grad
        or gate.weight.dtype != x.dtype
        or (gate.bias is not None and gate.bias.requires_grad)
    ):
        return None
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415

    if relative is not None:
        if type(relative) is not LoraLinear or not _supports_packed_relative(relative.weight, gate.weight):
            return None
        projections = (projections[0], relative, *projections[1:])
    adapters = []
    scaling = None
    for module in projections:
        if type(module) is not LoraLinear or _has_hooks(module) or module.fan_in_fan_out:
            return None
        ok, active = _can_use_fast_lora(module, x, None, {})
        if not ok or active is None or _has_hooks(module.lora_dropout[active]):
            return None
        a = module.lora_A[active].weight
        b = module.lora_B[active].weight
        scale = float(module.scaling[active])
        if adapters and (a.shape != adapters[0].shape or a.dtype != adapters[0].dtype or scaling != scale):
            return None
        adapters.extend((a, b))
        scaling = scale
    bases = (projections[0].base_layer, gate, *(p.base_layer for p in projections[1:]))
    weights = tuple(base.weight for base in bases)
    if any(w.shape[1] != x.shape[-1] for w in weights) or any(
        type(w) not in (nn.Parameter, torch.Tensor) or w.device != x.device for w in (*weights, *adapters)
    ):
        return None
    fp8 = [supports_sm90_fp8_frozen_linear(x, w) for i, w in enumerate(weights) if relative is None or i != 2]
    if (relative is not None or any(fp8)) and not all(fp8):
        return None
    pack = _get_attention_pack(weights, fp8[0])
    return run_kernel_function(
        _FusedAttentionLoRAFunction, x, weights, tuple(p.bias for p in bases), pack, scaling, quantized, return_views, *adapters
    )


def fused_qkv_ogate_lora(
    x: torch.Tensor, q: nn.Module, k: nn.Module, v: nn.Module, gate: nn.Module, *, quantized=None, return_views=False,
    relative=None,
):
    """Return (Q, gate logits, [relative], K, V) or None if the shared-input projections cannot be fused."""
    return _fused_attention_lora(x, gate, (q, k, v), quantized, return_views, relative)


def fused_q_ogate_lora(x: torch.Tensor, q: nn.Module, gate: nn.Module, *, quantized=None, return_views=False, relative=None):
    """Return (Q, gate logits, [relative]) or None if the shared-input projections cannot be fused."""
    return _fused_attention_lora(x, gate, (q,), quantized, return_views, relative)


def apply_fast_lora_patch(patch_fn: Any = None) -> None:
    """Patch PEFT ``lora.Linear.forward`` once so frozen-base bf16/fp16 LoRA runs Tensor Core GEMMs without fp32
    input casts."""
    global _peft_patched
    if _peft_patched:
        return
    try:
        from peft.tuners.lora.layer import VARIANT_KWARG_KEYS  # noqa: PLC0415
        from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415
    except Exception:
        return
    if getattr(LoraLinear.forward, "_halo_fast_lora", False):
        _peft_patched = True
        return
    orig_forward = LoraLinear.forward

    @functools.wraps(orig_forward)
    def fast_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not args:
            adapter_names = kwargs.get("adapter_names")
            variant_kwargs = {k: kwargs[k] for k in VARIANT_KWARG_KEYS if k in kwargs and kwargs[k] is not None}
            ok, active = _can_use_fast_lora(self, x, adapter_names, variant_kwargs)
            if ok and active is not None and len(kwargs) == (1 if "adapter_names" in kwargs else 0):
                base = self.base_layer
                lora_a = self.lora_A[active]
                lora_b = self.lora_B[active]
                scaling = float(self.scaling[active])
                return run_kernel_function(
                    _FastFrozenBaseLoRAFunction,
                    x,
                    base.weight,
                    base.bias,
                    lora_a.weight,
                    lora_b.weight,
                    scaling,
                )
        return orig_forward(self, x, *args, **kwargs)

    fast_forward._halo_fast_lora = True
    if patch_fn is None:
        return
    patch_fn(LoraLinear, fast_forward)
    _peft_patched = True
