"""Persistent SM90 ragged FP8 GEMMs for frozen experts. Host TMA descriptors keep launches graph-capturable.

The optional MXFP4 bank is shared by forward and backward. Its first scale byte per expert is the E8M0
factor taken outside the FP8 dot; the remaining bytes are the original block exponents.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.fused_glu import GluCombine, fast_tanh
from halo.kernels.lowp.deepgemm_cast_triton import REFERENCE_AMAX_FLOOR, cast_weight_rows_to_mxfp4
from halo.kernels.lowp.quantization import E2M1_MAX, E4M3_MAX, E8M0_BIAS, FORMAT_BLOCK_SIZE

_BLOCK_M = 64
_BLOCK_N = 128
_BLOCK_K = 128
_MX_GROUP = FORMAT_BLOCK_SIZE["mxfp4"]


def pack_mxfp4_bank(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack frozen [E,K,N] weights once; both directions read the same [E,N,K/2] bytes."""
    if weight.requires_grad or weight.ndim != 3 or weight.shape[1] % _MX_GROUP:
        raise ValueError("MXFP4 experts require a frozen [E,K,N] bank with K divisible by 32")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare the MXFP4 expert banks before CUDA graph capture")
    bad = weight.new_zeros(1, dtype=torch.int32)
    data, scale = cast_weight_rows_to_mxfp4(weight, weight.shape[1], bad)
    if bad.item():
        raise ValueError("Nonfinite expert weight cannot be encoded as MXFP4")
    # Power-of-two scaling keeps E2M1 levels exact in E4M3 down to the latter's subnormal range.
    scale = scale.flatten(1)
    peak = scale.amax(dim=1, keepdim=True) * E2M1_MAX
    anchor = torch.ceil(torch.log2(peak / E4M3_MAX)) + E8M0_BIAS
    exp = (scale.view(torch.int32) >> 23).to(torch.uint8)
    return data.view(torch.uint8), torch.cat((anchor.to(torch.uint8), exp), dim=1)


@triton.jit
def _unpack_mxfp4(packed, exponents, anchor, R: tl.constexpr, C: tl.constexpr, GROUP: tl.constexpr):
    # E2M1 codes 2..7 are normal with bias one; codes 0 and 1 represent zero and one half.
    codes = tl.reshape(tl.join(packed & 15, packed >> 4), (R, C)).to(tl.int32)
    mag = codes & 7
    normal = ((mag + 252) << 22).to(tl.float32, bitcast=True)
    value = tl.where(mag < 2, mag.to(tl.float32) * 0.5, normal)
    signed = tl.where((codes & 8) != 0, -value, value)
    exp = exponents.to(tl.int32) - anchor + 127
    ratio = (tl.maximum(exp, 1) << 23).to(tl.float32, bitcast=True)
    return tl.reshape(tl.reshape(signed, (R, C // GROUP, GROUP)) * ratio[:, :, None], (R, C))


@triton.jit
def _restore_mxfp4_kernel(data, scale, dst, K: tl.constexpr, N: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1)
    row = tl.program_id(0) // tl.cdiv(K, BLOCK)
    col = tl.program_id(0) % tl.cdiv(K, BLOCK) * BLOCK
    offsets = col // 2 + tl.arange(0, BLOCK // 2)
    packed = tl.load(data + (e * N + row) * (K // 2) + offsets, mask=offsets < K // 2, other=0)
    groups = col // GROUP + tl.arange(0, BLOCK // GROUP)
    exp = tl.load(scale + e * (N * K // GROUP + 1) + 1 + row * (K // GROUP) + groups, mask=groups < K // GROUP, other=0)
    value = _unpack_mxfp4(packed[None, :], exp[None, :], 127, 1, BLOCK, GROUP)
    k = col + tl.arange(0, BLOCK)
    tl.store(dst + (e * N + row) * K + k, tl.reshape(value, (BLOCK,)), mask=k < K)


def restore_mxfp4_bank(data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Restore [E,K,N] on state-dict export without materializing a full FP32 bank."""
    e, n, half_k = data.shape
    k = 2 * half_k
    dst = data.new_empty((e, n, k), dtype=dtype)
    _restore_mxfp4_kernel[(n * triton.cdiv(k, 1024), e)](data, scale, dst, k, n, _MX_GROUP, 1024)
    return dst.transpose(1, 2)


@triton.jit
def _tile_ends(offs, experts, E_PAD: tl.constexpr, BM: tl.constexpr):
    e = tl.arange(0, E_PAD)
    end = tl.load(offs + e, mask=e < experts, other=0)
    start = tl.load(offs + e - 1, mask=(e > 0) & (e < experts), other=0)
    ends = tl.cumsum(tl.cdiv(end - start, BM), axis=0)
    return ends, tl.max(ends, axis=0)


@triton.jit
def _tile_bounds(offs, ends, tile, BM: tl.constexpr):
    # A repeated prefix is an empty expert. Never pad its activation rows or launch a tile for it.
    before = ends <= tile
    expert = tl.sum(before.to(tl.int32), axis=0)
    first = tl.max(tl.where(before, ends, 0), axis=0)
    start = tl.load(offs + expert - 1, mask=expert > 0, other=0)
    limit = tl.load(offs + expert)
    return expert, start + (tile - first) * BM, limit


@triton.jit
def _weight_tile(b, sf, expert, n, k, anchor, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, GROUP: tl.constexpr, TRANSPOSE: tl.constexpr):
    rows: tl.constexpr = K if TRANSPOSE else N
    cols: tl.constexpr = N if TRANSPOSE else K
    r0 = k if TRANSPOSE else n
    c0 = n if TRANSPOSE else k
    if GROUP:
        packed = b.load([expert * rows + r0, c0 // 2])
        r = r0 + tl.arange(0, BN)
        c = c0 // GROUP + tl.arange(0, BK // GROUP)
        base = expert * (N * K // GROUP + 1) + 1
        exps = tl.load(sf + base + r[:, None] * (cols // GROUP) + c[None, :])
        w = _unpack_mxfp4(packed, exps, anchor, BN, BK, GROUP).to(tl.float8e4nv)
    else:
        w = b.load([expert * rows + r0, c0])
    if TRANSPOSE:
        return w
    return tl.trans(w)


@triton.jit
def _dot_tile(a, b, sf, expert, row, col, anchor, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, TRANSPOSE: tl.constexpr,
              FAST: tl.constexpr, GLU: tl.constexpr):
    acc = tl.full((BM, BN), 0, tl.float32)
    if GLU:
        up = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        k = block * BK
        x = a.load([row, k])
        w = _weight_tile(b, sf, expert, col, k, anchor, K, N, BN, BK, GROUP, TRANSPOSE)
        acc = tl.dot(x, w, acc, max_num_imprecise_acc=None if FAST else BK, out_dtype=tl.float32)
        if GLU:
            w_up = _weight_tile(b, sf, expert, col + N // 2, k, anchor, K, N, BN, BK, GROUP, TRANSPOSE)
            up = tl.dot(x, w_up, up, max_num_imprecise_acc=None if FAST else BK, out_dtype=tl.float32)
    if GLU:
        return acc, up
    else:
        return acc


@triton.jit
def _grouped_kernel(a, b, sa, sb, offs, dst, experts, E_PAD: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
                    TRANSPOSE: tl.constexpr, FAST: tl.constexpr):
    ends, total = _tile_ends(offs, experts, E_PAD, BM)
    for tile in tl.range(tl.program_id(0), total * (N // BN), tl.num_programs(0), num_stages=1):
        expert, row, end = _tile_bounds(offs, ends, tile // (N // BN), BM)
        col = tile % (N // BN) * BN
        m = row + tl.arange(0, BM)
        n = col + tl.arange(0, BN)
        if GROUP:
            anchor = tl.load(sb + expert * (N * K // GROUP + 1)).to(tl.int32)
            sw = (anchor << 23).to(tl.float32, bitcast=True)
        else:
            anchor = 0
            sw = 1.0
        acc = _dot_tile(a, b, sb, expert, row, col, anchor, K, N, BM, BN, BK, GROUP, TRANSPOSE, FAST, False)
        if not GROUP and not TRANSPOSE:
            acc *= tl.load(sb + expert * N + n)[None, :]
        else:
            acc *= sw
        result = acc * tl.load(sa + m, mask=m < end, other=0.0)[:, None]
        tl.store(dst + m[:, None] * N + n[None, :], result, mask=(m < end)[:, None])


def _operands(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, offs: torch.Tensor,
              transpose: bool) -> tuple[TensorDescriptor, TensorDescriptor, dict]:
    if not a.is_cuda or torch.cuda.get_device_capability(a.device)[0] != 9:
        raise ValueError("Persistent grouped FP8 requires SM90; use scaled_fp8 on other architectures")
    w4 = b.dtype == torch.uint8
    bank = b if w4 else b.transpose(1, 2)
    e, rows, width = bank.shape
    cols = width * (2 if w4 else 1)
    k, n = (rows, cols) if transpose else (cols, rows)
    if (not e or not a.shape[0] or a.shape[1] != k or k % _BLOCK_K or n % _BLOCK_N or not k or not n
            or a.dtype != torch.float8_e4m3fn or (not w4 and b.dtype != a.dtype)
            or offs.shape != (e,) or offs.dtype != torch.int32 or sa.shape != (a.shape[0],) or sa.dtype != torch.float32
            or sb.shape != (e, 1 + n * k // _MX_GROUP if w4 else rows)
            or sb.dtype != (torch.uint8 if w4 else torch.float32)
            or not all(t.device == a.device and t.is_contiguous() for t in (a, bank, sa, sb, offs))
            or a.shape[0] * n >= 2**31):
        raise ValueError("Expected contiguous SM90 FP8 rows, matching scales/offsets and 128-aligned frozen experts")
    a_desc = TensorDescriptor.from_tensor(a, [_BLOCK_M, _BLOCK_K])
    b_desc = TensorDescriptor.from_tensor(bank.view(-1, width), [_BLOCK_N, _BLOCK_K // 2 if w4 else _BLOCK_K])
    meta = {
        "E_PAD": max(128, triton.next_power_of_2(e)),
        "K": k,
        "N": n,
        "BM": _BLOCK_M,
        "BN": _BLOCK_N,
        "BK": _BLOCK_K,
        "GROUP": _MX_GROUP if w4 else 0,
    }
    return a_desc, b_desc, meta


def grouped_fp8_mm(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, offs: torch.Tensor,
                   *, fast_accum: bool, transpose: bool = False) -> torch.Tensor:
    """Compute ragged [M,K] @ [E,K,N]. Compact FP8 backward folds forward scales into A before this call."""
    ad, bd, meta = _operands(a, b, sa, sb, offs, transpose)
    out = a.new_empty((a.shape[0], meta['N']), dtype=torch.bfloat16)
    grid = (torch.cuda.get_device_properties(a.device).multi_processor_count,)
    _grouped_kernel[grid](ad, bd, sa, sb, offs, out, offs.numel(), **meta, TRANSPOSE=transpose, FAST=fast_accum,
                          num_warps=4, num_stages=3)
    return out


@triton.jit
def _save_projection(values, d1, scales, m, end, col, N: tl.constexpr, BN: tl.constexpr,
                     COMPACT: tl.constexpr, FLOOR: tl.constexpr, FMAX: tl.constexpr):
    n = col + tl.arange(0, BN)
    if COMPACT:
        peak = tl.maximum(tl.max(tl.abs(values), axis=1), FLOOR)
        tl.store(scales + m * (N // BN) + col // BN, peak / FMAX, mask=m < end)
        values = tl.clamp(values * (FMAX / peak)[:, None], -FMAX, FMAX)
    tl.store(d1 + m[:, None] * N + n[None, :], values, mask=(m < end)[:, None])


@triton.jit
def _grouped_glu_kernel(a, b, sa, sb, offs, dst, scales, d1, d1_sf, scratch, experts,
                        gate_cap, inv_gate, up_cap, inv_up, E_PAD: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
                        FAST: tl.constexpr, SAVE: tl.constexpr, COMPACT: tl.constexpr,
                        FLOOR: tl.constexpr, FMAX: tl.constexpr):
    # One persistent CTA owns complete output rows. The exact FP32 GLU values span more than an SM's
    # register file at I=1152. Reuse a bounded stripe per CTA rather than spilling a full projection.
    half_n: tl.constexpr = N // 2
    pid = tl.program_id(0)
    lane = tl.arange(0, BM)
    stripe = scratch + (pid * BM + lane[:, None]) * half_n + tl.arange(0, BN)[None, :]
    ends, total = _tile_ends(offs, experts, E_PAD, BM)
    for tile in tl.range(pid, total, tl.num_programs(0), num_stages=1):
        expert, row, end = _tile_bounds(offs, ends, tile, BM)
        m = row + lane
        sx = tl.load(sa + m, mask=m < end, other=0.0)
        peak = tl.full((BM,), FLOOR, tl.float32)
        for j in tl.range(half_n // BN, num_stages=1):
            col = j * BN
            n = col + tl.arange(0, BN)
            g, u = _dot_tile(a, b, sb, expert, row, col, 0, K, N, BM, BN, BK, GROUP, False, FAST, True)
            g *= tl.load(sb + expert * N + n)[None, :]
            u *= tl.load(sb + expert * N + half_n + n)[None, :]
            gate = (g * sx[:, None]).to(tl.bfloat16).to(tl.float32)
            up = (u * sx[:, None]).to(tl.bfloat16).to(tl.float32)
            if SAVE:
                _save_projection(gate, d1, d1_sf, m, end, col, N, BN, COMPACT, FLOOR, FMAX)
                _save_projection(up, d1, d1_sf, m, end, col + half_n, N, BN, COMPACT, FLOOR, FMAX)
            y = (gate_cap * fast_tanh(gate * inv_gate)) * tl.sigmoid(gate) * (up_cap * fast_tanh(up * inv_up))
            peak = tl.maximum(peak, tl.max(tl.abs(y), axis=1))
            tl.store(stripe + col, y)
        tl.debug_barrier()
        tl.store(scales + m, peak / FMAX, mask=m < end)
        for j in tl.range(half_n // BN, num_stages=1):
            y = tl.load(stripe + j * BN)
            q = tl.clamp(y * (FMAX / peak)[:, None], -FMAX, FMAX)
            n = j * BN + tl.arange(0, BN)
            tl.store(dst + m[:, None] * half_n + n[None, :], q, mask=(m < end)[:, None])
        tl.debug_barrier()


def grouped_fp8_glu(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, offs: torch.Tensor,
                    glu: GluCombine, *, fast_accum: bool, save: bool, compact: bool
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """W1 + softcapped SwiGLU + rowwise FP8, optionally saving the two projections for backward."""
    ad, bd, meta = _operands(a, b, sa, sb, offs, False)
    m, n = a.shape[0], meta['N']
    if meta['GROUP'] or n % (2 * _BLOCK_N):
        raise ValueError("Fused W1 requires FP8 weights and 128-aligned gate and up halves")
    sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    scratch = a.new_empty((sms * _BLOCK_M, n // 2), dtype=torch.float32)
    out = a.new_empty((m, n // 2))
    scale = sa.new_empty(m)
    d1 = a.new_empty((m, n), dtype=a.dtype if compact else torch.bfloat16) if save else None
    d1_sf = sa.new_empty((m, n // _BLOCK_N)) if save and compact else None
    gate, up = float(glu.gate_softcap), float(glu.up_softcap)
    _grouped_glu_kernel[(sms,)](ad, bd, sa, sb, offs, out, scale, d1, d1_sf, scratch, offs.numel(),
                                gate, 1.0 / gate, up, 1.0 / up, **meta, FAST=fast_accum, SAVE=save,
                                COMPACT=compact, FLOOR=REFERENCE_AMAX_FLOOR, FMAX=E4M3_MAX,
                                num_warps=4, num_stages=3)
    return out, scale, d1, d1_sf
