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
_WIDE_N = 256
_BLOCK_K = 128
_LARGE_M_ROWS = 65536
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
def _tile_bounds(offs, ends, tile):
    # The greatest prefix breaks ties towards the last empty expert. Pack its index into
    # the low bits to find both values in one CTA reduction. A 31-bit output with N >= 128
    # has at most 2**18 full M tiles plus one tail per expert.
    before = ends <= tile
    if ends.shape[0] <= 1024:
        stride: tl.constexpr = 2 * ends.shape[0]
        indices = tl.arange(0, ends.shape[0])
        prefix = tl.max(tl.where(before, ends * stride + (indices + 1), 0), axis=0)
        expert = prefix % stride
        first = prefix // stride
    else:
        expert = tl.sum(before.to(tl.int32), axis=0)
        first = tl.max(tl.where(before, ends, 0), axis=0)
    start = tl.load(offs + expert - 1, mask=expert > 0, other=0)
    limit = tl.load(offs + expert)
    return expert, start, limit, tile - first


@triton.jit
def _grouped_tile(offs, ends, tile, BM: tl.constexpr, COLS: tl.constexpr, GROUP_M: tl.constexpr):
    tl.assume(tile >= 0)
    expert, start, end, local = _tile_bounds(offs, ends, tile // COLS)
    col = tile % COLS
    if GROUP_M > 1:
        # Interleave rows only within this expert. Use constant divisors even for a short final group.
        tl.assume(local >= 0)
        base = local // GROUP_M * GROUP_M
        pos = (local % GROUP_M) * COLS + col
        for size in tl.static_range(2, GROUP_M + 1):
            fits = start + (base + size - 1) * BM < end
            local = tl.where(fits, base + pos % size, local)
            col = tl.where(fits, pos // size, col)
    return expert, start + local * BM, end, col


@triton.jit
def _weight_tile(b, sf, expert, n, k, anchor, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, GROUP: tl.constexpr, TRANSPOSE: tl.constexpr):
    rows: tl.constexpr = K if TRANSPOSE else N
    cols: tl.constexpr = N if TRANSPOSE else K
    r0 = k if TRANSPOSE else n
    c0 = n if TRANSPOSE else k
    if GROUP:
        br: tl.constexpr = BK if TRANSPOSE else BN
        bc: tl.constexpr = BN if TRANSPOSE else BK
        packed = b.load([expert * rows + r0, c0 // 2])
        r = r0 + tl.arange(0, br)
        c = c0 // GROUP + tl.arange(0, bc // GROUP)
        base = expert * (N * K // GROUP + 1) + 1
        exps = tl.load(sf + base + r[:, None] * (cols // GROUP) + c[None, :])
        w = _unpack_mxfp4(packed, exps, anchor, br, bc, GROUP).to(tl.float8e4nv)
    else:
        w = b.load([expert * rows + r0, c0])
    if TRANSPOSE:
        return w
    else:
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
        # The limit is per tl.dot, not the enclosing K loop. BK forces an FP32 add after each tile.
        acc = tl.dot(x, w, acc, max_num_imprecise_acc=None if FAST else BK, out_dtype=tl.float32)
        if GLU:
            w_up = _weight_tile(b, sf, expert, col + N // 2, k, anchor, K, N, BN, BK, GROUP, TRANSPOSE)
            up = tl.dot(x, w_up, up, max_num_imprecise_acc=None if FAST else BK, out_dtype=tl.float32)
    if GLU:
        return acc, up
    else:
        return acc


@triton.jit(do_not_specialize=["experts"])
def _grouped_kernel(a, b, sa, sb, offs, dst, experts, E_PAD: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
                    TRANSPOSE: tl.constexpr, FAST: tl.constexpr, GROUP_M: tl.constexpr, SCALE_A_FIRST: tl.constexpr):
    ends, total = _tile_ends(offs, experts, E_PAD, BM)
    for tile in tl.range(tl.program_id(0), total * (N // BN), tl.num_programs(0), num_stages=1):
        expert, row, end, col = _grouped_tile(offs, ends, tile, BM, N // BN, GROUP_M)
        col *= BN
        m = row + tl.arange(0, BM)
        n = col + tl.arange(0, BN)
        # Keep two 128x128 CTAs resident: only hold both scales across K on the single-CTA tile.
        prefetch: tl.constexpr = BM == 128 and BN == 256 and FAST and not GROUP and not TRANSPOSE
        sx = tl.load(sa + m, mask=m < end, other=0.0)
        if GROUP:
            anchor = tl.load(sb + expert * (N * K // GROUP + 1)).to(tl.int32)
            sw = (anchor << 23).to(tl.float32, bitcast=True)
        else:
            anchor = 0
            sw = 1.0
        if prefetch:
            sw = tl.load(sb + expert * N + n)[None, :]
        acc = _dot_tile(a, b, sb, expert, row, col, anchor, K, N, BM, BN, BK, GROUP, TRANSPOSE, FAST, False)
        if not GROUP and not TRANSPOSE and not prefetch:
            sw = tl.load(sb + expert * N + n)[None, :]
        # CUTLASS applies the row multiplier first. Swapping the FP32 multiplies can flip a BF16 tie.
        result = (acc * sx[:, None]) * sw if SCALE_A_FIRST else (acc * sw) * sx[:, None]
        # The output is streamed once; keep the reusable A and B tiles in L2 instead.
        tl.store(dst + m[:, None] * N + n[None, :], result.to(tl.bfloat16), mask=(m < end)[:, None],
                 eviction_policy="" if GROUP else "evict_first")


def _operands(
    a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, offs: torch.Tensor,
    transpose: bool, bm: int = _BLOCK_M, expert_capacity: int = 0, bn: int = _BLOCK_N,
) -> tuple[TensorDescriptor, TensorDescriptor, dict]:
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

    br, bc = (_BLOCK_K, bn) if transpose else (bn, _BLOCK_K)
    a_desc = TensorDescriptor.from_tensor(a, [bm, _BLOCK_K])
    b_desc = TensorDescriptor.from_tensor(bank.view(-1, width), [br, bc // 2 if w4 else bc])
    meta = {
        "E_PAD": max(128, triton.next_power_of_2(max(e, expert_capacity))),
        "K": k,
        "N": n,
        "BM": bm,
        "BN": bn,
        "BK": _BLOCK_K,
        "GROUP": _MX_GROUP if w4 else 0,
    }
    return a_desc, b_desc, meta


def grouped_fp8_mm(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, offs: torch.Tensor,
                   *, fast_accum: bool, transpose: bool = False, expert_capacity: int = 0,
                   block_m: int | None = None, group_m: int | None = None, scale_a_first: bool = False) -> torch.Tensor:
    """Compute ragged [M,K] @ [E,K,N]. Tile overrides allow small warm-ups and like-for-like comparisons."""
    w4 = b.dtype == torch.uint8
    large = a.shape[0] >= _LARGE_M_ROWS
    if block_m is None:
        block_m = 128 if not w4 and (transpose or large) else _BLOCK_M
    if group_m is None:
        group_m = 1 if transpose or w4 else (4 if large else 2)
    if block_m not in (64, 128) or group_m not in (1, 2, 4):
        raise ValueError("SM90 grouped GEMM requires block_m in (64, 128) and group_m in (1, 2, 4)")
    # Two 128x256 accumulators (per-tile FP32 promotion) cannot fit in the SM90 register file.
    pipeline = not w4 and a.shape[1] >= 4 * _BLOCK_K
    wide = pipeline and fast_accum and not transpose and b.shape[2] % _WIDE_N == 0
    bn = _WIDE_N if wide else _BLOCK_N
    ad, bd, meta = _operands(a, b, sa, sb, offs, transpose, block_m, expert_capacity, bn)
    out = a.new_empty((a.shape[0], meta['N']), dtype=torch.bfloat16)
    # Four stages fit two 64x128 CTAs, but only three fit two 128x128 CTAs. At M=64 the
    # wide tile splits N over two warp groups to keep each accumulator 128 columns wide.
    single = wide or transpose or w4 or (block_m == 128 and not fast_accum)
    stages = 4 if pipeline and (single or block_m == 64) else 3
    warps = 8 if wide or block_m == 128 else 4
    sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    grid = (sms if single else 2 * sms,)
    _grouped_kernel[grid](ad, bd, sa, sb, offs, out, offs.numel(), **meta, TRANSPOSE=transpose, FAST=fast_accum,
                          GROUP_M=group_m, SCALE_A_FIRST=scale_a_first, num_warps=warps, num_stages=stages)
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


@triton.jit(do_not_specialize=["experts"])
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
    stripe = scratch + (pid * BM + lane[:, None]) * (half_n - BN) + tl.arange(0, BN)[None, :]
    ends, total = _tile_ends(offs, experts, E_PAD, BM)
    for tile in tl.range(pid, total, tl.num_programs(0), num_stages=1, disable_licm=True):
        expert, start, end, local = _tile_bounds(offs, ends, tile)
        row = start + local * BM
        m = row + lane
        sx = tl.load(sa + m, mask=m < end, other=0.0)
        peak = tl.full((BM,), FLOOR, tl.float32)
        y = tl.full((BM, BN), 0, tl.float32)
        for j in tl.range(half_n // BN, num_stages=1, disable_licm=True):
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
            if j < half_n // BN - 1:
                tl.store(stripe + col, y)
        # The last stripe is live when the exact row peak becomes known. Quantize it
        # directly and fence only the stripes shared between store and reload layouts.
        inv = FMAX / peak
        tl.store(scales + m, peak / FMAX, mask=m < end)
        out = dst + m[:, None] * half_n + tl.arange(0, BN)[None, :]
        tl.store(out + (half_n - BN), tl.clamp(y * inv[:, None], -FMAX, FMAX), mask=(m < end)[:, None])
        if half_n > BN:
            tl.debug_barrier()
            for j in tl.range(half_n // BN - 1, num_stages=1, disable_licm=True):
                q = tl.clamp(tl.load(stripe + j * BN) * inv[:, None], -FMAX, FMAX)
                tl.store(out + j * BN, q, mask=(m < end)[:, None])
            tl.debug_barrier()


def grouped_fp8_glu(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, offs: torch.Tensor,
                    glu: GluCombine, *, fast_accum: bool, save: bool, compact: bool, expert_capacity: int = 0
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """W1 + softcapped SwiGLU + rowwise FP8, optionally saving the two projections for backward."""
    ad, bd, meta = _operands(a, b, sa, sb, offs, False, expert_capacity=expert_capacity)
    m, n = a.shape[0], meta['N']
    if meta['GROUP'] or n % (2 * _BLOCK_N):
        raise ValueError("Fused W1 requires FP8 weights and 128-aligned gate and up halves")
    sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    scratch = sa.new_empty((sms * _BLOCK_M, n // 2 - _BLOCK_N)) if n > 2 * _BLOCK_N else sa
    out = a.new_empty((m, n // 2))
    scale = sa.new_empty(m)
    d1 = a.new_empty((m, n), dtype=a.dtype if compact else torch.bfloat16) if save else None
    d1_sf = sa.new_empty((m, n // _BLOCK_N)) if save and compact else None
    gate, up = float(glu.gate_softcap), float(glu.up_softcap)
    _grouped_glu_kernel[(sms,)](ad, bd, sa, sb, offs, out, scale, d1, d1_sf, scratch, offs.numel(),
                                gate, 1.0 / gate, up, 1.0 / up, **meta, FAST=fast_accum, SAVE=save,
                                COMPACT=compact, FLOOR=REFERENCE_AMAX_FLOOR, FMAX=E4M3_MAX,
                                num_warps=8, num_stages=3)
    return out, scale, d1, d1_sf
