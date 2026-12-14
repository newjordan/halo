"""Blackwell SM100 FlashAttention-4 (CuTe DSL) backend for Inkling 2 / Inkling-2-Mini relative-bias + sink attention.

Default-on on SM100 (opt-out via ``HALO_INKLING2_FA4=0``) for single-document unpadded batches: consumes zero-copy
``[B, S, H, D]`` views, supports factorized rank-``d_rel`` relative bias (saving 64x HBM), and writes ``dPositionBias``
lock-free in ``bfloat16`` inside ``score_mod_bwd``."""

from __future__ import annotations

import contextlib
import ctypes
import weakref
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd import Function
from torch.cuda import get_device_capability
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.env import env_flag
from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose
from halo.kernels.inkling2_cudagraph import get_inkling2_graph_cache

_INV_LN2 = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
_PACKED_FWD = (64, 32, 4, 3)
_PACKED_DQ = (64, 32, 4, 3)
_PACKED_DKDV = (64, 64, 4, 2)
_LONG_FWD = (128, 64, 8, 3)
_LONG_DQ = (128, 64, 8, 3)
_LONG_DKDV = (64, 128, 8, 3)
_MERGE_BLOCK_M = 64

_fa4_available: bool | None = None
_fa4_fwd = None
_fa4_bwd = None
_fa4_score_mod = None
_fa4_score_mod_bwd_bf16 = None
_fa4_score_mod_bwd_fp32 = None
_fa3_available: bool | None = None
_fa3_fwd = None
_fa3_bwd = None
_proj_rev_cache: dict[int, tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}
_cute_bwd_support_cache: dict[tuple[int, int, int], bool] = {}


def _triton_tma_alloc(size: int, alignment: int, stream: int | None):
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_triton_tma_allocator() -> bool:
    """Ensure Triton's ContextVar TMA scratch allocator is set on the active thread/context."""
    if not (hasattr(tl, "make_tensor_descriptor") and hasattr(triton, "set_allocator")):
        return False
    triton.set_allocator(_triton_tma_alloc)
    return True


def _load_fa3() -> bool:
    global _fa3_available, _fa3_fwd, _fa3_bwd
    if _fa3_available is not None:
        return _fa3_available
    try:
        import flash_attn_interface as fai  # noqa: PLC0415

        fwd = getattr(fai, "_flash_attn_forward", None)
        bwd = getattr(fai, "_flash_attn_backward", None)
        if callable(fwd) and callable(bwd):
            _fa3_fwd = fwd
            _fa3_bwd = bwd
            _fa3_available = True
            return True
    except Exception:
        pass
    _fa3_available = False
    return False


def _normalize_sink_for_fusion(
    sinks: torch.Tensor | None,
    batch: int,
    heads: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, bool, tuple[int, int, int]] | None:
    """Return ``(sinks_view, shared, (sb, sh, sl))`` when sink scaling can be absorbed into Rel-FA LSE."""
    if sinks is None or not env_flag("HALO_FUSED_SINK_SCALE", True):
        return None
    if not sinks.is_cuda or sinks.device != device or sinks.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if sinks.shape in ((heads,), (heads, 1), (1, heads, 1)):
        s_view = sinks.reshape(heads)
        return s_view, True, (0, int(s_view.stride(0)), 0)
    s_view = sinks.squeeze(-1) if sinks.ndim == 4 and sinks.shape[-1] == 1 else sinks
    if s_view.shape == (batch, heads, seq_len):
        return s_view, False, (int(s_view.stride(0)), int(s_view.stride(1)), int(s_view.stride(2)))
    return None


def _compute_dsinks_from_delta(
    lse: torch.Tensor,
    sinks: torch.Tensor,
    delta: torch.Tensor,
    shared: bool,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    s_f = sinks.float().reshape(1, -1, 1) if shared else sinks.float().reshape(lse.shape)
    ds = -(torch.exp(s_f - lse) * delta)
    if shared:
        ds = ds.sum(dim=(0, 2))
    return ds.to(sinks.dtype).reshape(orig_shape)


def _can_use_fa3_hybrid(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    extent: int,
    window_left: int | None,
) -> bool:
    """True on Hopper SM90 full attention (``S > extent``) to split far-past into FA3 and near-band into Triton."""
    if window_left is not None or not env_flag("HALO_SM90_FA3_HYBRID", True):
        return False
    if q_bshd.shape[1] <= extent or q_bshd.shape[3] != 128:
        return False
    if q_bshd.dtype not in (torch.bfloat16, torch.float16):
        return False
    if q_bshd.shape[2] % k_bshd.shape[2] != 0:
        return False
    if q_bshd.stride(-1) != 1 or k_bshd.stride(-1) != 1 or v_bshd.stride(-1) != 1:
        return False
    major, _ = get_device_capability(q_bshd.device)
    return major == 9 and _load_fa3()


def _get_proj_rev(proj: torch.Tensor) -> torch.Tensor:
    # A cache hit would bake a stale projection into replay if the graph input changes.
    if torch.cuda.is_current_stream_capturing():
        return proj.flip(-1).contiguous()
    key = id(proj)
    ver = proj._version
    hit = _proj_rev_cache.get(key)
    if hit is not None:
        ref, cached_ver, cached = hit
        if ref() is proj and cached_ver == ver:
            return cached
    rev = proj.flip(-1).contiguous()
    if len(_proj_rev_cache) >= 64:
        _proj_rev_cache.clear()
    _proj_rev_cache[key] = (weakref.ref(proj), ver, rev)
    return rev


@triton.jit
def _query_tile(ALIGNED_BAND: tl.constexpr, PACKED: tl.constexpr, GQA_GROUP: tl.constexpr, BLOCK_M: tl.constexpr):
    # The last queries have the most keys. Run their heads together before the short causal prefix,
    # keeping a batch element's tiles adjacent to preserve K/V locality on large batches.
    if ALIGNED_BAND:
        tile, head = tl.num_programs(1) - 1 - tl.program_id(1), tl.program_id(0)
    else:
        tile, head = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, BLOCK_M)
    if PACKED:
        # Adjacent CTAs share a KV head. Each phase packs all three query heads
        # into at most BLOCK_M/2 tokens relative to its origin, including the seams.
        tl.static_assert(GQA_GROUP == 3)
        kv = head // 3
        phase = head % 3 * (BLOCK_M // 4)
        start = tile * BLOCK_M + phase
        row = ((rows + phase).to(tl.uint32) // 3).to(tl.int32)
        h = kv * 3 + rows + phase - row * 3
        return start, start + row, h, kv, tl.program_id(2)
    else:
        start = tile * BLOCK_M
        return start, start + rows, head, head // GQA_GROUP, tl.program_id(2)


class _RelativeFusions(NamedTuple):
    bias: bool
    drel: bool
    bwd_bias: bool


def _sm90_rel_fa_fusions(
    batch: int, seq_len: int, window_left: int | None, use_fa3: bool, *, packed: bool = False
) -> _RelativeFusions:
    small = batch * seq_len <= 1024
    full_local = window_left is None and not use_fa3
    return _RelativeFusions(
        env_flag("HALO_SM90_REL_FA_FUSED_BIAS", packed or small or (full_local and seq_len <= 2048)),
        env_flag("HALO_SM90_REL_FA_FUSED_DREL", packed or small or full_local),
        env_flag("HALO_SM90_REL_FA_FUSED_BWD_BIAS", packed or (seq_len <= 1024 and (small or full_local))),
    )


def _sm90_rel_fa_replay(batch: int, seq_len: int) -> bool:
    return env_flag("HALO_SM90_REL_FA_REPLAY", False)


def _sm90_rel_fa_fused_tile() -> tuple[int, int, int, int]:
    # A 64-row contraction spans 128 padded diagonals. Limit live scores to 32 columns per CTA.
    return (64, 32, 8, 2) if env_flag("HALO_SM90_REL_FA_FUSED_BM64") else (32, 32, 4, 2)


def _supports_packed_band(q: torch.Tensor, k: torch.Tensor, extent: int) -> bool:
    return q.shape[2] == 3 * k.shape[2] and q.shape[-1] == 128 and extent == 1024


def _use_long_band_tiles(batch: int, seq_len: int) -> bool:
    # Independent batch rows fill the wider WGMMA grid even for short causal prefixes.
    return seq_len >= 2048 or batch * seq_len >= 4096


def _can_stream_tiles(*tensors: torch.Tensor) -> bool:
    return all(
        t.dtype == torch.bfloat16 and t.stride(-1) == 1 and t.data_ptr() % 16 == 0
        and all(s > 0 and s % 8 == 0 for s in t.stride()[:3])
        for t in tensors
    )


def _stream_tiles(t: torch.Tensor, rows: int) -> TensorDescriptor:
    # A by-value host tensor map needs neither GPU descriptor construction nor a capture-time allocator.
    if t.is_contiguous():
        return TensorDescriptor.from_tensor(t.view(-1, t.shape[2] * t.shape[3]), [rows, t.shape[-1]])
    return TensorDescriptor.from_tensor(t.transpose(1, 2), [1, 1, rows, t.shape[-1]])


@triton.jit
def _load_tile(desc, b, h, start, seq_len, ROWS: tl.constexpr, DIM: tl.constexpr):
    if len(desc.shape) == 2:
        return desc.load([b * seq_len + start, h * DIM])
    else:
        return tl.reshape(desc.load([b, h, start, 0]), (ROWS, DIM))


def _supports_relative_tiles(
    q: torch.Tensor, rel: torch.Tensor, proj_rev: torch.Tensor, window_left: int | None, hybrid: bool
) -> bool:
    extent = proj_rev.shape[-1]
    return (
        rel.shape[-1] == 16
        and rel.stride(-1) == 1
        and proj_rev.shape == (16, extent)
        and proj_rev.is_contiguous()
        and q.dtype == rel.dtype == proj_rev.dtype == torch.bfloat16
        and q.shape[1] > 0 and q.shape[1] % 128 == 0
        and extent > 0 and extent & (extent - 1) == 0
        and (hybrid or window_left == extent - 1 or (window_left is None and q.shape[1] <= extent))
        and get_device_capability(q.device)[0] == 9
    )


@triton.jit
def _relative_tile(Proj, q_start, k0, EXTENT: tl.constexpr, BLOCK: tl.constexpr):
    # A tile spans at most 2*BLOCK-1 diagonals. Wrapped columns only affect masked scores.
    col = (k0 - q_start - BLOCK + tl.arange(0, 2 * BLOCK)) & (EXTENT - 1)
    if EXTENT >= 8:
        col = tl.max_contiguous(tl.multiple_of(col, 8), 8)
    return tl.load(Proj + tl.arange(0, 16)[:, None] * EXTENT + col[None, :])


@triton.jit
def _skew_rows(tile, offset, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # A row gather lowers to a shuffle/select for every candidate register. Gather across
    # the CTA instead: one shared-memory exchange, with the row skew in the read address.
    values = tl.gather(tl.reshape(tile, (tile.numel,)), tl.reshape(offset, (ROWS * WIDTH,)), axis=0)
    return tl.reshape(values, (ROWS, WIDTH))


@triton.jit
def _join_panels(lo, hi):
    return tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (lo.shape[0], 2 * lo.shape[1]))


@triton.jit
def _striped_skew(tile, shift, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # A WGMMA warp writes eight rows of eight BF16s. Keep those 32 words in distinct
    # banks and factor the row shift so every eight-column panel reuses the same phase.
    width: tl.constexpr = tile.shape[1]
    tl.static_assert(width == 2 * BLOCK_N)
    panels = tl.permute(tl.reshape(tile, (BLOCK_M, width // 8, 8)), (1, 0, 2))
    n = tl.arange(0, BLOCK_N)[None, :]
    phase = shift[:, None] + (n & 7)
    panel = (phase & -8) + (n & -8)
    offset = tl.arange(0, BLOCK_M)[:, None] * 8 + (phase & 7) + panel * BLOCK_M
    return _skew_rows(panels, offset, BLOCK_M, BLOCK_N), phase + (n & -8)


@triton.jit
def _relative_bias(rel, proj, rows, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, STRIPED: tl.constexpr = False):
    width: tl.constexpr = proj.shape[1]
    shift = -rows + (width // 2 - 1)
    # Match the materialized matmul's BF16 output, not a BF16 accumulation.
    band = tl.dot(rel, proj, out_dtype=tl.float32).to(tl.bfloat16)
    if STRIPED:
        bias, _ = _striped_skew(band, shift, BLOCK_M, BLOCK_N)
        return bias
    else:
        diagonal = shift[:, None] + tl.arange(0, BLOCK_N)[None, :]
        offset = tl.arange(0, BLOCK_M)[:, None] * width + diagonal
        return _skew_rows(band, offset, BLOCK_M, BLOCK_N)


@triton.jit
def _mask_band_edge(x, m0, n0, rows, cols, SPAN: tl.constexpr, EXTENT: tl.constexpr):
    # Descriptor loads cover complete tiles. Only the two edges can cross a diagonal;
    # packed rows span fewer tokens than the number of rows in the contraction.
    if (n0 + cols.shape[0] > m0) | (m0 + SPAN > n0 + EXTENT):
        inside = (rows[:, None] - cols[None, :]).to(tl.uint32) < EXTENT
        x = tl.where(inside, x, -float("inf"))
    return x


@triton.jit
def _inkling2_rel_fa_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PB_rev_ptr,
    Sinks_ptr,
    Out_ptr,
    Lse_ptr,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_sb,
    stride_sh,
    stride_sl,
    stride_ob,
    stride_os,
    stride_oh,
    stride_lb,
    stride_lh,
    seq_len,
    sm_scale,
    GQA_GROUP: tl.constexpr,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGNED_BAND: tl.constexpr,
    HAS_SINK: tl.constexpr = False,
    Proj_ptr=None,
):
    """Coalesced Blackwell SM100 relative-bias FlashAttention forward (128x128 tmem=512, skips far-past bias loads)."""
    packed: tl.constexpr = isinstance(K_ptr, tl.tensor_descriptor)
    span: tl.constexpr = BLOCK_M // 2 if packed else BLOCK_M
    q_start, offs_m, h, h_kv, b = _query_tile(ALIGNED_BAND, packed, GQA_GROUP, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = tl.full([BLOCK_M], True, tl.int1) if ALIGNED_BAND else offs_m < seq_len

    q = tl.load(
        Q_ptr + b * stride_qb + (h * stride_qh + offs_m * stride_qs)[:, None] + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    if not packed:
        k_base = K_ptr + b * stride_kb + h_kv * stride_kh
        v_base = V_ptr + b * stride_vb + h_kv * stride_vh
    if Proj_ptr is not None:
        rel_rows = b * stride_pbb + h * stride_pbh + offs_m * stride_pbq
        rel = tl.load(PB_rev_ptr + rel_rows[:, None] + tl.arange(0, 16)[None, :])
    else:
        pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh

    kv_end = tl.minimum(q_start + span, seq_len)
    kv_start = tl.maximum(0, q_start - WINDOW + 1) // BLOCK_N * BLOCK_N if WINDOW > 0 else 0

    bias_start = tl.maximum(kv_start, (tl.maximum(0, q_start - EXTENT + 1) // BLOCK_N) * BLOCK_N)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    sm_scale_log2 = sm_scale * _INV_LN2
    offs_n_base = tl.arange(0, BLOCK_N)

    # Loop 1: far-past blocks where q - k >= EXTENT -> ZERO relative-bias loads!
    if WINDOW == 0 or WINDOW > EXTENT:
        for k0 in range(kv_start, bias_start, BLOCK_N):
            offs_n = k0 + offs_n_base
            k_valid = offs_n < seq_len
            k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale_log2
            if WINDOW > 0:
                dist = offs_m[:, None] - offs_n[None, :]
                s = tl.where((dist >= 0) & (dist < WINDOW) & k_valid[None, :], s, -float("inf"))
            else:
                s = tl.where(k_valid[None, :], s, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            p = tl.math.exp2(s - m_safe[:, None])
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

    # Loop 2: near-band blocks with 128-bit coalesced PB_rev loads.
    if packed:
        bias_start = tl.maximum(q_start - EXTENT, 0)
        tl.assume(bias_start < kv_end)  # Every complete GQA tile intersects the causal band.
    for k0 in range(bias_start, kv_end, BLOCK_N):
        offs_n = k0 + offs_n_base
        k_valid = tl.full([BLOCK_N], True, tl.int1) if ALIGNED_BAND else offs_n < seq_len
        if packed:
            k = _load_tile(K_ptr, b, h_kv, k0, seq_len, BLOCK_N, HEAD_DIM)
        else:
            k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k))
            dist = offs_m[:, None] - offs_n[None, :]
            in_bias = (dist >= 0) & (dist < EXTENT) & q_mask[:, None] & k_valid[None, :]
        if Proj_ptr is not None:
            proj = _relative_tile(Proj_ptr, q_start, k0, EXTENT, span)
            bias = _relative_bias(rel, proj, offs_m - q_start, BLOCK_M, BLOCK_N, packed and BLOCK_N == 64)
            if packed:
                pb = _mask_band_edge(bias, q_start, k0, offs_m, offs_n, span, EXTENT).to(tl.float32)
                s = tl.dot(q, tl.trans(k))
            else:
                pb = tl.where(in_bias, bias.to(tl.float32), -float("inf"))
        else:
            # When the window equals the bias extent the load predicate is also the entire causal mask.
            rev_idx = (EXTENT - 1) - dist
            missing: tl.constexpr = -float("inf") if ALIGNED_BAND else 0.0
            pb = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx, mask=in_bias, other=missing).to(tl.float32)
        # Fuse scaling with bias addition, deferring log2 conversion to the max and exp2 operations.
        score_scale: tl.constexpr = _INV_LN2 if packed else 1.0
        s = tl.fma(s, sm_scale, pb) if packed else tl.fma(pb, _INV_LN2, s * sm_scale_log2)
        if not ALIGNED_BAND:
            causal_ok = (dist >= 0) & k_valid[None, :]
            if WINDOW > 0:
                causal_ok = causal_ok & (dist < WINDOW)
            s = tl.where(causal_ok, s, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s, axis=1) * score_scale)
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.math.exp2(s * score_scale - m_safe[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if packed:
            v = _load_tile(V_ptr, b, h_kv, k0, seq_len, BLOCK_N, HEAD_DIM)
        else:
            v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    if HAS_SINK:
        sink = tl.load(
            Sinks_ptr + b * stride_sb + h * stride_sh + offs_m * stride_sl,
            mask=q_mask,
            other=-float("inf"),
        ).to(tl.float32)
        sink_log2 = sink * _INV_LN2
        m_tot = tl.maximum(m_i, sink_log2)
        m_safe = tl.where(m_tot == -float("inf"), 0.0, m_tot)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
        l_tot = l_i * alpha + tl.math.exp2(sink_log2 - m_safe)
        out = (acc * (alpha / l_tot)[:, None]).to(Out_ptr.dtype.element_ty)
        lse = m_tot * _LN2 + tl.log(l_tot)
    else:
        inv_l = 1.0 / l_i
        out = (acc * inv_l[:, None]).to(Out_ptr.dtype.element_ty)
        lse = m_i * _LN2 + tl.log(l_i)
    tl.store(
        Out_ptr + b * stride_ob + (h * stride_oh + offs_m * stride_os)[:, None] + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    tl.store(Lse_ptr + b * stride_lb + h * stride_lh + offs_m, lse, mask=q_mask)


@triton.jit
def _inkling2_rel_fa_tma_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PB_rev_ptr,
    Sinks_ptr,
    Out_ptr,
    Lse_ptr,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_sb,
    stride_sh,
    stride_sl,
    stride_ob,
    stride_os,
    stride_oh,
    stride_lb,
    stride_lh,
    seq_len,
    sm_scale,
    GQA_GROUP: tl.constexpr,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_SINK: tl.constexpr = False,
):
    """Zero-spill Hopper SM90 TMA 2D tensor-descriptor sliding-window Rel-FA forward with optional sink absorption."""
    h = tl.program_id(0)
    b = tl.program_id(1)
    pid_m = (tl.num_programs(2) - 1) - tl.program_id(2)
    h_kv = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < seq_len

    desc_q = tl.make_tensor_descriptor(
        Q_ptr + b * stride_qb + h * stride_qh,
        shape=[seq_len, HEAD_DIM],
        strides=[stride_qs, 1],
        block_shape=[BLOCK_M, HEAD_DIM],
    )
    desc_k = tl.make_tensor_descriptor(
        K_ptr + b * stride_kb + h_kv * stride_kh,
        shape=[seq_len, HEAD_DIM],
        strides=[stride_ks, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
    )
    desc_v = tl.make_tensor_descriptor(
        V_ptr + b * stride_vb + h_kv * stride_vh,
        shape=[seq_len, HEAD_DIM],
        strides=[stride_vs, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
    )
    q = desc_q.load([q_start, 0])
    pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh

    kv_end = tl.minimum(q_start + BLOCK_M, seq_len)
    kv_start = tl.maximum(0, q_start - WINDOW + 1) // BLOCK_N * BLOCK_N

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    sm_scale_log2 = sm_scale * _INV_LN2
    offs_n_base = tl.arange(0, BLOCK_N)

    for k0 in range(kv_start, kv_end, BLOCK_N):
        offs_n = k0 + offs_n_base
        k_valid = offs_n < seq_len
        k = desc_k.load([k0, 0])
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        dist = offs_m[:, None] - offs_n[None, :]
        in_bias = (dist >= 0) & (dist < EXTENT) & q_mask[:, None] & k_valid[None, :]
        rev_idx = (EXTENT - 1) - dist
        pb = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx, mask=in_bias, other=0.0).to(tl.float32)
        s = tl.fma(pb, _INV_LN2, s)
        causal_ok = (dist >= 0) & (dist < WINDOW) & k_valid[None, :]
        s = tl.where(causal_ok, s, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = desc_v.load([k0, 0])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    if HAS_SINK:
        sink = tl.load(
            Sinks_ptr + b * stride_sb + h * stride_sh + offs_m * stride_sl,
            mask=q_mask,
            other=-float("inf"),
        ).to(tl.float32)
        sink_log2 = sink * _INV_LN2
        m_tot = tl.maximum(m_i, sink_log2)
        m_safe = tl.where(m_tot == -float("inf"), 0.0, m_tot)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
        l_tot = l_i * alpha + tl.math.exp2(sink_log2 - m_safe)
        out = (acc * (alpha / l_tot)[:, None]).to(Out_ptr.dtype.element_ty)
        lse = m_tot * _LN2 + tl.log(l_tot)
    else:
        inv_l = 1.0 / l_i
        out = (acc * inv_l[:, None]).to(Out_ptr.dtype.element_ty)
        lse = m_i * _LN2 + tl.log(l_i)
    tl.store(
        Out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    tl.store(Lse_ptr + b * stride_lb + h * stride_lh + offs_m, lse, mask=q_mask)


@triton.jit
def _merge_fa3_rel_sink_inplace_kernel(
    O_near_ptr,
    Lse_near_ptr,
    O_far_ptr,
    Lse_far_ptr,
    Sinks_ptr,
    stride_onb,
    stride_ons,
    stride_onh,
    stride_lnb,
    stride_lnh,
    stride_ofb,
    stride_ofs,
    stride_ofh,
    stride_lfb,
    stride_lfh,
    stride_sb,
    stride_sh,
    stride_sl,
    seq_len,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Exact in-place logaddexp merge of near-band Rel-FA + far-past FA3 + optional attention sink."""
    pid_m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    q_start = pid_m * BLOCK_M
    if not HAS_SINK:
        q_start += EXTENT  # The near-only prefix needs no renormalization.
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < seq_len

    lse_n = tl.load(
        Lse_near_ptr + b * stride_lnb + h * stride_lnh + offs_m, mask=m_mask, other=-float("inf")
    ).to(tl.float32)
    o_n = tl.load(
        O_near_ptr + b * stride_onb + offs_m[:, None] * stride_ons + h * stride_onh + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if HAS_SINK:
        sink = tl.load(
            Sinks_ptr + b * stride_sb + h * stride_sh + offs_m * stride_sl, mask=m_mask, other=-float("inf")
        ).to(tl.float32)
    else:
        sink = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)

    if not HAS_SINK or q_start + BLOCK_M > EXTENT:
        has_far = m_mask & (offs_m >= EXTENT)
        f_m = tl.maximum(offs_m - EXTENT, 0)
        lse_f = tl.load(
            Lse_far_ptr + b * stride_lfb + h * stride_lfh + f_m, mask=has_far, other=-float("inf")
        ).to(tl.float32)
        o_f = tl.load(
            O_far_ptr + b * stride_ofb + f_m[:, None] * stride_ofs + h * stride_ofh + offs_d[None, :],
            mask=has_far[:, None],
            other=0.0,
        ).to(tl.float32)
        m = tl.maximum(tl.maximum(lse_n, lse_f), sink)
        m_safe = tl.where(m == -float("inf"), 0.0, m)
        en = tl.exp(lse_n - m_safe)
        ef = tl.where(has_far, tl.exp(lse_f - m_safe), 0.0)
        es = tl.exp(sink - m_safe) if HAS_SINK else 0.0
        denom = en + ef + es
        lse_tot = m + tl.log(denom)
        inv_d = 1.0 / denom
        out = (en * inv_d)[:, None] * o_n + (ef * inv_d)[:, None] * o_f
    else:
        m = tl.maximum(lse_n, sink)
        m_safe = tl.where(m == -float("inf"), 0.0, m)
        en = tl.exp(lse_n - m_safe)
        es = tl.exp(sink - m_safe)
        denom = en + es
        lse_tot = m + tl.log(denom)
        out = (en / denom)[:, None] * o_n

    tl.store(
        O_near_ptr + b * stride_onb + offs_m[:, None] * stride_ons + h * stride_onh + offs_d[None, :],
        out.to(O_near_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )
    tl.store(Lse_near_ptr + b * stride_lnb + h * stride_lnh + offs_m, lse_tot, mask=m_mask)


def triton_rel_fa_fwd_enabled() -> bool:
    """Whether the coalesced SM100 Triton relative-bias FlashAttention forward is enabled (default on)."""
    return env_flag("HALO_INKLING2_TRITON_FWD", True)


def triton_rel_fa_fwd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    pb_rev: torch.Tensor,
    scaling: float,
    window_left: int | None,
    *,
    sinks: torch.Tensor | None = None,
    sink_strides: tuple[int, int, int] | None = None,
    factor_proj: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Rel-FA. With ``factor_proj``, ``pb_rev`` is the compact input, not a projected bias."""
    batch, seq_len, num_heads, head_dim = q_bshd.shape
    num_kv_heads = k_bshd.shape[2]
    extent = pb_rev.shape[-1] if factor_proj is None else factor_proj.shape[-1]
    out_bshd = torch.empty(q_bshd.shape, device=q_bshd.device, dtype=q_bshd.dtype)
    lse = torch.empty((batch, num_heads, seq_len), device=q_bshd.device, dtype=torch.float32)
    major, _ = get_device_capability(q_bshd.device)
    window = 0 if window_left is None else int(window_left) + 1
    has_sink = sinks is not None and sink_strides is not None
    s_ptr = sinks if has_sink else lse
    sb, sh, sl = sink_strides if has_sink and sink_strides is not None else (0, 0, 0)

    if factor_proj is not None:
        if not _supports_relative_tiles(q_bshd, pb_rev, factor_proj, window_left, False):
            raise ValueError("Fused relative projection needs complete Hopper BF16 rank-16 bands")
        window = extent

    # Partial materialized tiles use device descriptors. Packed tiles below use host maps even in capture.
    aligned_band = major == 9 and window == extent and window > 0 and seq_len % 128 == 0
    es = q_bshd.element_size()
    use_tma = (
        major == 9
        and not aligned_band
        and window > 0
        and window <= extent
        and seq_len >= 128
        and (extent * pb_rev.element_size()) % 16 == 0
        and env_flag("HALO_SM90_TRITON_TMA_FWD", True)
        and _ensure_triton_tma_allocator()
        and not torch.cuda.is_current_stream_capturing()
        and q_bshd.stride(-1) == 1
        and k_bshd.stride(-1) == 1
        and v_bshd.stride(-1) == 1
        and pb_rev.stride(-1) == 1
        and (q_bshd.stride(0) * es) % 16 == 0
        and (q_bshd.stride(1) * es) % 16 == 0
        and (q_bshd.stride(2) * es) % 16 == 0
        and (k_bshd.stride(0) * es) % 16 == 0
        and (k_bshd.stride(1) * es) % 16 == 0
        and (k_bshd.stride(2) * es) % 16 == 0
        and (v_bshd.stride(0) * es) % 16 == 0
        and (v_bshd.stride(1) * es) % 16 == 0
        and (v_bshd.stride(2) * es) % 16 == 0
        and (q_bshd.data_ptr() % 16 == 0)
        and (k_bshd.data_ptr() % 16 == 0)
        and (v_bshd.data_ptr() % 16 == 0)
    )
    if use_tma:
        bm, bn, nw, ns = 128, 128, 8, 2
        _inkling2_rel_fa_tma_fwd_kernel[(num_heads, batch, triton.cdiv(seq_len, bm))](
            q_bshd,
            k_bshd,
            v_bshd,
            pb_rev,
            s_ptr,
            out_bshd,
            lse,
            q_bshd.stride(0),
            q_bshd.stride(1),
            q_bshd.stride(2),
            k_bshd.stride(0),
            k_bshd.stride(1),
            k_bshd.stride(2),
            v_bshd.stride(0),
            v_bshd.stride(1),
            v_bshd.stride(2),
            pb_rev.stride(0),
            pb_rev.stride(1),
            pb_rev.stride(2),
            sb,
            sh,
            sl,
            out_bshd.stride(0),
            out_bshd.stride(1),
            out_bshd.stride(2),
            lse.stride(0),
            lse.stride(1),
            seq_len,
            scaling,
            GQA_GROUP=num_heads // num_kv_heads,
            WINDOW=window,
            EXTENT=extent,
            HEAD_DIM=head_dim,
            BLOCK_M=bm,
            BLOCK_N=bn,
            HAS_SINK=has_sink,
            num_warps=nw,
            num_stages=ns,
        )
        return out_bshd, lse

    packed = (
        factor_proj is not None and _supports_packed_band(q_bshd, k_bshd, extent)
        and env_flag("HALO_SM90_TRITON_TMA_FWD", True) and _can_stream_tiles(k_bshd, v_bshd)
    )
    if packed:
        bm, bn, nw, ns = _LONG_FWD if _use_long_band_tiles(batch, seq_len) else _PACKED_FWD
    elif factor_proj is not None:
        bm, bn, nw, ns = _sm90_rel_fa_fused_tile()
    elif major == 9 and window == 0:
        # Zero-spill Hopper SM90 full-attention forward tile (-5% to -19% across S=1k..16k, spills 114->0).
        bm, bn, nw, ns = 64, 32, 4, 3
    elif major >= 9:
        bm, bn, nw, ns = 128, 128, 8, 2
    else:
        bm, bn, nw, ns = 64, 64, 4, 2
    tiles = triton.cdiv(seq_len, bm)
    query_grid = (num_heads, tiles, batch) if aligned_band else (tiles, num_heads, batch)
    _inkling2_rel_fa_fwd_kernel[query_grid](
        q_bshd,
        _stream_tiles(k_bshd, bn) if packed else k_bshd,
        _stream_tiles(v_bshd, bn) if packed else v_bshd,
        pb_rev,
        s_ptr,
        out_bshd,
        lse,
        q_bshd.stride(0),
        q_bshd.stride(1),
        q_bshd.stride(2),
        k_bshd.stride(0),
        k_bshd.stride(1),
        k_bshd.stride(2),
        v_bshd.stride(0),
        v_bshd.stride(1),
        v_bshd.stride(2),
        pb_rev.stride(0),
        pb_rev.stride(1),
        pb_rev.stride(2),
        sb,
        sh,
        sl,
        out_bshd.stride(0),
        out_bshd.stride(1),
        out_bshd.stride(2),
        lse.stride(0),
        lse.stride(1),
        seq_len,
        scaling,
        GQA_GROUP=num_heads // num_kv_heads,
        WINDOW=window,
        EXTENT=extent,
        HEAD_DIM=head_dim,
        BLOCK_M=bm,
        BLOCK_N=bn,
        ALIGNED_BAND=aligned_band,
        Proj_ptr=factor_proj,
        HAS_SINK=has_sink,
        num_warps=nw,
        num_stages=ns,
    )
    return out_bshd, lse


def _fa3_disjoint_rel_fa_fwd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    pb_rev: torch.Tensor,
    scaling: float,
    *,
    sinks: torch.Tensor | None = None,
    sink_strides: tuple[int, int, int] | None = None,
    factor_proj: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine near-band Rel-FA and causal FA3. Optional E4M3 affects only the far forward; backward stays BF16."""
    batch, seq_len, num_heads, head_dim = q_bshd.shape
    extent = pb_rev.shape[-1] if factor_proj is None else factor_proj.shape[-1]
    o_near, lse_near = triton_rel_fa_fwd(
        q_bshd, k_bshd, v_bshd, pb_rev, scaling, extent - 1, factor_proj=factor_proj
    )
    q_far = q_bshd[:, extent:]
    k_far = k_bshd[:, :-extent]
    v_far = v_bshd[:, :-extent]
    descale = None
    if q_far.dtype == torch.bfloat16 and env_flag("HALO_SM90_FA3_FP8_FWD", seq_len >= 8192):
        # FA3 takes one fp32 descale per batch and KV head, including for grouped queries.
        descale = torch.ones((batch, k_far.shape[2]), device=q_far.device, dtype=torch.float32)
        q_far, k_far, v_far = (x.to(torch.float8_e4m3fn) for x in (q_far, k_far, v_far))
    o_far, lse_far, *_ = _fa3_fwd(
        q_far,
        k_far,
        v_far,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        descale,  # q_descale
        descale,  # k_descale
        descale,  # v_descale
        scaling,
        causal=True,
        window_size_left=-1,
        window_size_right=-1,
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=True if num_heads > k_far.shape[2] and env_flag("HALO_SM90_FA3_PACK_GQA") else None,
        sm_margin=0,
    )
    del q_far, k_far, v_far
    has_sink = sinks is not None and sink_strides is not None
    s_ptr = sinks if has_sink else lse_near
    sb, sh, sl = sink_strides if has_sink and sink_strides is not None else (0, 0, 0)
    merge_rows = seq_len if has_sink else seq_len - extent
    _merge_fa3_rel_sink_inplace_kernel[(triton.cdiv(merge_rows, _MERGE_BLOCK_M), num_heads, batch)](
        o_near,
        lse_near,
        o_far,
        lse_far,
        s_ptr,
        o_near.stride(0),
        o_near.stride(1),
        o_near.stride(2),
        lse_near.stride(0),
        lse_near.stride(1),
        o_far.stride(0),
        o_far.stride(1),
        o_far.stride(2),
        lse_far.stride(0),
        lse_far.stride(1),
        sb,
        sh,
        sl,
        seq_len,
        EXTENT=extent,
        HEAD_DIM=head_dim,
        BLOCK_M=_MERGE_BLOCK_M,
        HAS_SINK=has_sink,
        num_warps=4,
    )
    del o_far, lse_far
    return o_near, lse_near


@triton.jit
def _rel_fa_bwd_preprocess_kernel(
    Out_ptr,
    dOut_ptr,
    dLse_ptr,
    Delta_ptr,
    stride_ob,
    stride_os,
    stride_oh,
    stride_dob,
    stride_dos,
    stride_doh,
    stride_dlb,
    stride_dlh,
    stride_deltab,
    stride_deltah,
    seq_len,
    HAS_DLSE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    h = tl.program_id(1)
    b = tl.program_id(2)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < seq_len
    o = tl.load(
        Out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dOut_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dos + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    if HAS_DLSE:
        dl = tl.load(dLse_ptr + b * stride_dlb + h * stride_dlh + offs_m, mask=m_mask, other=0.0).to(tl.float32)
        delta = delta - dl
    tl.store(Delta_ptr + b * stride_deltab + h * stride_deltah + offs_m, delta, mask=m_mask)


@triton.jit
def _relative_kv_bias(rel_base, stride_m, Proj, m0, n0, EXTENT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = m0 + tl.arange(0, BLOCK_M)
    rel = tl.load(rel_base + rows[:, None] * stride_m + tl.arange(0, 16)[None, :])
    proj = _relative_tile(Proj, m0, n0, EXTENT, max(BLOCK_M, BLOCK_N))
    return _relative_bias(rel, proj, tl.arange(0, BLOCK_M), BLOCK_M, BLOCK_N)


@triton.jit
def _rel_fa_bwd_dkdv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PB_rev_ptr,
    dOut_ptr,
    Lse_ptr,
    Delta_ptr,
    dK_ptr,
    dV_ptr,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_dob,
    stride_dos,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_deltab,
    stride_deltah,
    stride_dkb,
    stride_dks,
    stride_dkh,
    stride_dvb,
    stride_dvs,
    stride_dvh,
    seq_len,
    sm_scale,
    GQA_GROUP: tl.constexpr,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGNED_BAND: tl.constexpr,
    Proj_ptr=None,
):
    """Lock-free KV-centric relative-bias FlashAttention dK/dV kernel (skips far-future bias loads, O(S*W) windowed)."""
    if ALIGNED_BAND:
        h_kv, b, pid_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    else:
        pid_n, h_kv, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    n_mask = tl.full([BLOCK_N], True, tl.int1) if ALIGNED_BAND else offs_n < seq_len

    k = tl.load(
        K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )
    v = tl.load(
        V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    sm_scale_log2 = sm_scale * _INV_LN2
    offs_m_base = tl.arange(0, BLOCK_M)

    # Align the second 64x32 key tile down so unmasked query loads cannot cross the end.
    # The causal mask discards the extra prefix.
    m_start = n0 // BLOCK_M * BLOCK_M if Proj_ptr is not None else n0
    m_end = tl.minimum(seq_len, n0 + BLOCK_N + WINDOW - 1) if WINDOW > 0 else seq_len
    bias_span_aligned = ((BLOCK_N + EXTENT - 2 + BLOCK_M) // BLOCK_M) * BLOCK_M
    loop1_end = tl.minimum(m_end, n0 + bias_span_aligned)

    stream_q: tl.constexpr = isinstance(Q_ptr, tl.tensor_descriptor)
    for g in range(GQA_GROUP):
        if stream_q:
            tl.assume(m_start < loop1_end)  # Even the last full key tile has matching queries.
        h = h_kv * GQA_GROUP + g
        if not stream_q:
            q_base = Q_ptr + b * stride_qb + h * stride_qh
            do_base = dOut_ptr + b * stride_dob + h * stride_doh
        pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh
        lse_base = Lse_ptr + b * stride_lb + h * stride_lh
        delta_base = Delta_ptr + b * stride_deltab + h * stride_deltah

        # Hoisting one skew address per score competes with the two FP32 accumulators.
        # A zero-based induction variable shortens the four-warp tile's address live ranges.
        origin = m_start if stream_q and BLOCK_N == BLOCK_M else 0
        for offset in tl.range(m_start - origin, loop1_end - origin, BLOCK_M, disable_licm=stream_q):
            m0 = origin + offset
            offs_m = m0 + offs_m_base
            m_mask = tl.full([BLOCK_M], True, tl.int1) if ALIGNED_BAND else offs_m < seq_len
            if stream_q:
                q = _load_tile(Q_ptr, b, h, m0, seq_len, BLOCK_M, HEAD_DIM)
                do = _load_tile(dOut_ptr, b, h, m0, seq_len, BLOCK_M, HEAD_DIM)
            else:
                q = tl.load(q_base + offs_m[:, None] * stride_qs + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                do = tl.load(do_base + offs_m[:, None] * stride_dos + offs_d[None, :], mask=m_mask[:, None], other=0.0)
            dist_mn = offs_m[:, None] - offs_n[None, :]
            causal_mn = (
                (dist_mn >= 0) & (dist_mn < WINDOW) & m_mask[:, None] & n_mask[None, :]
                if WINDOW > 0
                else (dist_mn >= 0) & m_mask[:, None] & n_mask[None, :]
            )
            in_bias_mn = causal_mn & (dist_mn < EXTENT)
            rev_idx_mn = (EXTENT - 1) - dist_mn
            if stream_q:
                tl.static_assert(BLOCK_M <= BLOCK_N)
                # Put the long diagonal dimension first so the 16-wide projection uses WGMMA too.
                rel = tl.load(pb_base + offs_m[:, None] * stride_pbq + tl.arange(0, 16)[None, :])
                proj = _relative_tile(Proj_ptr, m0, n0, EXTENT, BLOCK_N)
                band = tl.dot(tl.trans(proj), tl.trans(rel)).to(tl.bfloat16)
                # Each lane pair writes adjacent queries. Striping the diagonals into eight-column
                # panels sends the eight warp rows to distinct banks instead of a 64-B+ stride.
                band = tl.permute(tl.reshape(band, (2 * BLOCK_N, BLOCK_M // 8, 8)), (1, 0, 2))
                # Advancing eight queries skips a panel minus eight diagonals. Factor that
                # stride out so the gather uses immediate offsets, not a register per score.
                row = (BLOCK_N - 1 + tl.arange(0, BLOCK_N)) * 8
                col = (offs_m_base // 8) * ((2 * BLOCK_N - 8) * 8) - (offs_m_base % 8) * 7
                pbT = _skew_rows(band, row[:, None] + col[None, :], BLOCK_N, BLOCK_M).to(tl.float32)
            elif Proj_ptr is not None:
                pb_mn = _relative_kv_bias(pb_base, stride_pbq, Proj_ptr, m0, n0, EXTENT, BLOCK_M, BLOCK_N)
            elif ALIGNED_BAND:
                # Invalid scores are discarded below. Wrap just their addresses into this power-of-two bias row.
                pb_mn = tl.load(pb_base + offs_m[:, None] * stride_pbq + (rev_idx_mn & (EXTENT - 1)))
            else:
                pb_mn = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx_mn, mask=in_bias_mn, other=0.0)
            if not stream_q:
                pbT = tl.trans(pb_mn).to(tl.float32)
            causal_ok = tl.trans(causal_mn)
            # Consume the wide projection before opening the QK score accumulator.
            sT = tl.dot(k, tl.trans(q))
            sT = tl.fma(sT, sm_scale, pbT) if stream_q else tl.fma(pbT, _INV_LN2, sT * sm_scale_log2)
            # Keep the broadcast operands out of the projection's live range.
            lse = tl.load(lse_base + offs_m, mask=m_mask, other=0.0)
            score_scale: tl.constexpr = _INV_LN2 if stream_q else 1.0
            pT = tl.where(causal_ok, tl.math.exp2(sT * score_scale - lse[None, :] * _INV_LN2), 0.0)
            dv_acc = tl.dot(pT.to(do.dtype), do, dv_acc)
            dpT = tl.dot(v, tl.trans(do))
            delta = tl.load(delta_base + offs_m, mask=m_mask, other=0.0)
            dsT = pT * (dpT - delta[None, :])
            dk_acc = tl.dot(dsT.to(q.dtype), q, dk_acc)

        if WINDOW == 0 or WINDOW > EXTENT:
            for m0 in range(loop1_end, m_end, BLOCK_M):
                offs_m = m0 + offs_m_base
                m_mask = offs_m < seq_len
                q = tl.load(q_base + offs_m[:, None] * stride_qs + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                do = tl.load(do_base + offs_m[:, None] * stride_dos + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                lse = tl.load(lse_base + offs_m, mask=m_mask, other=0.0)
                delta = tl.load(delta_base + offs_m, mask=m_mask, other=0.0)

                sT = tl.dot(k, tl.trans(q)) * sm_scale_log2
                if WINDOW > 0:
                    dist = offs_m[None, :] - offs_n[:, None]
                    causal_ok = (dist >= 0) & (dist < WINDOW) & n_mask[:, None] & m_mask[None, :]
                else:
                    causal_ok = n_mask[:, None] & m_mask[None, :]
                pT = tl.where(causal_ok, tl.math.exp2(sT - lse[None, :] * _INV_LN2), 0.0)
                dv_acc = tl.dot(pT.to(do.dtype), do, dv_acc)
                dpT = tl.dot(v, tl.trans(do))
                dsT = pT * (dpT - delta[None, :])
                dk_acc = tl.dot(dsT.to(q.dtype), q, dk_acc)

    tl.store(
        dK_ptr + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dks + offs_d[None, :],
        (dk_acc * sm_scale).to(dK_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        dV_ptr + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvs + offs_d[None, :],
        dv_acc.to(dV_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


@triton.jit
def _rel_fa_bwd_dkdv_per_qhead_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PB_rev_ptr,
    dOut_ptr,
    Lse_ptr,
    Delta_ptr,
    dK_part_ptr,
    dV_part_ptr,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_dob,
    stride_dos,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_deltab,
    stride_deltah,
    stride_dkb,
    stride_dks,
    stride_dkh,
    stride_dvb,
    stride_dvs,
    stride_dvh,
    seq_len,
    sm_scale,
    GQA_GROUP: tl.constexpr,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Proj_ptr=None,
):
    """Per-query-head split-GQA DKDV for small grids (3x more CTAs on 132 SMs -> 1.45x faster at 1024x1)."""
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    h_kv = h // GQA_GROUP

    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    n_mask = offs_n < seq_len

    k = tl.load(
        K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )
    v = tl.load(
        V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :],
        mask=n_mask[:, None],
        other=0.0,
    )

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    sm_scale_log2 = sm_scale * _INV_LN2
    offs_m_base = tl.arange(0, BLOCK_M)

    m_start = n0 // BLOCK_M * BLOCK_M if Proj_ptr is not None else n0
    m_end = tl.minimum(seq_len, n0 + BLOCK_N + WINDOW - 1) if WINDOW > 0 else seq_len
    bias_span_aligned = ((BLOCK_N + EXTENT - 2 + BLOCK_M) // BLOCK_M) * BLOCK_M
    loop1_end = tl.minimum(m_end, n0 + bias_span_aligned)

    q_base = Q_ptr + b * stride_qb + h * stride_qh
    do_base = dOut_ptr + b * stride_dob + h * stride_doh
    pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh
    lse_base = Lse_ptr + b * stride_lb + h * stride_lh
    delta_base = Delta_ptr + b * stride_deltab + h * stride_deltah

    for m0 in range(m_start, loop1_end, BLOCK_M):
        offs_m = m0 + offs_m_base
        m_mask = offs_m < seq_len
        q = tl.load(q_base + offs_m[:, None] * stride_qs + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_dos + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        lse = tl.load(lse_base + offs_m, mask=m_mask, other=0.0)
        delta = tl.load(delta_base + offs_m, mask=m_mask, other=0.0)

        sT = tl.dot(k, tl.trans(q)) * sm_scale_log2
        dist_mn = offs_m[:, None] - offs_n[None, :]
        causal_mn = (
            (dist_mn >= 0) & (dist_mn < WINDOW) & m_mask[:, None] & n_mask[None, :]
            if WINDOW > 0
            else (dist_mn >= 0) & m_mask[:, None] & n_mask[None, :]
        )
        in_bias_mn = causal_mn & (dist_mn < EXTENT)
        rev_idx_mn = (EXTENT - 1) - dist_mn
        if Proj_ptr is not None:
            pb_mn = _relative_kv_bias(pb_base, stride_pbq, Proj_ptr, m0, n0, EXTENT, BLOCK_M, BLOCK_N)
        else:
            pb_mn = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx_mn, mask=in_bias_mn, other=0.0)
        pbT = tl.trans(pb_mn).to(tl.float32)
        causal_ok = tl.trans(causal_mn)
        sT = tl.fma(pbT, _INV_LN2, sT)
        pT = tl.where(causal_ok, tl.math.exp2(sT - lse[None, :] * _INV_LN2), 0.0)
        dv_acc = tl.dot(pT.to(do.dtype), do, dv_acc)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk_acc = tl.dot(dsT.to(q.dtype), q, dk_acc)

    if WINDOW == 0 or WINDOW > EXTENT:
        for m0 in range(loop1_end, m_end, BLOCK_M):
            offs_m = m0 + offs_m_base
            m_mask = offs_m < seq_len
            q = tl.load(q_base + offs_m[:, None] * stride_qs + offs_d[None, :], mask=m_mask[:, None], other=0.0)
            do = tl.load(do_base + offs_m[:, None] * stride_dos + offs_d[None, :], mask=m_mask[:, None], other=0.0)
            lse = tl.load(lse_base + offs_m, mask=m_mask, other=0.0)
            delta = tl.load(delta_base + offs_m, mask=m_mask, other=0.0)

            sT = tl.dot(k, tl.trans(q)) * sm_scale_log2
            if WINDOW > 0:
                dist = offs_m[None, :] - offs_n[:, None]
                causal_ok = (dist >= 0) & (dist < WINDOW) & n_mask[:, None] & m_mask[None, :]
            else:
                causal_ok = n_mask[:, None] & m_mask[None, :]
            pT = tl.where(causal_ok, tl.math.exp2(sT - lse[None, :] * _INV_LN2), 0.0)
            dv_acc = tl.dot(pT.to(do.dtype), do, dv_acc)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - delta[None, :])
            dk_acc = tl.dot(dsT.to(q.dtype), q, dk_acc)

    tl.store(
        dK_part_ptr + b * stride_dkb + h * stride_dkh + offs_n[:, None] * stride_dks + offs_d[None, :],
        (dk_acc * sm_scale).to(dK_part_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        dV_part_ptr + b * stride_dvb + h * stride_dvh + offs_n[:, None] * stride_dvs + offs_d[None, :],
        dv_acc.to(dV_part_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


@triton.jit
def _rel_fa_bwd_dq_dpb_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PB_rev_ptr,
    dOut_ptr,
    Lse_ptr,
    Delta_ptr,
    dQ_ptr,
    dPB_rev_ptr,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_dob,
    stride_dos,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_deltab,
    stride_deltah,
    stride_dqb,
    stride_dqs,
    stride_dqh,
    stride_dpbb,
    stride_dpbh,
    stride_dpbq,
    seq_len,
    sm_scale,
    GQA_GROUP: tl.constexpr,
    WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    NEED_DPB: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGNED_BAND: tl.constexpr,
    Out_ptr=None,
    Proj_ptr=None,
    Factor_proj_ptr=None,
    P_ptr=None,
    P_WIDTH: tl.constexpr = 0,
):
    """Lock-free Q-centric relative-bias FlashAttention dQ + unit-stride coalesced dPB_rev kernel (0 atomics)."""
    packed: tl.constexpr = isinstance(K_ptr, tl.tensor_descriptor)
    span: tl.constexpr = BLOCK_N if packed else BLOCK_M
    q_start, offs_m, h, h_kv, b = _query_tile(ALIGNED_BAND, packed, GQA_GROUP, BLOCK_M)
    if packed and BLOCK_M == BLOCK_N:
        # A square tile's three GQA phases all fit the same key block.
        q_start = q_start // BLOCK_N * BLOCK_N
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = tl.full([BLOCK_M], True, tl.int1) if ALIGNED_BAND else offs_m < seq_len

    q = tl.load(
        Q_ptr + b * stride_qb + (h * stride_qh + offs_m * stride_qs)[:, None] + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    do = tl.load(
        dOut_ptr + b * stride_dob + (h * stride_doh + offs_m * stride_dos)[:, None] + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    lse_log2 = tl.load(Lse_ptr + b * stride_lb + h * stride_lh + offs_m, mask=m_mask, other=0.0) * _INV_LN2
    delta_ptr = Delta_ptr + b * stride_deltab + h * stride_deltah + offs_m
    if Out_ptr is not None:
        # Complete bands have a contiguous BSHD output. Replay consumes delta only after this kernel.
        o_rows = (b * seq_len + offs_m) * tl.num_programs(0) + h
        o = tl.load(Out_ptr + o_rows[:, None] * HEAD_DIM + offs_d[None, :])
        delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
        tl.store(delta_ptr, delta)
    else:
        delta = tl.load(delta_ptr, mask=m_mask, other=0.0)

    if not packed:
        k_base = K_ptr + b * stride_kb + h_kv * stride_kh
        v_base = V_ptr + b * stride_vb + h_kv * stride_vh
    dpb_rows = b * stride_dpbb + h * stride_dpbh + offs_m * stride_dpbq
    if Factor_proj_ptr is not None:
        rel_rows = b * stride_pbb + h * stride_pbh + offs_m * stride_pbq
        rel = tl.load(PB_rev_ptr + rel_rows[:, None] + tl.arange(0, 16)[None, :])
    else:
        pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh
    if P_ptr is not None:
        p_row = ((b * tl.num_programs(0) + h) * seq_len + offs_m) * P_WIDTH

    kv_end = tl.minimum(q_start + span, seq_len)
    kv_start = tl.maximum(0, q_start - WINDOW + 1) // BLOCK_N * BLOCK_N if WINDOW > 0 else 0
    bias_start = tl.maximum(kv_start, (tl.maximum(0, q_start - EXTENT + 1) // BLOCK_N) * BLOCK_N)

    if Proj_ptr is not None:
        dr = tl.zeros((BLOCK_M, 16), tl.float32)
        # Invert the forward diagonal gather. Offset each row of dS before the tensor-core contraction.
        width: tl.constexpr = BLOCK_N if packed else 2 * span
        key = tl.arange(0, width)[None, :] + (offs_m - q_start)[:, None] - (span - 1)
        offset = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + (key & (BLOCK_N - 1))
    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    sm_scale_log2 = sm_scale * _INV_LN2
    offs_n_base = tl.arange(0, BLOCK_N)

    if WINDOW == 0 or WINDOW > EXTENT:
        for k0 in range(kv_start, bias_start, BLOCK_N):
            offs_n = k0 + offs_n_base
            k_valid = offs_n < seq_len
            k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale_log2
            if WINDOW > 0:
                dist = offs_m[:, None] - offs_n[None, :]
                causal_ok = (dist >= 0) & (dist < WINDOW) & m_mask[:, None] & k_valid[None, :]
            else:
                causal_ok = m_mask[:, None] & k_valid[None, :]
            p = tl.where(causal_ok, tl.math.exp2(s - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq_acc = tl.dot(ds.to(k.dtype), k, dq_acc)

    if packed:
        bias_start = tl.maximum(q_start - EXTENT, 0)
        # Every packed tile contains a causal diagonal. A zero-trip exit would initialize
        # accumulators between WGMMA commit and wait, forcing ptxas to serialize every MMA.
        tl.assume(bias_start < kv_end)
    wide: tl.constexpr = packed and BLOCK_N == 64
    for k0 in range(bias_start, kv_end, BLOCK_N):
        offs_n = k0 + offs_n_base
        k_valid = tl.full([BLOCK_N], True, tl.int1) if ALIGNED_BAND else offs_n < seq_len
        if packed:
            k = _load_tile(K_ptr, b, h_kv, k0, seq_len, BLOCK_N, HEAD_DIM)
            v = _load_tile(V_ptr, b, h_kv, k0, seq_len, BLOCK_N, HEAD_DIM)
        else:
            k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        if not wide:
            s = tl.dot(q, tl.trans(k))
        edge_only: tl.constexpr = packed and not wide and Factor_proj_ptr is not None and P_ptr is None
        if not edge_only:
            dist = offs_m[:, None] - offs_n[None, :]
            causal_ok = (
                (dist >= 0) & (dist < WINDOW) & m_mask[:, None] & k_valid[None, :]
                if WINDOW > 0
                else (dist >= 0) & m_mask[:, None] & k_valid[None, :]
            )
            in_bias = causal_ok & (dist < EXTENT)
            rev_idx = (EXTENT - 1) - dist
        missing: tl.constexpr = -float("inf") if ALIGNED_BAND else 0.0
        if Factor_proj_ptr is not None:
            proj = _relative_tile(Factor_proj_ptr, q_start, k0, EXTENT, span)
            bias = _relative_bias(rel, proj, offs_m - q_start, BLOCK_M, BLOCK_N, wide)
            if edge_only:
                pb = _mask_band_edge(bias, q_start, k0, offs_m, offs_n, span, EXTENT).to(tl.float32)
            else:
                # On the wide tile, consume the projection before opening QK, then mask P.
                pb = bias.to(tl.float32) if wide else tl.where(in_bias, bias.to(tl.float32), missing)
        else:
            pb = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx, mask=in_bias, other=missing).to(tl.float32)
        if wide:
            # Finish dP before opening QK so its WGMMA doesn't constrain softmax register allocation.
            dp = tl.dot(do, tl.trans(v))
            s = tl.dot(q, tl.trans(k))
        if packed:
            s = tl.fma(s, sm_scale, pb)
            p = tl.math.exp2(tl.fma(s, _INV_LN2, -lse_log2[:, None]))
        else:
            s = tl.fma(pb, _INV_LN2, s * sm_scale_log2)
            p = tl.math.exp2(s - lse_log2[:, None])
        if not edge_only and (wide or not ALIGNED_BAND):
            p = tl.where(causal_ok, p, 0.0)
        if P_ptr is not None:
            tl.store(P_ptr + p_row[:, None] + (P_WIDTH - 1 - dist), p, mask=in_bias)
        if not wide:
            dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        if Proj_ptr is not None:
            if Factor_proj_ptr is None:
                proj = _relative_tile(Proj_ptr, q_start, k0, EXTENT, BLOCK_M)
            if wide:
                # Mirror dS in the projection's existing shared scratch. The inverse skew then
                # uses immediate panel offsets instead of keeping 32 wrapped addresses live.
                x = ds.to(tl.bfloat16)
                shifted, unwrapped = _striped_skew(_join_panels(x, x), offs_m - q_start + 1, BLOCK_M, BLOCK_N)
                key = unwrapped - BLOCK_N
            else:
                shifted = _skew_rows(ds.to(tl.bfloat16), offset, BLOCK_M, width)
            if packed:
                # Each wrapped derivative belongs to exactly one half of the projection.
                tl.static_assert(BLOCK_M == BLOCK_N or BLOCK_M == 2 * BLOCK_N)
                lo = tl.where(key >= 0, shifted, 0.0).to(tl.bfloat16)
                hi = tl.where(key >= 0, 0.0, shifted).to(tl.bfloat16)
                band = _join_panels(lo, hi)
            else:
                band = tl.where((key >= 0) & (key < BLOCK_N), shifted, 0.0).to(tl.bfloat16)
            dr = tl.dot(band, tl.trans(proj), dr)
        elif NEED_DPB:
            tl.store(dPB_rev_ptr + dpb_rows[:, None] + rev_idx, ds, mask=in_bias)
        dq_acc = tl.dot(ds.to(k.dtype), k, dq_acc)

    if Proj_ptr is not None:
        tl.store(dPB_rev_ptr + dpb_rows[:, None] + tl.arange(0, 16)[None, :], dr)
    tl.store(
        dQ_ptr + b * stride_dqb + (h * stride_dqh + offs_m * stride_dqs)[:, None] + offs_d[None, :],
        (dq_acc * sm_scale).to(dQ_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


@triton.jit
def _rel_fa_bwd_replay_kernel(
    Q, DO, P, DS, DK, DV, V, Delta,
    stride_vb_in, stride_vs_in, stride_vh_in,
    stride_qb, stride_qs, stride_qh,
    stride_ob, stride_os, stride_oh,
    stride_pb, stride_ph, stride_pm,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    seq_len, sm_scale,
    GQA_GROUP: tl.constexpr, HEAD_DIM: tl.constexpr, WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, KV_GROUP: tl.constexpr,
):
    """Replay both bands, or only P when dQ already contracted dS against the frozen projection."""
    hk, b, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n0 = tile * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    d = tl.arange(0, HEAD_DIM)
    dk = tl.zeros((BLOCK_N, HEAD_DIM), tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), tl.float32)
    end = tl.minimum(seq_len, n0 + WINDOW + BLOCK_N - 1)
    if DS is None:
        kv = hk * GQA_GROUP // KV_GROUP
        v = tl.load(V + b * stride_vb_in + kv * stride_vh_in + n[:, None] * stride_vs_in + d[None, :])
    for g in range(GQA_GROUP):
        h = hk * GQA_GROUP + g
        base = b * stride_pb + h * stride_ph
        for m0 in range(n0, end, BLOCK_M):
            m = m0 + tl.arange(0, BLOCK_M)
            delta = m[:, None] - n[None, :]
            valid = (delta >= 0) & (delta < WINDOW)
            addr = base + m[:, None] * stride_pm + (WINDOW - 1 - delta)
            p = tl.load(P + addr, mask=valid, other=0.0)
            q = tl.load(Q + b * stride_qb + h * stride_qh + m[:, None] * stride_qs + d[None, :])
            do = tl.load(DO + b * stride_ob + h * stride_oh + m[:, None] * stride_os + d[None, :])
            if DS is None:
                # Keep P in FP32 until after reconstructing dS on compact replay.
                row_delta = tl.load(Delta + (b * tl.num_programs(0) * GQA_GROUP + h) * seq_len + m)
                dp = tl.dot(do, tl.trans(v))
                ds = (p.to(tl.float32) * (dp - row_delta[:, None])).to(q.dtype)
            else:
                ds = tl.load(DS + addr, mask=valid, other=0.0)
            dk = tl.dot(tl.trans(ds), q, dk)
            dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)
    tl.store(DK + b * stride_kb + hk * stride_kh + n[:, None] * stride_ks + d[None, :], dk * sm_scale)
    tl.store(DV + b * stride_vb + hk * stride_vh + n[:, None] * stride_vs + d[None, :], dv)


def _triton_rel_fa_bwd_impl(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    pb_rev: torch.Tensor,
    out_bshd: torch.Tensor,
    dout_bshd: torch.Tensor,
    lse: torch.Tensor,
    dlse: torch.Tensor | None,
    scaling: float,
    window_left: int | None,
    *,
    allow_split_gqa: bool = True,
    private_bias: bool = False,
    factor_proj: torch.Tensor | None = None,
    rel_grad: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_dpb: bool = True,
    dpb_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Lock-free SM90/SM100/SM103 Triton relative-bias FlashAttention backward returning ``(dq, dk, dv, d_pb_rev, delta)``."""
    batch, seq_len, num_heads, head_dim = q_bshd.shape
    num_kv_heads = k_bshd.shape[2]
    # As in forward, pb_rev holds the strided rank-16 input when factor_proj is supplied.
    extent = pb_rev.shape[-1] if factor_proj is None else factor_proj.shape[-1]
    band_shape = (batch, num_heads, seq_len, extent)
    if factor_proj is not None and not _supports_relative_tiles(q_bshd, pb_rev, factor_proj, window_left, False):
        raise ValueError("Fused backward projection needs complete Hopper BF16 rank-16 bands")
    dq = torch.empty_like(q_bshd)
    dk = torch.empty_like(k_bshd)
    dv = torch.empty_like(v_bshd)
    out_dpb_dtype = pb_rev.dtype if dpb_dtype is None else dpb_dtype
    if seq_len == 0:
        dpb_zero = torch.zeros_like(pb_rev, dtype=out_dpb_dtype) if need_dpb else None
        delta_zero = torch.empty((batch, num_heads, 0), device=q_bshd.device, dtype=torch.float32)
        return dq, dk, dv, dpb_zero, delta_zero

    dpb_rev: torch.Tensor | None = None
    if need_dpb and rel_grad is None:
        if window_left is None or window_left >= extent - 1:
            dpb_rev = torch.empty(band_shape, dtype=out_dpb_dtype, device=pb_rev.device)
            dpb_rev[:, :, : min(seq_len, extent), :].zero_()
        else:
            dpb_rev = torch.zeros(band_shape, dtype=out_dpb_dtype, device=pb_rev.device)

    delta = torch.empty((batch, num_heads, seq_len), device=q_bshd.device, dtype=torch.float32)
    has_dlse = dlse is not None
    dlse_c = dlse.contiguous() if has_dlse and dlse is not None else lse

    bm_pre = 64
    major, _ = get_device_capability(q_bshd.device)
    window = 0 if window_left is None else int(window_left) + 1
    replay_requested = major == 9 and _sm90_rel_fa_replay(batch, seq_len)
    if window_left is None and seq_len <= extent and (
        factor_proj is not None or rel_grad is not None or (private_bias and replay_requested)
    ):
        window = extent
    if major == 9:
        # Hopper uses narrower tiles for sliding dK/dV and for all dQ.
        bm_dkdv, bn_dkdv = (32, 64) if window > 0 else (64, 64)
        bm_dq, bn_dq = 64, 32
        nw_bwd = 4
        ns_dkdv, ns_dq = 2, 3
    else:
        bm_dkdv, bn_dkdv = 64, 64
        bm_dq, bn_dq = 64, 64
        nw_bwd = 8
        ns_dkdv, ns_dq = 2, 2
    gqa_group = num_heads // num_kv_heads

    tile = max(bm_dkdv, bn_dkdv, bm_dq, bn_dq)
    aligned_band = major == 9 and window == extent and window > 0 and seq_len % tile == 0
    wrap_band = aligned_band and (extent & (extent - 1)) == 0
    if rel_grad is not None and (not wrap_band or not need_dpb or out_dpb_dtype != torch.bfloat16):
        raise ValueError("Fused dRel needs a complete BF16 relative band")
    replay = (
        replay_requested
        and wrap_band
        and need_dpb
        and (factor_proj is not None or (private_bias and pb_rev.is_contiguous()))
        and pb_rev.dtype == out_dpb_dtype == q_bshd.dtype == dout_bshd.dtype == torch.bfloat16
    )
    # Never overwrite the caller's compact factors. Only an unfused private bias can double as P.
    p_replay = None
    if replay:
        if factor_proj is None:
            p_replay = pb_rev
        elif rel_grad is not None:
            # Rounding P before multiplying by (dP - delta) perturbs dK. No dS band is needed,
            # so use just the reachable diagonals, even if the projection is wider than the sequence.
            p_replay = pb_rev.new_empty((batch, num_heads, seq_len, min(seq_len, extent)), dtype=torch.float32)
        else:
            p_replay = pb_rev.new_empty(band_shape)
    nw_dq = nw_bwd
    packed = (
        factor_proj is not None and rel_grad is not None and not replay
        and _supports_packed_band(q_bshd, k_bshd, extent) and _can_stream_tiles(k_bshd, v_bshd)
    )
    stream_q = packed and _can_stream_tiles(q_bshd, dout_bshd)
    if packed:
        long_band = _use_long_band_tiles(batch, seq_len)
        bm_dq, bn_dq, nw_dq, ns_dq = _LONG_DQ if long_band else _PACKED_DQ
        if stream_q:
            bm_dkdv, bn_dkdv, nw_bwd, ns_dkdv = _LONG_DKDV if long_band else _PACKED_DKDV
        else:
            # Without TMA the Q/dO pointers need a second warpgroup to avoid spills.
            bm_dkdv, bn_dkdv, nw_bwd, ns_dkdv = 64, 64, 8, 2
    elif factor_proj is not None or rel_grad is not None:
        bm_dq, bn_dq, nw_dq, ns_dq = _sm90_rel_fa_fused_tile()
        if factor_proj is not None and not replay:
            bm_dkdv, bn_dkdv, nw_bwd, ns_dkdv = bm_dq, bn_dq, nw_dq, ns_dq
    num_n_tiles = triton.cdiv(seq_len, bn_dkdv)
    split_gqa = (
        major == 9
        and not packed
        and allow_split_gqa
        and gqa_group > 1
        and batch * num_n_tiles * num_kv_heads <= 160
        and env_flag("HALO_SM90_SPLIT_GQA_DKDV", True)
    )

    fuse_delta = (replay or packed) and not has_dlse and out_bshd.is_contiguous()
    if not fuse_delta:
        _rel_fa_bwd_preprocess_kernel[(triton.cdiv(seq_len, bm_pre), num_heads, batch)](
            out_bshd,
            dout_bshd,
            dlse_c,
            delta,
            out_bshd.stride(0),
            out_bshd.stride(1),
            out_bshd.stride(2),
            dout_bshd.stride(0),
            dout_bshd.stride(1),
            dout_bshd.stride(2),
            dlse_c.stride(0),
            dlse_c.stride(1),
            delta.stride(0),
            delta.stride(1),
            seq_len,
            HAS_DLSE=has_dlse,
            HEAD_DIM=head_dim,
            BLOCK_M=bm_pre,
            num_warps=4,
        )

    dpb_arg = dpb_rev if dpb_rev is not None else pb_rev
    proj_arg = None
    if rel_grad is not None:
        proj_arg, dpb_arg = rel_grad
    tiles = triton.cdiv(seq_len, bm_dq)
    query_grid = (num_heads, tiles, batch) if aligned_band else (tiles, num_heads, batch)
    _rel_fa_bwd_dq_dpb_kernel[query_grid](
        q_bshd,
        _stream_tiles(k_bshd, bn_dq) if packed else k_bshd,
        _stream_tiles(v_bshd, bn_dq) if packed else v_bshd,
        pb_rev,
        dout_bshd,
        lse,
        delta,
        dq,
        dpb_arg,
        q_bshd.stride(0),
        q_bshd.stride(1),
        q_bshd.stride(2),
        k_bshd.stride(0),
        k_bshd.stride(1),
        k_bshd.stride(2),
        v_bshd.stride(0),
        v_bshd.stride(1),
        v_bshd.stride(2),
        pb_rev.stride(0),
        pb_rev.stride(1),
        pb_rev.stride(2),
        dout_bshd.stride(0),
        dout_bshd.stride(1),
        dout_bshd.stride(2),
        lse.stride(0),
        lse.stride(1),
        delta.stride(0),
        delta.stride(1),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dpb_arg.stride(0),
        dpb_arg.stride(1),
        dpb_arg.stride(2),
        seq_len,
        scaling,
        GQA_GROUP=gqa_group,
        WINDOW=window,
        EXTENT=extent,
        NEED_DPB=need_dpb,
        HEAD_DIM=head_dim,
        BLOCK_M=bm_dq,
        BLOCK_N=bn_dq,
        ALIGNED_BAND=aligned_band,
        Out_ptr=out_bshd if fuse_delta else None,
        Proj_ptr=proj_arg,
        Factor_proj_ptr=factor_proj,
        P_ptr=p_replay,
        P_WIDTH=p_replay.shape[-1] if replay else 0,
        num_warps=nw_dq,
        num_stages=ns_dq,
    )

    if split_gqa:
        dk_part = torch.empty((batch, seq_len, num_heads, head_dim), device=k_bshd.device, dtype=k_bshd.dtype)
        dv_part = torch.empty((batch, seq_len, num_heads, head_dim), device=v_bshd.device, dtype=v_bshd.dtype)
    else:
        dk_part, dv_part = dk, dv

    if p_replay is not None:
        # Preserve the small-grid reduction order as well as the long-first scheduling of complete bands.
        heads = num_heads if split_gqa else num_kv_heads
        _rel_fa_bwd_replay_kernel[(heads, batch, num_n_tiles)](
            q_bshd, dout_bshd, p_replay, dpb_rev, dk_part, dv_part, v_bshd, delta,
            *v_bshd.stride()[:3],
            *q_bshd.stride()[:3], *dout_bshd.stride()[:3], *p_replay.stride()[:3],
            *dk_part.stride()[:3], *dv_part.stride()[:3], seq_len, scaling,
            GQA_GROUP=1 if split_gqa else gqa_group, KV_GROUP=gqa_group, HEAD_DIM=head_dim, WINDOW=p_replay.shape[-1],
            BLOCK_M=bm_dkdv, BLOCK_N=bn_dkdv, num_warps=nw_bwd, num_stages=3,
        )
    elif split_gqa:
        _rel_fa_bwd_dkdv_per_qhead_kernel[(num_n_tiles, num_heads, batch)](
            q_bshd,
            k_bshd,
            v_bshd,
            pb_rev,
            dout_bshd,
            lse,
            delta,
            dk_part,
            dv_part,
            q_bshd.stride(0),
            q_bshd.stride(1),
            q_bshd.stride(2),
            k_bshd.stride(0),
            k_bshd.stride(1),
            k_bshd.stride(2),
            v_bshd.stride(0),
            v_bshd.stride(1),
            v_bshd.stride(2),
            pb_rev.stride(0),
            pb_rev.stride(1),
            pb_rev.stride(2),
            dout_bshd.stride(0),
            dout_bshd.stride(1),
            dout_bshd.stride(2),
            lse.stride(0),
            lse.stride(1),
            delta.stride(0),
            delta.stride(1),
            dk_part.stride(0),
            dk_part.stride(1),
            dk_part.stride(2),
            dv_part.stride(0),
            dv_part.stride(1),
            dv_part.stride(2),
            seq_len,
            scaling,
            GQA_GROUP=gqa_group,
            WINDOW=window,
            EXTENT=extent,
            HEAD_DIM=head_dim,
            BLOCK_M=bm_dkdv,
            BLOCK_N=bn_dkdv,
            Proj_ptr=factor_proj,
            num_warps=nw_bwd,
            num_stages=ns_dkdv,
        )
    else:
        # Later key tiles see fewer queries. Dispatch all heads of a tile together so long CTAs
        # start first, and pipeline the unmasked Q/dO loads one stage further on complete bands.
        grid = (num_kv_heads, batch, num_n_tiles) if wrap_band else (num_n_tiles, num_kv_heads, batch)
        _rel_fa_bwd_dkdv_kernel[grid](
            _stream_tiles(q_bshd, bm_dkdv) if stream_q else q_bshd,
            k_bshd,
            v_bshd,
            pb_rev,
            _stream_tiles(dout_bshd, bm_dkdv) if stream_q else dout_bshd,
            lse,
            delta,
            dk,
            dv,
            q_bshd.stride(0),
            q_bshd.stride(1),
            q_bshd.stride(2),
            k_bshd.stride(0),
            k_bshd.stride(1),
            k_bshd.stride(2),
            v_bshd.stride(0),
            v_bshd.stride(1),
            v_bshd.stride(2),
            pb_rev.stride(0),
            pb_rev.stride(1),
            pb_rev.stride(2),
            dout_bshd.stride(0),
            dout_bshd.stride(1),
            dout_bshd.stride(2),
            lse.stride(0),
            lse.stride(1),
            delta.stride(0),
            delta.stride(1),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            seq_len,
            scaling,
            GQA_GROUP=gqa_group,
            WINDOW=window,
            EXTENT=extent,
            HEAD_DIM=head_dim,
            BLOCK_M=bm_dkdv,
            BLOCK_N=bn_dkdv,
            ALIGNED_BAND=wrap_band,
            Proj_ptr=factor_proj,
            num_warps=nw_bwd,
            num_stages=3 if wrap_band and factor_proj is None else ns_dkdv,
        )

    if split_gqa:
        dk.copy_(dk_part.view(batch, seq_len, num_kv_heads, gqa_group, head_dim).sum(dim=3, dtype=torch.float32))
        dv.copy_(dv_part.view(batch, seq_len, num_kv_heads, gqa_group, head_dim).sum(dim=3, dtype=torch.float32))
        del dk_part, dv_part
    return dq, dk, dv, dpb_rev, delta


def triton_rel_fa_bwd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    pb_rev: torch.Tensor,
    out_bshd: torch.Tensor,
    dout_bshd: torch.Tensor,
    lse: torch.Tensor,
    dlse: torch.Tensor | None,
    scaling: float,
    window_left: int | None,
    *,
    need_dpb: bool = True,
    dpb_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Lock-free SM90/SM100/SM103 Triton relative-bias FlashAttention backward returning ``(dq, dk, dv, d_pb_rev)``."""
    dq, dk, dv, dpb_rev, _ = _triton_rel_fa_bwd_impl(
        q_bshd,
        k_bshd,
        v_bshd,
        pb_rev,
        out_bshd,
        dout_bshd,
        lse,
        dlse,
        scaling,
        window_left,
        need_dpb=need_dpb,
        dpb_dtype=dpb_dtype,
    )
    return dq, dk, dv, dpb_rev


def _fa3_disjoint_rel_fa_bwd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    pb_rev: torch.Tensor,
    out_bshd: torch.Tensor,
    dout_bshd: torch.Tensor,
    lse: torch.Tensor,
    scaling: float,
    *,
    private_bias: bool = False,
    factor_proj: torch.Tensor | None = None,
    rel_grad: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_dpb: bool = True,
    dpb_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Exact disjoint-key SM90 backward: near-band (Triton) + far-past (Hopper FA3) using shared ``(out, lse)``."""
    extent = pb_rev.shape[-1] if factor_proj is None else factor_proj.shape[-1]
    dq, dk, dv, dpb_rev, delta = _triton_rel_fa_bwd_impl(
        q_bshd,
        k_bshd,
        v_bshd,
        pb_rev,
        out_bshd,
        dout_bshd,
        lse,
        None,
        scaling,
        extent - 1,
        private_bias=private_bias,
        factor_proj=factor_proj,
        rel_grad=rel_grad,
        need_dpb=need_dpb,
        dpb_dtype=dpb_dtype,
    )
    q_far = q_bshd[:, extent:]
    k_far = k_bshd[:, :-extent]
    v_far = v_bshd[:, :-extent]
    o_far = out_bshd[:, extent:]
    do_far = dout_bshd[:, extent:]
    lse_far = lse[:, :, extent:].contiguous()
    dq_f = torch.empty(q_far.shape, device=q_far.device, dtype=q_far.dtype)
    dk_f = torch.empty(k_far.shape, device=k_far.device, dtype=k_far.dtype)
    dv_f = torch.empty(v_far.shape, device=v_far.device, dtype=v_far.dtype)
    _fa3_bwd(
        do_far,
        q_far,
        k_far,
        v_far,
        o_far,
        lse_far,
        None,
        None,
        None,
        None,
        None,
        None,
        dq_f,
        dk_f,
        dv_f,
        scaling,
        True,
        -1,
        -1,
        0.0,
        False,
        0,
    )
    # Fuse the three adds for dense slices (including single-row BSHD batches).
    torch._foreach_add_([dq[:, extent:], dk[:, :-extent], dv[:, :-extent]], [dq_f, dk_f, dv_f])
    del dq_f, dk_f, dv_f, lse_far
    return dq, dk, dv, dpb_rev, delta


class CompactRelativeBias(NamedTuple):
    """Factorized Inkling 2 relative bias ``rel_bhsd @ proj`` keeping only ``[B, H, S, d_rel]`` across backward."""

    rel_bhsd: torch.Tensor
    proj: torch.Tensor


def _tag_contiguous_aux(t: torch.Tensor) -> torch.Tensor:
    """Annotate contiguous 4D aux tensor so CuTe TVM FFI specializes stride-1 inner dim & 16B alignment."""
    t_c = t.contiguous()
    t_c.__leading_dim__ = t_c.ndim - 1
    t_c.__assumed_align__ = 16
    return t_c


def _load_fa4():
    global _fa4_available, _fa4_fwd, _fa4_bwd, _fa4_score_mod, _fa4_score_mod_bwd_bf16, _fa4_score_mod_bwd_fp32
    if _fa4_available is not None:
        return _fa4_available
    try:
        import cutlass  # noqa: PLC0415
        import cutlass.cute as cute  # noqa: PLC0415
        from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd  # noqa: PLC0415
        from flash_attn.cute.utils import scalar_to_ssa  # noqa: PLC0415

        @cute.jit
        def _inkling2_score_mod(score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            pos_bias = aux_tensors[0]
            b_i = batch_idx[0]
            h_i = head_idx[0]
            q_i = q_idx[0]
            kv_i = kv_idx[0]
            dist = q_i - kv_i
            extent = pos_bias.shape[3]
            valid = (dist >= cutlass.Int32(0)) & (dist < extent)
            safe_dist = cutlass.select_(valid, dist, cutlass.Int32(0))
            bias_val = cutlass.Float32(pos_bias[b_i, h_i, q_i, safe_dist])
            applied = cutlass.select_(valid, bias_val, cutlass.Float32(0.0))
            return score + scalar_to_ssa(applied, cutlass.Float32)

        @cute.jit
        def _inkling2_score_mod_bwd_bf16(
            grad_out, score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors
        ):
            d_pos_bias = aux_tensors[1]
            b_i = batch_idx[0]
            h_i = head_idx[0]
            q_i = q_idx[0]
            kv_i = kv_idx[0]
            dist = q_i - kv_i
            extent = d_pos_bias.shape[3]
            if (
                (dist >= cutlass.Int32(0))
                & (dist < extent)
                & (q_i < seqlen_info.seqlen_q)
                & (kv_i < seqlen_info.seqlen_k)
            ):
                d_pos_bias[b_i, h_i, q_i, dist] = cutlass.BFloat16(grad_out[0])
            return grad_out

        @cute.jit
        def _inkling2_score_mod_bwd_fp32(
            grad_out, score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors
        ):
            d_pos_bias = aux_tensors[1]
            b_i = batch_idx[0]
            h_i = head_idx[0]
            q_i = q_idx[0]
            kv_i = kv_idx[0]
            dist = q_i - kv_i
            extent = d_pos_bias.shape[3]
            if (
                (dist >= cutlass.Int32(0))
                & (dist < extent)
                & (q_i < seqlen_info.seqlen_q)
                & (kv_i < seqlen_info.seqlen_k)
            ):
                d_pos_bias[b_i, h_i, q_i, dist] = grad_out[0]
            return grad_out

        # Mark explicit vec_size=1 so FA4 dispatches scalar elementwise indices for aux_tensors.
        _inkling2_score_mod.__vec_size__ = 1
        _inkling2_score_mod_bwd_bf16.__vec_size__ = 1
        _inkling2_score_mod_bwd_fp32.__vec_size__ = 1

        _fa4_fwd = _flash_attn_fwd
        _fa4_bwd = _flash_attn_bwd
        _fa4_score_mod = _inkling2_score_mod
        _fa4_score_mod_bwd_bf16 = _inkling2_score_mod_bwd_bf16
        _fa4_score_mod_bwd_fp32 = _inkling2_score_mod_bwd_fp32
        _fa4_available = True
    except Exception:
        _fa4_available = False
    return _fa4_available


def fa4_enabled() -> bool:
    """Whether Blackwell SM100 FA4 relative-bias attention is enabled (default on for SM100)."""
    return env_flag("HALO_INKLING2_FA4", True)


def _cute_bwd_supported(device: torch.device, num_heads: int, num_kv_heads: int) -> bool:
    """Verify once per ``(device, num_heads, num_kv_heads)`` that CuTe ``_fa4_bwd`` has a valid SASS/PTX image on this
    GPU (e.g. ``halo:blackwell-1.3.0`` embeds ``sm_100a`` CuTe backward binaries that work on B200 SM100 but lack an
    image for 24/8 GQA on B300 SM103, where ``triton_rel_fa_bwd`` seamlessly takes over)."""
    major, minor = get_device_capability(device)
    if major < 10 or not _load_fa4():
        return False
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, int(num_heads), int(num_kv_heads))
    cached = _cute_bwd_support_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing() or get_inkling2_graph_cache().is_capturing:
        return False
    try:
        with torch.inference_mode(False), torch.no_grad():
            q_p = torch.zeros((1, 8, num_heads, 128), device=device, dtype=torch.bfloat16)
            k_p = torch.zeros((1, 8, num_kv_heads, 128), device=device, dtype=torch.bfloat16)
            o_p = torch.zeros_like(q_p)
            lse_p = torch.zeros((1, num_heads, 8), device=device, dtype=torch.float32)
            pb_p = _tag_contiguous_aux(torch.zeros((1, num_heads, 8, 16), device=device, dtype=torch.bfloat16))
            dpb_p = _tag_contiguous_aux(torch.zeros_like(pb_p))
            _fa4_bwd(
                q_p,
                k_p,
                k_p,
                o_p,
                o_p,
                lse_p,
                softmax_scale=128**-0.5,
                causal=True,
                window_size_left=None,
                window_size_right=0,
                pack_gqa=False,
                score_mod=_fa4_score_mod,
                score_mod_bwd=_fa4_score_mod_bwd_bf16,
                aux_tensors=[pb_p, dpb_p],
                dlse=None,
            )
            torch.cuda.current_stream(device).synchronize()
        ok = True
    except Exception:
        with contextlib.suppress(Exception):
            ctypes.CDLL("libcudart.so").cudaGetLastError()
        ok = False
    _cute_bwd_support_cache[key] = ok
    return ok


def warm_inkling2_fa4_kernels(device: torch.device, dtype: torch.dtype, num_heads: int, num_kv_heads: int) -> None:
    """Pre-probe CuTe FA4 backward and pre-compile Triton relative-FA forward/backward on default stream before step 1."""
    if not fa4_enabled() or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return
    major, _ = get_device_capability(device)
    if major < 9:
        return
    with torch.inference_mode(False), torch.no_grad():
        q = torch.zeros((1, 8, num_heads, 128), device=device, dtype=dtype)
        k = torch.zeros((1, 8, num_kv_heads, 128), device=device, dtype=dtype)
        sinks = torch.zeros((num_heads,), device=device, dtype=dtype)
        s_strides = (0, 1, 0)
        cute_ok = _cute_bwd_supported(device, num_heads, num_kv_heads) if major >= 10 else False
        for extent, win_left in ((16, 7), (1024, 1023)):
            pb_rev = torch.zeros((1, num_heads, 8, extent), device=device, dtype=dtype)
            out, lse = triton_rel_fa_fwd(q, k, k, pb_rev, 128**-0.5, None, sinks=sinks, sink_strides=s_strides)
            triton_rel_fa_fwd(q, k, k, pb_rev, 128**-0.5, win_left, sinks=sinks, sink_strides=s_strides)
            if not cute_ok:
                for dpb_dt in (dtype, torch.float32):
                    triton_rel_fa_bwd(
                        q, k, k, pb_rev, out, out, lse, None, 128**-0.5, None, need_dpb=True, dpb_dtype=dpb_dt
                    )
                    triton_rel_fa_bwd(
                        q, k, k, pb_rev, out, out, lse, None, 128**-0.5, win_left, need_dpb=True, dpb_dtype=dpb_dt
                    )
        if major == 9:
            # Warm the complete-tile variants, including the grouped backward normally skipped by small grids.
            q_a = torch.zeros((1, 128, num_heads, 128), device=device, dtype=dtype)
            k_a = torch.zeros((1, 128, num_kv_heads, 128), device=device, dtype=dtype)
            pb_a = torch.zeros((1, num_heads, 128, 1024), device=device, dtype=dtype)
            out, lse = triton_rel_fa_fwd(q_a, k_a, k_a, pb_a, 128**-0.5, 1023, sinks=sinks, sink_strides=s_strides)
            triton_rel_fa_fwd(q_a, k_a, k_a, pb_a, 128**-0.5, 1023)
            if dtype == torch.bfloat16 and _supports_packed_band(q_a, k_a, 1024):
                proj = q_a.new_zeros((16, 1024))
                for length in (128, 2048):
                    qp = q_a.new_zeros((1, length, num_heads, 128))
                    kp = k_a.new_zeros((1, length, num_kv_heads, 128))
                    rel = q_a.new_zeros((1, length, num_heads, 16)).transpose(1, 2)
                    token_sinks = q_a.new_zeros((1, length, num_heads)).transpose(1, 2)
                    triton_rel_fa_fwd(qp, kp, kp, rel, 128**-0.5, 1023, factor_proj=proj)
                    packed_out, packed_lse = triton_rel_fa_fwd(
                        qp, kp, kp, rel, 128**-0.5, 1023, factor_proj=proj,
                        sinks=token_sinks, sink_strides=token_sinks.stride(),
                    )
                    _triton_rel_fa_bwd_impl(
                        qp, kp, kp, rel, packed_out, packed_out, packed_lse, None, 128**-0.5, 1023,
                        factor_proj=proj, rel_grad=(proj, torch.empty_like(rel, memory_format=torch.contiguous_format)),
                    )
            for dpb_dt in (dtype, torch.float32):
                _triton_rel_fa_bwd_impl(
                    q_a, k_a, k_a, pb_a, out, out, lse, None, 128**-0.5, 1023,
                    allow_split_gqa=False, dpb_dtype=dpb_dt,
                )
            if dtype == torch.bfloat16 and env_flag("HALO_SM90_REL_FA_REPLAY", True):
                for split in (False, True):
                    _triton_rel_fa_bwd_impl(
                        q_a, k_a, k_a, pb_a, out, out, lse, None, 128**-0.5, 1023,
                        allow_split_gqa=split, private_bias=True,
                    )
        # Warm the partial-tile TMA path and the FA3 disjoint-key merge.
        if major == 9 and env_flag("HALO_SM90_TRITON_TMA_FWD", True) and _ensure_triton_tma_allocator():
            q_t = torch.zeros((1, 144, num_heads, 128), device=device, dtype=dtype)
            k_t = torch.zeros((1, 144, num_kv_heads, 128), device=device, dtype=dtype)
            pb_t = torch.zeros((1, num_heads, 144, 1024), device=device, dtype=dtype)
            triton_rel_fa_fwd(q_t, k_t, k_t, pb_t, 128**-0.5, 1023, sinks=sinks, sink_strides=s_strides)
            triton_rel_fa_fwd(q_t, k_t, k_t, pb_t, 128**-0.5, 1023)
            if _load_fa3() and env_flag("HALO_SM90_FA3_HYBRID", True):
                o_w = q_a.new_zeros((1, 1024 + _MERGE_BLOCK_M, num_heads, 128))
                l_w = lse.new_zeros((1, num_heads, o_w.shape[1]))
                o_f = q_a.new_zeros((1, _MERGE_BLOCK_M, num_heads, 128))
                l_f = lse.new_zeros((1, num_heads, _MERGE_BLOCK_M))
                for has_sink in (True, False):
                    rows = o_w.shape[1] if has_sink else _MERGE_BLOCK_M
                    _merge_fa3_rel_sink_inplace_kernel[(rows // _MERGE_BLOCK_M, num_heads, 1)](
                        o_w, l_w, o_f, l_f, sinks if has_sink else l_w,
                        *o_w.stride()[:3], *l_w.stride()[:2], *o_f.stride()[:3], *l_f.stride()[:2],
                        0, int(has_sink), 0, o_w.shape[1], EXTENT=1024, HEAD_DIM=128,
                        BLOCK_M=_MERGE_BLOCK_M, HAS_SINK=has_sink, num_warps=4,
                    )


def supports_inkling2_fa4(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor | CompactRelativeBias,
    *,
    single_document: bool,
) -> bool:
    """True when FA4 / Triton factorized relative-bias attention can serve this Inkling 2 call without extra masks."""
    if not fa4_enabled() or not single_document or torch.compiler.is_compiling():
        return False
    pb_tensor = position_bias.rel_bhsd if isinstance(position_bias, CompactRelativeBias) else position_bias
    if not (query.is_cuda and key.is_cuda and value.is_cuda and pb_tensor.is_cuda):
        return False
    if query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if query.shape[-1] != 128 or key.shape[-1] != 128 or value.shape[-1] != 128:
        return False
    major, _ = get_device_capability(query.device)
    gqa_ok = key.shape[1] > 0 and query.shape[1] % key.shape[1] == 0
    if major >= 10:
        if gqa_ok and triton_rel_fa_fwd_enabled():
            _cute_bwd_supported(query.device, int(query.shape[1]), int(key.shape[1]))
            return True
        return _load_fa4() and _cute_bwd_supported(query.device, int(query.shape[1]), int(key.shape[1]))
    return bool(major >= 9 and gqa_ok and triton_rel_fa_fwd_enabled())


def _as_bshd(t: torch.Tensor) -> torch.Tensor:
    """``[B, H, S, D]`` -> contiguous ``[B, S, H, D]``."""
    return t.transpose(1, 2).contiguous()


def _as_bshd_view_or_contig(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy ``[B, S, H, D]`` view when head dim is unit-stride (Triton kernels take explicit strides)."""
    v = t.transpose(1, 2)
    return v if v.stride(-1) == 1 else v.contiguous()


def _select_bwd_mod(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return _fa4_score_mod_bwd_bf16, torch.bfloat16
    return _fa4_score_mod_bwd_fp32, torch.float32


def _alloc_d_pos_bias(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, window_left: int | None
) -> torch.Tensor:
    """Allocate ``d_pos_bias`` and zero only rows ``q < extent`` where ``dist > q`` is never written by FA4 backward."""
    seq_len, extent = shape[2], shape[3]
    if window_left is None or window_left >= extent - 1:
        buf = torch.empty(shape, dtype=dtype, device=device)
        buf[:, :, : min(seq_len, extent), :].zero_()
        return _tag_contiguous_aux(buf)
    return _tag_contiguous_aux(torch.zeros(shape, dtype=dtype, device=device))


class _Inkling2FA4Function(Function):
    """Differentiable SM100 FA4 attention with materialized ``pos_bias`` and lock-free ``dPositionBias``."""

    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        pos_bias: torch.Tensor,
        scaling: float,
        window_left: int | None,
    ):
        pos_bias_c = _tag_contiguous_aux(pos_bias)
        use_triton_fwd = (
            triton_rel_fa_fwd_enabled() or not _cute_bwd_supported(q_bshd.device, q_bshd.shape[2], k_bshd.shape[2])
        ) and q_bshd.shape[2] % k_bshd.shape[2] == 0
        if use_triton_fwd:
            pb_rev = pos_bias.flip(-1).contiguous()
            out_bshd, lse = triton_rel_fa_fwd(q_bshd, k_bshd, v_bshd, pb_rev, scaling, window_left)
            del pb_rev
        else:
            out_bshd, lse, _, _, _ = _fa4_fwd(
                q_bshd,
                k_bshd,
                v_bshd,
                softmax_scale=scaling,
                causal=True,
                window_size_left=window_left,
                window_size_right=0,
                pack_gqa=True,
                score_mod=_fa4_score_mod,
                aux_tensors=[pos_bias_c],
                return_lse=True,
            )
        ctx.scaling = scaling
        ctx.window_left = window_left
        ctx.bias_dtype = pos_bias.dtype
        ctx.needs_bias_grad = pos_bias.requires_grad
        ctx.save_for_backward(q_bshd, k_bshd, v_bshd, pos_bias_c, out_bshd, lse)
        return out_bshd, lse

    @staticmethod
    def backward(ctx, dout_bshd: torch.Tensor, dlse: torch.Tensor | None):
        q_bshd, k_bshd, v_bshd, pos_bias_c, out_bshd, lse = ctx.saved_tensors
        dout_c = dout_bshd if dout_bshd.stride(-1) == 1 else dout_bshd.contiguous()
        if _cute_bwd_supported(q_bshd.device, q_bshd.shape[2], k_bshd.shape[2]):
            bwd_mod, grad_dtype = _select_bwd_mod(ctx.bias_dtype)
            d_pos_bias = _alloc_d_pos_bias(pos_bias_c.shape, grad_dtype, pos_bias_c.device, ctx.window_left)
            dq, dk, dv = _fa4_bwd(
                q_bshd,
                k_bshd,
                v_bshd,
                out_bshd,
                dout_c.contiguous(),
                lse,
                softmax_scale=ctx.scaling,
                causal=True,
                window_size_left=ctx.window_left,
                window_size_right=0,
                pack_gqa=False,
                score_mod=_fa4_score_mod,
                score_mod_bwd=bwd_mod,
                aux_tensors=[_tag_contiguous_aux(pos_bias_c), d_pos_bias],
                dlse=dlse,
            )
            d_bias_out = (
                (d_pos_bias if d_pos_bias.dtype == ctx.bias_dtype else d_pos_bias.to(ctx.bias_dtype))
                if ctx.needs_bias_grad
                else None
            )
            return dq, dk, dv, d_bias_out, None, None
        pb_rev = pos_bias_c.flip(-1).contiguous()
        dq, dk, dv, dpb_rev = triton_rel_fa_bwd(
            q_bshd,
            k_bshd,
            v_bshd,
            pb_rev,
            out_bshd,
            dout_c,
            lse,
            dlse,
            ctx.scaling,
            ctx.window_left,
            need_dpb=ctx.needs_bias_grad,
        )
        del pb_rev
        d_bias_out = dpb_rev.flip(-1) if (ctx.needs_bias_grad and dpb_rev is not None) else None
        return dq, dk, dv, d_bias_out, None, None


class _Inkling2FA4FactorizedFunction(Function):
    """Differentiable SM100 FA4 attention saving only rank-``d_rel`` ``rel_bhsd`` (64x smaller than ``pos_bias``)."""

    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        rel_bhsd: torch.Tensor,
        proj: torch.Tensor,
        scaling: float,
        window_left: int | None,
    ):
        rel_c = rel_bhsd.contiguous()
        if triton_rel_fa_fwd_enabled() and q_bshd.shape[2] % k_bshd.shape[2] == 0:
            pb_rev = (rel_c @ _get_proj_rev(proj)).contiguous()
            out_bshd, lse = triton_rel_fa_fwd(q_bshd, k_bshd, v_bshd, pb_rev, scaling, window_left)
            del pb_rev
        else:
            # Compute contiguous [B, H, S, rel_extent] directly and discard immediately after FA4 forward.
            pos_bias_c = _tag_contiguous_aux(rel_c @ proj)
            out_bshd, lse, _, _, _ = _fa4_fwd(
                q_bshd,
                k_bshd,
                v_bshd,
                softmax_scale=scaling,
                causal=True,
                window_size_left=window_left,
                window_size_right=0,
                pack_gqa=True,
                score_mod=_fa4_score_mod,
                aux_tensors=[pos_bias_c],
                return_lse=True,
            )
            del pos_bias_c
        ctx.scaling = scaling
        ctx.window_left = window_left
        ctx.save_for_backward(q_bshd, k_bshd, v_bshd, rel_c, proj, out_bshd, lse)
        return out_bshd, lse

    @staticmethod
    def backward(ctx, dout_bshd: torch.Tensor, dlse: torch.Tensor | None):
        q_bshd, k_bshd, v_bshd, rel_c, proj, out_bshd, lse = ctx.saved_tensors
        dout_c = dout_bshd if dout_bshd.stride(-1) == 1 else dout_bshd.contiguous()
        need_rel_or_proj = ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
        fp32_short_seq = q_bshd.shape[0] * q_bshd.shape[1] <= 2048
        if _cute_bwd_supported(q_bshd.device, q_bshd.shape[2], k_bshd.shape[2]):
            pos_bias_c = _tag_contiguous_aux(rel_c @ proj)
            bwd_mod, grad_dtype = (
                (_fa4_score_mod_bwd_fp32, torch.float32) if fp32_short_seq else _select_bwd_mod(pos_bias_c.dtype)
            )
            d_pos_bias = _alloc_d_pos_bias(pos_bias_c.shape, grad_dtype, pos_bias_c.device, ctx.window_left)
            dq, dk, dv = _fa4_bwd(
                q_bshd,
                k_bshd,
                v_bshd,
                out_bshd,
                dout_c.contiguous(),
                lse,
                softmax_scale=ctx.scaling,
                causal=True,
                window_size_left=ctx.window_left,
                window_size_right=0,
                pack_gqa=False,
                score_mod=_fa4_score_mod,
                score_mod_bwd=bwd_mod,
                aux_tensors=[pos_bias_c, d_pos_bias],
                dlse=dlse,
            )
            del pos_bias_c
            d_rel = None
            d_proj = None
            if need_rel_or_proj:
                if fp32_short_seq:
                    d_pb_f = d_pos_bias.float()
                    if ctx.needs_input_grad[3]:
                        d_rel = (d_pb_f @ proj.float().transpose(0, 1)).to(rel_c.dtype)
                    if ctx.needs_input_grad[4]:
                        d_rel_dim = rel_c.shape[-1]
                        extent = d_pb_f.shape[-1]
                        d_proj = (
                            rel_c.float().reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb_f.reshape(-1, extent)
                        ).to(proj.dtype)
                else:
                    d_pb = d_pos_bias if d_pos_bias.dtype == rel_c.dtype else d_pos_bias.to(rel_c.dtype)
                    if ctx.needs_input_grad[3]:
                        d_rel = d_pb @ proj.transpose(0, 1)
                    if ctx.needs_input_grad[4]:
                        d_rel_dim = rel_c.shape[-1]
                        extent = d_pb.shape[-1]
                        d_proj = rel_c.reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb.reshape(-1, extent)
            del d_pos_bias
            return dq, dk, dv, d_rel, d_proj, None, None

        proj_rev = _get_proj_rev(proj)
        pb_rev = (rel_c @ proj_rev).contiguous()
        dq, dk, dv, dpb_rev, _ = _triton_rel_fa_bwd_impl(
            q_bshd,
            k_bshd,
            v_bshd,
            pb_rev,
            out_bshd,
            dout_c,
            lse,
            dlse,
            ctx.scaling,
            ctx.window_left,
            private_bias=True,
            need_dpb=need_rel_or_proj,
            dpb_dtype=torch.float32 if fp32_short_seq else rel_c.dtype,
        )
        del pb_rev
        d_rel = None
        d_proj = None
        if need_rel_or_proj and dpb_rev is not None:
            if fp32_short_seq:
                d_pb_f = dpb_rev.float()
                proj_rev_f = proj_rev.float()
                if ctx.needs_input_grad[3]:
                    d_rel = (d_pb_f @ proj_rev_f.transpose(0, 1)).to(rel_c.dtype)
                if ctx.needs_input_grad[4]:
                    d_rel_dim = rel_c.shape[-1]
                    extent = d_pb_f.shape[-1]
                    d_proj = (
                        (rel_c.float().reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb_f.reshape(-1, extent))
                        .flip(-1)
                        .to(proj.dtype)
                    )
            else:
                d_pb_r = dpb_rev if dpb_rev.dtype == rel_c.dtype else dpb_rev.to(rel_c.dtype)
                if ctx.needs_input_grad[3]:
                    d_rel = d_pb_r @ proj_rev.transpose(0, 1)
                if ctx.needs_input_grad[4]:
                    d_rel_dim = rel_c.shape[-1]
                    extent = d_pb_r.shape[-1]
                    d_proj = (rel_c.reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb_r.reshape(-1, extent)).flip(-1)
        del dpb_rev
        return dq, dk, dv, d_rel, d_proj, None, None


class _Inkling2FA4SinkFunction(Function):
    """Relative-bias attention with exact sink absorption into LSE (zero separate sink kernel or duplicate ``out_raw``)."""

    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        pos_bias: torch.Tensor,
        sinks: torch.Tensor,
        scaling: float,
        window_left: int | None,
    ):
        batch, seq_len, num_heads, _ = q_bshd.shape
        sink_info = _normalize_sink_for_fusion(sinks, batch, num_heads, seq_len, q_bshd.device)
        assert sink_info is not None
        sinks_view, shared, sink_strides = sink_info
        pb_rev = pos_bias.flip(-1).contiguous()
        cute_ok = _cute_bwd_supported(q_bshd.device, num_heads, k_bshd.shape[2])
        use_fa3 = (not cute_ok) and _can_use_fa3_hybrid(q_bshd, k_bshd, v_bshd, pb_rev.shape[-1], window_left)
        if use_fa3:
            out_bshd, lse = _fa3_disjoint_rel_fa_fwd(
                q_bshd, k_bshd, v_bshd, pb_rev, scaling, sinks=sinks_view, sink_strides=sink_strides
            )
        else:
            out_bshd, lse = triton_rel_fa_fwd(
                q_bshd, k_bshd, v_bshd, pb_rev, scaling, window_left, sinks=sinks_view, sink_strides=sink_strides
            )
        del pb_rev
        pos_bias_c = _tag_contiguous_aux(pos_bias) if cute_ok else pos_bias
        ctx.scaling = scaling
        ctx.window_left = window_left
        ctx.bias_dtype = pos_bias.dtype
        ctx.needs_bias_grad = pos_bias.requires_grad
        ctx.use_fa3 = use_fa3
        ctx.sink_shared = shared
        ctx.orig_sink_shape = sinks.shape
        ctx.save_for_backward(q_bshd, k_bshd, v_bshd, pos_bias_c, sinks_view, out_bshd, lse)
        return out_bshd

    @staticmethod
    def backward(ctx, dout_bshd: torch.Tensor):
        q_bshd, k_bshd, v_bshd, pos_bias_c, sinks_view, out_bshd, lse = ctx.saved_tensors
        dout_c = dout_bshd if dout_bshd.stride(-1) == 1 else dout_bshd.contiguous()
        need_dsink = bool(ctx.needs_input_grad[4])
        if _cute_bwd_supported(q_bshd.device, q_bshd.shape[2], k_bshd.shape[2]):
            bwd_mod, grad_dtype = _select_bwd_mod(ctx.bias_dtype)
            d_pos_bias = _alloc_d_pos_bias(pos_bias_c.shape, grad_dtype, pos_bias_c.device, ctx.window_left)
            dq, dk, dv = _fa4_bwd(
                q_bshd,
                k_bshd,
                v_bshd,
                out_bshd,
                dout_c.contiguous(),
                lse,
                softmax_scale=ctx.scaling,
                causal=True,
                window_size_left=ctx.window_left,
                window_size_right=0,
                pack_gqa=False,
                score_mod=_fa4_score_mod,
                score_mod_bwd=bwd_mod,
                aux_tensors=[_tag_contiguous_aux(pos_bias_c), d_pos_bias],
                dlse=None,
            )
            d_bias_out = (
                (d_pos_bias if d_pos_bias.dtype == ctx.bias_dtype else d_pos_bias.to(ctx.bias_dtype))
                if ctx.needs_bias_grad
                else None
            )
            d_sinks = None
            if need_dsink:
                delta = (out_bshd.float() * dout_c.float()).sum(dim=-1).transpose(1, 2)
                d_sinks = _compute_dsinks_from_delta(lse, sinks_view, delta, ctx.sink_shared, ctx.orig_sink_shape)
            return dq, dk, dv, d_bias_out, d_sinks, None, None

        pb_rev = pos_bias_c.flip(-1).contiguous()
        if ctx.use_fa3:
            dq, dk, dv, dpb_rev, delta = _fa3_disjoint_rel_fa_bwd(
                q_bshd, k_bshd, v_bshd, pb_rev, out_bshd, dout_c, lse, ctx.scaling, need_dpb=ctx.needs_bias_grad
            )
        else:
            dq, dk, dv, dpb_rev, delta = _triton_rel_fa_bwd_impl(
                q_bshd,
                k_bshd,
                v_bshd,
                pb_rev,
                out_bshd,
                dout_c,
                lse,
                None,
                ctx.scaling,
                ctx.window_left,
                need_dpb=ctx.needs_bias_grad,
            )
        del pb_rev
        d_bias_out = dpb_rev.flip(-1) if (ctx.needs_bias_grad and dpb_rev is not None) else None
        d_sinks = (
            _compute_dsinks_from_delta(lse, sinks_view, delta, ctx.sink_shared, ctx.orig_sink_shape)
            if need_dsink
            else None
        )
        return dq, dk, dv, d_bias_out, d_sinks, None, None


class _Inkling2FA4FactorizedSinkFunction(Function):
    """Factorized relative-bias attention with exact sink absorption + SM90 Hopper FA3 disjoint-key full attention."""

    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        rel_bhsd: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        scaling: float,
        window_left: int | None,
    ):
        batch, seq_len, num_heads, _ = q_bshd.shape
        sink_info = _normalize_sink_for_fusion(sinks, batch, num_heads, seq_len, q_bshd.device)
        assert sink_info is not None
        sinks_view, shared, sink_strides = sink_info
        proj_rev = _get_proj_rev(proj)
        use_fa3 = _can_use_fa3_hybrid(q_bshd, k_bshd, v_bshd, proj_rev.shape[-1], window_left)
        ctx.fusions = _sm90_rel_fa_fusions(
            batch, seq_len, window_left, use_fa3, packed=_supports_packed_band(q_bshd, k_bshd, proj_rev.shape[-1])
        )
        fuse_bias = ctx.fusions.bias and _supports_relative_tiles(
            q_bshd, rel_bhsd, proj_rev, window_left, use_fa3
        )
        rel_c = rel_bhsd if fuse_bias else rel_bhsd.contiguous()
        pb_rev = rel_c if fuse_bias else (rel_c @ proj_rev).contiguous()
        factor_proj = proj_rev if fuse_bias else None
        if use_fa3:
            out_bshd, lse = _fa3_disjoint_rel_fa_fwd(
                q_bshd, k_bshd, v_bshd, pb_rev, scaling, sinks=sinks_view, sink_strides=sink_strides,
                factor_proj=factor_proj,
            )
        else:
            out_bshd, lse = triton_rel_fa_fwd(
                q_bshd, k_bshd, v_bshd, pb_rev, scaling, window_left, sinks=sinks_view, sink_strides=sink_strides,
                factor_proj=factor_proj,
            )
        del pb_rev
        ctx.scaling = scaling
        ctx.window_left = window_left
        ctx.use_fa3 = use_fa3
        ctx.sink_shared = shared
        ctx.orig_sink_shape = sinks.shape
        ctx.save_for_backward(q_bshd, k_bshd, v_bshd, rel_c, proj, sinks_view, out_bshd, lse)
        return out_bshd

    @staticmethod
    def backward(ctx, dout_bshd: torch.Tensor):
        q_bshd, k_bshd, v_bshd, rel_c, proj, sinks_view, out_bshd, lse = ctx.saved_tensors
        dout_c = dout_bshd if dout_bshd.stride(-1) == 1 else dout_bshd.contiguous()
        need_rel_or_proj = ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
        need_dsink = bool(ctx.needs_input_grad[5])
        major_d, _ = get_device_capability(q_bshd.device)
        fp32_short_seq = (
            q_bshd.shape[0] * q_bshd.shape[1] <= 2048
            and env_flag("HALO_SHORT_SEQ_FP32_DPB", major_d != 9)
        )
        if _cute_bwd_supported(q_bshd.device, q_bshd.shape[2], k_bshd.shape[2]):
            pos_bias_c = _tag_contiguous_aux(rel_c @ proj)
            bwd_mod, grad_dtype = (
                (_fa4_score_mod_bwd_fp32, torch.float32) if fp32_short_seq else _select_bwd_mod(pos_bias_c.dtype)
            )
            d_pos_bias = _alloc_d_pos_bias(pos_bias_c.shape, grad_dtype, pos_bias_c.device, ctx.window_left)
            dq, dk, dv = _fa4_bwd(
                q_bshd,
                k_bshd,
                v_bshd,
                out_bshd,
                dout_c.contiguous(),
                lse,
                softmax_scale=ctx.scaling,
                causal=True,
                window_size_left=ctx.window_left,
                window_size_right=0,
                pack_gqa=False,
                score_mod=_fa4_score_mod,
                score_mod_bwd=bwd_mod,
                aux_tensors=[pos_bias_c, d_pos_bias],
                dlse=None,
            )
            del pos_bias_c
            d_rel = None
            d_proj = None
            if need_rel_or_proj:
                if fp32_short_seq:
                    d_pb_f = d_pos_bias.float()
                    if ctx.needs_input_grad[3]:
                        d_rel = (d_pb_f @ proj.float().transpose(0, 1)).to(rel_c.dtype)
                    if ctx.needs_input_grad[4]:
                        d_rel_dim = rel_c.shape[-1]
                        extent = d_pb_f.shape[-1]
                        d_proj = (
                            rel_c.float().reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb_f.reshape(-1, extent)
                        ).to(proj.dtype)
                else:
                    d_pb = d_pos_bias if d_pos_bias.dtype == rel_c.dtype else d_pos_bias.to(rel_c.dtype)
                    if ctx.needs_input_grad[3]:
                        d_rel = d_pb @ proj.transpose(0, 1)
                    if ctx.needs_input_grad[4]:
                        d_rel_dim = rel_c.shape[-1]
                        extent = d_pb.shape[-1]
                        d_proj = rel_c.reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb.reshape(-1, extent)
            del d_pos_bias
            d_sinks = None
            if need_dsink:
                delta = (out_bshd.float() * dout_c.float()).sum(dim=-1).transpose(1, 2)
                d_sinks = _compute_dsinks_from_delta(lse, sinks_view, delta, ctx.sink_shared, ctx.orig_sink_shape)
            return dq, dk, dv, d_rel, d_proj, d_sinks, None, None

        proj_rev = _get_proj_rev(proj)
        tiled = (ctx.fusions.bwd_bias or ctx.fusions.drel) and _supports_relative_tiles(
            q_bshd, rel_c, proj_rev, ctx.window_left, ctx.use_fa3
        )
        factor_proj = proj_rev if tiled and ctx.fusions.bwd_bias else None
        pb_rev = rel_c if factor_proj is not None else (rel_c.contiguous() @ proj_rev).contiguous()
        d_rel = None
        rel_grad = None
        if (
            ctx.needs_input_grad[3] and not ctx.needs_input_grad[4]
            and not fp32_short_seq and tiled and ctx.fusions.drel
        ):
            d_rel = torch.empty_like(rel_c, memory_format=torch.contiguous_format)
            rel_grad = (proj_rev, d_rel)
        dpb_dt = torch.float32 if fp32_short_seq else rel_c.dtype
        if ctx.use_fa3:
            dq, dk, dv, dpb_rev, delta = _fa3_disjoint_rel_fa_bwd(
                q_bshd,
                k_bshd,
                v_bshd,
                pb_rev,
                out_bshd,
                dout_c,
                lse,
                ctx.scaling,
                private_bias=factor_proj is None,
                factor_proj=factor_proj,
                rel_grad=rel_grad,
                need_dpb=need_rel_or_proj,
                dpb_dtype=dpb_dt,
            )
        else:
            dq, dk, dv, dpb_rev, delta = _triton_rel_fa_bwd_impl(
                q_bshd,
                k_bshd,
                v_bshd,
                pb_rev,
                out_bshd,
                dout_c,
                lse,
                None,
                ctx.scaling,
                ctx.window_left,
                private_bias=factor_proj is None,
                factor_proj=factor_proj,
                rel_grad=rel_grad,
                need_dpb=need_rel_or_proj,
                dpb_dtype=dpb_dt,
            )
        del pb_rev
        d_proj = None
        if need_rel_or_proj and dpb_rev is not None:
            if fp32_short_seq:
                d_pb_f = dpb_rev.float()
                proj_rev_f = proj_rev.float()
                if ctx.needs_input_grad[3]:
                    d_rel = (d_pb_f @ proj_rev_f.transpose(0, 1)).to(rel_c.dtype)
                if ctx.needs_input_grad[4]:
                    d_rel_dim = rel_c.shape[-1]
                    extent = d_pb_f.shape[-1]
                    d_proj = (
                        (rel_c.float().reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb_f.reshape(-1, extent))
                        .flip(-1)
                        .to(proj.dtype)
                    )
            else:
                d_pb_r = dpb_rev if dpb_rev.dtype == rel_c.dtype else dpb_rev.to(rel_c.dtype)
                if ctx.needs_input_grad[3]:
                    d_rel = d_pb_r @ proj_rev.transpose(0, 1)
                if ctx.needs_input_grad[4]:
                    d_rel_dim = rel_c.shape[-1]
                    extent = d_pb_r.shape[-1]
                    d_proj = (rel_c.reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb_r.reshape(-1, extent)).flip(-1)
        del dpb_rev
        d_sinks = (
            _compute_dsinks_from_delta(lse, sinks_view, delta, ctx.sink_shared, ctx.orig_sink_shape)
            if need_dsink
            else None
        )
        return dq, dk, dv, d_rel, d_proj, d_sinks, None, None


def inkling2_fa4_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor | CompactRelativeBias,
    sinks: torch.Tensor,
    *,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """Run SM100 FA4 / SM90 Triton+FA3 relative-bias attention with absorbed sink scaling, returning ``[B, S, H, D]``."""
    _load_fa4()
    use_triton_only = (
        triton_rel_fa_fwd_enabled()
        and query.shape[1] % key.shape[1] == 0
        and (not torch.is_grad_enabled() or not _cute_bwd_supported(query.device, query.shape[1], key.shape[1]))
    )
    to_bshd = _as_bshd_view_or_contig if use_triton_only else _as_bshd
    q_bshd = to_bshd(query)
    k_bshd = to_bshd(key)
    v_bshd = to_bshd(value)
    # Inkling 2 sliding window allows ``q_idx - kv_idx < sliding_window`` -> window_size_left = sliding_window - 1.
    window_left = None if sliding_window is None else max(0, int(sliding_window) - 1)
    is_factorized = isinstance(position_bias, CompactRelativeBias)
    batch, seq_len, num_heads, _ = q_bshd.shape
    sink_info = _normalize_sink_for_fusion(sinks, batch, num_heads, seq_len, q_bshd.device)
    can_fuse_sink = (
        sink_info is not None
        and triton_rel_fa_fwd_enabled()
        and num_heads % k_bshd.shape[2] == 0
    )
    if can_fuse_sink:
        if is_factorized:
            return _Inkling2FA4FactorizedSinkFunction.apply(
                q_bshd, k_bshd, v_bshd, position_bias.rel_bhsd, position_bias.proj, sinks, scaling, window_left
            )
        if not torch.is_grad_enabled():
            sinks_view, _, sink_strides = sink_info
            pb_rev = position_bias.flip(-1).contiguous()
            if _can_use_fa3_hybrid(q_bshd, k_bshd, v_bshd, pb_rev.shape[-1], window_left):
                out_bshd, _ = _fa3_disjoint_rel_fa_fwd(
                    q_bshd, k_bshd, v_bshd, pb_rev, scaling, sinks=sinks_view, sink_strides=sink_strides
                )
            else:
                out_bshd, _ = triton_rel_fa_fwd(
                    q_bshd, k_bshd, v_bshd, pb_rev, scaling, window_left, sinks=sinks_view, sink_strides=sink_strides
                )
            del pb_rev
            return out_bshd
        return _Inkling2FA4SinkFunction.apply(q_bshd, k_bshd, v_bshd, position_bias, sinks, scaling, window_left)

    if not torch.is_grad_enabled():
        if triton_rel_fa_fwd_enabled() and q_bshd.shape[2] % k_bshd.shape[2] == 0:
            pb_rev = (
                (position_bias.rel_bhsd.contiguous() @ _get_proj_rev(position_bias.proj)).contiguous()
                if is_factorized
                else position_bias.flip(-1).contiguous()
            )
            out_bshd, lse = triton_rel_fa_fwd(q_bshd, k_bshd, v_bshd, pb_rev, scaling, window_left)
            del pb_rev
        else:
            pb_c = _tag_contiguous_aux(position_bias.rel_bhsd @ position_bias.proj if is_factorized else position_bias)
            out_bshd, lse, _, _, _ = _fa4_fwd(
                q_bshd,
                k_bshd,
                v_bshd,
                softmax_scale=scaling,
                causal=True,
                window_size_left=window_left,
                window_size_right=0,
                pack_gqa=True,
                score_mod=_fa4_score_mod,
                aux_tensors=[pb_c],
                return_lse=True,
            )
    elif is_factorized:
        out_bshd, lse = _Inkling2FA4FactorizedFunction.apply(
            q_bshd, k_bshd, v_bshd, position_bias.rel_bhsd, position_bias.proj, scaling, window_left
        )
    else:
        out_bshd, lse = _Inkling2FA4Function.apply(q_bshd, k_bshd, v_bshd, position_bias, scaling, window_left)
    # Zero-copy [B, H, S, D] view -> fused_attention_sink_scale_transpose returns contiguous [B, S, H, D].
    return fused_attention_sink_scale_transpose(out_bshd.transpose(1, 2), lse, sinks)
