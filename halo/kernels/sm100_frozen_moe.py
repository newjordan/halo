"""Blackwell SM100 & Hopper SM90 frozen-expert MoE engine for Inkling 2 / Inkling-2-Mini.

Supports ``deepgemm_fp8`` (SM100+ PSUM), ``scaled_fp8`` (ragged Hopper TMA or CUTLASS with BF16 storage
release) and ``triton_bf16`` (TMA ``triton_kernels``)."""

from __future__ import annotations

import threading
import weakref
from functools import partial

import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_int, env_str
from halo.kernels import sm90_moe_prepost_cuda as prepost
from halo.kernels.fused_glu import _SOFTCAPPED_SILU, GluCombine, fast_tanh
from halo.kernels.gradient_mode import run_kernel_function
from halo.kernels.lowp.deepgemm import (
    _deep_gemm,
    _launch,
    deepgemm_available,
    ensure_contiguous_alignment,
)
from halo.kernels.lowp.deepgemm_cast_triton import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    TILE,
    _ue8m0_scale,
    cast_rows_to_fp8,
    cast_weight_blocks_to_fp8,
)
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.moe_permute import MoEWeightedUnpermute
from halo.kernels.moe_route_sort import (
    _BLOCK_SLOTS,
    _LANE_BITS,
    _SCAN_TILE,
    _block_slots,
    _histogram_kernel,
    sort_routing_by_expert,
)
from halo.kernels.sm90_grouped_fp8_gemm import grouped_fp8_glu, grouped_fp8_mm, pack_mxfp4_bank, restore_mxfp4_bank

_PERSISTENT_MODES = ("sm90_fp8", "sm90_fp8_glu", "sm90_fp8_hybrid", "sm90_w4")
_RAGGED_MODES = ("scaled_fp8", *_PERSISTENT_MODES)
_BLOCK_H = 1024
_BLOCK_SCATTER = 1024
_PSUM_ALIGN = 128
_PSUM_GLU_ROWS = 16
_PSUM_UNPERM_H = 512
_PSUM_DW_H = 256
_DIRECT_K_BITS = 4
_DIRECT_MAX_MCAP = (1 << 27) - 1
_fp8_ones_scale_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

_remat_w2_local = threading.local()


def set_sm100_frozen_moe_remat_w2(active: bool) -> bool:
    """Scope thread-local ``remat_w2`` mode (saves FP8 ``a2_op`` instead of BF16 ``d2_psum``); returns prior state."""
    prev = bool(getattr(_remat_w2_local, "active", False))
    _remat_w2_local.active = bool(active)
    return prev


def set_sm100_frozen_moe_remat_d1_fp8(active: bool) -> bool:
    """Scope thread-local FP8 ``d1`` compression for ``remat_w2`` on 2-copy layers; returns prior state."""
    prev = bool(getattr(_remat_w2_local, "d1_fp8", False))
    _remat_w2_local.d1_fp8 = bool(active)
    return prev


def sm100_frozen_moe_remat_w2_active() -> bool:
    """Whether the current layer call is scheduled to rematerialize ``d2_psum`` from saved FP8 ``a2_op`` in backward."""
    return bool(getattr(_remat_w2_local, "active", False))


def sm100_frozen_moe_remat_d1_fp8_active() -> bool:
    """Whether the current ``remat_w2`` call should compress saved ``d1`` to FP8 even on 2-copy weight layers."""
    return bool(getattr(_remat_w2_local, "d1_fp8", False))


_triton_kernels_available: bool | None = None
_triton_matmul = None
_triton_precision_config = None
_triton_make_ragged = None

# Cache of pre-packed SM100/SM90 FP8 frozen weights (fwd_op, bwd_op) keyed by (backend, param id, version).
_fp8_frozen_cache: dict[
    tuple[str, int],
    tuple[
        weakref.ref[torch.Tensor],
        int,
        tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None],
    ],
] = {}


_scaled_grouped_mm_fast_accum_supported: bool | None = None


def _scaled_grouped_mm_available() -> bool:
    return callable(getattr(torch, "_scaled_grouped_mm", None))


def _sm90_fp8_fast_accum_enabled(num_tokens: int) -> bool:
    return env_flag("HALO_SM90_FP8_FAST_ACCUM", True) and num_tokens >= env_int("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", 1)


def _sm90_fp8_fast_accum_flags(num_tokens: int, *, tma: bool = False) -> tuple[bool, bool]:
    """Choose W1 and W2 accumulation for explicitly selected engines."""
    if not _sm90_fp8_fast_accum_enabled(num_tokens):
        return False, False
    # Only the persistent dot can accumulate across every K tile without an FP32 promotion.
    if tma and num_tokens <= 4096:
        return False, num_tokens > 1024
    return not (2048 < num_tokens < 6144), True


def _run_scaled_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    fast_accum: bool,
) -> torch.Tensor:
    global _scaled_grouped_mm_fast_accum_supported
    if _scaled_grouped_mm_fast_accum_supported is not False:
        try:
            out = torch._scaled_grouped_mm(
                mat_a, mat_b, scale_a, scale_b, offs=offs, out_dtype=torch.bfloat16, use_fast_accum=fast_accum
            )
            _scaled_grouped_mm_fast_accum_supported = True
            return out
        except TypeError as exc:
            if "use_fast_accum" not in str(exc):
                raise
            _scaled_grouped_mm_fast_accum_supported = False
    return torch._scaled_grouped_mm(mat_a, mat_b, scale_a, scale_b, offs=offs, out_dtype=torch.bfloat16)


def _load_triton_kernels():
    global _triton_kernels_available, _triton_matmul, _triton_precision_config, _triton_make_ragged
    if _triton_kernels_available is not None:
        return _triton_kernels_available
    try:
        from triton_kernels.matmul import PrecisionConfig, matmul  # noqa: PLC0415
        from triton_kernels.tensor_details.ragged_tensor import make_ragged_tensor_metadata  # noqa: PLC0415

        _triton_matmul = matmul
        _triton_precision_config = PrecisionConfig
        _triton_make_ragged = make_ragged_tensor_metadata
        _triton_kernels_available = True
    except Exception:
        _triton_kernels_available = False
    return _triton_kernels_available


def sm100_frozen_moe_mode() -> str:
    """Select the frozen engine before packing. ``sm90_fp8_hybrid`` opts into short TMA and compact dgrad;
    ``sm90_fp8`` forces TMA throughout, and ``sm90_fp8_glu`` also fuses W1 and the GLU.
    """
    if not env_flag("HALO_SM100_FROZEN_MOE", True):
        return "off"
    mode = (env_str("HALO_SM100_FROZEN_MOE_MODE") or "deepgemm_fp8").strip().lower()
    if mode in ("0", "false", "off", "none"):
        return "off"
    if mode not in ("triton_bf16", "deepgemm_fp8", *_RAGGED_MODES):
        raise ValueError(f"Invalid HALO_SM100_FROZEN_MOE_MODE: {mode!r}")
    if env_flag("HALO_SM90_MOE_W4", False):
        if mode not in ("scaled_fp8", "deepgemm_fp8", "sm90_w4"):
            raise ValueError("HALO_SM90_MOE_W4 conflicts with the selected frozen MoE mode")
        return "sm90_w4"
    return mode


def _resolve_frozen_moe_backend(
    device: torch.device,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    mode: str | None = None,
) -> str:
    """Resolve the hardware backend; requested Hopper kernels never silently change precision."""
    active = sm100_frozen_moe_mode() if mode is None else mode
    if active == "off" or device.type != "cuda":
        return "off"
    major, _ = torch.cuda.get_device_capability(device)
    if active in _PERSISTENT_MODES:
        if major != 9 or any(d % 128 for w in (gate_up_proj, down_proj) for d in w.shape[1:]):
            raise ValueError(f"{active} needs SM90 and 128-aligned expert widths; select scaled_fp8 instead")
        if active == "sm90_fp8_hybrid" and not _scaled_grouped_mm_available():
            raise ValueError("sm90_fp8_hybrid needs torch._scaled_grouped_mm for large products; select sm90_fp8")
        return active
    if active == "triton_bf16":
        return "triton_bf16" if (major >= 10 and _load_triton_kernels()) else "off"
    if active == "deepgemm_fp8":
        if (
            major >= 10
            and deepgemm_available()
            and gate_up_proj.shape[1] % 128 == 0
            and gate_up_proj.shape[2] % 128 == 0
            and down_proj.shape[1] % 128 == 0
            and down_proj.shape[2] % 128 == 0
        ):
            return "deepgemm_fp8"
        if (
            major >= 9
            and _scaled_grouped_mm_available()
            and gate_up_proj.shape[1] % 16 == 0
            and gate_up_proj.shape[2] % 16 == 0
            and down_proj.shape[1] % 16 == 0
            and down_proj.shape[2] % 16 == 0
        ):
            return "scaled_fp8"
        return "off"
    if active == "scaled_fp8" and (
        major >= 9
        and _scaled_grouped_mm_available()
        and gate_up_proj.shape[1] % 16 == 0
        and gate_up_proj.shape[2] % 16 == 0
        and down_proj.shape[1] % 16 == 0
        and down_proj.shape[2] % 16 == 0
    ):
        return "scaled_fp8"
    return "off"


def supports_sm100_frozen_moe(
    tokens: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    mode: str | None = None,
) -> bool:
    """Whether the frozen-expert SM90/SM100+ MoE path can run these tensors."""
    if not (tokens.is_cuda and gate_up_proj.is_cuda and down_proj.is_cuda):
        return False
    if tokens.dtype != torch.bfloat16 or gate_up_proj.dtype != torch.bfloat16 or down_proj.dtype != torch.bfloat16:
        return False
    if gate_up_proj.requires_grad or down_proj.requires_grad:
        return False
    if torch.compiler.is_compiling():
        return False
    return _resolve_frozen_moe_backend(tokens.device, gate_up_proj, down_proj, mode=mode) != "off"


# ---------------------------------------------------------------------------
# Shared Triton helpers & Triton-BF16 kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_slots"])
def _invert_inv_map_kernel(inv_map_ptr, scatter_slot_ptr, n_slots, BLOCK: tl.constexpr):
    """Build ``scatter_slot_idx[sorted_pos] = slot_idx`` from ``inv_map[slot_idx] = sorted_pos``."""
    slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = slot < n_slots
    sorted_pos = tl.load(inv_map_ptr + slot, mask=mask, other=-1).to(tl.int64)
    valid = mask & (sorted_pos >= 0)
    tl.store(scatter_slot_ptr + sorted_pos, slot.to(tl.int32), mask=valid)


@triton.jit(do_not_specialize=["num_tokens"])
def _reduce_topk_rows_kernel(
    src_ptr,
    out_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Coalesced fp32 sum across ``TOP_K`` contiguous slots per token: ``out[t, h] = sum_k src[t * TOP_K + k, h]``."""
    token = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    base = token * TOP_K * hidden + h_offs
    for k in tl.static_range(TOP_K):
        acc += tl.load(src_ptr + base + k * hidden, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + token * hidden + h_offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def build_scatter_slot_idx(inv_map: torch.Tensor, n_sorted: int) -> torch.Tensor:
    """``scatter_slot_idx[sorted_pos] = token_idx * top_k + k`` (int32), zero host sync."""
    flat_inv = inv_map.reshape(-1).contiguous()
    n_slots = flat_inv.numel()
    if n_sorted == 0:
        return torch.empty(0, dtype=torch.int32, device=inv_map.device)
    if not inv_map.is_cuda:
        out = torch.empty(n_sorted, dtype=torch.int32, device=inv_map.device)
        valid = flat_inv >= 0
        slots = torch.arange(n_slots, dtype=torch.int32, device=inv_map.device)[valid]
        out[flat_inv[valid].long()] = slots
        return out
    out = torch.empty(n_sorted, dtype=torch.int32, device=inv_map.device)
    grid = (triton.cdiv(n_slots, _BLOCK_SCATTER),)
    _invert_inv_map_kernel[grid](flat_inv, out, n_slots, BLOCK=_BLOCK_SCATTER)
    return out


def reduce_topk_rows(scattered: torch.Tensor, num_tokens: int, top_k: int) -> torch.Tensor:
    """Coalesced fp32 reduction of ``[num_tokens * top_k, hidden]`` -> ``[num_tokens, hidden]``."""
    hidden = scattered.shape[-1]
    if num_tokens == 0:
        return scattered.new_empty((0, hidden))
    if not scattered.is_cuda:
        return scattered.view(num_tokens, top_k, hidden).sum(dim=1, dtype=torch.float32).to(scattered.dtype)
    out = scattered.new_empty((num_tokens, hidden))
    grid = (num_tokens, triton.cdiv(hidden, _BLOCK_H))
    _reduce_topk_rows_kernel[grid](scattered, out, num_tokens, hidden, TOP_K=top_k, BLOCK_H=_BLOCK_H)
    return out


# ---------------------------------------------------------------------------
# Zero-sync PSUM DeepGEMM FP8 Triton kernels (100% CUDA Graph safe)
# ---------------------------------------------------------------------------


@triton.jit
def _build_psum_meta_kernel(
    offs_ptr,
    psum_ends_ptr,
    shifts_ptr,
    num_experts,
    E_PAD: tl.constexpr,
    ALIGN: tl.constexpr,
):
    """Single-CTA zero-sync PSUM metadata builder matching DeepGEMM's ``use_psum_layout=True`` contract."""
    e = tl.arange(0, E_PAD)
    mask = e < num_experts
    end = tl.load(offs_ptr + e, mask=mask, other=0).to(tl.int32)
    orig_start = tl.load(offs_ptr + e - 1, mask=(e > 0) & mask, other=0).to(tl.int32)
    count = tl.where(mask, end - orig_start, 0)
    aligned_seg = ((count + (ALIGN - 1)) // ALIGN) * ALIGN
    seg_ends = tl.cumsum(aligned_seg, axis=0)
    psum_start = seg_ends - aligned_seg
    psum_end = psum_start + count
    shift = psum_start - orig_start
    tl.store(psum_ends_ptr + e, psum_end, mask=mask)
    tl.store(shifts_ptr + e, shift, mask=mask)


@triton.jit(do_not_specialize=["n_sorted"])
def _scatter_psum_src_kernel(
    sorted_tok_ptr,
    sorted_exp_ptr,
    sorted_w_ptr,
    shifts_ptr,
    src_tok_psum_ptr,
    weights_psum_ptr,
    n_sorted,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = s < n_sorted
    e = tl.load(sorted_exp_ptr + s, mask=mask, other=0).to(tl.int32)
    tok = tl.load(sorted_tok_ptr + s, mask=mask, other=0).to(tl.int32)
    w = tl.load(sorted_w_ptr + s, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shifts_ptr + e, mask=mask, other=0).to(tl.int64)
    p = s + sh
    tl.store(src_tok_psum_ptr + p, tok, mask=mask)
    tl.store(weights_psum_ptr + p, w, mask=mask)


@triton.jit(do_not_specialize=["n_slots", "n_sorted"])
def _map_inv_to_psum_kernel(
    inv_map_ptr,
    sorted_exp_ptr,
    shifts_ptr,
    psum_inv_ptr,
    n_slots,
    n_sorted,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = slot < n_slots
    s = tl.load(inv_map_ptr + slot, mask=mask, other=-1).to(tl.int64)
    valid = mask & (s >= 0) & (s < n_sorted)
    e = tl.load(sorted_exp_ptr + s, mask=valid, other=0).to(tl.int32)
    sh = tl.load(shifts_ptr + e, mask=valid, other=0).to(tl.int64)
    tl.store(psum_inv_ptr + slot, tl.where(valid, s + sh, -1).to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["m_cap"])
def _softcapped_glu_cast_fp8_psum_kernel(
    gate_up_ptr,
    src_tok_psum_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    m_cap,
    inter,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Fused softcapped SwiGLU + 1x128 UE8M0 FP8 cast directly over PSUM rows (zero BF16 glu_out round-trip)."""
    r = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    c_blk = tl.program_id(1)
    c = c_blk * TILE + tl.arange(0, TILE)
    in_r = r < m_cap
    tok = tl.load(src_tok_psum_ptr + r, mask=in_r, other=-1)
    valid_r = in_r & (tok >= 0)
    if tl.sum(valid_r.to(tl.int32), axis=0) == 0:
        return

    row_off = r[:, None] * (2 * inter)
    gate = tl.load(gate_up_ptr + row_off + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + row_off + inter + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)

    g_cap = gate_cap * fast_tanh(gate * inv_gate_cap)
    u_cap = up_cap * fast_tanh(up * inv_up_cap)
    y = tl.where(valid_r[:, None], g_cap * tl.sigmoid(gate) * u_cap, 0.0)

    scale, inv = _ue8m0_scale(tl.max(tl.abs(y), axis=1), FLOOR, FMAX)
    q = mul_rn(y, inv[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + r[:, None] * inter + c[None, :], q, mask=in_r[:, None])
    tl.store(out_sf_ptr + r * tl.num_programs(1) + c_blk, scale, mask=in_r)


@triton.jit(do_not_specialize=["m_cap"])
def _softcapped_glu_bwd_cast_fp8_psum_kernel(
    gate_up_ptr,
    d_glu_ptr,
    src_tok_psum_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    m_cap,
    inter,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Fused softcapped SwiGLU backward + 1x128 UE8M0 FP8 cast for both gate and up halves (zero BF16 d_gate_up)."""
    r = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    c_blk = tl.program_id(1)
    n_half_blks = tl.num_programs(1)
    c = c_blk * TILE + tl.arange(0, TILE)
    in_r = r < m_cap
    tok = tl.load(src_tok_psum_ptr + r, mask=in_r, other=-1)
    valid_r = in_r & (tok >= 0)
    if tl.sum(valid_r.to(tl.int32), axis=0) == 0:
        return

    row_2i = r[:, None] * (2 * inter)
    gate = tl.load(gate_up_ptr + row_2i + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + row_2i + inter + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)
    dy = tl.load(d_glu_ptr + r[:, None] * inter + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)

    tg = fast_tanh(gate * inv_gate_cap)
    tu = fast_tanh(up * inv_up_cap)
    g_cap = gate_cap * tg
    u_cap = up_cap * tu
    sig = tl.sigmoid(gate)
    dg_cap = 1.0 - tg * tg
    du_cap = 1.0 - tu * tu

    d_gate = tl.where(valid_r[:, None], dy * u_cap * (dg_cap * sig + g_cap * sig * (1.0 - sig)), 0.0)
    d_up = tl.where(valid_r[:, None], dy * (g_cap * sig) * du_cap, 0.0)

    sg, inv_g = _ue8m0_scale(tl.max(tl.abs(d_gate), axis=1), FLOOR, FMAX)
    qg = mul_rn(d_gate, inv_g[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + row_2i + c[None, :], qg, mask=in_r[:, None])
    tl.store(out_sf_ptr + r * (2 * n_half_blks) + c_blk, sg, mask=in_r)

    su, inv_u = _ue8m0_scale(tl.max(tl.abs(d_up), axis=1), FLOOR, FMAX)
    qu = mul_rn(d_up, inv_u[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + row_2i + inter + c[None, :], qu, mask=in_r[:, None])
    tl.store(out_sf_ptr + r * (2 * n_half_blks) + n_half_blks + c_blk, su, mask=in_r)


@triton.jit(do_not_specialize=["n_blocks"])
def _psum_scan_kernel(
    hist_ptr,
    psum_ends_ptr,
    shift_ptr,
    n_blocks,
    n_local,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    ALIGN: tl.constexpr,
):
    """Single-CTA scan fusing expert totals, 128-aligned PSUM segment ends, and direct per-block PSUM shifts."""
    e = tl.arange(0, E_PAD)
    mask = e < n_local
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    count = tl.where(mask, totals, 0)
    aligned_seg = ((count + (ALIGN - 1)) // ALIGN) * ALIGN
    seg_ends = tl.cumsum(aligned_seg, axis=0)
    psum_start = seg_ends - aligned_seg
    tl.store(psum_ends_ptr + e, psum_start + count, mask=mask)
    running = psum_start
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)


@triton.jit(do_not_specialize=["n_rows", "m_cap"])
def _psum_place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    src_tok_psum_ptr,
    weights_psum_ptr,
    psum_packed_inv_ptr,
    src_exp_ptr,
    src_slot_ptr,
    n_rows,
    n_local,
    m_cap,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
    K_BITS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    WRITE_SRC_EXP: tl.constexpr = False,
    WRITE_SRC_SLOT: tl.constexpr = False,
):
    """Place tokens & weights directly into PSUM/ragged slots and write packed ``(p << K_BITS) | orig_k`` map."""
    lane, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    # Sort within each token first. Carry its inverse-map rank through the block sort, so no second
    # block-wide inverse permutation is needed. Equal experts retain the original slot order.
    key = tl.where(local, expert, n_local).to(tl.int32)
    per_row = tl.sort(tl.reshape((key << K_BITS) | (lane % K_PAD), ROWS, K_PAD), dim=1)
    ranked = tl.reshape(per_row, ROWS * K_PAD)
    k_mask: tl.constexpr = (1 << K_BITS) - 1
    packed = tl.sort((((ranked >> K_BITS) << LANE_BITS) | lane) << K_BITS | (ranked & k_mask))
    s_key = packed >> (LANE_BITS + K_BITS)
    s_lane = (packed >> K_BITS) & ((1 << LANE_BITS) - 1)
    orig_k = packed & k_mask
    s_local = s_key < n_local
    pid = tl.program_id(0)
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0)
    s_dest = shift + lane
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + orig_k
    w_raw = tl.load(weights_ptr + s_slot, mask=s_local, other=0.0)
    w = w_raw.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else w_raw.to(tl.float32)
    tl.store(src_tok_psum_ptr + s_dest, s_row, mask=s_local)
    tl.store(weights_psum_ptr + s_dest, w, mask=s_local)
    if WRITE_SRC_EXP:
        tl.store(src_exp_ptr + s_dest, s_key.to(tl.int16), mask=s_local)
    if WRITE_SRC_SLOT:
        tl.store(src_slot_ptr + s_dest, s_slot, mask=s_local)
    rank = s_lane % K_PAD
    out_packed = tl.where(s_local, (s_dest << K_BITS) | orig_k, -1)
    tl.store(psum_packed_inv_ptr + s_row * TOP_K + rank, out_packed, mask=(s_row < n_rows) & (rank < TOP_K))


@triton.jit(do_not_specialize=["m_cap"])
def _gather_cast_fp8_psum_fwd_kernel(
    tokens_ptr,
    src_tok_psum_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    m_cap,
    hidden,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Fused ``tokens[src_tok_psum]`` gather + 1x128 UE8M0 FP8 cast in PSUM layout with empty-tile early exit."""
    r = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    c_blk = tl.program_id(1)
    c = c_blk * TILE + tl.arange(0, TILE)
    in_r = r < m_cap
    tok = tl.load(src_tok_psum_ptr + r, mask=in_r, other=-1).to(tl.int64)
    valid_r = in_r & (tok >= 0)
    if tl.sum(valid_r.to(tl.int32), axis=0) == 0:
        return
    x = tl.load(tokens_ptr + tok[:, None] * hidden + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)
    scale, inv = _ue8m0_scale(tl.max(tl.abs(x), axis=1), FLOOR, FMAX)
    q = mul_rn(x, inv[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + r[:, None] * hidden + c[None, :], q, mask=in_r[:, None])
    tl.store(out_sf_ptr + r * tl.num_programs(1) + c_blk, scale, mask=in_r)


@triton.jit(do_not_specialize=["num_tokens"])
def _weighted_unpermute_psum_fwd_kernel(
    d2_psum_ptr,
    weights_psum_ptr,
    psum_inv_ptr,
    out_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_BITS: tl.constexpr = 0,
):
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_h = h_offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    slot_base = t * TOP_K
    for k in tl.static_range(TOP_K):
        raw = tl.load(psum_inv_ptr + slot_base + k).to(tl.int64)
        valid_p = raw >= 0
        p = (raw >> K_BITS) if K_BITS > 0 else raw
        w = tl.load(weights_psum_ptr + p, mask=valid_p, other=0.0).to(tl.float32)
        x = tl.load(d2_psum_ptr + p * hidden + h_offs, mask=valid_p & in_h, other=0.0).to(tl.float32)
        acc += w * x
    tl.store(out_ptr + t * hidden + h_offs, acc.to(out_ptr.dtype.element_ty), mask=in_h)


@triton.jit(do_not_specialize=["num_tokens"])
def _weighted_unpermute_psum_split_fwd_kernel(
    d2_psum_ptr,
    weights_psum_ptr,
    psum_inv_ptr,
    out_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    K_BITS: tl.constexpr = 0,
    DENSE_FULL: tl.constexpr = False,
):
    """Zero-waste split-vector weighted unpermute (``2048 + 256`` for ``H=2304``), reading routing indices once."""
    t = tl.program_id(0) if DENSE_FULL else tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = tl.full((BLOCK_HI,), True, tl.int1) if DENSE_FULL else c1 < hidden
    acc0 = tl.zeros([BLOCK_LO], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_HI], dtype=tl.float32)
    slot_base = t * TOP_K
    for k in tl.static_range(TOP_K):
        raw = tl.load(psum_inv_ptr + slot_base + k)
        if not DENSE_FULL:
            raw = raw.to(tl.int64)
        valid_p = True if DENSE_FULL else raw >= 0
        p = (raw >> K_BITS) if K_BITS > 0 else raw
        w = tl.load(weights_psum_ptr + p, mask=valid_p, other=0.0).to(tl.float32)
        base = p * hidden
        acc0 += w * tl.load(d2_psum_ptr + base + c0, mask=valid_p, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc1 += w * tl.load(d2_psum_ptr + base + c1, mask=valid_p & in1, other=0.0, eviction_policy="evict_first").to(tl.float32)
    ob = t * hidden
    tl.store(out_ptr + ob + c0, acc0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + ob + c1, acc1.to(out_ptr.dtype.element_ty), mask=in1)


@triton.jit(do_not_specialize=["num_tokens"])
def _weighted_unpermute_psum_bwd_dw_direct_kernel(
    grad_out_ptr,
    d2_psum_ptr,
    psum_packed_inv_ptr,
    d_weights_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_BITS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    """Direct ``d_weights[t, orig_k] = dot(grad_out[t], d2_psum[p])`` without intermediate sort/gather buffers."""
    t = tl.program_id(0).to(tl.int64)
    k_idx = tl.arange(0, K_PAD)
    in_k = k_idx < TOP_K
    slot_base = t * TOP_K
    raw = tl.load(psum_packed_inv_ptr + slot_base + k_idx, mask=in_k, other=-1).to(tl.int64)
    valid_k = in_k & (raw >= 0)
    p_vec = raw >> K_BITS
    orig_k = raw & ((1 << K_BITS) - 1)
    p_safe = tl.where(valid_k, p_vec, 0)
    acc = tl.zeros((K_PAD, BLOCK_H), dtype=tl.float32)

    for start in range(0, hidden, BLOCK_H):
        h_offs = start + tl.arange(0, BLOCK_H)
        in_h = h_offs < hidden
        g = tl.load(grad_out_ptr + t * hidden + h_offs, mask=in_h, other=0.0).to(tl.float32)
        x = tl.load(
            d2_psum_ptr + p_safe[:, None] * hidden + h_offs[None, :],
            mask=valid_k[:, None] & in_h[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += g[None, :] * x
    dots = tl.sum(acc, axis=1)
    dots_out = (
        dots.to(tl.bfloat16).to(d_weights_ptr.dtype.element_ty)
        if ROUND_BF16
        else dots.to(d_weights_ptr.dtype.element_ty)
    )
    if tl.sum(valid_k.to(tl.int32), axis=0) < TOP_K:
        tl.store(
            d_weights_ptr + slot_base + k_idx, tl.zeros((K_PAD,), dtype=d_weights_ptr.dtype.element_ty), mask=in_k
        )
    tl.store(d_weights_ptr + slot_base + orig_k, dots_out, mask=valid_k)


@triton.jit(do_not_specialize=["num_tokens", "n_sorted"])
def _weighted_unpermute_psum_bwd_dw_kernel(
    grad_out_ptr,
    d2_psum_ptr,
    inv_map_ptr,
    psum_inv_ptr,
    d_sorted_weights_ptr,
    num_tokens,
    n_sorted,
    hidden,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact fp32 router-weight gradient ``d_sorted_weights[inv_map[t, k]] = dot(grad_out[t], d2_psum[p_k])``."""
    t = tl.program_id(0).to(tl.int64)
    k_idx = tl.arange(0, K_PAD)
    in_k = k_idx < TOP_K
    slot_base = t * TOP_K
    s_vec = tl.load(inv_map_ptr + slot_base + k_idx, mask=in_k, other=-1).to(tl.int64)
    p_vec = tl.load(psum_inv_ptr + slot_base + k_idx, mask=in_k, other=-1).to(tl.int64)
    valid_k = in_k & (p_vec >= 0) & (s_vec >= 0) & (s_vec < n_sorted)
    p_safe = tl.where(valid_k, p_vec, 0)
    acc = tl.zeros((K_PAD, BLOCK_H), dtype=tl.float32)

    for start in range(0, hidden, BLOCK_H):
        h_offs = start + tl.arange(0, BLOCK_H)
        in_h = h_offs < hidden
        g = tl.load(grad_out_ptr + t * hidden + h_offs, mask=in_h, other=0.0).to(tl.float32)
        x = tl.load(
            d2_psum_ptr + p_safe[:, None] * hidden + h_offs[None, :],
            mask=valid_k[:, None] & in_h[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += g[None, :] * x
    dots = tl.sum(acc, axis=1)
    tl.store(d_sorted_weights_ptr + s_vec, dots.to(d_sorted_weights_ptr.dtype.element_ty), mask=valid_k)


@triton.jit(do_not_specialize=["m_cap"])
def _weighted_gather_cast_fp8_psum_kernel(
    grad_out_ptr,
    src_tok_psum_ptr,
    weights_psum_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    m_cap,
    hidden,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Fused ``grad_expert = grad_out[tok] * weight`` + 1x128 UE8M0 FP8 cast in PSUM layout (zero BF16 buffer)."""
    r = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    c_blk = tl.program_id(1)
    c = c_blk * TILE + tl.arange(0, TILE)
    in_r = r < m_cap
    tok = tl.load(src_tok_psum_ptr + r, mask=in_r, other=-1).to(tl.int64)
    valid_r = in_r & (tok >= 0)
    if tl.sum(valid_r.to(tl.int32), axis=0) == 0:
        return
    w = tl.load(weights_psum_ptr + r, mask=valid_r, other=0.0)
    g = tl.load(grad_out_ptr + tok[:, None] * hidden + c[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)
    y = g * w[:, None]
    scale, inv = _ue8m0_scale(tl.max(tl.abs(y), axis=1), FLOOR, FMAX)
    q = mul_rn(y, inv[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + r[:, None] * hidden + c[None, :], q, mask=in_r[:, None])
    tl.store(out_sf_ptr + r * tl.num_programs(1) + c_blk, scale, mask=in_r)


@triton.jit(do_not_specialize=["num_tokens"])
def _reduce_topk_psum_kernel(
    d_tok_psum_ptr,
    psum_inv_ptr,
    d_tokens_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_BITS: tl.constexpr = 0,
):
    """Coalesced fp32 sum across ``TOP_K`` PSUM slots per token -> deterministic zero-atomic ``d_tokens``."""
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_h = h_offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    slot_base = t * TOP_K
    for k in tl.static_range(TOP_K):
        raw = tl.load(psum_inv_ptr + slot_base + k).to(tl.int64)
        valid = (raw >= 0) & in_h
        p = (raw >> K_BITS) if K_BITS > 0 else raw
        acc += tl.load(d_tok_psum_ptr + p * hidden + h_offs, mask=valid, other=0.0).to(tl.float32)
    tl.store(d_tokens_ptr + t * hidden + h_offs, acc.to(d_tokens_ptr.dtype.element_ty), mask=in_h)


@triton.jit(do_not_specialize=["num_tokens"])
def _reduce_topk_psum_split_kernel(
    d_tok_psum_ptr,
    psum_inv_ptr,
    d_tokens_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    K_BITS: tl.constexpr = 0,
    DENSE_FULL: tl.constexpr = False,
):
    """Zero-waste split-vector top-k PSUM reduction (``2048 + 256`` for ``H=2304``), reading routing indices once."""
    t = tl.program_id(0) if DENSE_FULL else tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = tl.full((BLOCK_HI,), True, tl.int1) if DENSE_FULL else c1 < hidden
    acc0 = tl.zeros([BLOCK_LO], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_HI], dtype=tl.float32)
    slot_base = t * TOP_K
    for k in tl.static_range(TOP_K):
        raw = tl.load(psum_inv_ptr + slot_base + k)
        if not DENSE_FULL:
            raw = raw.to(tl.int64)
        valid_p = True if DENSE_FULL else raw >= 0
        p = (raw >> K_BITS) if K_BITS > 0 else raw
        base = p * hidden
        acc0 += tl.load(d_tok_psum_ptr + base + c0, mask=valid_p, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc1 += tl.load(d_tok_psum_ptr + base + c1, mask=valid_p & in1, other=0.0, eviction_policy="evict_first").to(tl.float32)
    ob = t * hidden
    tl.store(d_tokens_ptr + ob + c0, acc0.to(d_tokens_ptr.dtype.element_ty))
    tl.store(d_tokens_ptr + ob + c1, acc1.to(d_tokens_ptr.dtype.element_ty), mask=in1)


def build_direct_psum_routing_gpu(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    *,
    round_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Fused counting-sort + PSUM layout in 3 Triton kernels + 1 ``int32`` fill (no intermediate ``sorted_*``/``inv_map``)."""
    n_rows, top_k = experts.shape
    device = experts.device
    n_sorted = n_rows * top_k
    max_pad = min(num_experts, n_sorted) * (_PSUM_ALIGN - 1)
    m_cap = max(_PSUM_ALIGN, ((n_sorted + max_pad + _PSUM_ALIGN - 1) // _PSUM_ALIGN) * _PSUM_ALIGN)

    k_pad = max(1, triton.next_power_of_2(top_k))
    rows = _BLOCK_SLOTS // k_pad
    e_pad = triton.next_power_of_2(num_experts)
    n_blocks = triton.cdiv(n_rows, rows)
    experts_c = experts.contiguous()
    weights_c = weights.contiguous()

    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    psum_ends = torch.empty((num_experts,), dtype=torch.int32, device=device)
    src_tok_psum = torch.full((m_cap,), -1, dtype=torch.int32, device=device)
    weights_psum = torch.empty((m_cap,), dtype=torch.float32, device=device)
    psum_packed_inv = torch.empty((n_rows, top_k), dtype=torch.int32, device=device)

    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
    _histogram_kernel[(n_blocks,)](experts_c, hist, n_rows, num_experts, **block)
    _psum_scan_kernel[(1,)](
        hist,
        psum_ends,
        shift,
        n_blocks,
        num_experts,
        E_PAD=e_pad,
        CHUNK=max(1, _SCAN_TILE // e_pad),
        ALIGN=_PSUM_ALIGN,
    )
    _psum_place_kernel[(n_blocks,)](
        experts_c,
        weights_c,
        shift,
        src_tok_psum,
        weights_psum,
        psum_packed_inv,
        src_tok_psum,
        src_tok_psum,
        n_rows,
        num_experts,
        m_cap,
        LANE_BITS=_LANE_BITS,
        K_BITS=_DIRECT_K_BITS,
        ROUND_BF16=round_bf16,
        WRITE_SRC_EXP=False,
        WRITE_SRC_SLOT=False,
        **block,
    )
    return psum_ends, src_tok_psum, weights_psum, psum_packed_inv, m_cap


def _build_direct_ragged_routing_impl(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    *,
    round_bf16: bool = True,
    with_src_exp: bool = False,
    with_src_slot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor | None, torch.Tensor | None]:
    """Fused zero-sync ``ALIGN=1`` counting-sort returning ``(offs, src_tok, weights_sorted, packed_inv, m_cap, src_exp, src_slot)``."""
    n_rows, top_k = experts.shape
    device = experts.device
    m_cap = max(1, n_rows * top_k)

    k_pad = max(1, triton.next_power_of_2(top_k))
    # More independent CTAs for short prompts, without expanding the single-CTA scan at long lengths.
    rows = (256 if n_rows * k_pad <= 32768 else _BLOCK_SLOTS) // k_pad
    e_pad = triton.next_power_of_2(num_experts)
    n_blocks = triton.cdiv(n_rows, rows)
    experts_c = experts.contiguous()
    weights_c = weights.contiguous()

    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    offs = torch.empty((num_experts,), dtype=torch.int32, device=device)
    # ALIGN=1 EP=1 ragged routing overwrites every slot 0..n_rows*top_k-1 inside _psum_place_kernel when n_rows > 0.
    if n_rows > 0:
        src_tok = torch.empty((m_cap,), dtype=torch.int32, device=device)
        weights_sorted = torch.empty((m_cap,), dtype=torch.float32, device=device)
        src_exp = torch.empty((m_cap,), dtype=torch.int16, device=device) if with_src_exp else None
        src_slot = torch.empty((m_cap,), dtype=torch.int32, device=device) if with_src_slot else None
    else:
        src_tok = torch.full((m_cap,), -1, dtype=torch.int32, device=device)
        weights_sorted = torch.zeros((m_cap,), dtype=torch.float32, device=device)
        src_exp = torch.zeros((m_cap,), dtype=torch.int16, device=device) if with_src_exp else None
        src_slot = torch.full((m_cap,), -1, dtype=torch.int32, device=device) if with_src_slot else None
    packed_inv = torch.empty((n_rows, top_k), dtype=torch.int32, device=device)

    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
    _histogram_kernel[(n_blocks,)](experts_c, hist, n_rows, num_experts, **block)
    _psum_scan_kernel[(1,)](
        hist,
        offs,
        shift,
        n_blocks,
        num_experts,
        E_PAD=e_pad,
        CHUNK=max(1, _SCAN_TILE // e_pad),
        ALIGN=1,
    )
    _psum_place_kernel[(n_blocks,)](
        experts_c,
        weights_c,
        shift,
        src_tok,
        weights_sorted,
        packed_inv,
        src_exp if src_exp is not None else src_tok,
        src_slot if src_slot is not None else src_tok,
        n_rows,
        num_experts,
        m_cap,
        LANE_BITS=(rows * k_pad - 1).bit_length(),
        K_BITS=_DIRECT_K_BITS,
        ROUND_BF16=round_bf16,
        WRITE_SRC_EXP=with_src_exp,
        WRITE_SRC_SLOT=with_src_slot,
        **block,
    )
    return offs, src_tok, weights_sorted, packed_inv, m_cap, src_exp, src_slot


def build_direct_ragged_routing_gpu(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    *,
    round_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Fused zero-sync ``ALIGN=1`` counting-sort returning ``(offs, src_tok, weights_sorted, packed_inv, m_cap)``."""
    offs, src_tok, weights_sorted, packed_inv, m_cap, _, _ = _build_direct_ragged_routing_impl(
        experts, weights, num_experts, round_bf16=round_bf16, with_src_exp=False, with_src_slot=False
    )
    return offs, src_tok, weights_sorted, packed_inv, m_cap


def build_psum_layout_gpu(
    offs: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    inv_map: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Zero-sync GPU PSUM layout: returns ``(psum_ends, src_tok_psum, weights_psum, psum_inv_map, m_cap)``."""
    device = offs.device
    n_sorted = int(sorted_token_idx.shape[0])
    max_pad = min(num_experts, n_sorted) * (_PSUM_ALIGN - 1)
    m_cap = max(_PSUM_ALIGN, ((n_sorted + max_pad + _PSUM_ALIGN - 1) // _PSUM_ALIGN) * _PSUM_ALIGN)

    psum_ends = torch.empty((num_experts,), dtype=torch.int32, device=device)
    shifts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    e_pad = max(16, triton.next_power_of_2(num_experts))
    _build_psum_meta_kernel[(1,)](offs, psum_ends, shifts, num_experts, E_PAD=e_pad, ALIGN=_PSUM_ALIGN, num_warps=4)

    src_tok_psum = torch.full((m_cap,), -1, dtype=torch.int32, device=device)
    weights_psum = torch.zeros((m_cap,), dtype=torch.float32, device=device)
    if n_sorted > 0:
        _scatter_psum_src_kernel[(triton.cdiv(n_sorted, _BLOCK_SCATTER),)](
            sorted_token_idx,
            sorted_expert_ids,
            sorted_weights,
            shifts,
            src_tok_psum,
            weights_psum,
            n_sorted,
            BLOCK=_BLOCK_SCATTER,
        )

    flat_inv = inv_map.reshape(-1).contiguous()
    n_slots = flat_inv.numel()
    psum_inv_map = torch.empty((n_slots,), dtype=torch.int32, device=device)
    if n_slots > 0:
        _map_inv_to_psum_kernel[(triton.cdiv(n_slots, _BLOCK_SCATTER),)](
            flat_inv,
            sorted_expert_ids.contiguous(),
            shifts,
            psum_inv_map,
            n_slots,
            n_sorted,
            BLOCK=_BLOCK_SCATTER,
        )
    return psum_ends, src_tok_psum, weights_psum, psum_inv_map.view(inv_map.shape), m_cap


def _offs_to_slice_sizes(offs: torch.Tensor) -> torch.Tensor:
    offs_i32 = offs.to(torch.int32)
    return torch.diff(offs_i32, prepend=offs_i32.new_zeros(1))


class _TritonFrozenGatherGroupedMM(Function):
    """``out = tokens[gather_indx] @ W_e`` for frozen ``W`` via SM100 TMA ``triton_kernels.matmul``."""

    @staticmethod
    def forward(ctx, tokens, weight, ragged_meta, gather_indx, scatter_slot_idx, top_k: int):
        pc = _triton_precision_config()
        out = _triton_matmul(
            tokens.contiguous(),
            weight,
            None,
            a_ragged_metadata=ragged_meta,
            gather_indx=gather_indx,
            precision_config=pc,
        )
        ctx.ragged_meta = ragged_meta
        ctx.top_k = top_k
        ctx.num_tokens = tokens.shape[0]
        ctx.save_for_backward(weight, scatter_slot_idx)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        weight, scatter_slot_idx = ctx.saved_tensors
        pc = _triton_precision_config()
        d_scattered = _triton_matmul(
            grad_output.contiguous(),
            weight.transpose(-2, -1),
            None,
            a_ragged_metadata=ctx.ragged_meta,
            scatter_indx=scatter_slot_idx,
            precision_config=pc,
        )
        d_tokens = reduce_topk_rows(d_scattered, ctx.num_tokens, ctx.top_k)
        return d_tokens, None, None, None, None, None


class _TritonFrozenGroupedMM(Function):
    """``out = x @ W_e`` for frozen ``W`` via SM100 persistent TMA ``triton_kernels.matmul`` (no wgrad)."""

    @staticmethod
    def forward(ctx, x, weight, ragged_meta):
        pc = _triton_precision_config()
        out = _triton_matmul(x.contiguous(), weight, None, a_ragged_metadata=ragged_meta, precision_config=pc)
        ctx.ragged_meta = ragged_meta
        ctx.save_for_backward(weight)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (weight,) = ctx.saved_tensors
        pc = _triton_precision_config()
        grad_x = _triton_matmul(
            grad_output.contiguous(),
            weight.transpose(-2, -1),
            None,
            a_ragged_metadata=ctx.ragged_meta,
            precision_config=pc,
        )
        return grad_x, None, None


def _pack_frozen_fp8_weight_with_sf(
    w: torch.Tensor,
) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Quantize frozen ``[E, K, N]`` BF16 weight to 128x128 FP8, pre-pack TMA-aligned UE8M0 SFs, and keep raw ``sf``."""
    deep_gemm, _ = _deep_gemm()
    data, sf = cast_weight_blocks_to_fp8(w)
    num_experts, k, n = data.shape
    sfb_fwd = deep_gemm.transform_sf_into_required_layout(
        sf.transpose(1, 2).contiguous(), n, k, (1, 128, 128), num_experts, False, False
    )
    sfb_bwd = deep_gemm.transform_sf_into_required_layout(sf, k, n, (1, 128, 128), num_experts, False, False)
    return ((data.transpose(1, 2), sfb_fwd), (data, sfb_bwd)), sf


def _pack_frozen_fp8_weight(
    w: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Quantize frozen ``[E, K, N]`` BF16 weight to 128x128 FP8 and pre-pack SM100 TMA-aligned UE8M0 SFs once."""
    packed, _ = _pack_frozen_fp8_weight_with_sf(w)
    return packed


@triton.jit
def _fp8_transpose_3d_kernel(src_ptr, dst_ptr, R, C, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, FULL: tl.constexpr = False):
    """Coalesced 1-byte 3D matrix transpose ``[E, R, C] -> [E, C, R]`` via ``uint8`` view (~4 TB/s on H200)."""
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    e = tl.program_id(2) if FULL else tl.program_id(2).to(tl.int64)
    r = pr * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    base = e * R * C
    if FULL:
        tile = tl.load(src_ptr + base + r[:, None] * C + c[None, :])
        tl.store(dst_ptr + base + c[:, None] * R + r[None, :], tl.trans(tile))
        return
    in_mask = (r[:, None] < R) & (c[None, :] < C)
    tile = tl.load(src_ptr + base + r[:, None].to(tl.int64) * C + c[None, :].to(tl.int64), mask=in_mask, other=0)
    out_mask = (c[:, None] < C) & (r[None, :] < R)
    tl.store(dst_ptr + base + c[:, None].to(tl.int64) * R + r[None, :].to(tl.int64), tl.trans(tile), mask=out_mask)


def _fp8_transpose_3d(w_fp8: torch.Tensor) -> torch.Tensor:
    """Transpose contiguous 3D FP8 tensor ``[E, R, C]`` -> contiguous ``[E, C, R]`` at peak HBM bandwidth."""
    src = w_fp8.contiguous()
    e, r, c = src.shape
    dst_u8 = torch.empty((e, c, r), dtype=torch.uint8, device=src.device)
    if e > 0 and r > 0 and c > 0:
        if (
            src.element_size() == 1 and e <= 65535 and r // 128 <= 65535 and r % 128 == 0 and c % 128 == 0
            and prepost.launch("moe_transpose", e, (src, dst_u8), r, c)
        ):
            return dst_u8.view(src.dtype)
        grid = (triton.cdiv(r, 128), triton.cdiv(c, 64), e)
        _fp8_transpose_3d_kernel[grid](
            src.view(torch.uint8), dst_u8, r, c, BLOCK_R=128, BLOCK_C=64,
            FULL=r % 128 == 0 and c % 64 == 0 and src.numel() < 2**31, num_warps=8,
        )
    return dst_u8.view(src.dtype)


def _get_fp8_ones_scale(num_experts: int, cols: int, device: torch.device) -> torch.Tensor:
    """Cached ``[E, cols]`` all-ones float32 scale buffer for scale-folded 1-copy ``torch._scaled_grouped_mm``."""
    key = (num_experts, cols, device)
    cached = _fp8_ones_scale_cache.get(key)
    if cached is not None:
        return cached
    ones = torch.ones((num_experts, cols), dtype=torch.float32, device=device)
    if not torch.cuda.is_current_stream_capturing():
        _fp8_ones_scale_cache[key] = ones
    return ones


def _pack_scaled_fp8_frozen_weight_with_sf(
    w: torch.Tensor,
    *,
    compact_bwd: bool = False,
) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None], torch.Tensor]:
    """Quantize frozen ``[E, K, N]`` BF16 weight to col-major channelwise FP8 operands for ``torch._scaled_grouped_mm``."""
    num_experts, k, n = w.shape
    step = max(1, (256 << 20) // max(1, 4 * k * n))
    w_enk_fp8 = torch.empty((num_experts, n, k), dtype=torch.float8_e4m3fn, device=w.device)
    sf_fwd = torch.empty((num_experts, n), dtype=torch.float32, device=w.device)
    w_ekn_fp8 = None if compact_bwd else torch.empty((num_experts, k, n), dtype=torch.float8_e4m3fn, device=w.device)
    sf_bwd = None if compact_bwd else torch.empty((num_experts, k), dtype=torch.float32, device=w.device)

    for start in range(0, num_experts, step):
        stop = min(num_experts, start + step)
        chunk_f = w[start:stop].to(torch.float32)
        chunk_t = chunk_f.transpose(-2, -1)
        s_fwd = chunk_t.abs().amax(dim=2).clamp(min=REFERENCE_AMAX_FLOOR) / E4M3_MAX
        sf_fwd[start:stop] = s_fwd
        w_enk_fp8[start:stop] = (chunk_t / s_fwd.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)

        if w_ekn_fp8 is not None and sf_bwd is not None:
            s_bwd = chunk_f.abs().amax(dim=2).clamp(min=REFERENCE_AMAX_FLOOR) / E4M3_MAX
            sf_bwd[start:stop] = s_bwd
            w_ekn_fp8[start:stop] = (chunk_f / s_bwd.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        del chunk_f, chunk_t

    if w_ekn_fp8 is None or sf_bwd is None:
        return ((w_enk_fp8.transpose(-2, -1), sf_fwd), None), sf_fwd
    return ((w_enk_fp8.transpose(-2, -1), sf_fwd), (w_ekn_fp8.transpose(-2, -1), sf_bwd)), sf_bwd


def _pack_scaled_fp8_frozen_weight(
    w: torch.Tensor,
    *,
    compact_bwd: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
    packed, _ = _pack_scaled_fp8_frozen_weight_with_sf(w, compact_bwd=compact_bwd)
    return packed


def compact_sm100_frozen_fp8_bwd_weights(
    text_model: nn.Module, *, outer_only: bool = False, max_layers: int | None = None
) -> int:
    """Drop duplicated backward FP8 weight banks on SM90 ``scaled_fp8`` layers (+18.8 GiB full, +9.4 GiB outer-only).

    When ``outer_only=True``, compacts only non-looped outer layers (25% of dynamic calls) while keeping looped core
    layers in fast 2-copy layout. ``max_layers`` limits newly compacted layers in this call, not layers already compacted.
    """
    if max_layers is not None and max_layers < 0:
        raise ValueError("max_layers must be nonnegative")
    if not env_flag("HALO_SM90_COMPACT_FP8_BWD", True):
        return 0
    layers = getattr(text_model, "layers", None)
    if layers is None:
        return 0
    cfg = getattr(text_model, "config", None)
    loop_start = int(getattr(cfg, "loop_layer_index_start", 0)) if outer_only else -1
    loop_end = int(getattr(cfg, "loop_layer_index_end", 0)) if outer_only else -1
    compacted = 0
    for layer_idx, layer in enumerate(layers):
        if max_layers is not None and compacted >= max_layers:
            break
        if outer_only and loop_start <= layer_idx < loop_end:
            continue
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        did = False
        for fp8_attr, sf_attr in (("_sm100_fp8_w1", "_sm100_fp8_w1_sf"), ("_sm100_fp8_w2", "_sm100_fp8_w2_sf")):
            packed = getattr(mlp, fp8_attr, None)
            if (
                packed is not None
                and len(packed) == 2
                and packed[1] is not None
                and len(packed[0]) == 2
                and isinstance(packed[0][0], torch.Tensor)
                and isinstance(packed[0][1], torch.Tensor)
                and packed[0][1].ndim == 2
            ):
                fwd_mat, sf_fwd = packed[0]
                setattr(mlp, fp8_attr, ((fwd_mat, sf_fwd), None))
                setattr(mlp, sf_attr, sf_fwd)
                _get_fp8_ones_scale(fwd_mat.shape[0], fwd_mat.shape[1], fwd_mat.device)
                did = True
        if did:
            compacted += 1
    if compacted > 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return compacted


def dequantize_sm100_fp8_weight(data: torch.Tensor, sf: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Reconstruct ``[E, K, N]`` BF16/FP16 weight from 128x128 block-quantized or channelwise FP8 ``data`` and ``sf``."""
    if sf.ndim == 2:
        return (data.to(torch.float32) * sf.unsqueeze(-1)).to(dtype)
    num_experts, k, n = data.shape
    return (
        (data.to(torch.float32).view(num_experts, k // TILE, TILE, n // TILE, TILE) * sf[:, :, None, :, None])
        .reshape(num_experts, k, n)
        .to(dtype)
    )


def restore_sm100_frozen_bf16_weights(mlp: nn.Module) -> bool:
    """Restore BF16 storage on ``gate_up_proj``/``down_proj`` from cached FP8 banks if storage was released."""
    restored = False
    for attr, fp8_attr, sf_attr in (
        ("gate_up_proj", "_sm100_fp8_w1", "_sm100_fp8_w1_sf"),
        ("down_proj", "_sm100_fp8_w2", "_sm100_fp8_w2_sf"),
    ):
        w = getattr(mlp, attr, None)
        if not isinstance(w, torch.Tensor) or w.untyped_storage().size() != 0:
            continue
        packed = getattr(mlp, fp8_attr, None)
        sf = getattr(mlp, sf_attr, None)
        if packed is None or sf is None:
            continue
        if packed[0][0].dtype == torch.uint8:
            deq = restore_mxfp4_bank(*packed[0], w.dtype)
        elif packed[1] is None:
            deq = (packed[0][0].to(torch.float32) * packed[0][1].unsqueeze(1)).to(w.dtype).contiguous()
        else:
            data_ekn = packed[1][0].transpose(-2, -1) if sf.ndim == 2 else packed[1][0]
            deq = dequantize_sm100_fp8_weight(data_ekn, sf, w.dtype).contiguous()
        w.data.untyped_storage().resize_(deq.untyped_storage().nbytes())
        w.data.copy_(deq)
        restored = True
    return restored


def _restore_bf16_state_dict_pre_hook(module: nn.Module, prefix: str, keep_vars: bool) -> None:
    restore_sm100_frozen_bf16_weights(module)


def _get_cached_fp8_frozen_weight(
    w: torch.Tensor,
    *,
    backend: str = "deepgemm_fp8",
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
    key = (backend, id(w))
    ver = w._version
    hit = _fp8_frozen_cache.get(key)
    if hit is not None:
        ref, cached_ver, op = hit
        if ref() is w and cached_ver == ver:
            return op
    if w.untyped_storage().size() == 0:
        raise RuntimeError("Frozen bank format changed after storage release; reload weights before switching to/from W4")
    if backend == "sm90_w4":
        op = (pack_mxfp4_bank(w), None)
    else:
        op = _pack_scaled_fp8_frozen_weight(w) if backend == "scaled_fp8" else _pack_frozen_fp8_weight(w)
    _fp8_frozen_cache[key] = (weakref.ref(w), ver, op)
    return op


def prepare_sm100_frozen_fp8_weights(
    text_model: nn.Module,
    *,
    world_size: int = 1,
    compact_bwd: bool = False,
) -> int:
    """Quantize frozen Inkling-2 MoE BF16 weights once into SM100/SM90 FP8 banks and release redundant BF16 storage."""
    if sm100_frozen_moe_mode() not in ("deepgemm_fp8", *_RAGGED_MODES) or world_size > 1:
        return 0
    layers = getattr(text_model, "layers", None)
    if layers is None:
        return 0
    drop_bf16 = env_flag("HALO_SM100_FROZEN_MOE_DROP_BF16", True)
    converted = 0
    for layer in layers:
        if hasattr(layer, "_fsdp_state"):
            return converted
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "ep_size", 1) > 1 or getattr(mlp, "has_frozen_banks", False):
            continue
        if getattr(mlp, "_expert_adapters_enabled", False) and getattr(mlp, "_expert_lora_attrs", ()):
            continue
        lowp = getattr(mlp, "_lowp", None)
        if lowp is not None and getattr(lowp, "enabled", False):
            continue
        if getattr(mlp, "_sm100_fp8_w1", None) is not None and getattr(mlp, "_sm100_fp8_w2", None) is not None:
            continue
        w1 = getattr(mlp, "gate_up_proj", None)
        w2 = getattr(mlp, "down_proj", None)
        if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
            continue
        if (
            not (w1.is_cuda and w2.is_cuda)
            or w1.dtype != torch.bfloat16
            or w2.dtype != torch.bfloat16
            or w1.requires_grad
            or w2.requires_grad
            or w1.untyped_storage().size() == 0
            or w2.untyped_storage().size() == 0
        ):
            continue
        backend = _resolve_frozen_moe_backend(w1.device, w1, w2)
        if backend not in ("deepgemm_fp8", *_RAGGED_MODES):
            continue
        if backend == "sm90_w4":
            bank1, bank2 = pack_mxfp4_bank(w1), pack_mxfp4_bank(w2)
            mlp._sm100_fp8_w1, mlp._sm100_fp8_w1_sf = (bank1, None), bank1[1]
            mlp._sm100_fp8_w2, mlp._sm100_fp8_w2_sf = (bank2, None), bank2[1]
        elif backend in _RAGGED_MODES:
            use_compact = compact_bwd and env_flag("HALO_SM90_COMPACT_FP8_BWD", True)
            mlp._sm100_fp8_w1, mlp._sm100_fp8_w1_sf = _pack_scaled_fp8_frozen_weight_with_sf(
                w1, compact_bwd=use_compact
            )
            mlp._sm100_fp8_w2, mlp._sm100_fp8_w2_sf = _pack_scaled_fp8_frozen_weight_with_sf(
                w2, compact_bwd=use_compact
            )
            if use_compact and backend == "scaled_fp8":
                _get_fp8_ones_scale(w1.shape[0], w1.shape[1], w1.device)
                _get_fp8_ones_scale(w2.shape[0], w2.shape[1], w2.device)
        else:
            mlp._sm100_fp8_w1, mlp._sm100_fp8_w1_sf = _pack_frozen_fp8_weight_with_sf(w1)
            mlp._sm100_fp8_w2, mlp._sm100_fp8_w2_sf = _pack_frozen_fp8_weight_with_sf(w2)
        if not getattr(mlp, "_sm100_fp8_state_dict_hook_registered", False):
            mlp.register_state_dict_pre_hook(_restore_bf16_state_dict_pre_hook)
            mlp._sm100_fp8_state_dict_hook_registered = True
        if drop_bf16:
            w1.data.untyped_storage().resize_(0)
            w2.data.untyped_storage().resize_(0)
        converted += 1
    if converted > 0:
        torch.cuda.empty_cache()
    return converted


def _gather_cast_fp8_psum_fwd(
    tokens_bf16: torch.Tensor,
    src_tok_psum: torch.Tensor,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 4-warp ``tokens_bf16[src_tok_psum]`` gather + 1x128 UE8M0 FP8 cast skipping empty PSUM padding tiles."""
    tokens_c = tokens_bf16.contiguous()
    m_cap = int(src_tok_psum.numel())
    if hidden % TILE != 0:
        return cast_rows_to_fp8(tokens_c, src_tok_psum, hidden)
    out_fp8 = tokens_c.new_empty((m_cap, hidden), dtype=torch.float8_e4m3fn)
    out_sf = tokens_c.new_empty((m_cap, hidden // TILE), dtype=torch.float32)
    grid = (triton.cdiv(m_cap, _PSUM_GLU_ROWS), hidden // TILE)
    _gather_cast_fp8_psum_fwd_kernel[grid](
        tokens_c,
        src_tok_psum,
        out_fp8,
        out_sf,
        m_cap,
        hidden,
        ROWS=_PSUM_GLU_ROWS,
        TILE=TILE,
        FLOOR=REFERENCE_AMAX_FLOOR,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return out_fp8, out_sf


def _fused_softcapped_glu_cast_fp8_psum(
    d1_psum: torch.Tensor,
    src_tok_psum: torch.Tensor,
    glu_combine: GluCombine,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_cap, two_inter = d1_psum.shape
    inter = two_inter // 2
    out_fp8 = d1_psum.new_empty((m_cap, inter), dtype=torch.float8_e4m3fn)
    out_sf = d1_psum.new_empty((m_cap, inter // TILE), dtype=torch.float32)
    gate_cap = float(glu_combine.gate_softcap)
    up_cap = float(glu_combine.up_softcap)
    grid = (triton.cdiv(m_cap, _PSUM_GLU_ROWS), inter // TILE)
    _softcapped_glu_cast_fp8_psum_kernel[grid](
        d1_psum,
        src_tok_psum,
        out_fp8,
        out_sf,
        m_cap,
        inter,
        gate_cap,
        1.0 / gate_cap,
        up_cap,
        1.0 / up_cap,
        ROWS=_PSUM_GLU_ROWS,
        TILE=TILE,
        FLOOR=REFERENCE_AMAX_FLOOR,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return out_fp8, out_sf


def _fused_softcapped_glu_bwd_cast_fp8_psum(
    d1_psum: torch.Tensor,
    d_glu_psum: torch.Tensor,
    src_tok_psum: torch.Tensor,
    glu_combine: GluCombine,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_cap, two_inter = d1_psum.shape
    inter = two_inter // 2
    out_fp8 = d1_psum.new_empty((m_cap, two_inter), dtype=torch.float8_e4m3fn)
    out_sf = d1_psum.new_empty((m_cap, two_inter // TILE), dtype=torch.float32)
    gate_cap = float(glu_combine.gate_softcap)
    up_cap = float(glu_combine.up_softcap)
    grid = (triton.cdiv(m_cap, _PSUM_GLU_ROWS), inter // TILE)
    _softcapped_glu_bwd_cast_fp8_psum_kernel[grid](
        d1_psum,
        d_glu_psum,
        src_tok_psum,
        out_fp8,
        out_sf,
        m_cap,
        inter,
        gate_cap,
        1.0 / gate_cap,
        up_cap,
        1.0 / up_cap,
        ROWS=_PSUM_GLU_ROWS,
        TILE=TILE,
        FLOOR=GRADIENT_AMAX_FLOOR,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return out_fp8, out_sf


def _weighted_unpermute_psum_fwd(
    d2_psum: torch.Tensor,
    weights_psum: torch.Tensor,
    psum_inv_map: torch.Tensor,
    *,
    k_bits: int = 0,
    dense_routes: bool = False,
) -> torch.Tensor:
    num_tokens, top_k = psum_inv_map.shape
    hidden = d2_psum.shape[1]
    out = d2_psum.new_empty((num_tokens, hidden))
    if num_tokens == 0:
        return out
    if dense_routes and prepost.reduce_topk(d2_psum, psum_inv_map, weights_psum, out, k_bits):
        return out
    if 2048 < hidden <= 4096:
        blk_hi = max(64, triton.next_power_of_2(hidden - 2048))
        _weighted_unpermute_psum_split_fwd_kernel[(num_tokens,)](
            d2_psum,
            weights_psum.contiguous(),
            psum_inv_map.contiguous(),
            out,
            num_tokens,
            hidden,
            TOP_K=top_k,
            BLOCK_LO=2048,
            BLOCK_HI=blk_hi,
            K_BITS=k_bits,
            DENSE_FULL=dense_routes and hidden == 2048 + blk_hi and d2_psum.numel() < 2**31,
            num_warps=4,
        )
        return out
    grid = (num_tokens, triton.cdiv(hidden, _PSUM_UNPERM_H))
    _weighted_unpermute_psum_fwd_kernel[grid](
        d2_psum,
        weights_psum.contiguous(),
        psum_inv_map.contiguous(),
        out,
        num_tokens,
        hidden,
        TOP_K=top_k,
        BLOCK_H=_PSUM_UNPERM_H,
        K_BITS=k_bits,
        num_warps=4,
    )
    return out


class _DeepGEMMPSUMDirectFrozenMoE(Function):
    """Single-rank zero-sync PSUM DeepGEMM FP8 frozen-expert MoE with direct PSUM routing and optional ``remat_w2``."""

    @staticmethod
    def forward(
        ctx,
        tokens_bf16: torch.Tensor,
        weights: torch.Tensor,
        experts: torch.Tensor,
        w1_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        w2_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        glu_combine: GluCombine,
        num_local_experts: int,
        remat_w2: bool,
    ) -> torch.Tensor:
        deep_gemm, _ = _deep_gemm()
        ensure_contiguous_alignment()
        w1_fwd, w1_bwd = w1_fp8
        w2_fwd, w2_bwd = w2_fp8
        hidden = tokens_bf16.shape[1]
        two_inter = w1_fwd[0].shape[1]
        num_tokens, top_k = experts.shape
        n_sorted = num_tokens * top_k
        expected_m = max(1, n_sorted // max(1, num_local_experts))

        psum_ends, src_tok_psum, weights_psum, psum_packed_inv, m_cap = build_direct_psum_routing_gpu(
            experts, weights, num_local_experts, round_bf16=True
        )

        a1_op = _gather_cast_fp8_psum_fwd(tokens_bf16, src_tok_psum, hidden)
        d1_psum = tokens_bf16.new_empty((m_cap, two_inter), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            a1_op,
            w1_fwd,
            d1_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=expected_m,
            what=f"frozen psum fp8 w1 fwd M={m_cap} N={two_inter} K={hidden}",
        )
        del a1_op

        a2_op = _fused_softcapped_glu_cast_fp8_psum(d1_psum, src_tok_psum, glu_combine)
        d2_psum = tokens_bf16.new_empty((m_cap, hidden), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            a2_op,
            w2_fwd,
            d2_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=expected_m,
            what=f"frozen psum fp8 w2 fwd M={m_cap} N={hidden} K={two_inter // 2}",
        )

        out = _weighted_unpermute_psum_fwd(d2_psum, weights_psum, psum_packed_inv, k_bits=_DIRECT_K_BITS)

        need_dw = bool(weights.requires_grad)
        use_remat_w2 = bool(remat_w2 and need_dw)
        if not need_dw:
            del a2_op, d2_psum
            ctx.save_for_backward(d1_psum, None, None, psum_ends, src_tok_psum, weights_psum, psum_packed_inv)
        elif use_remat_w2:
            a2_fp8, a2_sf = a2_op
            del a2_op, d2_psum
            ctx.save_for_backward(d1_psum, a2_fp8, a2_sf, psum_ends, src_tok_psum, weights_psum, psum_packed_inv)
        else:
            del a2_op
            ctx.save_for_backward(d1_psum, d2_psum, None, psum_ends, src_tok_psum, weights_psum, psum_packed_inv)

        ctx.remat_w2 = use_remat_w2
        ctx.w1_bwd = w1_bwd
        ctx.w2_fwd = w2_fwd if use_remat_w2 else None
        ctx.w2_bwd = w2_bwd
        ctx.glu_combine = glu_combine
        ctx.m_cap = m_cap
        ctx.expected_m = expected_m
        ctx.weights_dtype = weights.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dtok = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dtok or need_dw):
            return (None,) * 8

        d1_psum, saved_d2_or_a2, saved_a2_sf, psum_ends, src_tok_psum, weights_psum, psum_packed_inv = (
            ctx.saved_tensors
        )
        grad_c = grad_out.contiguous()
        num_tokens, top_k = psum_packed_inv.shape
        hidden = grad_c.shape[1]
        m_cap = ctx.m_cap
        deep_gemm, _ = _deep_gemm()

        d_weights = None
        if need_dw:
            if ctx.remat_w2:
                d2_psum = grad_c.new_empty((m_cap, hidden), dtype=torch.bfloat16)
                _launch(
                    deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
                    (saved_d2_or_a2, saved_a2_sf),
                    ctx.w2_fwd,
                    d2_psum,
                    psum_ends,
                    use_psum_layout=True,
                    ensure_zero_padding=False,
                    expected_m_for_psum_layout=ctx.expected_m,
                    what=f"frozen psum fp8 w2 remat M={m_cap} N={hidden}",
                )
            else:
                d2_psum = saved_d2_or_a2

            d_weights = grad_c.new_empty((num_tokens, top_k), dtype=ctx.weights_dtype)
            if num_tokens > 0:
                k_pad = max(1, triton.next_power_of_2(top_k))
                _weighted_unpermute_psum_bwd_dw_direct_kernel[(num_tokens,)](
                    grad_c,
                    d2_psum,
                    psum_packed_inv,
                    d_weights,
                    num_tokens,
                    hidden,
                    TOP_K=top_k,
                    K_PAD=k_pad,
                    BLOCK_H=_PSUM_DW_H,
                    K_BITS=_DIRECT_K_BITS,
                    ROUND_BF16=True,
                    num_warps=4,
                )
            del d2_psum

        if not need_dtok:
            return None, d_weights, None, None, None, None, None, None

        inter = d1_psum.shape[1] // 2
        grad_d2_fp8 = grad_c.new_empty((m_cap, hidden), dtype=torch.float8_e4m3fn)
        grad_d2_sf = grad_c.new_empty((m_cap, hidden // TILE), dtype=torch.float32)
        _weighted_gather_cast_fp8_psum_kernel[(triton.cdiv(m_cap, _PSUM_GLU_ROWS), hidden // TILE)](
            grad_c,
            src_tok_psum,
            weights_psum,
            grad_d2_fp8,
            grad_d2_sf,
            m_cap,
            hidden,
            ROWS=_PSUM_GLU_ROWS,
            TILE=TILE,
            FLOOR=GRADIENT_AMAX_FLOOR,
            FMAX=E4M3_MAX,
            num_warps=4,
        )

        d_glu_psum = grad_c.new_empty((m_cap, inter), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            (grad_d2_fp8, grad_d2_sf),
            ctx.w2_bwd,
            d_glu_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=ctx.expected_m,
            what=f"frozen psum fp8 w2 dgrad M={m_cap} N={inter} K={hidden}",
        )
        del grad_d2_fp8, grad_d2_sf

        d_gate_up_op = _fused_softcapped_glu_bwd_cast_fp8_psum(d1_psum, d_glu_psum, src_tok_psum, ctx.glu_combine)
        del d_glu_psum

        d_tok_psum = grad_c.new_empty((m_cap, hidden), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            d_gate_up_op,
            ctx.w1_bwd,
            d_tok_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=ctx.expected_m,
            what=f"frozen psum fp8 w1 dgrad M={m_cap} N={hidden} K={2 * inter}",
        )
        del d_gate_up_op

        d_tokens = grad_c.new_empty((num_tokens, hidden))
        if num_tokens > 0:
            _reduce_topk_psum_kernel[(num_tokens, triton.cdiv(hidden, _PSUM_UNPERM_H))](
                d_tok_psum,
                psum_packed_inv,
                d_tokens,
                num_tokens,
                hidden,
                TOP_K=top_k,
                BLOCK_H=_PSUM_UNPERM_H,
                K_BITS=_DIRECT_K_BITS,
                num_warps=4,
            )
        return d_tokens, d_weights, None, None, None, None, None, None


class _DeepGEMMPSUMFrozenMoE(Function):
    """Unified zero-sync PSUM DeepGEMM FP8 frozen-expert MoE (fused gather/GLU/unpermute-cast fwd & bwd)."""

    @staticmethod
    def forward(
        ctx,
        tokens_bf16: torch.Tensor,
        sorted_weights_bf16: torch.Tensor,
        inv_map: torch.Tensor,
        psum_ends: torch.Tensor,
        src_tok_psum: torch.Tensor,
        weights_psum: torch.Tensor,
        psum_inv_map: torch.Tensor,
        w1_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        w2_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        glu_combine: GluCombine,
        m_cap: int,
        expected_m: int,
    ) -> torch.Tensor:
        deep_gemm, _ = _deep_gemm()
        ensure_contiguous_alignment()
        w1_fwd, w1_bwd = w1_fp8
        w2_fwd, w2_bwd = w2_fp8
        hidden = tokens_bf16.shape[1]
        two_inter = w1_fwd[0].shape[1]

        # F1: Fused gather + 1x128 FP8 cast directly into PSUM slots (eliminates MoEGatherPermute & sorted_tokens).
        a1_op = _gather_cast_fp8_psum_fwd(tokens_bf16, src_tok_psum, hidden)

        # F2: DeepGEMM PSUM gate_up projection (NT on pre-packed SFB).
        d1_psum = tokens_bf16.new_empty((m_cap, two_inter), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            a1_op,
            w1_fwd,
            d1_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=expected_m,
            what=f"frozen psum fp8 w1 fwd M={m_cap} N={two_inter} K={hidden}",
        )
        del a1_op

        # F3: Fused softcapped SwiGLU + 1x128 FP8 cast directly over PSUM slots (zero BF16 glu_out).
        a2_op = _fused_softcapped_glu_cast_fp8_psum(d1_psum, src_tok_psum, glu_combine)

        # F4: DeepGEMM PSUM down projection (NT on pre-packed SFB).
        d2_psum = tokens_bf16.new_empty((m_cap, hidden), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            a2_op,
            w2_fwd,
            d2_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=expected_m,
            what=f"frozen psum fp8 w2 fwd M={m_cap} N={hidden} K={two_inter // 2}",
        )
        del a2_op

        # F5: Weighted unpermute reading directly from PSUM slots.
        out = _weighted_unpermute_psum_fwd(d2_psum, weights_psum, psum_inv_map)

        ctx.save_for_backward(d1_psum, d2_psum, inv_map, psum_ends, src_tok_psum, weights_psum, psum_inv_map)
        ctx.w1_bwd = w1_bwd
        ctx.w2_bwd = w2_bwd
        ctx.glu_combine = glu_combine
        ctx.m_cap = m_cap
        ctx.expected_m = expected_m
        ctx.n_sorted = int(sorted_weights_bf16.shape[0])
        ctx.weights_dtype = sorted_weights_bf16.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dtok = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dtok or need_dw):
            return (None,) * 12

        d1_psum, d2_psum, inv_map, psum_ends, src_tok_psum, weights_psum, psum_inv_map = ctx.saved_tensors
        grad_c = grad_out.contiguous()
        num_tokens, top_k = psum_inv_map.shape
        hidden = grad_c.shape[1]
        m_cap = ctx.m_cap
        n_sorted = ctx.n_sorted

        # B1a: Router-weight gradient d_sorted_weights[inv_map[t, k]] = dot(grad_out[t], d2_psum[p_k]).
        d_sorted_weights = None
        if need_dw:
            d_sorted_weights = grad_c.new_zeros((n_sorted,), dtype=ctx.weights_dtype)
            if num_tokens > 0 and n_sorted > 0:
                k_pad = max(1, triton.next_power_of_2(top_k))
                _weighted_unpermute_psum_bwd_dw_kernel[(num_tokens,)](
                    grad_c,
                    d2_psum,
                    inv_map.contiguous(),
                    psum_inv_map.contiguous(),
                    d_sorted_weights,
                    num_tokens,
                    n_sorted,
                    hidden,
                    TOP_K=top_k,
                    K_PAD=k_pad,
                    BLOCK_H=_PSUM_DW_H,
                    num_warps=4,
                )

        if not need_dtok:
            return None, d_sorted_weights, None, None, None, None, None, None, None, None, None, None

        deep_gemm, _ = _deep_gemm()
        inter = d1_psum.shape[1] // 2

        # B1b: Fused weighted gather + 1x128 FP8 cast of grad_expert into PSUM slots (zero BF16 grad_expert).
        grad_d2_fp8 = grad_c.new_empty((m_cap, hidden), dtype=torch.float8_e4m3fn)
        grad_d2_sf = grad_c.new_empty((m_cap, hidden // TILE), dtype=torch.float32)
        _weighted_gather_cast_fp8_psum_kernel[(triton.cdiv(m_cap, _PSUM_GLU_ROWS), hidden // TILE)](
            grad_c,
            src_tok_psum,
            weights_psum,
            grad_d2_fp8,
            grad_d2_sf,
            m_cap,
            hidden,
            ROWS=_PSUM_GLU_ROWS,
            TILE=TILE,
            FLOOR=GRADIENT_AMAX_FLOOR,
            FMAX=E4M3_MAX,
            num_warps=4,
        )

        # B2: DeepGEMM PSUM down dgrad (NT on pre-packed SFB).
        d_glu_psum = grad_c.new_empty((m_cap, inter), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            (grad_d2_fp8, grad_d2_sf),
            ctx.w2_bwd,
            d_glu_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=ctx.expected_m,
            what=f"frozen psum fp8 w2 dgrad M={m_cap} N={inter} K={hidden}",
        )
        del grad_d2_fp8, grad_d2_sf

        # B3: Fused softcapped SwiGLU backward + 1x128 FP8 cast (zero BF16 d_gate_up).
        d_gate_up_op = _fused_softcapped_glu_bwd_cast_fp8_psum(d1_psum, d_glu_psum, src_tok_psum, ctx.glu_combine)
        del d_glu_psum

        # B4: DeepGEMM PSUM gate_up dgrad (NT on pre-packed SFB).
        d_tok_psum = grad_c.new_empty((m_cap, hidden), dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            d_gate_up_op,
            ctx.w1_bwd,
            d_tok_psum,
            psum_ends,
            use_psum_layout=True,
            ensure_zero_padding=False,
            expected_m_for_psum_layout=ctx.expected_m,
            what=f"frozen psum fp8 w1 dgrad M={m_cap} N={hidden} K={2 * inter}",
        )
        del d_gate_up_op

        # B5: Deterministic coalesced top-k reduction from PSUM slots -> d_tokens.
        d_tokens = grad_c.new_empty((num_tokens, hidden))
        if num_tokens > 0:
            _reduce_topk_psum_kernel[(num_tokens, triton.cdiv(hidden, _PSUM_UNPERM_H))](
                d_tok_psum,
                psum_inv_map,
                d_tokens,
                num_tokens,
                hidden,
                TOP_K=top_k,
                BLOCK_H=_PSUM_UNPERM_H,
                num_warps=4,
            )
        return d_tokens, d_sorted_weights, None, None, None, None, None, None, None, None, None, None


def _run_glu_packed(gate_up: torch.Tensor, glu_combine: GluCombine) -> torch.Tensor:
    return glu_combine.packed(gate_up)


def _warm_scaled_products(
    w1: torch.Tensor, w2: torch.Tensor, rows: int, num_experts: int, *, backend: str = "scaled_fp8",
    glu: GluCombine | None = None,
) -> None:
    """Warm the selected engine's short and long products without allocating a full routed batch."""
    offs = w1.new_full((w1.shape[0],), rows, dtype=torch.int32)
    sa = w1.new_ones(rows, dtype=torch.float32)
    pack = "sm90_w4" if backend == "sm90_w4" else "scaled_fp8"
    cutlass = backend in ("scaled_fp8", "sm90_fp8_hybrid")
    compact = backend != "scaled_fp8" and env_flag("HALO_SM90_COMPACT_FP8_BWD", True)
    for weight in (w1, w2):
        fwd, bwd = _get_cached_fp8_frozen_weight(weight, backend=pack)
        for backward in (False, True):
            b, sb = bwd if backward and bwd is not None else fwd
            a = weight.new_zeros((rows, weight.shape[2 if backward else 1]), dtype=torch.float8_e4m3fn)
            for fast in (False, True):
                if cutlass:
                    _run_scaled_grouped_mm(a, b, sa, sb, offs, fast_accum=fast)
                if weight.shape[1] % 128 or weight.shape[2] % 128:
                    continue
                opts = {"fast_accum": fast, "expert_capacity": num_experts}
                if backend == "scaled_fp8":
                    # The dummy row count cannot select the long schedules. Warm overrides too.
                    for bm, group in ((64, 2), (128, 2), (128, 4)):
                        grouped_fp8_mm(a, b, sa, sb, offs, transpose=False, block_m=bm, group_m=group, **opts)
                        if weight is w1 and fast and (group == 4 or (bm == 64 and not backward)):
                            grouped_fp8_mm(a, b, sa, sb, offs, transpose=False, block_m=bm, group_m=group,
                                           scale_a_first=True, **opts)
                    continue
                if backend == "sm90_fp8_glu" and weight is w1 and not backward:
                    for save, compress in ((False, False), (True, False), (True, True)):
                        grouped_fp8_glu(a, b, sa, sb, offs, glu, save=save, compact=compress, **opts)
                    continue
                if backward and (compact or bwd is None):
                    grouped_fp8_mm(a, fwd[0], sa, fwd[1], offs, transpose=True, **opts)
                if backward and bwd is None:
                    continue
                grouped_fp8_mm(a, b, sa, sb, offs, transpose=False, **opts)
                if backend in ("sm90_fp8", "sm90_fp8_glu"):
                    grouped_fp8_mm(a, b, sa, sb, offs, transpose=False, block_m=128, group_m=4, **opts)


def warm_sm100_frozen_moe_kernels(
    device: torch.device,
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Warm native and Triton frozen-expert MoE kernels on small dummy tensors before step 1."""
    if sm100_frozen_moe_mode() == "off" or device.type != "cuda":
        return
    major, _ = torch.cuda.get_device_capability(device)
    if hidden == 2304 and intermediate == 1152 and top_k == 8 and not torch.cuda.is_current_stream_capturing():
        prepost.get_moe_prepost_cuda(device)
    if major < 9 or top_k <= 0 or top_k > 16 or num_experts <= 0 or num_experts > 1024:
        return
    if hidden % 16 != 0 or intermediate % 16 != 0:
        return
    glu = GluCombine.softcapped_silu(10.0, 10.0)
    with torch.inference_mode(False):
        tok = torch.zeros((4, hidden), device=device, dtype=torch.bfloat16, requires_grad=True)
        exp = torch.zeros((4, top_k), device=device, dtype=torch.long)
        wts = torch.full((4, top_k), 1.0 / top_k, device=device, dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.zeros((min(num_experts, 4), hidden, 2 * intermediate), device=device, dtype=torch.bfloat16)
        w2 = torch.zeros((min(num_experts, 4), intermediate, hidden), device=device, dtype=torch.bfloat16)
        e_warm = min(num_experts, 4)
        backend = _resolve_frozen_moe_backend(device, w1, w2)
        if backend == "off":
            return
        for remat in (False, True):
            prev = set_sm100_frozen_moe_remat_w2(remat)
            try:
                out = sm100_frozen_moe_forward(tok, exp, wts, w1, w2, glu, e_warm, torch.bfloat16)
                out.sum().backward()
                tok.grad = None
                wts.grad = None
            finally:
                set_sm100_frozen_moe_remat_w2(prev)
        if backend in _PERSISTENT_MODES:
            with torch.no_grad():
                sm100_frozen_moe_forward(tok, exp, wts, w1, w2, glu, e_warm, torch.bfloat16)
        if major == 9 and backend in _RAGGED_MODES:
            _warm_scaled_products(w1, w2, tok.shape[0] * top_k, num_experts, backend=backend, glu=glu)
        if backend in _RAGGED_MODES and hidden == 2304 and intermediate == 1152:
            # Warm the saved GLU even when no layer has dropped its backward bank.
            d1 = tok.new_zeros((tok.shape[0], 2 * intermediate))
            src = tok.new_zeros(tok.shape[0], dtype=torch.int32)
            _fused_softcapped_glu_cast_rowwise_fp8(d1, src, glu, dense_routes=True, save_d1_fp8=True)
        if backend in _RAGGED_MODES and backend != "sm90_w4" and env_flag("HALO_SM90_COMPACT_FP8_BWD", True):
            w1_compact = _pack_scaled_fp8_frozen_weight(w1, compact_bwd=True)
            w2_compact = _pack_scaled_fp8_frozen_weight(w2, compact_bwd=True)
            _get_fp8_ones_scale(num_experts, hidden, device)
            _get_fp8_ones_scale(num_experts, intermediate, device)
            for remat in (False, True):
                prev = set_sm100_frozen_moe_remat_w2(remat)
                prev_d1 = set_sm100_frozen_moe_remat_d1_fp8(remat)
                try:
                    out = sm100_frozen_moe_forward(
                        tok, exp, wts, w1, w2, glu, e_warm, torch.bfloat16, w1_fp8=w1_compact, w2_fp8=w2_compact
                    )
                    out.sum().backward()
                    tok.grad = None
                    wts.grad = None
                finally:
                    set_sm100_frozen_moe_remat_d1_fp8(prev_d1)
                    set_sm100_frozen_moe_remat_w2(prev)


# ---------------------------------------------------------------------------
# Hopper SM90+ Zero-Sync Ragged Rowwise x Channelwise FP8 Engine (torch._scaled_grouped_mm)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["m_cap"])
def _gather_cast_rowwise_fp8_kernel(
    src_ptr,
    src_tok_ptr,
    weights_ptr,
    src_exp_ptr,
    w_scale_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    m_cap,
    cols,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Fused ``src[src_tok] (* weight) (* w_scale[exp])`` gather + 1D rowwise float32-scaled FP8 cast."""
    r = tl.program_id(0).to(tl.int64)
    if r >= m_cap:
        return
    tok = tl.load(src_tok_ptr + r).to(tl.int64)
    if tok < 0:
        for start in range(0, cols, BLOCK_C):
            c = start + tl.arange(0, BLOCK_C)
            tl.store(
                out_fp8_ptr + r * cols + c, tl.zeros([BLOCK_C], dtype=tl.float32).to(tl.float8e4nv), mask=c < cols
            )
        tl.store(out_scale_ptr + r, 1.0)
        return

    w = tl.load(weights_ptr + r).to(tl.float32) if HAS_WEIGHT else 1.0
    exp = tl.load(src_exp_ptr + r).to(tl.int64) if HAS_W_SCALE else 0
    if SINGLE_PASS:
        c = tl.arange(0, BLOCK_C)
        in_c = c < cols
        x = tl.load(src_ptr + tok * cols + c, mask=in_c, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            x = x * w
        if HAS_W_SCALE:
            x = x * tl.load(w_scale_ptr + exp * cols + c, mask=in_c, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.where(in_c, tl.abs(x), 0.0), axis=0), FLOOR)
        scale = amax / FMAX
        inv_scale = FMAX / amax
        q = tl.clamp(x * inv_scale, -FMAX, FMAX).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + r * cols + c, q, mask=in_c)
        tl.store(out_scale_ptr + r, scale)
    else:
        amax = tl.full((), FLOOR, dtype=tl.float32)
        for start in range(0, cols, BLOCK_C):
            c = start + tl.arange(0, BLOCK_C)
            in_c = c < cols
            x = tl.load(src_ptr + tok * cols + c, mask=in_c, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                x = x * w
            if HAS_W_SCALE:
                x = x * tl.load(w_scale_ptr + exp * cols + c, mask=in_c, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.where(in_c, tl.abs(x), 0.0), axis=0))
        scale = amax / FMAX
        inv_scale = FMAX / amax
        tl.store(out_scale_ptr + r, scale)
        for start in range(0, cols, BLOCK_C):
            c = start + tl.arange(0, BLOCK_C)
            in_c = c < cols
            x = tl.load(src_ptr + tok * cols + c, mask=in_c, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                x = x * w
            if HAS_W_SCALE:
                x = x * tl.load(w_scale_ptr + exp * cols + c, mask=in_c, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_scale, -FMAX, FMAX).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + r * cols + c, q, mask=in_c)


def _rowwise_storage(x: torch.Tensor) -> torch.Tensor:
    # Triton cannot lower e4nv loads or stores before SM89. Keep the split kernels and use byte storage there.
    if x.dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability(x.device) < (8, 9):
        return x.view(torch.uint8)
    return x


@triton.jit
def _rowwise_cast(x, out_ptr, FMAX: tl.constexpr):
    # A zero gradient row gives 0 * inf. Pin the Hopper min-before-max order on
    # the byte-storage path too: tl.clamp can lower in the opposite order on SM86.
    x = tl.maximum(tl.minimum(x, FMAX), -FMAX)
    if out_ptr.dtype.element_ty == tl.uint8:
        # Round FP32's 23 mantissa bits to three (ties to even), changing the exponent bias from 127 to 7.
        mag = tl.abs(x)
        bits = mag.to(tl.int32, bitcast=True)
        normal = ((bits + ((1 << 19) - 1) + ((bits >> 20) & 1)) >> 20) - ((127 - 7) << 3)
        # Adding 2^14 rounds on the E4M3 subnormal grid (one FP32 ULP here is 2^-9).
        sub = (mag + 16384.0).to(tl.int32, bitcast=True) & 15
        sign = (x.to(tl.int32, bitcast=True) >> 24) & 128
        return (sign | tl.where(mag < 0.015625, sub, normal)).to(tl.uint8)
    else:
        return x.to(tl.float8e4nv)


@triton.jit
def _rowwise_float(x):
    if x.dtype == tl.uint8:
        # Shift the fraction into the high three FP16 fraction bits, then undo the exponent bias difference.
        bits = ((x.to(tl.uint16) & 127) << 7) | ((x.to(tl.uint16) & 128) << 8)
        value = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
        return tl.where((x & 127) == 127, float("nan"), value)
    else:
        return x.to(tl.float32)


@triton.jit(do_not_specialize=["m_cap"])
def _gather_cast_rowwise_fp8_split_kernel(
    src_ptr,
    route_ptr,
    weights_ptr,
    src_exp_ptr,
    w_scale_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    m_cap,
    cols,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
    FANOUT: tl.constexpr,
    K_BITS: tl.constexpr,
    DENSE_FULL: tl.constexpr = False,
):
    """Quantize once per token for unweighted fan-out, or once per destination for expert-specific scales."""
    r = tl.program_id(0) if DENSE_FULL else tl.program_id(0).to(tl.int64)
    if not DENSE_FULL and r >= m_cap:
        return
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = tl.full((BLOCK_HI,), True, tl.int1) if DENSE_FULL else c1 < cols
    tok = r if FANOUT else tl.load(route_ptr + r)
    if not DENSE_FULL:
        tok = tok.to(tl.int64)
    if not DENSE_FULL and tok < 0:
        tl.store(out_fp8_ptr + r * cols + c0, tl.zeros([BLOCK_LO], dtype=out_fp8_ptr.dtype.element_ty))
        tl.store(out_fp8_ptr + r * cols + c1, tl.zeros([BLOCK_HI], dtype=out_fp8_ptr.dtype.element_ty), mask=in1)
        tl.store(out_scale_ptr + r, 1.0)
        return

    src_base = tok * cols
    x0 = tl.load(src_ptr + src_base + c0).to(tl.float32)
    x1 = tl.load(src_ptr + src_base + c1, mask=in1, other=0.0).to(tl.float32)
    if HAS_WEIGHT:
        w = tl.load(weights_ptr + r).to(tl.float32)
        x0 = x0 * w
        x1 = x1 * w
    if HAS_W_SCALE:
        exp = tl.load(src_exp_ptr + r).to(tl.int64)
        ws_base = exp * cols
        x0 = x0 * tl.load(w_scale_ptr + ws_base + c0).to(tl.float32)
        x1 = x1 * tl.load(w_scale_ptr + ws_base + c1, mask=in1, other=0.0).to(tl.float32)

    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(x0), axis=0), tl.max(tl.where(in1, tl.abs(x1), 0.0), axis=0)),
        FLOOR,
    )
    scale = amax / FMAX
    inv_scale = FMAX / amax
    y0 = _rowwise_cast(x0 * inv_scale, out_fp8_ptr, FMAX)
    y1 = _rowwise_cast(x1 * inv_scale, out_fp8_ptr, FMAX)
    if FANOUT:
        # Ragged EP1 routing owns every destination exactly once. The low bits encode the original top-k slot.
        for k in tl.static_range(FANOUT):
            dst = tl.load(route_ptr + r * FANOUT + k) >> K_BITS
            if not DENSE_FULL:
                dst = dst.to(tl.int64)
            valid = True if DENSE_FULL else dst >= 0
            tl.store(out_fp8_ptr + dst * cols + c0, y0, mask=valid)
            tl.store(out_fp8_ptr + dst * cols + c1, y1, mask=valid & in1)
            tl.store(out_scale_ptr + dst, scale, mask=valid)
    else:
        tl.store(out_fp8_ptr + r * cols + c0, y0)
        tl.store(out_fp8_ptr + r * cols + c1, y1, mask=in1)
        tl.store(out_scale_ptr + r, scale)


@triton.jit(do_not_specialize=["m_cap"])
def _softcapped_glu_cast_rowwise_fp8_kernel(
    gate_up_ptr,
    src_tok_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    d1_fp8_ptr,
    d1_scale_ptr,
    m_cap,
    inter,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK_I: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    SAVE_D1_FP8: tl.constexpr,
):
    """Fused softcapped SwiGLU + 1D rowwise FP8 cast (with optional fused FP8 ``d1`` save for ``remat_w2``)."""
    r = tl.program_id(0).to(tl.int64)
    if r >= m_cap:
        return
    row_2i = r * (2 * inter)
    tok = tl.load(src_tok_ptr + r).to(tl.int64)
    if tok < 0:
        for start in range(0, inter, BLOCK_I):
            c = start + tl.arange(0, BLOCK_I)
            in_c = c < inter
            z = tl.zeros([BLOCK_I], dtype=tl.float32).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + r * inter + c, z, mask=in_c)
            if SAVE_D1_FP8:
                tl.store(d1_fp8_ptr + row_2i + c, z, mask=in_c)
                tl.store(d1_fp8_ptr + row_2i + inter + c, z, mask=in_c)
        tl.store(out_scale_ptr + r, 1.0)
        if SAVE_D1_FP8:
            tl.store(d1_scale_ptr + r * 2, 1.0)
            tl.store(d1_scale_ptr + r * 2 + 1, 1.0)
        return

    if SINGLE_PASS:
        c = tl.arange(0, BLOCK_I)
        in_c = c < inter
        gate = tl.load(gate_up_ptr + row_2i + c, mask=in_c, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + row_2i + inter + c, mask=in_c, other=0.0).to(tl.float32)
        if SAVE_D1_FP8:
            amax_g = tl.maximum(tl.max(tl.where(in_c, tl.abs(gate), 0.0), axis=0), FLOOR)
            sg = amax_g / FMAX
            inv_sg = FMAX / amax_g
            tl.store(d1_fp8_ptr + row_2i + c, tl.clamp(gate * inv_sg, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c)
            tl.store(d1_scale_ptr + r * 2, sg)

            amax_u = tl.maximum(tl.max(tl.where(in_c, tl.abs(up), 0.0), axis=0), FLOOR)
            su = amax_u / FMAX
            inv_su = FMAX / amax_u
            tl.store(d1_fp8_ptr + row_2i + inter + c, tl.clamp(up * inv_su, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c)
            tl.store(d1_scale_ptr + r * 2 + 1, su)

        g_cap = gate_cap * fast_tanh(gate * inv_gate_cap)
        u_cap = up_cap * fast_tanh(up * inv_up_cap)
        y = tl.where(in_c, g_cap * tl.sigmoid(gate) * u_cap, 0.0)
        amax = tl.maximum(tl.max(tl.abs(y), axis=0), FLOOR)
        scale = amax / FMAX
        inv_scale = FMAX / amax
        q = tl.clamp(y * inv_scale, -FMAX, FMAX).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + r * inter + c, q, mask=in_c)
        tl.store(out_scale_ptr + r, scale)
    else:
        amax = tl.full((), FLOOR, dtype=tl.float32)
        amax_g = tl.full((), FLOOR, dtype=tl.float32)
        amax_u = tl.full((), FLOOR, dtype=tl.float32)
        for start in range(0, inter, BLOCK_I):
            c = start + tl.arange(0, BLOCK_I)
            in_c = c < inter
            gate = tl.load(gate_up_ptr + row_2i + c, mask=in_c, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_2i + inter + c, mask=in_c, other=0.0).to(tl.float32)
            if SAVE_D1_FP8:
                amax_g = tl.maximum(amax_g, tl.max(tl.where(in_c, tl.abs(gate), 0.0), axis=0))
                amax_u = tl.maximum(amax_u, tl.max(tl.where(in_c, tl.abs(up), 0.0), axis=0))
            y = tl.where(
                in_c,
                (gate_cap * fast_tanh(gate * inv_gate_cap))
                * tl.sigmoid(gate)
                * (up_cap * fast_tanh(up * inv_up_cap)),
                0.0,
            )
            amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
        scale = amax / FMAX
        inv_scale = FMAX / amax
        tl.store(out_scale_ptr + r, scale)
        inv_sg = FMAX / amax_g
        inv_su = FMAX / amax_u
        if SAVE_D1_FP8:
            tl.store(d1_scale_ptr + r * 2, amax_g / FMAX)
            tl.store(d1_scale_ptr + r * 2 + 1, amax_u / FMAX)
        for start in range(0, inter, BLOCK_I):
            c = start + tl.arange(0, BLOCK_I)
            in_c = c < inter
            gate = tl.load(gate_up_ptr + row_2i + c, mask=in_c, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_2i + inter + c, mask=in_c, other=0.0).to(tl.float32)
            if SAVE_D1_FP8:
                tl.store(d1_fp8_ptr + row_2i + c, tl.clamp(gate * inv_sg, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c)
                tl.store(
                    d1_fp8_ptr + row_2i + inter + c, tl.clamp(up * inv_su, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c
                )
            y = (
                (gate_cap * fast_tanh(gate * inv_gate_cap))
                * tl.sigmoid(gate)
                * (up_cap * fast_tanh(up * inv_up_cap))
            )
            q = tl.clamp(y * inv_scale, -FMAX, FMAX).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + r * inter + c, q, mask=in_c)


@triton.jit(do_not_specialize=["m_cap"])
def _softcapped_glu_cast_rowwise_fp8_split_kernel(
    gate_up_ptr,
    src_tok_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    d1_fp8_ptr,
    d1_scale_ptr,
    m_cap,
    inter,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    SAVE_D1_FP8: tl.constexpr,
    DENSE_FULL: tl.constexpr = False,
):
    """Zero-waste split-vector softcapped SwiGLU + rowwise FP8 cast (exact ``1024 + 128`` for ``inter=1152``)."""
    r = tl.program_id(0) if DENSE_FULL else tl.program_id(0).to(tl.int64)
    if not DENSE_FULL and r >= m_cap:
        return
    row_2i = r * (2 * inter)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = tl.full((BLOCK_HI,), True, tl.int1) if DENSE_FULL else c1 < inter
    tok = 0 if DENSE_FULL else tl.load(src_tok_ptr + r)
    if tok < 0:
        z0 = tl.zeros([BLOCK_LO], dtype=out_fp8_ptr.dtype.element_ty)
        z1 = tl.zeros([BLOCK_HI], dtype=out_fp8_ptr.dtype.element_ty)
        tl.store(out_fp8_ptr + r * inter + c0, z0)
        tl.store(out_fp8_ptr + r * inter + c1, z1, mask=in1)
        tl.store(out_scale_ptr + r, 1.0)
        if SAVE_D1_FP8:
            tl.store(d1_fp8_ptr + row_2i + c0, z0)
            tl.store(d1_fp8_ptr + row_2i + c1, z1, mask=in1)
            tl.store(d1_fp8_ptr + row_2i + inter + c0, z0)
            tl.store(d1_fp8_ptr + row_2i + inter + c1, z1, mask=in1)
            tl.store(d1_scale_ptr + r * 2, 1.0)
            tl.store(d1_scale_ptr + r * 2 + 1, 1.0)
        return

    gate0 = tl.load(gate_up_ptr + row_2i + c0).to(tl.float32)
    gate1 = tl.load(gate_up_ptr + row_2i + c1, mask=in1, other=0.0).to(tl.float32)
    up0 = tl.load(gate_up_ptr + row_2i + inter + c0).to(tl.float32)
    up1 = tl.load(gate_up_ptr + row_2i + inter + c1, mask=in1, other=0.0).to(tl.float32)

    if SAVE_D1_FP8:
        amax_g = tl.maximum(
            tl.maximum(tl.max(tl.abs(gate0), axis=0), tl.max(tl.where(in1, tl.abs(gate1), 0.0), axis=0)), FLOOR
        )
        sg = amax_g / FMAX
        inv_sg = FMAX / amax_g
        tl.store(d1_fp8_ptr + row_2i + c0, _rowwise_cast(gate0 * inv_sg, out_fp8_ptr, FMAX))
        tl.store(d1_fp8_ptr + row_2i + c1, _rowwise_cast(gate1 * inv_sg, out_fp8_ptr, FMAX), mask=in1)
        tl.store(d1_scale_ptr + r * 2, sg)

        amax_u = tl.maximum(
            tl.maximum(tl.max(tl.abs(up0), axis=0), tl.max(tl.where(in1, tl.abs(up1), 0.0), axis=0)), FLOOR
        )
        su = amax_u / FMAX
        inv_su = FMAX / amax_u
        tl.store(d1_fp8_ptr + row_2i + inter + c0, _rowwise_cast(up0 * inv_su, out_fp8_ptr, FMAX))
        tl.store(d1_fp8_ptr + row_2i + inter + c1, _rowwise_cast(up1 * inv_su, out_fp8_ptr, FMAX), mask=in1)
        tl.store(d1_scale_ptr + r * 2 + 1, su)

    y0 = (gate_cap * fast_tanh(gate0 * inv_gate_cap)) * tl.sigmoid(gate0) * (up_cap * fast_tanh(up0 * inv_up_cap))
    y1 = tl.where(
        in1,
        (gate_cap * fast_tanh(gate1 * inv_gate_cap)) * tl.sigmoid(gate1) * (up_cap * fast_tanh(up1 * inv_up_cap)),
        0.0,
    )
    amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=0), tl.max(tl.abs(y1), axis=0)), FLOOR)
    scale = amax / FMAX
    inv_scale = FMAX / amax
    tl.store(out_fp8_ptr + r * inter + c0, _rowwise_cast(y0 * inv_scale, out_fp8_ptr, FMAX))
    tl.store(out_fp8_ptr + r * inter + c1, _rowwise_cast(y1 * inv_scale, out_fp8_ptr, FMAX), mask=in1)
    tl.store(out_scale_ptr + r, scale)


@triton.jit
def _restore_glu_pair(gate, up, sf, r, inter, c, mask, BLOCK: tl.constexpr):
    if BLOCK:
        base = (r * (2 * inter) + c) // BLOCK
        sg = tl.load(sf + base, mask=mask, other=0.0)
        su = tl.load(sf + base + inter // BLOCK, mask=mask, other=0.0)
    else:
        sg = tl.load(sf + r * 2)
        su = tl.load(sf + r * 2 + 1)
    return gate * sg, up * su


@triton.jit(do_not_specialize=["m_cap"])
def _softcapped_glu_bwd_cast_rowwise_fp8_kernel(
    gate_up_ptr,
    d_glu_ptr,
    src_tok_ptr,
    d1_scale_ptr,
    src_exp_ptr,
    w_scale_ptr,
    weights_sorted_ptr,
    src_slot_ptr,
    d_weights_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    m_cap,
    inter,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK_I: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    D1_IS_FP8: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
    MUL_ROUTER_W: tl.constexpr = False,
    COMPUTE_DW: tl.constexpr = False,
    ROUND_DW_BF16: tl.constexpr = True,
    D1_BLOCK: tl.constexpr = 0,
):
    """Fused softcapped SwiGLU backward + adjoint router-weight grad + joint 2*inter rowwise FP8 cast."""
    r = tl.program_id(0).to(tl.int64)
    if r >= m_cap:
        return
    row_2i = r * (2 * inter)
    tok = tl.load(src_tok_ptr + r).to(tl.int64)
    if tok < 0:
        for start in range(0, inter, BLOCK_I):
            c = start + tl.arange(0, BLOCK_I)
            z = tl.zeros([BLOCK_I], dtype=tl.float32).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + row_2i + c, z, mask=c < inter)
            tl.store(out_fp8_ptr + row_2i + inter + c, z, mask=c < inter)
        tl.store(out_scale_ptr + r, 1.0)
        return

    exp = tl.load(src_exp_ptr + r).to(tl.int64) if HAS_W_SCALE else 0
    w_base = exp * (2 * inter)
    rw = tl.load(weights_sorted_ptr + r).to(tl.float32) if MUL_ROUTER_W else 1.0

    if SINGLE_PASS:
        c = tl.arange(0, BLOCK_I)
        in_c = c < inter
        gate = tl.load(gate_up_ptr + row_2i + c, mask=in_c, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + row_2i + inter + c, mask=in_c, other=0.0).to(tl.float32)
        if D1_IS_FP8:
            gate, up = _restore_glu_pair(gate, up, d1_scale_ptr, r, inter, c, in_c, D1_BLOCK)
        u_glu = tl.load(d_glu_ptr + r * inter + c, mask=in_c, other=0.0).to(tl.float32)

        tg = fast_tanh(gate * inv_gate_cap)
        tu = fast_tanh(up * inv_up_cap)
        g_cap = gate_cap * tg
        u_cap = up_cap * tu
        sig = tl.sigmoid(gate)
        gs = g_cap * sig

        if COMPUTE_DW:
            y = tl.where(in_c, gs * u_cap, 0.0)
            dw_val = tl.sum(u_glu * y, axis=0)
            s_slot = tl.load(src_slot_ptr + r).to(tl.int64)
            if s_slot >= 0:
                dw_out = (
                    dw_val.to(tl.bfloat16).to(d_weights_ptr.dtype.element_ty)
                    if ROUND_DW_BF16
                    else dw_val.to(d_weights_ptr.dtype.element_ty)
                )
                tl.store(d_weights_ptr + s_slot, dw_out)

        dy = u_glu * rw if MUL_ROUTER_W else u_glu
        d_gate = tl.where(in_c, dy * u_cap * ((1.0 - tg * tg) * sig + gs * (1.0 - sig)), 0.0)
        d_up = tl.where(in_c, dy * gs * (1.0 - tu * tu), 0.0)
        if HAS_W_SCALE:
            d_gate = d_gate * tl.load(w_scale_ptr + w_base + c, mask=in_c, other=0.0).to(tl.float32)
            d_up = d_up * tl.load(w_scale_ptr + w_base + inter + c, mask=in_c, other=0.0).to(tl.float32)

        amax = tl.maximum(tl.maximum(tl.max(tl.abs(d_gate), axis=0), tl.max(tl.abs(d_up), axis=0)), FLOOR)
        scale = amax / FMAX
        inv_scale = FMAX / amax
        tl.store(out_fp8_ptr + row_2i + c, tl.clamp(d_gate * inv_scale, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c)
        tl.store(
            out_fp8_ptr + row_2i + inter + c, tl.clamp(d_up * inv_scale, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c
        )
        tl.store(out_scale_ptr + r, scale)
    else:
        amax = tl.full((), FLOOR, dtype=tl.float32)
        dw_acc = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, inter, BLOCK_I):
            c = start + tl.arange(0, BLOCK_I)
            in_c = c < inter
            gate = tl.load(gate_up_ptr + row_2i + c, mask=in_c, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_2i + inter + c, mask=in_c, other=0.0).to(tl.float32)
            if D1_IS_FP8:
                gate, up = _restore_glu_pair(gate, up, d1_scale_ptr, r, inter, c, in_c, D1_BLOCK)
            u_glu = tl.load(d_glu_ptr + r * inter + c, mask=in_c, other=0.0).to(tl.float32)
            tg = fast_tanh(gate * inv_gate_cap)
            tu = fast_tanh(up * inv_up_cap)
            g_cap = gate_cap * tg
            u_cap = up_cap * tu
            sig = tl.sigmoid(gate)
            gs = g_cap * sig
            if COMPUTE_DW:
                dw_acc += tl.sum(u_glu * tl.where(in_c, gs * u_cap, 0.0), axis=0)
            dy = u_glu * rw if MUL_ROUTER_W else u_glu
            dg = tl.where(in_c, dy * u_cap * ((1.0 - tg * tg) * sig + gs * (1.0 - sig)), 0.0)
            du = tl.where(in_c, dy * gs * (1.0 - tu * tu), 0.0)
            if HAS_W_SCALE:
                dg = dg * tl.load(w_scale_ptr + w_base + c, mask=in_c, other=0.0).to(tl.float32)
                du = du * tl.load(w_scale_ptr + w_base + inter + c, mask=in_c, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.maximum(tl.max(tl.abs(dg), axis=0), tl.max(tl.abs(du), axis=0)))
        if COMPUTE_DW:
            s_slot = tl.load(src_slot_ptr + r).to(tl.int64)
            if s_slot >= 0:
                dw_out = (
                    dw_acc.to(tl.bfloat16).to(d_weights_ptr.dtype.element_ty)
                    if ROUND_DW_BF16
                    else dw_acc.to(d_weights_ptr.dtype.element_ty)
                )
                tl.store(d_weights_ptr + s_slot, dw_out)
        scale = amax / FMAX
        inv_scale = FMAX / amax
        tl.store(out_scale_ptr + r, scale)
        for start in range(0, inter, BLOCK_I):
            c = start + tl.arange(0, BLOCK_I)
            in_c = c < inter
            gate = tl.load(gate_up_ptr + row_2i + c, mask=in_c, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_2i + inter + c, mask=in_c, other=0.0).to(tl.float32)
            if D1_IS_FP8:
                gate, up = _restore_glu_pair(gate, up, d1_scale_ptr, r, inter, c, in_c, D1_BLOCK)
            u_glu = tl.load(d_glu_ptr + r * inter + c, mask=in_c, other=0.0).to(tl.float32)
            dy = u_glu * rw if MUL_ROUTER_W else u_glu
            tg = fast_tanh(gate * inv_gate_cap)
            tu = fast_tanh(up * inv_up_cap)
            g_cap = gate_cap * tg
            u_cap = up_cap * tu
            sig = tl.sigmoid(gate)
            gs = g_cap * sig
            dg = dy * u_cap * ((1.0 - tg * tg) * sig + gs * (1.0 - sig))
            du = dy * gs * (1.0 - tu * tu)
            if HAS_W_SCALE:
                dg = dg * tl.load(w_scale_ptr + w_base + c, mask=in_c, other=0.0).to(tl.float32)
                du = du * tl.load(w_scale_ptr + w_base + inter + c, mask=in_c, other=0.0).to(tl.float32)
            tl.store(out_fp8_ptr + row_2i + c, tl.clamp(dg * inv_scale, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c)
            tl.store(
                out_fp8_ptr + row_2i + inter + c, tl.clamp(du * inv_scale, -FMAX, FMAX).to(tl.float8e4nv), mask=in_c
            )


@triton.jit(do_not_specialize=["m_cap"])
def _softcapped_glu_bwd_cast_rowwise_fp8_split_kernel(
    gate_up_ptr,
    d_glu_ptr,
    src_tok_ptr,
    d1_scale_ptr,
    src_exp_ptr,
    w_scale_ptr,
    weights_sorted_ptr,
    src_slot_ptr,
    d_weights_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    m_cap,
    inter,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    D1_IS_FP8: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
    MUL_ROUTER_W: tl.constexpr = False,
    COMPUTE_DW: tl.constexpr = False,
    ROUND_DW_BF16: tl.constexpr = True,
    DENSE_FULL: tl.constexpr = False,
    D1_BLOCK: tl.constexpr = 0,
):
    """Zero-waste split-vector SwiGLU backward + adjoint router-weight grad + rowwise FP8 cast (``1024 + 128``)."""
    r = tl.program_id(0) if DENSE_FULL else tl.program_id(0).to(tl.int64)
    if not DENSE_FULL and r >= m_cap:
        return
    row_2i = r * (2 * inter)
    c0 = tl.arange(0, BLOCK_LO)
    c1 = BLOCK_LO + tl.arange(0, BLOCK_HI)
    in1 = tl.full((BLOCK_HI,), True, tl.int1) if DENSE_FULL else c1 < inter
    tok = 0 if DENSE_FULL else tl.load(src_tok_ptr + r)
    if tok < 0:
        z0 = tl.zeros([BLOCK_LO], dtype=out_fp8_ptr.dtype.element_ty)
        z1 = tl.zeros([BLOCK_HI], dtype=out_fp8_ptr.dtype.element_ty)
        tl.store(out_fp8_ptr + row_2i + c0, z0)
        tl.store(out_fp8_ptr + row_2i + c1, z1, mask=in1)
        tl.store(out_fp8_ptr + row_2i + inter + c0, z0)
        tl.store(out_fp8_ptr + row_2i + inter + c1, z1, mask=in1)
        tl.store(out_scale_ptr + r, 1.0)
        return

    gate0 = _rowwise_float(tl.load(gate_up_ptr + row_2i + c0))
    gate1 = _rowwise_float(tl.load(gate_up_ptr + row_2i + c1, mask=in1, other=0.0))
    up0 = _rowwise_float(tl.load(gate_up_ptr + row_2i + inter + c0))
    up1 = _rowwise_float(tl.load(gate_up_ptr + row_2i + inter + c1, mask=in1, other=0.0))
    if D1_IS_FP8:
        gate0, up0 = _restore_glu_pair(gate0, up0, d1_scale_ptr, r, inter, c0, True, D1_BLOCK)
        gate1, up1 = _restore_glu_pair(gate1, up1, d1_scale_ptr, r, inter, c1, in1, D1_BLOCK)

    u0 = tl.load(d_glu_ptr + r * inter + c0).to(tl.float32)
    u1 = tl.load(d_glu_ptr + r * inter + c1, mask=in1, other=0.0).to(tl.float32)

    tg0 = fast_tanh(gate0 * inv_gate_cap)
    tu0 = fast_tanh(up0 * inv_up_cap)
    g_cap0 = gate_cap * tg0
    u_cap0 = up_cap * tu0
    sig0 = tl.sigmoid(gate0)
    gs0 = g_cap0 * sig0

    tg1 = fast_tanh(gate1 * inv_gate_cap)
    tu1 = fast_tanh(up1 * inv_up_cap)
    g_cap1 = gate_cap * tg1
    u_cap1 = up_cap * tu1
    sig1 = tl.sigmoid(gate1)
    gs1 = g_cap1 * sig1

    if COMPUTE_DW:
        y0 = gs0 * u_cap0
        y1 = tl.where(in1, gs1 * u_cap1, 0.0)
        dw_val = tl.sum(u0 * y0, axis=0) + tl.sum(u1 * y1, axis=0)
        s_slot = tl.load(src_slot_ptr + r)
        if DENSE_FULL or s_slot >= 0:
            dw_out = (
                dw_val.to(tl.bfloat16).to(d_weights_ptr.dtype.element_ty)
                if ROUND_DW_BF16
                else dw_val.to(d_weights_ptr.dtype.element_ty)
            )
            tl.store(d_weights_ptr + s_slot, dw_out)

    if MUL_ROUTER_W:
        rw = tl.load(weights_sorted_ptr + r).to(tl.float32)
        dy0 = u0 * rw
        dy1 = u1 * rw
    else:
        dy0 = u0
        dy1 = u1

    dg0 = dy0 * u_cap0 * ((1.0 - tg0 * tg0) * sig0 + gs0 * (1.0 - sig0))
    du0 = dy0 * gs0 * (1.0 - tu0 * tu0)
    dg1 = tl.where(in1, dy1 * u_cap1 * ((1.0 - tg1 * tg1) * sig1 + gs1 * (1.0 - sig1)), 0.0)
    du1 = tl.where(in1, dy1 * gs1 * (1.0 - tu1 * tu1), 0.0)

    if HAS_W_SCALE:
        exp = tl.load(src_exp_ptr + r).to(tl.int32)
        w_base = exp * (2 * inter)
        dg0 = dg0 * tl.load(w_scale_ptr + w_base + c0).to(tl.float32)
        dg1 = dg1 * tl.load(w_scale_ptr + w_base + c1, mask=in1, other=0.0).to(tl.float32)
        du0 = du0 * tl.load(w_scale_ptr + w_base + inter + c0).to(tl.float32)
        du1 = du1 * tl.load(w_scale_ptr + w_base + inter + c1, mask=in1, other=0.0).to(tl.float32)

    # Pair gate and up in registers before the warp/CTA reductions (one reduction per vector, not two).
    amax0 = tl.max(tl.maximum(tl.abs(dg0), tl.abs(du0)), axis=0)
    amax1 = tl.max(tl.maximum(tl.abs(dg1), tl.abs(du1)), axis=0)
    amax = tl.maximum(tl.maximum(amax0, amax1), FLOOR)
    scale = amax / FMAX
    inv_scale = FMAX / amax
    tl.store(out_fp8_ptr + row_2i + c0, _rowwise_cast(dg0 * inv_scale, out_fp8_ptr, FMAX))
    tl.store(out_fp8_ptr + row_2i + c1, _rowwise_cast(dg1 * inv_scale, out_fp8_ptr, FMAX), mask=in1)
    tl.store(out_fp8_ptr + row_2i + inter + c0, _rowwise_cast(du0 * inv_scale, out_fp8_ptr, FMAX))
    tl.store(out_fp8_ptr + row_2i + inter + c1, _rowwise_cast(du1 * inv_scale, out_fp8_ptr, FMAX), mask=in1)
    tl.store(out_scale_ptr + r, scale)


def _rowwise_block_and_warps(cols: int) -> tuple[int, int, bool]:
    if cols <= 4096:
        blk = max(64, triton.next_power_of_2(cols))
        warps = 4 if blk >= 1024 else 2
        return blk, warps, True
    return 2048, 4, False


def _gather_cast_rowwise_fp8(
    src_bf16: torch.Tensor,
    src_tok: torch.Tensor,
    cols: int,
    *,
    packed_inv: torch.Tensor | None = None,
    dense_routes: bool = False,
    weights_sorted: torch.Tensor | None = None,
    src_exp: torch.Tensor | None = None,
    w_scale: torch.Tensor | None = None,
    floor: float = REFERENCE_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_c = src_bf16.contiguous()
    m_cap = int(src_tok.numel())
    out_fp8 = src_c.new_empty((m_cap, cols), dtype=torch.float8_e4m3fn)
    out_scale = src_c.new_empty((m_cap,), dtype=torch.float32)
    has_w = weights_sorted is not None
    has_ws = src_exp is not None and w_scale is not None
    w_arg = weights_sorted if has_w else out_scale
    exp_arg = src_exp if has_ws else src_tok
    ws_arg = w_scale if has_ws else out_scale
    if 2048 < cols <= 4096:
        blk_hi = max(64, triton.next_power_of_2(cols - 2048))
        fanout = 0
        if packed_inv is not None and not has_w and not has_ws and 2 <= packed_inv.shape[1] <= 8:
            fanout = packed_inv.shape[1]
        rows = src_c.shape[0] if fanout else m_cap
        route = packed_inv if fanout else src_tok
        if (
            dense_routes and cols == 2304 and src_c.dtype == torch.bfloat16 and src_c.shape[1] == cols
            and route.dtype == torch.int32 and route.numel() == m_cap and out_fp8.numel() < 2**31
            and (not fanout or (fanout == 8 and route.shape[0] == rows))
            and prepost.supports_route_scaling(m_cap, weights_sorted, src_exp, w_scale)
            and prepost.launch(
                "moe_gather", rows,
                (src_c, route, weights_sorted, src_exp if has_ws else None, w_scale if has_ws else None, out_fp8, out_scale),
                _DIRECT_K_BITS, bool(fanout), floor,
            )
        ):
            return out_fp8, out_scale
        _gather_cast_rowwise_fp8_split_kernel[(rows,)](
            src_c,
            route,
            w_arg,
            exp_arg,
            ws_arg,
            _rowwise_storage(out_fp8),
            out_scale,
            rows,
            cols,
            FLOOR=floor,
            FMAX=E4M3_MAX,
            BLOCK_LO=2048,
            BLOCK_HI=blk_hi,
            HAS_WEIGHT=has_w,
            HAS_W_SCALE=has_ws,
            FANOUT=fanout,
            K_BITS=_DIRECT_K_BITS,
            DENSE_FULL=dense_routes and cols == 2048 + blk_hi and max(src_c.numel(), out_fp8.numel()) < 2**31,
            num_warps=4,
        )
        return out_fp8, out_scale
    blk, warps, single = _rowwise_block_and_warps(cols)
    _gather_cast_rowwise_fp8_kernel[(m_cap,)](
        src_c,
        src_tok,
        w_arg,
        exp_arg,
        ws_arg,
        out_fp8,
        out_scale,
        m_cap,
        cols,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        BLOCK_C=blk,
        HAS_WEIGHT=has_w,
        HAS_W_SCALE=has_ws,
        SINGLE_PASS=single,
        num_warps=warps,
    )
    return out_fp8, out_scale


def _fused_softcapped_glu_cast_rowwise_fp8(
    d1: torch.Tensor,
    src_tok: torch.Tensor,
    glu_combine: GluCombine,
    *,
    dense_routes: bool = False,
    save_d1_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    m_cap, two_inter = d1.shape
    inter = two_inter // 2
    out_fp8 = d1.new_empty((m_cap, inter), dtype=torch.float8_e4m3fn)
    out_scale = d1.new_empty((m_cap,), dtype=torch.float32)
    d1_fp8 = d1.new_empty((m_cap, two_inter), dtype=torch.float8_e4m3fn) if save_d1_fp8 else None
    d1_scale = d1.new_empty((m_cap, 2), dtype=torch.float32) if save_d1_fp8 else None
    d1_fp8_arg = d1_fp8 if save_d1_fp8 else out_fp8
    d1_scale_arg = d1_scale if save_d1_fp8 else out_scale
    gate_cap = float(glu_combine.gate_softcap)
    up_cap = float(glu_combine.up_softcap)
    if (
        dense_routes and two_inter == 2304 and d1.dtype == torch.bfloat16
        and prepost.launch(
            "moe_glu", m_cap, (d1, out_fp8, out_scale, d1_fp8, d1_scale),
            gate_cap, 1.0 / gate_cap, up_cap, 1.0 / up_cap, REFERENCE_AMAX_FLOOR,
        )
    ):
        return out_fp8, out_scale, d1_fp8, d1_scale
    if 1024 < inter <= 2048:
        blk_hi = max(64, triton.next_power_of_2(inter - 1024))
        _softcapped_glu_cast_rowwise_fp8_split_kernel[(m_cap,)](
            d1,
            src_tok,
            _rowwise_storage(out_fp8),
            out_scale,
            _rowwise_storage(d1_fp8_arg),
            d1_scale_arg,
            m_cap,
            inter,
            gate_cap,
            1.0 / gate_cap,
            up_cap,
            1.0 / up_cap,
            FLOOR=REFERENCE_AMAX_FLOOR,
            FMAX=E4M3_MAX,
            BLOCK_LO=1024,
            BLOCK_HI=blk_hi,
            DENSE_FULL=dense_routes and inter == 1024 + blk_hi and d1.numel() < 2**31,
            SAVE_D1_FP8=save_d1_fp8,
            num_warps=4,
        )
        return out_fp8, out_scale, d1_fp8, d1_scale
    blk, warps, single = _rowwise_block_and_warps(inter)
    _softcapped_glu_cast_rowwise_fp8_kernel[(m_cap,)](
        d1,
        src_tok,
        out_fp8,
        out_scale,
        d1_fp8_arg,
        d1_scale_arg,
        m_cap,
        inter,
        gate_cap,
        1.0 / gate_cap,
        up_cap,
        1.0 / up_cap,
        FLOOR=REFERENCE_AMAX_FLOOR,
        FMAX=E4M3_MAX,
        BLOCK_I=blk,
        SINGLE_PASS=single,
        SAVE_D1_FP8=save_d1_fp8,
        num_warps=warps,
    )
    return out_fp8, out_scale, d1_fp8, d1_scale


def _fused_softcapped_glu_bwd_cast_rowwise_fp8(
    d1: torch.Tensor,
    d_glu: torch.Tensor,
    src_tok: torch.Tensor,
    glu_combine: GluCombine,
    *,
    dense_routes: bool = False,
    d1_scale: torch.Tensor | None = None,
    src_exp: torch.Tensor | None = None,
    w_scale: torch.Tensor | None = None,
    weights_sorted: torch.Tensor | None = None,
    src_slot: torch.Tensor | None = None,
    d_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_cap, two_inter = d1.shape
    inter = two_inter // 2
    out_fp8 = d1.new_empty((m_cap, two_inter), dtype=torch.float8_e4m3fn)
    out_scale = d1.new_empty((m_cap,), dtype=torch.float32)
    d1_is_fp8 = d1_scale is not None
    d1_block = two_inter // d1_scale.shape[1] if d1_is_fp8 and d1_scale.shape[1] > 2 else 0
    has_ws = src_exp is not None and w_scale is not None
    mul_rw = weights_sorted is not None
    compute_dw = src_slot is not None and d_weights is not None
    d1_scale_arg = d1_scale if d1_is_fp8 else out_scale
    exp_arg = src_exp if has_ws else src_tok
    ws_arg = w_scale if has_ws else out_scale
    rw_arg = weights_sorted if mul_rw else out_scale
    slot_arg = src_slot if compute_dw else src_tok
    dw_arg = d_weights if compute_dw else out_scale
    gate_cap = float(glu_combine.gate_softcap)
    up_cap = float(glu_combine.up_softcap)
    if (
        dense_routes and two_inter == 2304 and d_glu.dtype == torch.bfloat16 and d_glu.shape == (m_cap, inter)
        and d1.dtype == (torch.float8_e4m3fn if d1_is_fp8 else torch.bfloat16)
        and (not d1_is_fp8 or (d1_scale.dtype == torch.float32 and d1_scale.shape == (m_cap, 2)))
        and prepost.supports_route_scaling(m_cap, weights_sorted, src_exp, w_scale)
        and (not compute_dw or (src_slot.dtype == torch.int32 and src_slot.numel() == m_cap
                                and d_weights.dtype in (torch.float32, torch.bfloat16) and d_weights.numel() == m_cap))
        and prepost.launch(
            "moe_bwd", m_cap,
            (d1, d_glu, d1_scale, src_exp if has_ws else None, w_scale if has_ws else None, weights_sorted,
             src_slot if compute_dw else None, d_weights if compute_dw else None, out_fp8, out_scale),
            compute_dw and d_weights.dtype == torch.float32, gate_cap, 1.0 / gate_cap, up_cap, 1.0 / up_cap,
            GRADIENT_AMAX_FLOOR,
        )
    ):
        return out_fp8, out_scale
    if 1024 < inter <= 2048:
        blk_hi = max(64, triton.next_power_of_2(inter - 1024))
        _softcapped_glu_bwd_cast_rowwise_fp8_split_kernel[(m_cap,)](
            _rowwise_storage(d1),
            d_glu,
            src_tok,
            d1_scale_arg,
            exp_arg,
            ws_arg,
            rw_arg,
            slot_arg,
            dw_arg,
            _rowwise_storage(out_fp8),
            out_scale,
            m_cap,
            inter,
            gate_cap,
            1.0 / gate_cap,
            up_cap,
            1.0 / up_cap,
            FLOOR=GRADIENT_AMAX_FLOOR,
            FMAX=E4M3_MAX,
            BLOCK_LO=1024,
            BLOCK_HI=blk_hi,
            DENSE_FULL=dense_routes and inter == 1024 + blk_hi and d1.numel() < 2**31,
            D1_IS_FP8=d1_is_fp8,
            D1_BLOCK=d1_block,
            HAS_W_SCALE=has_ws,
            MUL_ROUTER_W=mul_rw,
            COMPUTE_DW=compute_dw,
            ROUND_DW_BF16=True,
            num_warps=4,
        )
        return out_fp8, out_scale
    blk, warps, single = _rowwise_block_and_warps(inter)
    _softcapped_glu_bwd_cast_rowwise_fp8_kernel[(m_cap,)](
        d1,
        d_glu,
        src_tok,
        d1_scale_arg,
        exp_arg,
        ws_arg,
        rw_arg,
        slot_arg,
        dw_arg,
        out_fp8,
        out_scale,
        m_cap,
        inter,
        gate_cap,
        1.0 / gate_cap,
        up_cap,
        1.0 / up_cap,
        FLOOR=GRADIENT_AMAX_FLOOR,
        FMAX=E4M3_MAX,
        BLOCK_I=blk,
        SINGLE_PASS=single,
        D1_IS_FP8=d1_is_fp8,
        D1_BLOCK=d1_block,
        HAS_W_SCALE=has_ws,
        MUL_ROUTER_W=mul_rw,
        COMPUTE_DW=compute_dw,
        ROUND_DW_BF16=True,
        num_warps=warps,
    )
    return out_fp8, out_scale


def _reduce_topk_psum(d_tok_sorted: torch.Tensor, packed_inv: torch.Tensor) -> torch.Tensor:
    """Sum dense direct routes in slot order into the input token gradients."""
    num_tokens, top_k = packed_inv.shape
    hidden = d_tok_sorted.shape[1]
    d_tokens = d_tok_sorted.new_empty((num_tokens, hidden))
    if num_tokens == 0 or prepost.reduce_topk(d_tok_sorted, packed_inv, None, d_tokens, _DIRECT_K_BITS):
        return d_tokens
    if 2048 < hidden <= 4096:
        blk_hi = max(64, triton.next_power_of_2(hidden - 2048))
        _reduce_topk_psum_split_kernel[(num_tokens,)](
            d_tok_sorted,
            packed_inv,
            d_tokens,
            num_tokens,
            hidden,
            TOP_K=top_k,
            BLOCK_LO=2048,
            BLOCK_HI=blk_hi,
            K_BITS=_DIRECT_K_BITS,
            DENSE_FULL=hidden == 2048 + blk_hi and d_tok_sorted.numel() < 2**31,
            num_warps=4,
        )
    else:
        _reduce_topk_psum_kernel[(num_tokens, triton.cdiv(hidden, _PSUM_UNPERM_H))](
            d_tok_sorted,
            packed_inv,
            d_tokens,
            num_tokens,
            hidden,
            TOP_K=top_k,
            BLOCK_H=_PSUM_UNPERM_H,
            K_BITS=_DIRECT_K_BITS,
            num_warps=4,
        )
    return d_tokens


def _tma_scaled_mm(a, b, sa, sb, offs, *, fast_accum: bool, block_m: int, group_m: int, scale_a_first: bool = False):
    # Keep CUTLASS for its precise accumulator, 16-wide projections and strided banks without TMA descriptors.
    if (
        (fast_accum or not scale_a_first) and a.is_cuda and torch.cuda.get_device_capability(a.device) == (9, 0)
        and a.shape[1] % 128 == b.shape[2] % 128 == 0 and a.shape[0] * b.shape[2] < 2**31
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
        and all(t.is_contiguous() for t in (a, b.transpose(1, 2), sa, sb, offs))
    ):
        return grouped_fp8_mm(a, b, sa, sb, offs, fast_accum=fast_accum, transpose=False,
                              block_m=block_m, group_m=group_m, scale_a_first=scale_a_first)
    return _run_scaled_grouped_mm(a, b, sa, sb, offs, fast_accum=fast_accum)


def _ragged_mm(backend: str, num_tokens: int, *, w2: bool = False, backward: bool = False, compact: bool = False):
    """Select a product by unrouted token count. Only compact dgrad needs the transposed bank."""
    if backend == "scaled_fp8":
        if compact or num_tokens <= 0:
            return _run_scaled_grouped_mm
        if num_tokens <= 1024:
            return partial(_tma_scaled_mm, block_m=128 if backward and not w2 else 64, group_m=2)
        if not w2:
            # Preserve the CUTLASS fast-accumulation epilogue on these W1 products.
            if not backward and num_tokens <= 2048:
                return partial(_tma_scaled_mm, block_m=64, group_m=2, scale_a_first=True)
            if (not backward and 4096 < num_tokens <= 8192) or (backward and 8192 < num_tokens <= 16384):
                return partial(_tma_scaled_mm, block_m=128, group_m=4, scale_a_first=True)
            if 2048 < num_tokens <= 4096 or 8192 < num_tokens <= 16384:
                return partial(_tma_scaled_mm, block_m=128, group_m=2)
        return partial(_tma_scaled_mm, block_m=128, group_m=4)
    if backend == "sm90_fp8_hybrid" and num_tokens > 2048 and not compact:
        return _run_scaled_grouped_mm
    return grouped_fp8_mm


def _backward_mm(mm, x, scale, offs, fwd, bwd, fast_accum):
    if bwd is not None:
        return mm(x, bwd[0], scale, bwd[1], offs, fast_accum=fast_accum)
    if mm is grouped_fp8_mm:
        # The persistent consumer transposes in the tile, not via a global weight-sized scratch buffer.
        return mm(x, fwd[0], scale, fwd[1], offs, fast_accum=fast_accum, transpose=True)
    mat = _fp8_transpose_3d(fwd[0].transpose(-2, -1)).transpose(-2, -1)
    ones = _get_fp8_ones_scale(mat.shape[0], mat.shape[2], mat.device)
    return mm(x, mat, scale, ones, offs, fast_accum=fast_accum)


class _ScaledGroupedMMDirectFrozenMoE(Function):
    """Zero-sync ragged SM90+ FP8 frozen-expert MoE with adjoint ``d_weights`` (zero ``d2``/``a2`` saved)."""

    @staticmethod
    def forward(
        ctx,
        tokens_bf16: torch.Tensor,
        weights: torch.Tensor,
        experts: torch.Tensor,
        w1_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None],
        w2_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None],
        glu_combine: GluCombine,
        num_local_experts: int,
        remat_w2: bool,
        remat_d1_fp8: bool,
        backend: str,
    ) -> torch.Tensor:
        w1_fwd, w1_bwd = w1_fp8
        w2_fwd, w2_bwd = w2_fp8
        hidden = tokens_bf16.shape[1]
        num_tokens = tokens_bf16.shape[0]
        compact = w1_bwd is None or w2_bwd is None
        w1_mm = _ragged_mm(backend, num_tokens)
        w2_mm = _ragged_mm(backend, num_tokens, w2=True)
        need_dw = ctx is not None and weights.requires_grad
        need_src_exp = ctx is not None and backend != "sm90_w4" and compact
        if backend == "scaled_fp8":
            # The shortest forward products and W2 dgrad need per-tile promotion, W1 dgrad does not.
            fa_dx1 = _sm90_fp8_fast_accum_enabled(num_tokens)
            fa_w1 = fa_w2 = fa_dx1 and num_tokens > 1024
        else:
            fa_w1, fa_w2 = _sm90_fp8_fast_accum_flags(num_tokens, tma=w1_mm is not _run_scaled_grouped_mm)
            fa_dx1 = fa_w1
        offs, src_tok, weights_sorted, packed_inv, m_cap, src_exp, src_slot = _build_direct_ragged_routing_impl(
            experts,
            weights,
            num_local_experts,
            round_bf16=True,
            with_src_exp=need_src_exp,
            with_src_slot=need_dw,
        )
        a1_fp8, a1_scale = _gather_cast_rowwise_fp8(tokens_bf16, src_tok, hidden, packed_inv=packed_inv, dense_routes=True)
        use_d1_fp8 = bool(
            ctx is not None and remat_w2 and (w1_bwd is None or remat_d1_fp8) and env_flag("HALO_SM90_REMAT_D1_FP8", True)
        )
        if backend == "sm90_fp8_glu":
            a2_fp8, a2_scale, saved_d1, d1_scale = grouped_fp8_glu(
                a1_fp8, w1_fwd[0], a1_scale, w1_fwd[1], offs, glu_combine,
                fast_accum=fa_w1, save=ctx is not None, compact=use_d1_fp8,
            )
            del a1_fp8, a1_scale
        else:
            d1 = w1_mm(a1_fp8, w1_fwd[0], a1_scale, w1_fwd[1], offs, fast_accum=fa_w1)
            del a1_fp8, a1_scale
            a2_fp8, a2_scale, saved_d1, d1_scale = _fused_softcapped_glu_cast_rowwise_fp8(
                d1, src_tok, glu_combine, dense_routes=True, save_d1_fp8=use_d1_fp8,
            )
            if ctx is not None and not use_d1_fp8:
                saved_d1 = d1
            del d1
        d2 = w2_mm(a2_fp8, w2_fwd[0], a2_scale, w2_fwd[1], offs, fast_accum=fa_w2)
        del a2_fp8, a2_scale
        out = _weighted_unpermute_psum_fwd(d2, weights_sorted, packed_inv, k_bits=_DIRECT_K_BITS, dense_routes=True)
        del d2

        if ctx is None:
            return out
        ctx.w1_mm = _ragged_mm(backend, num_tokens, backward=True, compact=w1_bwd is None)
        ctx.w2_mm = _ragged_mm(backend, num_tokens, w2=True, backward=True, compact=w2_bwd is None)
        ctx.save_for_backward(saved_d1, d1_scale, offs, src_tok, weights_sorted, packed_inv, src_exp, src_slot)
        ctx.w1_fwd = w1_fwd if w1_bwd is None else None
        ctx.w1_bwd = w1_bwd
        ctx.w2_fwd = w2_fwd if w2_bwd is None else None
        ctx.w2_bwd = w2_bwd
        ctx.glu_combine = glu_combine
        ctx.m_cap = m_cap
        ctx.fa_w1 = fa_dx1
        ctx.fa_w2 = fa_w2
        ctx.weights_dtype = weights.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dtok = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dtok or need_dw):
            return (None,) * 10

        saved_d1, saved_d1_scale, offs, src_tok, weights_sorted, packed_inv, src_exp, src_slot = ctx.saved_tensors
        grad_c = grad_out.contiguous()
        num_tokens, top_k = packed_inv.shape
        hidden = grad_c.shape[1]
        fa_w1, fa_w2 = ctx.fa_w1, ctx.fa_w2

        # W2 needs the unweighted adjoint for d_weights even at zero or negative route weights.
        # Two-copy FP8 and W4 reuse one cast per token. Only compact FP8 has route-dependent channel scales.
        fold_w2 = ctx.w2_bwd is None and src_exp is not None
        g_fp8, g_scale = _gather_cast_rowwise_fp8(
            grad_c, src_tok, hidden, packed_inv=packed_inv, dense_routes=True, src_exp=src_exp if fold_w2 else None,
            w_scale=ctx.w2_fwd[1] if fold_w2 else None, floor=GRADIENT_AMAX_FLOOR,
        )
        u_glu = _backward_mm(ctx.w2_mm, g_fp8, g_scale, offs, ctx.w2_fwd, ctx.w2_bwd, fa_w2)
        del g_fp8, g_scale
        d_weights = grad_c.new_empty((num_tokens, top_k), dtype=ctx.weights_dtype) if need_dw else None
        dgu_fp8, dgu_scale = _fused_softcapped_glu_bwd_cast_rowwise_fp8(
            saved_d1,
            u_glu,
            src_tok,
            ctx.glu_combine,
            dense_routes=packed_inv.numel() > 0,
            d1_scale=saved_d1_scale,
            src_exp=src_exp if ctx.w1_bwd is None else None,
            w_scale=ctx.w1_fwd[1] if ctx.w1_bwd is None and src_exp is not None else None,
            weights_sorted=weights_sorted,
            src_slot=src_slot if need_dw else None,
            d_weights=d_weights,
        )
        del u_glu

        if not need_dtok:
            del dgu_fp8, dgu_scale
            return None, d_weights, None, None, None, None, None, None, None, None

        d_tok_sorted = _backward_mm(ctx.w1_mm, dgu_fp8, dgu_scale, offs, ctx.w1_fwd, ctx.w1_bwd, fa_w1)
        del dgu_fp8, dgu_scale
        d_tokens = _reduce_topk_psum(d_tok_sorted, packed_inv)
        return d_tokens, d_weights, None, None, None, None, None, None, None, None


def sm100_frozen_moe_forward(
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    glu_combine: GluCombine,
    num_local_experts: int,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None = None,
    mode: str | None = None,
    w1_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    w2_fp8: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None] | None = None,
) -> torch.Tensor:
    """Execute frozen-expert Inkling 2 MoE on Hopper SM90 or Blackwell SM100+."""
    backend = _resolve_frozen_moe_backend(tokens.device, gate_up_proj, down_proj, mode=mode)
    if backend == "off":
        active = sm100_frozen_moe_mode() if mode is None else mode
        raise ValueError(f"Unsupported or unavailable frozen MoE mode on {tokens.device}: {active!r}")
    num_tokens, top_k = experts.shape
    if num_tokens == 0 or top_k == 0:
        return tokens.new_zeros((num_tokens, tokens.shape[-1]), dtype=output_dtype)

    if (
        backend in _RAGGED_MODES
        and recv_counts is None
        and output_dtype == torch.bfloat16
        and experts.is_cuda
        and weights.is_cuda
        and 1 <= top_k <= 16
        and 1 <= num_local_experts <= 1024
        and num_tokens * top_k <= _DIRECT_MAX_MCAP
    ):
        if glu_combine.activation != _SOFTCAPPED_SILU:
            raise ValueError(
                f"scaled_fp8 path currently supports softcapped_silu, got activation={glu_combine.activation}"
            )
        w4 = backend == "sm90_w4"
        pack = "sm90_w4" if w4 else "scaled_fp8"
        if w1_fp8 is None or w1_fp8[0][1].ndim != 2 or (w1_fp8[0][0].dtype == torch.uint8) != w4:
            w1_fp8 = _get_cached_fp8_frozen_weight(gate_up_proj, backend=pack)
        if w2_fp8 is None or w2_fp8[0][1].ndim != 2 or (w2_fp8[0][0].dtype == torch.uint8) != w4:
            w2_fp8 = _get_cached_fp8_frozen_weight(down_proj, backend=pack)
        return run_kernel_function(
            _ScaledGroupedMMDirectFrozenMoE,
            tokens.to(output_dtype),
            weights,
            experts,
            w1_fp8,
            w2_fp8,
            glu_combine,
            num_local_experts,
            sm100_frozen_moe_remat_w2_active(),
            sm100_frozen_moe_remat_d1_fp8_active(),
            backend,
        )

    if backend in _PERSISTENT_MODES:
        raise ValueError("Persistent MoE requires BF16 EP1 direct routes with at most 16 choices and 1024 experts")
    active = backend
    if (
        active == "deepgemm_fp8"
        and recv_counts is None
        and output_dtype == torch.bfloat16
        and experts.is_cuda
        and weights.is_cuda
        and 1 <= top_k <= 16
        and 1 <= num_local_experts <= 1024
        and num_tokens * top_k + num_local_experts * _PSUM_ALIGN <= _DIRECT_MAX_MCAP
    ):
        if glu_combine.activation != _SOFTCAPPED_SILU:
            raise ValueError(
                f"deepgemm_fp8 PSUM path currently supports softcapped_silu, got activation={glu_combine.activation}"
            )
        if w1_fp8 is None:
            w1_fp8 = _get_cached_fp8_frozen_weight(gate_up_proj)
        if w2_fp8 is None:
            w2_fp8 = _get_cached_fp8_frozen_weight(down_proj)
        tokens_bf16 = tokens.to(output_dtype)

        if not torch.is_grad_enabled():
            deep_gemm, _ = _deep_gemm()
            ensure_contiguous_alignment()
            w1_fwd = w1_fp8[0]
            w2_fwd = w2_fp8[0]
            hidden = tokens_bf16.shape[1]
            two_inter = w1_fwd[0].shape[1]
            n_sorted = num_tokens * top_k
            expected_m = max(1, n_sorted // max(1, num_local_experts))
            psum_ends, src_tok_psum, weights_psum, psum_packed_inv, m_cap = build_direct_psum_routing_gpu(
                experts, weights, num_local_experts, round_bf16=True
            )
            a1_op = _gather_cast_fp8_psum_fwd(tokens_bf16, src_tok_psum, hidden)
            d1_psum = tokens_bf16.new_empty((m_cap, two_inter), dtype=torch.bfloat16)
            _launch(
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
                a1_op,
                w1_fwd,
                d1_psum,
                psum_ends,
                use_psum_layout=True,
                ensure_zero_padding=False,
                expected_m_for_psum_layout=expected_m,
                what="frozen psum fp8 direct gate_up",
            )
            del a1_op
            a2_op = _fused_softcapped_glu_cast_fp8_psum(d1_psum, src_tok_psum, glu_combine)
            del d1_psum
            d2_psum = tokens_bf16.new_empty((m_cap, hidden), dtype=torch.bfloat16)
            _launch(
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
                a2_op,
                w2_fwd,
                d2_psum,
                psum_ends,
                use_psum_layout=True,
                ensure_zero_padding=False,
                expected_m_for_psum_layout=expected_m,
                what="frozen psum fp8 direct down",
            )
            del a2_op
            return _weighted_unpermute_psum_fwd(d2_psum, weights_psum, psum_packed_inv, k_bits=_DIRECT_K_BITS)

        return _DeepGEMMPSUMDirectFrozenMoE.apply(
            tokens_bf16,
            weights,
            experts,
            w1_fp8,
            w2_fp8,
            glu_combine,
            num_local_experts,
            sm100_frozen_moe_remat_w2_active(),
        )

    sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_local_experts, recv_counts
    )
    n_sorted = int(sorted_token_idx.shape[0])
    if n_sorted == 0:
        return tokens.new_zeros((num_tokens, tokens.shape[-1]), dtype=output_dtype)

    tokens_bf16 = tokens.to(output_dtype)
    weights_bf16 = sorted_weights.to(output_dtype)

    if active == "triton_bf16":
        _load_triton_kernels()
        slice_sizes = _offs_to_slice_sizes(offs)
        ragged_meta = _triton_make_ragged(slice_sizes, n_sorted)
        gather_i32 = sorted_token_idx.to(torch.int32).contiguous()
        scatter_slot_idx = build_scatter_slot_idx(inv_map, n_sorted)

        if not torch.is_grad_enabled():
            pc = _triton_precision_config()
            gate_up = _triton_matmul(
                tokens_bf16.contiguous(),
                gate_up_proj,
                None,
                a_ragged_metadata=ragged_meta,
                gather_indx=gather_i32,
                precision_config=pc,
            )
            glu_out = _run_glu_packed(gate_up, glu_combine)
            del gate_up
            scattered = _triton_matmul(
                glu_out.contiguous(),
                down_proj,
                None,
                a_ragged_metadata=ragged_meta,
                gammas=weights_bf16.contiguous(),
                scatter_indx=scatter_slot_idx,
                precision_config=pc,
            )
            return reduce_topk_rows(scattered, num_tokens, top_k)

        gate_up = _TritonFrozenGatherGroupedMM.apply(
            tokens_bf16, gate_up_proj, ragged_meta, gather_i32, scatter_slot_idx, top_k
        )
        glu_out = _run_glu_packed(gate_up, glu_combine)
        expert_out = _TritonFrozenGroupedMM.apply(glu_out, down_proj, ragged_meta)
        return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights_bf16, sorted_token_idx, inv_map)

    if active == "deepgemm_fp8":
        if glu_combine.activation != _SOFTCAPPED_SILU:
            raise ValueError(
                f"deepgemm_fp8 PSUM path currently supports softcapped_silu, got activation={glu_combine.activation}"
            )
        if w1_fp8 is None:
            w1_fp8 = _get_cached_fp8_frozen_weight(gate_up_proj)
        if w2_fp8 is None:
            w2_fp8 = _get_cached_fp8_frozen_weight(down_proj)

        psum_ends, src_tok_psum, weights_psum, psum_inv_map, m_cap = build_psum_layout_gpu(
            offs, sorted_token_idx, sorted_expert_ids, weights_bf16, inv_map, num_local_experts
        )
        expected_m = max(1, n_sorted // max(1, num_local_experts))

        if not torch.is_grad_enabled():
            deep_gemm, _ = _deep_gemm()
            ensure_contiguous_alignment()
            w1_fwd = w1_fp8[0]
            w2_fwd = w2_fp8[0]
            hidden = tokens_bf16.shape[1]
            two_inter = w1_fwd[0].shape[1]
            a1_op = _gather_cast_fp8_psum_fwd(tokens_bf16, src_tok_psum, hidden)
            d1_psum = tokens_bf16.new_empty((m_cap, two_inter), dtype=torch.bfloat16)
            _launch(
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
                a1_op,
                w1_fwd,
                d1_psum,
                psum_ends,
                use_psum_layout=True,
                ensure_zero_padding=False,
                expected_m_for_psum_layout=expected_m,
                what="frozen psum fp8 pass1 gate_up",
            )
            del a1_op
            a2_op = _fused_softcapped_glu_cast_fp8_psum(d1_psum, src_tok_psum, glu_combine)
            del d1_psum
            d2_psum = tokens_bf16.new_empty((m_cap, hidden), dtype=torch.bfloat16)
            _launch(
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
                a2_op,
                w2_fwd,
                d2_psum,
                psum_ends,
                use_psum_layout=True,
                ensure_zero_padding=False,
                expected_m_for_psum_layout=expected_m,
                what="frozen psum fp8 pass1 down",
            )
            del a2_op
            return _weighted_unpermute_psum_fwd(d2_psum, weights_psum, psum_inv_map)

        return _DeepGEMMPSUMFrozenMoE.apply(
            tokens_bf16,
            weights_bf16,
            inv_map,
            psum_ends,
            src_tok_psum,
            weights_psum,
            psum_inv_map,
            w1_fp8,
            w2_fp8,
            glu_combine,
            m_cap,
            expected_m,
        )

    raise ValueError(f"Unsupported SM100 frozen MoE mode: {active!r}")
