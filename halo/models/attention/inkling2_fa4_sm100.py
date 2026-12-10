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

from halo.env import env_flag
from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose
from halo.kernels.inkling2_cudagraph import get_inkling2_graph_cache

_INV_LN2 = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)

_fa4_available: bool | None = None
_fa4_fwd = None
_fa4_bwd = None
_fa4_score_mod = None
_fa4_score_mod_bwd_bf16 = None
_fa4_score_mod_bwd_fp32 = None
_proj_rev_cache: dict[int, tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}
_cute_bwd_support_cache: dict[tuple[int, int, int], bool] = {}


def _get_proj_rev(proj: torch.Tensor) -> torch.Tensor:
    key = id(proj)
    ver = proj._version
    hit = _proj_rev_cache.get(key)
    if hit is not None:
        ref, cached_ver, cached = hit
        if ref() is proj and cached_ver == ver:
            return cached
    rev = proj.flip(-1).contiguous()
    if not torch.cuda.is_current_stream_capturing():
        if len(_proj_rev_cache) >= 64:
            _proj_rev_cache.clear()
        _proj_rev_cache[key] = (weakref.ref(proj), ver, rev)
    return rev


@triton.jit
def _inkling2_rel_fa_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PB_rev_ptr,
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
):
    """Coalesced Blackwell SM100 relative-bias FlashAttention forward (128x128 tmem=512, skips far-past bias loads)."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    h_kv = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < seq_len

    q = tl.load(
        Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    k_base = K_ptr + b * stride_kb + h_kv * stride_kh
    v_base = V_ptr + b * stride_vb + h_kv * stride_vh
    pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh

    kv_end = tl.minimum(q_start + BLOCK_M, seq_len)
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
    for k0 in range(bias_start, kv_end, BLOCK_N):
        offs_n = k0 + offs_n_base
        k_valid = offs_n < seq_len
        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        dist = offs_m[:, None] - offs_n[None, :]
        in_bias = (dist >= 0) & (dist < EXTENT) & q_mask[:, None] & k_valid[None, :]
        rev_idx = (EXTENT - 1) - dist
        pb = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx, mask=in_bias, other=0.0).to(tl.float32)
        s = tl.fma(pb, _INV_LN2, s)
        causal_ok = (dist >= 0) & (dist < WINDOW) & k_valid[None, :] if WINDOW > 0 else (dist >= 0) & k_valid[None, :]
        s = tl.where(causal_ok, s, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    inv_l = 1.0 / l_i
    out = (acc * inv_l[:, None]).to(Out_ptr.dtype.element_ty)
    tl.store(
        Out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    lse = m_i * _LN2 + tl.log(l_i)
    tl.store(Lse_ptr + b * stride_lb + h * stride_lh + offs_m, lse, mask=q_mask)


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run coalesced relative-bias FlashAttention forward returning ``(out_bshd, lse_bhs)`` matching FA4."""
    batch, seq_len, num_heads, head_dim = q_bshd.shape
    num_kv_heads = k_bshd.shape[2]
    out_bshd = torch.empty(q_bshd.shape, device=q_bshd.device, dtype=q_bshd.dtype)
    lse = torch.empty((batch, num_heads, seq_len), device=q_bshd.device, dtype=torch.float32)
    major, _ = torch.cuda.get_device_capability(q_bshd.device)
    window = 0 if window_left is None else int(window_left) + 1
    if major == 9 and window == 0:
        # Zero-spill Hopper SM90 full-attention forward tile (-5% to -19% across S=1k..16k, spills 114->0).
        bm, bn, nw, ns = 64, 32, 4, 3
    elif major >= 9:
        bm, bn, nw, ns = 128, 128, 8, 2
    else:
        bm, bn, nw, ns = 64, 64, 4, 2
    _inkling2_rel_fa_fwd_kernel[(triton.cdiv(seq_len, bm), num_heads, batch)](
        q_bshd,
        k_bshd,
        v_bshd,
        pb_rev,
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
        out_bshd.stride(0),
        out_bshd.stride(1),
        out_bshd.stride(2),
        lse.stride(0),
        lse.stride(1),
        seq_len,
        scaling,
        GQA_GROUP=num_heads // num_kv_heads,
        WINDOW=window,
        EXTENT=pb_rev.shape[-1],
        HEAD_DIM=head_dim,
        BLOCK_M=bm,
        BLOCK_N=bn,
        num_warps=nw,
        num_stages=ns,
    )
    return out_bshd, lse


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
):
    """Lock-free KV-centric relative-bias FlashAttention dK/dV kernel (skips far-future bias loads, O(S*W) windowed)."""
    pid_n = tl.program_id(0)
    h_kv = tl.program_id(1)
    b = tl.program_id(2)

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

    m_start = n0
    m_end = tl.minimum(seq_len, n0 + BLOCK_N + WINDOW - 1) if WINDOW > 0 else seq_len
    bias_span_aligned = ((BLOCK_N + EXTENT - 2 + BLOCK_M) // BLOCK_M) * BLOCK_M
    loop1_end = tl.minimum(m_end, n0 + bias_span_aligned)

    for g in range(GQA_GROUP):
        h = h_kv * GQA_GROUP + g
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
            # Coalesced [BLOCK_M, BLOCK_N] load along unit-stride rev_idx, then in-register transpose (diff=0.0).
            dist_mn = offs_m[:, None] - offs_n[None, :]
            causal_mn = (
                (dist_mn >= 0) & (dist_mn < WINDOW) & m_mask[:, None] & n_mask[None, :]
                if WINDOW > 0
                else (dist_mn >= 0) & m_mask[:, None] & n_mask[None, :]
            )
            in_bias_mn = causal_mn & (dist_mn < EXTENT)
            rev_idx_mn = (EXTENT - 1) - dist_mn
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
):
    """Lock-free Q-centric relative-bias FlashAttention dQ + unit-stride coalesced dPB_rev kernel (0 atomics)."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    h_kv = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < seq_len

    q = tl.load(
        Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    do = tl.load(
        dOut_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dos + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    lse_log2 = tl.load(Lse_ptr + b * stride_lb + h * stride_lh + offs_m, mask=m_mask, other=0.0) * _INV_LN2
    delta = tl.load(Delta_ptr + b * stride_deltab + h * stride_deltah + offs_m, mask=m_mask, other=0.0)

    k_base = K_ptr + b * stride_kb + h_kv * stride_kh
    v_base = V_ptr + b * stride_vb + h_kv * stride_vh
    pb_base = PB_rev_ptr + b * stride_pbb + h * stride_pbh
    dpb_base = dPB_rev_ptr + b * stride_dpbb + h * stride_dpbh

    kv_end = tl.minimum(q_start + BLOCK_M, seq_len)
    kv_start = tl.maximum(0, q_start - WINDOW + 1) // BLOCK_N * BLOCK_N if WINDOW > 0 else 0
    bias_start = tl.maximum(kv_start, (tl.maximum(0, q_start - EXTENT + 1) // BLOCK_N) * BLOCK_N)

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

    for k0 in range(bias_start, kv_end, BLOCK_N):
        offs_n = k0 + offs_n_base
        k_valid = offs_n < seq_len
        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        dist = offs_m[:, None] - offs_n[None, :]
        causal_ok = (
            (dist >= 0) & (dist < WINDOW) & m_mask[:, None] & k_valid[None, :]
            if WINDOW > 0
            else (dist >= 0) & m_mask[:, None] & k_valid[None, :]
        )
        in_bias = causal_ok & (dist < EXTENT)
        rev_idx = (EXTENT - 1) - dist
        pb = tl.load(pb_base + offs_m[:, None] * stride_pbq + rev_idx, mask=in_bias, other=0.0).to(tl.float32)
        s = tl.fma(pb, _INV_LN2, s)
        p = tl.where(causal_ok, tl.math.exp2(s - lse_log2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        if NEED_DPB:
            tl.store(dpb_base + offs_m[:, None] * stride_dpbq + rev_idx, ds, mask=in_bias)
        dq_acc = tl.dot(ds.to(k.dtype), k, dq_acc)

    tl.store(
        dQ_ptr + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqs + offs_d[None, :],
        (dq_acc * sm_scale).to(dQ_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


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
    batch, seq_len, num_heads, head_dim = q_bshd.shape
    num_kv_heads = k_bshd.shape[2]
    extent = pb_rev.shape[-1]
    dq = torch.empty_like(q_bshd)
    dk = torch.empty_like(k_bshd)
    dv = torch.empty_like(v_bshd)
    out_dpb_dtype = pb_rev.dtype if dpb_dtype is None else dpb_dtype
    if seq_len == 0:
        dpb_zero = torch.zeros_like(pb_rev, dtype=out_dpb_dtype) if need_dpb else None
        return dq, dk, dv, dpb_zero

    dpb_rev: torch.Tensor | None = None
    if need_dpb:
        if window_left is None or window_left >= extent - 1:
            dpb_rev = torch.empty(pb_rev.shape, dtype=out_dpb_dtype, device=pb_rev.device)
            dpb_rev[:, :, : min(seq_len, extent), :].zero_()
        else:
            dpb_rev = torch.zeros(pb_rev.shape, dtype=out_dpb_dtype, device=pb_rev.device)

    delta = torch.empty((batch, num_heads, seq_len), device=q_bshd.device, dtype=torch.float32)
    has_dlse = dlse is not None
    dlse_c = dlse.contiguous() if has_dlse and dlse is not None else lse

    bm_pre = 64
    major, _ = torch.cuda.get_device_capability(q_bshd.device)
    window = 0 if window_left is None else int(window_left) + 1
    if major == 9:
        # Hopper SM90 tuned backward tiles: 32x64 ns=2 for sliding DKDV (+18%), 64x32 ns=3 for all DQ (+28% win, +13% full).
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

    _rel_fa_bwd_dkdv_kernel[(triton.cdiv(seq_len, bn_dkdv), num_kv_heads, batch)](
        q_bshd,
        k_bshd,
        v_bshd,
        pb_rev,
        dout_bshd,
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
        num_warps=nw_bwd,
        num_stages=ns_dkdv,
    )

    dpb_arg = dpb_rev if need_dpb and dpb_rev is not None else pb_rev
    _rel_fa_bwd_dq_dpb_kernel[(triton.cdiv(seq_len, bm_dq), num_heads, batch)](
        q_bshd,
        k_bshd,
        v_bshd,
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
        num_warps=nw_bwd,
        num_stages=ns_dq,
    )
    return dq, dk, dv, dpb_rev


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
    major, minor = torch.cuda.get_device_capability(device)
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
    major, _ = torch.cuda.get_device_capability(device)
    if major < 9:
        return
    with torch.inference_mode(False), torch.no_grad():
        q = torch.zeros((1, 8, num_heads, 128), device=device, dtype=dtype)
        k = torch.zeros((1, 8, num_kv_heads, 128), device=device, dtype=dtype)
        cute_ok = _cute_bwd_supported(device, num_heads, num_kv_heads) if major >= 10 else False
        for extent, win_left in ((16, 7), (1024, 1023)):
            pb_rev = torch.zeros((1, num_heads, 8, extent), device=device, dtype=dtype)
            out, lse = triton_rel_fa_fwd(q, k, k, pb_rev, 128**-0.5, None)
            triton_rel_fa_fwd(q, k, k, pb_rev, 128**-0.5, win_left)
            if not cute_ok:
                for dpb_dt in (dtype, torch.float32):
                    triton_rel_fa_bwd(
                        q, k, k, pb_rev, out, out, lse, None, 128**-0.5, None, need_dpb=True, dpb_dtype=dpb_dt
                    )
                    triton_rel_fa_bwd(
                        q, k, k, pb_rev, out, out, lse, lse, 128**-0.5, win_left, need_dpb=True, dpb_dtype=dpb_dt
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
    major, _ = torch.cuda.get_device_capability(query.device)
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
        dout_c = dout_bshd.contiguous()
        if _cute_bwd_supported(q_bshd.device, q_bshd.shape[2], k_bshd.shape[2]):
            bwd_mod, grad_dtype = _select_bwd_mod(ctx.bias_dtype)
            d_pos_bias = _alloc_d_pos_bias(pos_bias_c.shape, grad_dtype, pos_bias_c.device, ctx.window_left)
            dq, dk, dv = _fa4_bwd(
                q_bshd,
                k_bshd,
                v_bshd,
                out_bshd,
                dout_c,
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
        dout_c = dout_bshd.contiguous()
        need_rel_or_proj = ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
        fp32_short_seq = q_bshd.shape[1] <= 2048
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
                dout_c,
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
    """Run SM100 FA4 / SM90 Triton relative-bias attention and apply Inkling 2 sink scaling, returning ``[B, S, H, D]``."""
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
