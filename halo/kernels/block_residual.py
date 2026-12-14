"""Fused block attention residual for Inkling 2: unweighted per-block RMSNorm, query dot products, softmax over
blocks and weighted accumulation without materializing fp32 ``[B, S, M, H]`` stacked or normed tensors. Token and
block counts are dynamic; single-query split tiles specialize on whether the high vector needs a tail mask."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels import sm90_res_mg_cuda
from halo.kernels.gradient_mode import run_kernel_function

# Hidden-axis tile widths; powers of two as ``tl.arange`` requires.
_FWD_BLOCK_H = 512
_BWD_PREP_BLOCK_H = 512
_BWD_DX_BLOCK_H = 512
# Single-query (Q == 1, 97/121 Inkling-2-Mini calls) uses 1D vectors with 4x fewer registers -> wider 1024 tiles.
_Q1_BLOCK_H = 1024
# Maximum hidden width for single-pass online-softmax & register-resident fused backward kernels.
_FAST_MAX_H = 4096
_SPLIT_LO_H = 2048
# Minimum query padding so Q in {1, 2, 3, 4} (Inkling 2 Small & Mini) shares one compiled binary.
_MIN_Q_PAD = 4
# Block-count padding for race-free in-register softmax/reduction (Inkling 2 has <= 13 blocks -> one M_PAD=16 binary).
_MIN_M_PAD = 16
# Upper bound on token reduction groups for deterministic ``d_queries`` accumulation.
_MAX_DQ_GROUPS = 256
_MIN_TOKENS_PER_GROUP = 64


def _resolve_eps(eps: float | None) -> float:
    return float(torch.finfo(torch.float32).eps) if eps is None else float(eps)


def _q_pad(num_queries: int) -> int:
    return max(_MIN_Q_PAD, triton.next_power_of_2(num_queries))


def _m_pad(n_total: int) -> int:
    return max(_MIN_M_PAD, triton.next_power_of_2(n_total))


def _fast_block_h(hidden: int) -> int:
    return max(64, triton.next_power_of_2(hidden))


def _split_hi_h(hidden: int) -> int:
    return max(64, triton.next_power_of_2(hidden - _SPLIT_LO_H))


def _validate_inputs(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> tuple[tuple[int, ...], int, int, int, int]:
    if partial_block_states.ndim < 1:
        raise ValueError(
            f"partial_block_states must have at least 1 dimension, got shape {tuple(partial_block_states.shape)}"
        )
    lead = tuple(partial_block_states.shape[:-1])
    hidden = partial_block_states.shape[-1]
    if block_states.ndim != partial_block_states.ndim + 1:
        raise ValueError(
            f"block_states must have shape (*lead, n_blocks, hidden) matching partial_block_states "
            f"{tuple(partial_block_states.shape)}, got {tuple(block_states.shape)}"
        )
    if tuple(block_states.shape[:-2]) != lead or block_states.shape[-1] != hidden:
        raise ValueError(
            f"block_states shape {tuple(block_states.shape)} does not match partial_block_states "
            f"shape {tuple(partial_block_states.shape)}"
        )
    if queries.ndim != 2 or queries.shape[1] != hidden:
        raise ValueError(f"queries must have shape (num_queries, {hidden}), got {tuple(queries.shape)}")
    if hidden < 1 or queries.shape[0] < 1:
        raise ValueError(f"hidden ({hidden}) and num_queries ({queries.shape[0]}) must be positive")
    n_tokens = math.prod(lead) if lead else 1
    return lead, n_tokens, block_states.shape[-2], queries.shape[0], hidden


def _flatten_block_states(states: torch.Tensor) -> torch.Tensor:
    """Flatten the token axes without copying a per-token block slice when its strides allow it."""
    if states.stride(-1) != 1:
        states = states.contiguous()
    return states.flatten(0, -3) if states.ndim > 2 else states.unsqueeze(0)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "num_queries", "block_row_stride", "block_stride"])
def _block_residual_fwd_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    num_queries,
    block_row_stride,
    block_stride,
    eps,
    scale,
    Q_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < num_queries
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total
    scores_mat = tl.full((M_PAD, Q_PAD), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    # Pass 1a: finished blocks (accumulated purely in registers -> zero inter-warp global RAW hazard).
    for m in range(0, n_blocks):
        block_base = t * block_row_stride + m * block_stride
        sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        raw_dot = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            col_mask = cols < hidden
            x = tl.load(block_states_ptr + block_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            q_tile = tl.load(
                queries_ptr + q_idx[:, None].to(tl.int64) * hidden + cols[None, :],
                mask=q_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sum_sq += x * x
            raw_dot += q_tile * x[None, :]
        inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
        score = tl.sum(raw_dot, axis=1) * (inv_rms * scale)
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        scores_mat = tl.where(is_m[:, None], score[None, :], scores_mat)

    # Pass 1b: partial block (index m = n_blocks).
    partial_base = t * hidden
    sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
    raw_dot = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        q_tile = tl.load(
            queries_ptr + q_idx[:, None].to(tl.int64) * hidden + cols[None, :],
            mask=q_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_sq += x * x
        raw_dot += q_tile * x[None, :]
    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
    score = tl.sum(raw_dot, axis=1) * (inv_rms * scale)
    is_last = m_idx == n_blocks
    inv_rms_vec = tl.where(is_last, inv_rms, inv_rms_vec)
    scores_mat = tl.where(is_last[:, None], score[None, :], scores_mat)

    # Pure in-register softmax over M = n_blocks + 1 blocks per query; store final outputs ONCE for backward.
    max_score = tl.max(scores_mat, axis=0)
    exp_scores = tl.where(m_mask[:, None] & q_mask[None, :], tl.exp(scores_mat - max_score[None, :]), 0.0)
    denom = tl.where(q_mask, tl.sum(exp_scores, axis=0), 1.0)
    w_mat = exp_scores / denom[None, :]
    wr_mat = w_mat * inv_rms_vec[:, None]

    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    tl.store(
        weights_ptr + (t * n_total + m_idx[:, None]) * num_queries + q_idx[None, :],
        w_mat,
        mask=m_mask[:, None] & q_mask[None, :],
    )

    # Pass 2: weighted accumulation directly to fp32 ``out[t, q, h]`` reading ``wr_mat`` from registers.
    out_base = t * num_queries * hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for m in range(0, n_blocks):
            wr = tl.sum(tl.where((m_idx == m)[:, None], wr_mat, 0.0), axis=0)
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
            acc += wr[:, None] * x[None, :]
        wr = tl.sum(tl.where((m_idx == n_blocks)[:, None], wr_mat, 0.0), axis=0)
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += wr[:, None] * x[None, :]
        tl.store(
            out_ptr + out_base + q_idx[:, None].to(tl.int64) * hidden + cols[None, :],
            acc,
            mask=q_mask[:, None] & col_mask[None, :],
        )


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "num_queries", "block_row_stride", "block_stride"])
def _block_residual_bwd_prep_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    u_ptr,
    alpha_ptr,
    n_tokens,
    n_blocks,
    hidden,
    num_queries,
    block_row_stride,
    block_stride,
    scale,
    Q_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Computes ``u[t, m, q] = scale * r[t, m] * da[t, m, q]`` and the RMSNorm backward scalar
    # ``alpha[t, m] = (r^2 / H) * sum_q (w * dw + da * a)`` purely in registers (zero scratch buffer, zero RAW hazard).
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < num_queries
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total
    mq_mask = m_mask[:, None] & q_mask[None, :]
    grad_base = t * num_queries * hidden

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w_mat = tl.load(
        weights_ptr + (t * n_total + m_idx[:, None]) * num_queries + q_idx[None, :], mask=mq_mask, other=0.0
    )
    dw_mat = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)
    a_mat = tl.zeros((M_PAD, Q_PAD), dtype=tl.float32)

    for m in range(0, n_blocks):
        block_base = t * block_row_stride + m * block_stride
        dot_gx = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        dot_qx = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            col_mask = cols < hidden
            qc_mask = q_mask[:, None] & col_mask[None, :]
            x = tl.load(block_states_ptr + block_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            g = tl.load(
                grad_out_ptr + grad_base + q_idx[:, None].to(tl.int64) * hidden + cols[None, :],
                mask=qc_mask,
                other=0.0,
            ).to(tl.float32)
            q = tl.load(
                queries_ptr + q_idx[:, None].to(tl.int64) * hidden + cols[None, :], mask=qc_mask, other=0.0
            ).to(tl.float32)
            dot_gx += g * x[None, :]
            dot_qx += q * x[None, :]
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        dw = r * tl.sum(dot_gx, axis=1)
        a = (scale * r) * tl.sum(dot_qx, axis=1)
        dw_mat = tl.where(is_m[:, None], dw[None, :], dw_mat)
        a_mat = tl.where(is_m[:, None], a[None, :], a_mat)

    partial_base = t * hidden
    dot_gx = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    dot_qx = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        qc_mask = q_mask[:, None] & col_mask[None, :]
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        g = tl.load(
            grad_out_ptr + grad_base + q_idx[:, None].to(tl.int64) * hidden + cols[None, :], mask=qc_mask, other=0.0
        ).to(tl.float32)
        q = tl.load(queries_ptr + q_idx[:, None].to(tl.int64) * hidden + cols[None, :], mask=qc_mask, other=0.0).to(
            tl.float32
        )
        dot_gx += g * x[None, :]
        dot_qx += q * x[None, :]
    is_last = m_idx == n_blocks
    r = tl.sum(tl.where(is_last, r_vec, 0.0), axis=0)
    dw = r * tl.sum(dot_gx, axis=1)
    a = (scale * r) * tl.sum(dot_qx, axis=1)
    dw_mat = tl.where(is_last[:, None], dw[None, :], dw_mat)
    a_mat = tl.where(is_last[:, None], a[None, :], a_mat)

    softmax_dot = tl.sum(w_mat * dw_mat, axis=0)
    da_mat = w_mat * (dw_mat - softmax_dot[None, :])
    u_mat = (scale * r_vec[:, None]) * da_mat
    alpha_vec = (r_vec * r_vec / hidden) * tl.sum(w_mat * dw_mat + da_mat * a_mat, axis=1)
    tl.store(u_ptr + (t * n_total + m_idx[:, None]) * num_queries + q_idx[None, :], u_mat, mask=mq_mask)
    tl.store(alpha_ptr + t * n_total + m_idx, alpha_vec, mask=m_mask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "n_blocks",
        "hidden",
        "num_queries",
        "tokens_per_group",
        "block_row_stride",
        "block_stride",
    ]
)
def _block_residual_bwd_dx_dq_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    u_ptr,
    alpha_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    dq_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    num_queries,
    block_row_stride,
    block_stride,
    tokens_per_group,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_DBLOCKS: tl.constexpr,
    WRITE_DPARTIAL: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
):
    t_group = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1)
    cols = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < num_queries
    qc_mask = q_mask[:, None] & col_mask[None, :]
    n_total = n_blocks + 1

    q_tile = tl.load(queries_ptr + q_idx[:, None].to(tl.int64) * hidden + cols[None, :], mask=qc_mask, other=0.0).to(
        tl.float32
    )
    dq_acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)

    t_base = t_group * tokens_per_group
    remaining = n_tokens - t_base
    count = tl.minimum(tokens_per_group, tl.maximum(remaining, 0)).to(tl.int32)
    for t_step in range(0, count):
        t = t_base + t_step
        g_tile = tl.load(
            grad_out_ptr + t * num_queries * hidden + q_idx[:, None].to(tl.int64) * hidden + cols[None, :],
            mask=qc_mask,
            other=0.0,
        ).to(tl.float32)

        if WRITE_DBLOCKS or COMPUTE_DQ:
            for m in range(0, n_blocks):
                off = (t * n_total + m) * num_queries + q_idx
                w = tl.load(weights_ptr + off, mask=q_mask, other=0.0)
                u = tl.load(u_ptr + off, mask=q_mask, other=0.0)
                r = tl.load(inv_rms_ptr + t * n_total + m)
                alpha = tl.load(alpha_ptr + t * n_total + m)
                block_off = t * block_row_stride + m * block_stride + cols
                x = tl.load(block_states_ptr + block_off, mask=col_mask, other=0.0).to(tl.float32)
                if WRITE_DBLOCKS:
                    dx = tl.sum((r * w)[:, None] * g_tile + u[:, None] * q_tile, axis=0) - alpha * x
                    grad_off = (t * n_blocks + m) * hidden + cols
                    tl.store(d_block_states_ptr + grad_off, dx.to(d_block_states_ptr.dtype.element_ty), mask=col_mask)
                if COMPUTE_DQ:
                    dq_acc += u[:, None] * x[None, :]

        if WRITE_DPARTIAL or COMPUTE_DQ:
            off = (t * n_total + n_blocks) * num_queries + q_idx
            w = tl.load(weights_ptr + off, mask=q_mask, other=0.0)
            u = tl.load(u_ptr + off, mask=q_mask, other=0.0)
            r = tl.load(inv_rms_ptr + t * n_total + n_blocks)
            alpha = tl.load(alpha_ptr + t * n_total + n_blocks)
            partial_off = t * hidden + cols
            x = tl.load(partial_ptr + partial_off, mask=col_mask, other=0.0).to(tl.float32)
            if WRITE_DPARTIAL:
                dx = tl.sum((r * w)[:, None] * g_tile + u[:, None] * q_tile, axis=0) - alpha * x
                tl.store(d_partial_ptr + partial_off, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)
            if COMPUTE_DQ:
                dq_acc += u[:, None] * x[None, :]

    if COMPUTE_DQ:
        tl.store(
            dq_partial_ptr + t_group * num_queries * hidden + q_idx[:, None].to(tl.int64) * hidden + cols[None, :],
            dq_acc,
            mask=qc_mask,
        )


@triton.jit(
    do_not_specialize=["n_blocks", "hidden", "num_queries", "block_row_stride", "block_stride", "first", "stop"]
)
def _block_residual_bwd_dx_only_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    u_ptr,
    alpha_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_blocks,
    hidden,
    num_queries,
    block_row_stride,
    block_stride,
    first,
    stop,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < num_queries
    qc_mask = q_mask[:, None] & col_mask[None, :]
    q_off = q_idx[:, None].to(tl.int64) * hidden + cols[None, :]
    q_tile = tl.load(queries_ptr + q_off, mask=qc_mask, other=0.0).to(tl.float32)
    g_tile = tl.load(grad_out_ptr + t * num_queries * hidden + q_off, mask=qc_mask, other=0.0).to(tl.float32)

    # Finished blocks occupy [0, n_blocks); the partial block is at n_blocks.
    for m in range(first, stop):
        row = t * (n_blocks + 1) + m
        off = row * num_queries + q_idx
        w = tl.load(weights_ptr + off, mask=q_mask, other=0.0)
        u = tl.load(u_ptr + off, mask=q_mask, other=0.0)
        r = tl.load(inv_rms_ptr + row)
        alpha = tl.load(alpha_ptr + row)
        if m < n_blocks:
            block_off = t * block_row_stride + m * block_stride + cols
            x = tl.load(block_states_ptr + block_off, mask=col_mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        dx = tl.sum((r * w)[:, None] * g_tile + u[:, None] * q_tile, axis=0) - alpha * x
        if m < n_blocks:
            grad_off = (t * n_blocks + m) * hidden + cols
            tl.store(d_block_states_ptr + grad_off, dx.to(d_block_states_ptr.dtype.element_ty), mask=col_mask)
        else:
            tl.store(d_partial_ptr + t * hidden + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q1_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total
    scores_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks):
        block_base = t * block_row_stride + m * block_stride
        sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        raw_dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            col_mask = cols < hidden
            x = tl.load(block_states_ptr + block_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            q_tile = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            sum_sq += x * x
            raw_dot += q_tile * x
        inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
        score = tl.sum(raw_dot, axis=0) * (inv_rms * scale)
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        scores_vec = tl.where(is_m, score, scores_vec)

    partial_base = t * hidden
    sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
    raw_dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        q_tile = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        sum_sq += x * x
        raw_dot += q_tile * x
    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
    score = tl.sum(raw_dot, axis=0) * (inv_rms * scale)
    is_last = m_idx == n_blocks
    inv_rms_vec = tl.where(is_last, inv_rms, inv_rms_vec)
    scores_vec = tl.where(is_last, score, scores_vec)

    max_score = tl.max(scores_vec, axis=0)
    exp_scores = tl.where(m_mask, tl.exp(scores_vec - max_score), 0.0)
    w_vec = exp_scores / tl.sum(exp_scores, axis=0)
    wr_vec = w_vec * inv_rms_vec

    tl.store(weights_ptr + t * n_total + m_idx, w_vec, mask=m_mask)
    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)

    out_base = t * hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for m in range(0, n_blocks):
            wr = tl.sum(tl.where(m_idx == m, wr_vec, 0.0), axis=0)
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
            acc += wr * x
        wr = tl.sum(tl.where(m_idx == n_blocks, wr_vec, 0.0), axis=0)
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += wr * x
        tl.store(out_ptr + out_base + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_bwd_prep_q1_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    u_ptr,
    alpha_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total
    grad_base = t * hidden

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w_vec = tl.load(weights_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    dw_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    a_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks):
        block_base = t * block_row_stride + m * block_stride
        dot_gx = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_qx = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            col_mask = cols < hidden
            x = tl.load(block_states_ptr + block_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            g = tl.load(grad_out_ptr + grad_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            q = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            dot_gx += g * x
            dot_qx += q * x
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        dw_vec = tl.where(is_m, r * tl.sum(dot_gx, axis=0), dw_vec)
        a_vec = tl.where(is_m, (scale * r) * tl.sum(dot_qx, axis=0), a_vec)

    partial_base = t * hidden
    dot_gx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dot_qx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        g = tl.load(grad_out_ptr + grad_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        q = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        dot_gx += g * x
        dot_qx += q * x
    is_last = m_idx == n_blocks
    r = tl.sum(tl.where(is_last, r_vec, 0.0), axis=0)
    dw_vec = tl.where(is_last, r * tl.sum(dot_gx, axis=0), dw_vec)
    a_vec = tl.where(is_last, (scale * r) * tl.sum(dot_qx, axis=0), a_vec)

    softmax_dot = tl.sum(w_vec * dw_vec, axis=0)
    da_vec = w_vec * (dw_vec - softmax_dot)
    u_vec = (scale * r_vec) * da_vec
    alpha_vec = (r_vec * r_vec / hidden) * (w_vec * dw_vec + da_vec * a_vec)
    tl.store(u_ptr + t * n_total + m_idx, u_vec, mask=m_mask)
    tl.store(alpha_ptr + t * n_total + m_idx, alpha_vec, mask=m_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q1_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-kernel fused backward for Q==1 when queries are frozen (eliminates u/alpha HBM round-trip & 2nd launch)."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total
    grad_base = t * hidden

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w_vec = tl.load(weights_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    dw_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    a_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks):
        block_base = t * block_row_stride + m * block_stride
        dot_gx = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_qx = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            col_mask = cols < hidden
            x = tl.load(block_states_ptr + block_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            g = tl.load(grad_out_ptr + grad_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            q = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            dot_gx += g * x
            dot_qx += q * x
        r = tl.load(inv_rms_ptr + t * n_total + m)
        is_m = m_idx == m
        dw_vec = tl.where(is_m, r * tl.sum(dot_gx, axis=0), dw_vec)
        a_vec = tl.where(is_m, (scale * r) * tl.sum(dot_qx, axis=0), a_vec)

    partial_base = t * hidden
    dot_gx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dot_qx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        g = tl.load(grad_out_ptr + grad_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        q = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        dot_gx += g * x
        dot_qx += q * x
    r = tl.load(inv_rms_ptr + t * n_total + n_blocks)
    is_last = m_idx == n_blocks
    dw_vec = tl.where(is_last, r * tl.sum(dot_gx, axis=0), dw_vec)
    a_vec = tl.where(is_last, (scale * r) * tl.sum(dot_qx, axis=0), a_vec)

    softmax_dot = tl.sum(w_vec * dw_vec, axis=0)
    da_vec = w_vec * (dw_vec - softmax_dot)
    u_vec = (scale * r_vec) * da_vec
    alpha_vec = (r_vec * r_vec / hidden) * (w_vec * dw_vec + da_vec * a_vec)

    # Pass 2: compute d_block_states and d_partial directly from in-register u_vec / alpha_vec.
    for m in range(first, stop):
        row = t * n_total + m
        w_m = tl.load(weights_ptr + row)
        r_m = tl.load(inv_rms_ptr + row)
        rw_m = r_m * w_m
        is_m = m_idx == m
        u_m = tl.sum(tl.where(is_m, u_vec, 0.0), axis=0)
        alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            block_base = t * block_row_stride + m * block_stride
            grad_m_base = (t * n_blocks + m) * hidden
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                col_mask = cols < hidden
                g = tl.load(grad_out_ptr + grad_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                q = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                x = tl.load(block_states_ptr + block_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                dx = rw_m * g + u_m * q - alpha_m * x
                tl.store(
                    d_block_states_ptr + grad_m_base + cols, dx.to(d_block_states_ptr.dtype.element_ty), mask=col_mask
                )
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                col_mask = cols < hidden
                g = tl.load(grad_out_ptr + grad_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                q = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                x = tl.load(partial_ptr + partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                dx = rw_m * g + u_m * q - alpha_m * x
                tl.store(d_partial_ptr + partial_base + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_dx_only_q1_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    u_ptr,
    alpha_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    first,
    stop,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    q_tile = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    g_tile = tl.load(grad_out_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)

    for m in range(first, stop):
        row = t * (n_blocks + 1) + m
        w = tl.load(weights_ptr + row)
        u = tl.load(u_ptr + row)
        r = tl.load(inv_rms_ptr + row)
        alpha = tl.load(alpha_ptr + row)
        if m < n_blocks:
            block_off = t * block_row_stride + m * block_stride + cols
            x = tl.load(block_states_ptr + block_off, mask=col_mask, other=0.0).to(tl.float32)
            dx = (r * w) * g_tile + u * q_tile - alpha * x
            grad_off = (t * n_blocks + m) * hidden + cols
            tl.store(d_block_states_ptr + grad_off, dx.to(d_block_states_ptr.dtype.element_ty), mask=col_mask)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
            dx = (r * w) * g_tile + u * q_tile - alpha * x
            tl.store(d_partial_ptr + t * hidden + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q1_1pass_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass online-softmax forward for Q==1, hidden <= 2048 (reads each block & query once)."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    q_reg = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    scores_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    m_max = float("-inf")
    l_sum = 0.0
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        score = tl.sum(q_reg * x, axis=0) * (inv_rms * scale)
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        scores_vec = tl.where(is_m, score, scores_vec)
        m_new = tl.where(m == 0, score, tl.maximum(m_max, score))
        alpha = tl.where(m == 0, 0.0, tl.exp(m_max - m_new))
        p = tl.exp(score - m_new)
        l_sum = l_sum * alpha + p
        acc = acc * alpha + (p * inv_rms) * x
        m_max = m_new

    w_vec = tl.where(m_mask, tl.exp(scores_vec - m_max) / l_sum, 0.0)
    tl.store(weights_ptr + t * n_total + m_idx, w_vec, mask=m_mask)
    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    tl.store(out_ptr + t * hidden + cols, acc / l_sum, mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q1_split_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    last_ptr,
    cached_rms_ptr,
    M_PAD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    FULL_HI: tl.constexpr,
):
    """Zero-waste split-vector single-pass online-softmax forward for Q==1, 2048 < hidden <= 4096."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = tl.full((BLOCK_LO,), True, tl.int1)
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = tl.full((BLOCK_HI,), True, tl.int1) if FULL_HI else c_hi < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    q_lo = tl.load(queries_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q_hi = tl.load(queries_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    scores_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    m_max = float("-inf")
    l_sum = 0.0
    acc_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            if last_ptr is not None:
                b_base = tl.where(m == n_blocks - 1, last_ptr + t * hidden, b_base)
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        if cached_rms_ptr is not None and m < n_blocks:
            inv_rms = tl.load(cached_rms_ptr + t * n_total + m)
        else:
            inv_rms = tl.rsqrt((tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0)) / hidden + eps)
        score = (tl.sum(q_lo * x_lo, axis=0) + tl.sum(q_hi * x_hi, axis=0)) * (inv_rms * scale)
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        scores_vec = tl.where(is_m, score, scores_vec)
        m_new = tl.where(m == 0, score, tl.maximum(m_max, score))
        alpha = tl.where(m == 0, 0.0, tl.exp(m_max - m_new))
        p = tl.exp(score - m_new)
        l_sum = l_sum * alpha + p
        pir = p * inv_rms
        acc_lo = acc_lo * alpha + pir * x_lo
        acc_hi = acc_hi * alpha + pir * x_hi
        m_max = m_new

    w_vec = tl.where(m_mask, tl.exp(scores_vec - m_max) / l_sum, 0.0)
    tl.store(weights_ptr + t * n_total + m_idx, w_vec, mask=m_mask)
    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    inv_l = 1.0 / l_sum
    tl.store(out_ptr + t * hidden + c_lo, acc_lo * inv_l, mask=m_lo)
    tl.store(out_ptr + t * hidden + c_hi, acc_hi * inv_l, mask=m_hi)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q3_1pass_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass online-softmax forward for Q==3, hidden <= 2048 (zero Q_PAD waste, 1x block reads)."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    q0 = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    q1 = tl.load(queries_ptr + hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q2 = tl.load(queries_ptr + 2 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)

    s0_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s1_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s2_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    m0 = float("-inf")
    l0 = 0.0
    acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    m1 = float("-inf")
    l1 = 0.0
    acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    m2 = float("-inf")
    l2 = 0.0
    acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        rs = inv_rms * scale
        sc0 = tl.sum(q0 * x, axis=0) * rs
        sc1 = tl.sum(q1 * x, axis=0) * rs
        sc2 = tl.sum(q2 * x, axis=0) * rs
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        s0_vec = tl.where(is_m, sc0, s0_vec)
        s1_vec = tl.where(is_m, sc1, s1_vec)
        s2_vec = tl.where(is_m, sc2, s2_vec)

        mn0 = tl.where(m == 0, sc0, tl.maximum(m0, sc0))
        a0 = tl.where(m == 0, 0.0, tl.exp(m0 - mn0))
        p0 = tl.exp(sc0 - mn0)
        l0 = l0 * a0 + p0
        acc0 = acc0 * a0 + (p0 * inv_rms) * x
        m0 = mn0

        mn1 = tl.where(m == 0, sc1, tl.maximum(m1, sc1))
        a1 = tl.where(m == 0, 0.0, tl.exp(m1 - mn1))
        p1 = tl.exp(sc1 - mn1)
        l1 = l1 * a1 + p1
        acc1 = acc1 * a1 + (p1 * inv_rms) * x
        m1 = mn1

        mn2 = tl.where(m == 0, sc2, tl.maximum(m2, sc2))
        a2 = tl.where(m == 0, 0.0, tl.exp(m2 - mn2))
        p2 = tl.exp(sc2 - mn2)
        l2 = l2 * a2 + p2
        acc2 = acc2 * a2 + (p2 * inv_rms) * x
        m2 = mn2

    w0 = tl.where(m_mask, tl.exp(s0_vec - m0) / l0, 0.0)
    w1 = tl.where(m_mask, tl.exp(s1_vec - m1) / l1, 0.0)
    w2 = tl.where(m_mask, tl.exp(s2_vec - m2) / l2, 0.0)
    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 3 + 0, w0, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 3 + 1, w1, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 3 + 2, w2, mask=m_mask)
    ob = t * 3 * hidden
    tl.store(out_ptr + ob + cols, acc0 / l0, mask=col_mask)
    tl.store(out_ptr + ob + hidden + cols, acc1 / l1, mask=col_mask)
    tl.store(out_ptr + ob + 2 * hidden + cols, acc2 / l2, mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q3_split_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Zero-waste split-vector single-pass online-softmax forward for Q==3, 2048 < hidden <= 4096."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < hidden
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    q0_lo = tl.load(queries_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q0_hi = tl.load(queries_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q1_lo = tl.load(queries_ptr + hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q1_hi = tl.load(queries_ptr + hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q2_lo = tl.load(queries_ptr + 2 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q2_hi = tl.load(queries_ptr + 2 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    s0_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s1_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s2_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    m0 = float("-inf")
    l0 = 0.0
    acc0_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc0_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)
    m1 = float("-inf")
    l1 = 0.0
    acc1_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc1_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)
    m2 = float("-inf")
    l2 = 0.0
    acc2_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc2_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt((tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0)) / hidden + eps)
        rs = inv_rms * scale
        sc0 = (tl.sum(q0_lo * x_lo, axis=0) + tl.sum(q0_hi * x_hi, axis=0)) * rs
        sc1 = (tl.sum(q1_lo * x_lo, axis=0) + tl.sum(q1_hi * x_hi, axis=0)) * rs
        sc2 = (tl.sum(q2_lo * x_lo, axis=0) + tl.sum(q2_hi * x_hi, axis=0)) * rs
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        s0_vec = tl.where(is_m, sc0, s0_vec)
        s1_vec = tl.where(is_m, sc1, s1_vec)
        s2_vec = tl.where(is_m, sc2, s2_vec)

        mn0 = tl.where(m == 0, sc0, tl.maximum(m0, sc0))
        a0 = tl.where(m == 0, 0.0, tl.exp(m0 - mn0))
        p0 = tl.exp(sc0 - mn0)
        l0 = l0 * a0 + p0
        pir0 = p0 * inv_rms
        acc0_lo = acc0_lo * a0 + pir0 * x_lo
        acc0_hi = acc0_hi * a0 + pir0 * x_hi
        m0 = mn0

        mn1 = tl.where(m == 0, sc1, tl.maximum(m1, sc1))
        a1 = tl.where(m == 0, 0.0, tl.exp(m1 - mn1))
        p1 = tl.exp(sc1 - mn1)
        l1 = l1 * a1 + p1
        pir1 = p1 * inv_rms
        acc1_lo = acc1_lo * a1 + pir1 * x_lo
        acc1_hi = acc1_hi * a1 + pir1 * x_hi
        m1 = mn1

        mn2 = tl.where(m == 0, sc2, tl.maximum(m2, sc2))
        a2 = tl.where(m == 0, 0.0, tl.exp(m2 - mn2))
        p2 = tl.exp(sc2 - mn2)
        l2 = l2 * a2 + p2
        pir2 = p2 * inv_rms
        acc2_lo = acc2_lo * a2 + pir2 * x_lo
        acc2_hi = acc2_hi * a2 + pir2 * x_hi
        m2 = mn2

    w0 = tl.where(m_mask, tl.exp(s0_vec - m0) / l0, 0.0)
    w1 = tl.where(m_mask, tl.exp(s1_vec - m1) / l1, 0.0)
    w2 = tl.where(m_mask, tl.exp(s2_vec - m2) / l2, 0.0)
    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 3 + 0, w0, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 3 + 1, w1, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 3 + 2, w2, mask=m_mask)
    ob = t * 3 * hidden
    tl.store(out_ptr + ob + c_lo, acc0_lo / l0, mask=m_lo)
    tl.store(out_ptr + ob + c_hi, acc0_hi / l0, mask=m_hi)
    tl.store(out_ptr + ob + hidden + c_lo, acc1_lo / l1, mask=m_lo)
    tl.store(out_ptr + ob + hidden + c_hi, acc1_hi / l1, mask=m_hi)
    tl.store(out_ptr + ob + 2 * hidden + c_lo, acc2_lo / l2, mask=m_lo)
    tl.store(out_ptr + ob + 2 * hidden + c_hi, acc2_hi / l2, mask=m_hi)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q1_split_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    last_ptr,
    d_last_ptr,
    d_skip_ptr,
    M_PAD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    FULL_BF16: tl.constexpr,
):
    """Zero-waste split-vector single-kernel fused Q==1 frozen-query backward for 2048 < hidden <= 4096 (4 warps)."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = tl.full((BLOCK_LO,), True, tl.int1) if FULL_BF16 else c_lo < hidden
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = tl.full((BLOCK_HI,), True, tl.int1) if FULL_BF16 else c_hi < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    r_base = inv_rms_ptr + t * n_total
    r_vec = tl.load(r_base + m_idx, mask=m_mask, other=0.0)
    w_vec = tl.load(weights_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    gb = grad_out_ptr + t * hidden
    g_lo = tl.load(gb + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g_hi = tl.load(gb + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q_lo = tl.load(queries_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q_hi = tl.load(queries_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    dw_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    a_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            if last_ptr is not None:
                b_base = tl.where(m == n_blocks - 1, last_ptr + t * hidden, b_base)
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0, eviction_policy="evict_last").to(tl.float32)
        r = tl.load(r_base + m)
        is_m = m_idx == m
        dw_vec = tl.where(is_m, r * (tl.sum(g_lo * x_lo, axis=0) + tl.sum(g_hi * x_hi, axis=0)), dw_vec)
        a_vec = tl.where(is_m, (scale * r) * (tl.sum(q_lo * x_lo, axis=0) + tl.sum(q_hi * x_hi, axis=0)), a_vec)

    softmax_dot = tl.sum(w_vec * dw_vec, axis=0)
    da_vec = w_vec * (dw_vec - softmax_dot)
    u_vec = (scale * r_vec) * da_vec
    alpha_vec = (r_vec * r_vec / hidden) * (w_vec * dw_vec + da_vec * a_vec)
    rw_vec = r_vec * w_vec

    for m in range(first, stop):
        if M_PAD <= 32:
            # Each vector already holds one coefficient per block. Select its lane directly rather
            # than masking every other lane and reducing a mostly-zero vector three times per block.
            lane = tl.full((1,), m, tl.int32)
            rw_m = tl.sum(tl.gather(rw_vec, lane, axis=0), axis=0)
            u_m = tl.sum(tl.gather(u_vec, lane, axis=0), axis=0)
            alpha_m = tl.sum(tl.gather(alpha_vec, lane, axis=0), axis=0)
        else:
            is_m = m_idx == m
            rw_m = tl.sum(tl.where(is_m, rw_vec, 0.0), axis=0)
            u_m = tl.sum(tl.where(is_m, u_vec, 0.0), axis=0)
            alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            if last_ptr is not None:
                b_base = tl.where(m == n_blocks - 1, last_ptr + t * hidden, b_base)
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
            dx_lo = rw_m * g_lo + u_m * q_lo - alpha_m * x_lo
            dx_hi = rw_m * g_hi + u_m * q_hi - alpha_m * x_hi
            if d_last_ptr is not None:
                dst = tl.where(m == n_blocks - 1, d_last_ptr + t * hidden, d_block_states_ptr + (t * (n_blocks - 1) + m) * hidden)
            else:
                dst = d_block_states_ptr + (t * n_blocks + m) * hidden
            tl.store(dst + c_lo, dx_lo.to(d_block_states_ptr.dtype.element_ty), mask=m_lo)
            tl.store(dst + c_hi, dx_hi.to(d_block_states_ptr.dtype.element_ty), mask=m_hi)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
            dx_lo = rw_m * g_lo + u_m * q_lo - alpha_m * x_lo
            dx_hi = rw_m * g_hi + u_m * q_hi - alpha_m * x_hi
            ob = t * hidden
            if d_skip_ptr is not None:
                # Match the cast before autograd's residual add, including BF16 rounding.
                grad_lo = tl.load(d_skip_ptr + ob + c_lo, mask=m_lo, other=0.0)
                grad_hi = tl.load(d_skip_ptr + ob + c_hi, mask=m_hi, other=0.0)
                dx_lo = dx_lo.to(d_partial_ptr.dtype.element_ty).to(tl.float32) + grad_lo.to(tl.float32)
                dx_hi = dx_hi.to(d_partial_ptr.dtype.element_ty).to(tl.float32) + grad_hi.to(tl.float32)
            tl.store(d_partial_ptr + ob + c_lo, dx_lo.to(d_partial_ptr.dtype.element_ty), mask=m_lo)
            tl.store(d_partial_ptr + ob + c_hi, dx_hi.to(d_partial_ptr.dtype.element_ty), mask=m_hi)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q1_reg_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Register-resident fused Q==1 frozen-query backward (loads g & q once, pins x in L2 via evict_last)."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w_vec = tl.load(weights_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    g_reg = tl.load(grad_out_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q_reg = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    dw_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    a_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols,
                mask=col_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        dw_vec = tl.where(is_m, r * tl.sum(g_reg * x, axis=0), dw_vec)
        a_vec = tl.where(is_m, (scale * r) * tl.sum(q_reg * x, axis=0), a_vec)

    softmax_dot = tl.sum(w_vec * dw_vec, axis=0)
    da_vec = w_vec * (dw_vec - softmax_dot)
    u_vec = (scale * r_vec) * da_vec
    alpha_vec = (r_vec * r_vec / hidden) * (w_vec * dw_vec + da_vec * a_vec)
    rw_vec = r_vec * w_vec

    for m in range(first, stop):
        is_m = m_idx == m
        rw_m = tl.sum(tl.where(is_m, rw_vec, 0.0), axis=0)
        u_m = tl.sum(tl.where(is_m, u_vec, 0.0), axis=0)
        alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        dx = rw_m * g_reg + u_m * q_reg - alpha_m * x
        if m < n_blocks:
            tl.store(
                d_block_states_ptr + (t * n_blocks + m) * hidden + cols,
                dx.to(d_block_states_ptr.dtype.element_ty),
                mask=col_mask,
            )
        else:
            tl.store(d_partial_ptr + t * hidden + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q3_1pass_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-kernel register-resident fused Q==3 frozen-query backward for hidden <= 2048."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w0 = tl.load(weights_ptr + (t * n_total + m_idx) * 3 + 0, mask=m_mask, other=0.0)
    w1 = tl.load(weights_ptr + (t * n_total + m_idx) * 3 + 1, mask=m_mask, other=0.0)
    w2 = tl.load(weights_ptr + (t * n_total + m_idx) * 3 + 2, mask=m_mask, other=0.0)

    gb = t * 3 * hidden
    g0 = tl.load(grad_out_ptr + gb + cols, mask=col_mask, other=0.0).to(tl.float32)
    g1 = tl.load(grad_out_ptr + gb + hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    g2 = tl.load(grad_out_ptr + gb + 2 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q0 = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    q1 = tl.load(queries_ptr + hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q2 = tl.load(queries_ptr + 2 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)

    dw0 = tl.zeros((M_PAD,), dtype=tl.float32)
    a0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw1 = tl.zeros((M_PAD,), dtype=tl.float32)
    a1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw2 = tl.zeros((M_PAD,), dtype=tl.float32)
    a2 = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols,
                mask=col_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        rs = scale * r
        dw0 = tl.where(is_m, r * tl.sum(g0 * x, axis=0), dw0)
        a0 = tl.where(is_m, rs * tl.sum(q0 * x, axis=0), a0)
        dw1 = tl.where(is_m, r * tl.sum(g1 * x, axis=0), dw1)
        a1 = tl.where(is_m, rs * tl.sum(q1 * x, axis=0), a1)
        dw2 = tl.where(is_m, r * tl.sum(g2 * x, axis=0), dw2)
        a2 = tl.where(is_m, rs * tl.sum(q2 * x, axis=0), a2)

    da0 = w0 * (dw0 - tl.sum(w0 * dw0, axis=0))
    u0 = (scale * r_vec) * da0
    rw0 = r_vec * w0
    da1 = w1 * (dw1 - tl.sum(w1 * dw1, axis=0))
    u1 = (scale * r_vec) * da1
    rw1 = r_vec * w1
    da2 = w2 * (dw2 - tl.sum(w2 * dw2, axis=0))
    u2 = (scale * r_vec) * da2
    rw2 = r_vec * w2
    alpha_vec = (r_vec * r_vec / hidden) * (w0 * dw0 + da0 * a0 + w1 * dw1 + da1 * a1 + w2 * dw2 + da2 * a2)

    for m in range(first, stop):
        is_m = m_idx == m
        rw0_m = tl.sum(tl.where(is_m, rw0, 0.0), axis=0)
        u0_m = tl.sum(tl.where(is_m, u0, 0.0), axis=0)
        rw1_m = tl.sum(tl.where(is_m, rw1, 0.0), axis=0)
        u1_m = tl.sum(tl.where(is_m, u1, 0.0), axis=0)
        rw2_m = tl.sum(tl.where(is_m, rw2, 0.0), axis=0)
        u2_m = tl.sum(tl.where(is_m, u2, 0.0), axis=0)
        alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        dx = rw0_m * g0 + u0_m * q0 + rw1_m * g1 + u1_m * q1 + rw2_m * g2 + u2_m * q2 - alpha_m * x
        if m < n_blocks:
            tl.store(
                d_block_states_ptr + (t * n_blocks + m) * hidden + cols,
                dx.to(d_block_states_ptr.dtype.element_ty),
                mask=col_mask,
            )
        else:
            tl.store(d_partial_ptr + t * hidden + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q3_split_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    M_PAD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Zero-waste split-vector single-kernel fused Q==3 frozen-query backward for 2048 < hidden <= 4096."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < hidden
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w0 = tl.load(weights_ptr + (t * n_total + m_idx) * 3 + 0, mask=m_mask, other=0.0)
    w1 = tl.load(weights_ptr + (t * n_total + m_idx) * 3 + 1, mask=m_mask, other=0.0)
    w2 = tl.load(weights_ptr + (t * n_total + m_idx) * 3 + 2, mask=m_mask, other=0.0)

    gb = t * 3 * hidden
    g0_lo = tl.load(grad_out_ptr + gb + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g0_hi = tl.load(grad_out_ptr + gb + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    g1_lo = tl.load(grad_out_ptr + gb + hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g1_hi = tl.load(grad_out_ptr + gb + hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    g2_lo = tl.load(grad_out_ptr + gb + 2 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g2_hi = tl.load(grad_out_ptr + gb + 2 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    q0_lo = tl.load(queries_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q0_hi = tl.load(queries_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q1_lo = tl.load(queries_ptr + hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q1_hi = tl.load(queries_ptr + hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q2_lo = tl.load(queries_ptr + 2 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q2_hi = tl.load(queries_ptr + 2 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    dw0 = tl.zeros((M_PAD,), dtype=tl.float32)
    a0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw1 = tl.zeros((M_PAD,), dtype=tl.float32)
    a1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw2 = tl.zeros((M_PAD,), dtype=tl.float32)
    a2 = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0, eviction_policy="evict_last").to(tl.float32)
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        rs = scale * r
        dw0 = tl.where(is_m, r * (tl.sum(g0_lo * x_lo, axis=0) + tl.sum(g0_hi * x_hi, axis=0)), dw0)
        a0 = tl.where(is_m, rs * (tl.sum(q0_lo * x_lo, axis=0) + tl.sum(q0_hi * x_hi, axis=0)), a0)
        dw1 = tl.where(is_m, r * (tl.sum(g1_lo * x_lo, axis=0) + tl.sum(g1_hi * x_hi, axis=0)), dw1)
        a1 = tl.where(is_m, rs * (tl.sum(q1_lo * x_lo, axis=0) + tl.sum(q1_hi * x_hi, axis=0)), a1)
        dw2 = tl.where(is_m, r * (tl.sum(g2_lo * x_lo, axis=0) + tl.sum(g2_hi * x_hi, axis=0)), dw2)
        a2 = tl.where(is_m, rs * (tl.sum(q2_lo * x_lo, axis=0) + tl.sum(q2_hi * x_hi, axis=0)), a2)

    da0 = w0 * (dw0 - tl.sum(w0 * dw0, axis=0))
    u0 = (scale * r_vec) * da0
    rw0 = r_vec * w0
    da1 = w1 * (dw1 - tl.sum(w1 * dw1, axis=0))
    u1 = (scale * r_vec) * da1
    rw1 = r_vec * w1
    da2 = w2 * (dw2 - tl.sum(w2 * dw2, axis=0))
    u2 = (scale * r_vec) * da2
    rw2 = r_vec * w2
    alpha_vec = (r_vec * r_vec / hidden) * (w0 * dw0 + da0 * a0 + w1 * dw1 + da1 * a1 + w2 * dw2 + da2 * a2)

    for m in range(first, stop):
        is_m = m_idx == m
        rw0_m = tl.sum(tl.where(is_m, rw0, 0.0), axis=0)
        u0_m = tl.sum(tl.where(is_m, u0, 0.0), axis=0)
        rw1_m = tl.sum(tl.where(is_m, rw1, 0.0), axis=0)
        u1_m = tl.sum(tl.where(is_m, u1, 0.0), axis=0)
        rw2_m = tl.sum(tl.where(is_m, rw2, 0.0), axis=0)
        u2_m = tl.sum(tl.where(is_m, u2, 0.0), axis=0)
        alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        dx_lo = (
            rw0_m * g0_lo
            + u0_m * q0_lo
            + rw1_m * g1_lo
            + u1_m * q1_lo
            + rw2_m * g2_lo
            + u2_m * q2_lo
            - alpha_m * x_lo
        )
        dx_hi = (
            rw0_m * g0_hi
            + u0_m * q0_hi
            + rw1_m * g1_hi
            + u1_m * q1_hi
            + rw2_m * g2_hi
            + u2_m * q2_hi
            - alpha_m * x_hi
        )
        if m < n_blocks:
            ob = (t * n_blocks + m) * hidden
            tl.store(d_block_states_ptr + ob + c_lo, dx_lo.to(d_block_states_ptr.dtype.element_ty), mask=m_lo)
            tl.store(d_block_states_ptr + ob + c_hi, dx_hi.to(d_block_states_ptr.dtype.element_ty), mask=m_hi)
        else:
            ob = t * hidden
            tl.store(d_partial_ptr + ob + c_lo, dx_lo.to(d_partial_ptr.dtype.element_ty), mask=m_lo)
            tl.store(d_partial_ptr + ob + c_hi, dx_hi.to(d_partial_ptr.dtype.element_ty), mask=m_hi)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q4_1pass_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass online-softmax forward for Q==4 (Inkling2Loop message_input), hidden <= 2048."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    q0 = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    q1 = tl.load(queries_ptr + hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q2 = tl.load(queries_ptr + 2 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q3 = tl.load(queries_ptr + 3 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)

    s0_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s1_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s2_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s3_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    m0 = float("-inf")
    l0 = 0.0
    acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    m1 = float("-inf")
    l1 = 0.0
    acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    m2 = float("-inf")
    l2 = 0.0
    acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    m3 = float("-inf")
    l3 = 0.0
    acc3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        rs = inv_rms * scale
        sc0 = tl.sum(q0 * x, axis=0) * rs
        sc1 = tl.sum(q1 * x, axis=0) * rs
        sc2 = tl.sum(q2 * x, axis=0) * rs
        sc3 = tl.sum(q3 * x, axis=0) * rs
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        s0_vec = tl.where(is_m, sc0, s0_vec)
        s1_vec = tl.where(is_m, sc1, s1_vec)
        s2_vec = tl.where(is_m, sc2, s2_vec)
        s3_vec = tl.where(is_m, sc3, s3_vec)

        mn0 = tl.where(m == 0, sc0, tl.maximum(m0, sc0))
        a0 = tl.where(m == 0, 0.0, tl.exp(m0 - mn0))
        p0 = tl.exp(sc0 - mn0)
        l0 = l0 * a0 + p0
        acc0 = acc0 * a0 + (p0 * inv_rms) * x
        m0 = mn0

        mn1 = tl.where(m == 0, sc1, tl.maximum(m1, sc1))
        a1 = tl.where(m == 0, 0.0, tl.exp(m1 - mn1))
        p1 = tl.exp(sc1 - mn1)
        l1 = l1 * a1 + p1
        acc1 = acc1 * a1 + (p1 * inv_rms) * x
        m1 = mn1

        mn2 = tl.where(m == 0, sc2, tl.maximum(m2, sc2))
        a2 = tl.where(m == 0, 0.0, tl.exp(m2 - mn2))
        p2 = tl.exp(sc2 - mn2)
        l2 = l2 * a2 + p2
        acc2 = acc2 * a2 + (p2 * inv_rms) * x
        m2 = mn2

        mn3 = tl.where(m == 0, sc3, tl.maximum(m3, sc3))
        a3 = tl.where(m == 0, 0.0, tl.exp(m3 - mn3))
        p3 = tl.exp(sc3 - mn3)
        l3 = l3 * a3 + p3
        acc3 = acc3 * a3 + (p3 * inv_rms) * x
        m3 = mn3

    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 0, tl.where(m_mask, tl.exp(s0_vec - m0) / l0, 0.0), mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 1, tl.where(m_mask, tl.exp(s1_vec - m1) / l1, 0.0), mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 2, tl.where(m_mask, tl.exp(s2_vec - m2) / l2, 0.0), mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 3, tl.where(m_mask, tl.exp(s3_vec - m3) / l3, 0.0), mask=m_mask)
    ob = t * 4 * hidden
    tl.store(out_ptr + ob + cols, acc0 / l0, mask=col_mask)
    tl.store(out_ptr + ob + hidden + cols, acc1 / l1, mask=col_mask)
    tl.store(out_ptr + ob + 2 * hidden + cols, acc2 / l2, mask=col_mask)
    tl.store(out_ptr + ob + 3 * hidden + cols, acc3 / l3, mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride"])
def _block_residual_fwd_q4_split_kernel(
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    weights_ptr,
    inv_rms_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Zero-waste split-vector single-pass online-softmax forward for Q==4, 2048 < hidden <= 4096."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < hidden
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    q0_lo = tl.load(queries_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q0_hi = tl.load(queries_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q1_lo = tl.load(queries_ptr + hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q1_hi = tl.load(queries_ptr + hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q2_lo = tl.load(queries_ptr + 2 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q2_hi = tl.load(queries_ptr + 2 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q3_lo = tl.load(queries_ptr + 3 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q3_hi = tl.load(queries_ptr + 3 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    s0_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s1_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s2_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    s3_vec = tl.full((M_PAD,), float("-inf"), dtype=tl.float32)
    inv_rms_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    m0 = float("-inf")
    l0 = 0.0
    acc0_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc0_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)
    m1 = float("-inf")
    l1 = 0.0
    acc1_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc1_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)
    m2 = float("-inf")
    l2 = 0.0
    acc2_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc2_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)
    m3 = float("-inf")
    l3 = 0.0
    acc3_lo = tl.zeros((BLOCK_LO,), dtype=tl.float32)
    acc3_hi = tl.zeros((BLOCK_HI,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt((tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0)) / hidden + eps)
        rs = inv_rms * scale
        sc0 = (tl.sum(q0_lo * x_lo, axis=0) + tl.sum(q0_hi * x_hi, axis=0)) * rs
        sc1 = (tl.sum(q1_lo * x_lo, axis=0) + tl.sum(q1_hi * x_hi, axis=0)) * rs
        sc2 = (tl.sum(q2_lo * x_lo, axis=0) + tl.sum(q2_hi * x_hi, axis=0)) * rs
        sc3 = (tl.sum(q3_lo * x_lo, axis=0) + tl.sum(q3_hi * x_hi, axis=0)) * rs
        is_m = m_idx == m
        inv_rms_vec = tl.where(is_m, inv_rms, inv_rms_vec)
        s0_vec = tl.where(is_m, sc0, s0_vec)
        s1_vec = tl.where(is_m, sc1, s1_vec)
        s2_vec = tl.where(is_m, sc2, s2_vec)
        s3_vec = tl.where(is_m, sc3, s3_vec)

        mn0 = tl.where(m == 0, sc0, tl.maximum(m0, sc0))
        a0 = tl.where(m == 0, 0.0, tl.exp(m0 - mn0))
        p0 = tl.exp(sc0 - mn0)
        l0 = l0 * a0 + p0
        pir0 = p0 * inv_rms
        acc0_lo = acc0_lo * a0 + pir0 * x_lo
        acc0_hi = acc0_hi * a0 + pir0 * x_hi
        m0 = mn0

        mn1 = tl.where(m == 0, sc1, tl.maximum(m1, sc1))
        a1 = tl.where(m == 0, 0.0, tl.exp(m1 - mn1))
        p1 = tl.exp(sc1 - mn1)
        l1 = l1 * a1 + p1
        pir1 = p1 * inv_rms
        acc1_lo = acc1_lo * a1 + pir1 * x_lo
        acc1_hi = acc1_hi * a1 + pir1 * x_hi
        m1 = mn1

        mn2 = tl.where(m == 0, sc2, tl.maximum(m2, sc2))
        a2 = tl.where(m == 0, 0.0, tl.exp(m2 - mn2))
        p2 = tl.exp(sc2 - mn2)
        l2 = l2 * a2 + p2
        pir2 = p2 * inv_rms
        acc2_lo = acc2_lo * a2 + pir2 * x_lo
        acc2_hi = acc2_hi * a2 + pir2 * x_hi
        m2 = mn2

        mn3 = tl.where(m == 0, sc3, tl.maximum(m3, sc3))
        a3 = tl.where(m == 0, 0.0, tl.exp(m3 - mn3))
        p3 = tl.exp(sc3 - mn3)
        l3 = l3 * a3 + p3
        pir3 = p3 * inv_rms
        acc3_lo = acc3_lo * a3 + pir3 * x_lo
        acc3_hi = acc3_hi * a3 + pir3 * x_hi
        m3 = mn3

    tl.store(inv_rms_ptr + t * n_total + m_idx, inv_rms_vec, mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 0, tl.where(m_mask, tl.exp(s0_vec - m0) / l0, 0.0), mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 1, tl.where(m_mask, tl.exp(s1_vec - m1) / l1, 0.0), mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 2, tl.where(m_mask, tl.exp(s2_vec - m2) / l2, 0.0), mask=m_mask)
    tl.store(weights_ptr + (t * n_total + m_idx) * 4 + 3, tl.where(m_mask, tl.exp(s3_vec - m3) / l3, 0.0), mask=m_mask)
    ob = t * 4 * hidden
    tl.store(out_ptr + ob + c_lo, acc0_lo / l0, mask=m_lo)
    tl.store(out_ptr + ob + c_hi, acc0_hi / l0, mask=m_hi)
    tl.store(out_ptr + ob + hidden + c_lo, acc1_lo / l1, mask=m_lo)
    tl.store(out_ptr + ob + hidden + c_hi, acc1_hi / l1, mask=m_hi)
    tl.store(out_ptr + ob + 2 * hidden + c_lo, acc2_lo / l2, mask=m_lo)
    tl.store(out_ptr + ob + 2 * hidden + c_hi, acc2_hi / l2, mask=m_hi)
    tl.store(out_ptr + ob + 3 * hidden + c_lo, acc3_lo / l3, mask=m_lo)
    tl.store(out_ptr + ob + 3 * hidden + c_hi, acc3_hi / l3, mask=m_hi)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q4_1pass_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-kernel register-resident fused Q==4 frozen-query backward for hidden <= 2048."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w0 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 0, mask=m_mask, other=0.0)
    w1 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 1, mask=m_mask, other=0.0)
    w2 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 2, mask=m_mask, other=0.0)
    w3 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 3, mask=m_mask, other=0.0)

    gb = t * 4 * hidden
    g0 = tl.load(grad_out_ptr + gb + cols, mask=col_mask, other=0.0).to(tl.float32)
    g1 = tl.load(grad_out_ptr + gb + hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    g2 = tl.load(grad_out_ptr + gb + 2 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    g3 = tl.load(grad_out_ptr + gb + 3 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q0 = tl.load(queries_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    q1 = tl.load(queries_ptr + hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q2 = tl.load(queries_ptr + 2 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
    q3 = tl.load(queries_ptr + 3 * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)

    dw0 = tl.zeros((M_PAD,), dtype=tl.float32)
    a0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw1 = tl.zeros((M_PAD,), dtype=tl.float32)
    a1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw2 = tl.zeros((M_PAD,), dtype=tl.float32)
    a2 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw3 = tl.zeros((M_PAD,), dtype=tl.float32)
    a3 = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols,
                mask=col_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        rs = scale * r
        dw0 = tl.where(is_m, r * tl.sum(g0 * x, axis=0), dw0)
        a0 = tl.where(is_m, rs * tl.sum(q0 * x, axis=0), a0)
        dw1 = tl.where(is_m, r * tl.sum(g1 * x, axis=0), dw1)
        a1 = tl.where(is_m, rs * tl.sum(q1 * x, axis=0), a1)
        dw2 = tl.where(is_m, r * tl.sum(g2 * x, axis=0), dw2)
        a2 = tl.where(is_m, rs * tl.sum(q2 * x, axis=0), a2)
        dw3 = tl.where(is_m, r * tl.sum(g3 * x, axis=0), dw3)
        a3 = tl.where(is_m, rs * tl.sum(q3 * x, axis=0), a3)

    da0 = w0 * (dw0 - tl.sum(w0 * dw0, axis=0))
    u0 = (scale * r_vec) * da0
    rw0 = r_vec * w0
    da1 = w1 * (dw1 - tl.sum(w1 * dw1, axis=0))
    u1 = (scale * r_vec) * da1
    rw1 = r_vec * w1
    da2 = w2 * (dw2 - tl.sum(w2 * dw2, axis=0))
    u2 = (scale * r_vec) * da2
    rw2 = r_vec * w2
    da3 = w3 * (dw3 - tl.sum(w3 * dw3, axis=0))
    u3 = (scale * r_vec) * da3
    rw3 = r_vec * w3
    alpha_vec = (r_vec * r_vec / hidden) * (
        w0 * dw0 + da0 * a0 + w1 * dw1 + da1 * a1 + w2 * dw2 + da2 * a2 + w3 * dw3 + da3 * a3
    )

    for m in range(first, stop):
        is_m = m_idx == m
        rw0_m = tl.sum(tl.where(is_m, rw0, 0.0), axis=0)
        u0_m = tl.sum(tl.where(is_m, u0, 0.0), axis=0)
        rw1_m = tl.sum(tl.where(is_m, rw1, 0.0), axis=0)
        u1_m = tl.sum(tl.where(is_m, u1, 0.0), axis=0)
        rw2_m = tl.sum(tl.where(is_m, rw2, 0.0), axis=0)
        u2_m = tl.sum(tl.where(is_m, u2, 0.0), axis=0)
        rw3_m = tl.sum(tl.where(is_m, rw3, 0.0), axis=0)
        u3_m = tl.sum(tl.where(is_m, u3, 0.0), axis=0)
        alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            x = tl.load(
                block_states_ptr + t * block_row_stride + m * block_stride + cols, mask=col_mask, other=0.0
            ).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        dx = rw0_m * g0 + u0_m * q0 + rw1_m * g1 + u1_m * q1 + rw2_m * g2 + u2_m * q2 + rw3_m * g3 + u3_m * q3 - alpha_m * x
        if m < n_blocks:
            tl.store(
                d_block_states_ptr + (t * n_blocks + m) * hidden + cols,
                dx.to(d_block_states_ptr.dtype.element_ty),
                mask=col_mask,
            )
        else:
            tl.store(d_partial_ptr + t * hidden + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "hidden", "block_row_stride", "block_stride", "first", "stop"])
def _block_residual_bwd_fused_q4_split_kernel(
    grad_out_ptr,
    block_states_ptr,
    partial_ptr,
    queries_ptr,
    weights_ptr,
    inv_rms_ptr,
    d_block_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    hidden,
    block_row_stride,
    block_stride,
    scale,
    first,
    stop,
    M_PAD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Zero-waste split-vector single-kernel fused Q==4 frozen-query backward for 2048 < hidden <= 4096."""
    t = tl.program_id(0).to(tl.int64)
    n_total = n_blocks + 1
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < hidden
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < hidden
    m_idx = tl.arange(0, M_PAD)
    m_mask = m_idx < n_total

    r_vec = tl.load(inv_rms_ptr + t * n_total + m_idx, mask=m_mask, other=0.0)
    w0 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 0, mask=m_mask, other=0.0)
    w1 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 1, mask=m_mask, other=0.0)
    w2 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 2, mask=m_mask, other=0.0)
    w3 = tl.load(weights_ptr + (t * n_total + m_idx) * 4 + 3, mask=m_mask, other=0.0)

    gb = t * 4 * hidden
    g0_lo = tl.load(grad_out_ptr + gb + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g0_hi = tl.load(grad_out_ptr + gb + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    g1_lo = tl.load(grad_out_ptr + gb + hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g1_hi = tl.load(grad_out_ptr + gb + hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    g2_lo = tl.load(grad_out_ptr + gb + 2 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g2_hi = tl.load(grad_out_ptr + gb + 2 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    g3_lo = tl.load(grad_out_ptr + gb + 3 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g3_hi = tl.load(grad_out_ptr + gb + 3 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    q0_lo = tl.load(queries_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q0_hi = tl.load(queries_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q1_lo = tl.load(queries_ptr + hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q1_hi = tl.load(queries_ptr + hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q2_lo = tl.load(queries_ptr + 2 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q2_hi = tl.load(queries_ptr + 2 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    q3_lo = tl.load(queries_ptr + 3 * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    q3_hi = tl.load(queries_ptr + 3 * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    dw0 = tl.zeros((M_PAD,), dtype=tl.float32)
    a0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw1 = tl.zeros((M_PAD,), dtype=tl.float32)
    a1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw2 = tl.zeros((M_PAD,), dtype=tl.float32)
    a2 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw3 = tl.zeros((M_PAD,), dtype=tl.float32)
    a3 = tl.zeros((M_PAD,), dtype=tl.float32)

    for m in range(0, n_blocks + 1):
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0, eviction_policy="evict_last").to(tl.float32)
        is_m = m_idx == m
        r = tl.sum(tl.where(is_m, r_vec, 0.0), axis=0)
        rs = scale * r
        dw0 = tl.where(is_m, r * (tl.sum(g0_lo * x_lo, axis=0) + tl.sum(g0_hi * x_hi, axis=0)), dw0)
        a0 = tl.where(is_m, rs * (tl.sum(q0_lo * x_lo, axis=0) + tl.sum(q0_hi * x_hi, axis=0)), a0)
        dw1 = tl.where(is_m, r * (tl.sum(g1_lo * x_lo, axis=0) + tl.sum(g1_hi * x_hi, axis=0)), dw1)
        a1 = tl.where(is_m, rs * (tl.sum(q1_lo * x_lo, axis=0) + tl.sum(q1_hi * x_hi, axis=0)), a1)
        dw2 = tl.where(is_m, r * (tl.sum(g2_lo * x_lo, axis=0) + tl.sum(g2_hi * x_hi, axis=0)), dw2)
        a2 = tl.where(is_m, rs * (tl.sum(q2_lo * x_lo, axis=0) + tl.sum(q2_hi * x_hi, axis=0)), a2)
        dw3 = tl.where(is_m, r * (tl.sum(g3_lo * x_lo, axis=0) + tl.sum(g3_hi * x_hi, axis=0)), dw3)
        a3 = tl.where(is_m, rs * (tl.sum(q3_lo * x_lo, axis=0) + tl.sum(q3_hi * x_hi, axis=0)), a3)

    da0 = w0 * (dw0 - tl.sum(w0 * dw0, axis=0))
    u0 = (scale * r_vec) * da0
    rw0 = r_vec * w0
    da1 = w1 * (dw1 - tl.sum(w1 * dw1, axis=0))
    u1 = (scale * r_vec) * da1
    rw1 = r_vec * w1
    da2 = w2 * (dw2 - tl.sum(w2 * dw2, axis=0))
    u2 = (scale * r_vec) * da2
    rw2 = r_vec * w2
    da3 = w3 * (dw3 - tl.sum(w3 * dw3, axis=0))
    u3 = (scale * r_vec) * da3
    rw3 = r_vec * w3
    alpha_vec = (r_vec * r_vec / hidden) * (
        w0 * dw0 + da0 * a0 + w1 * dw1 + da1 * a1 + w2 * dw2 + da2 * a2 + w3 * dw3 + da3 * a3
    )

    for m in range(first, stop):
        is_m = m_idx == m
        rw0_m = tl.sum(tl.where(is_m, rw0, 0.0), axis=0)
        u0_m = tl.sum(tl.where(is_m, u0, 0.0), axis=0)
        rw1_m = tl.sum(tl.where(is_m, rw1, 0.0), axis=0)
        u1_m = tl.sum(tl.where(is_m, u1, 0.0), axis=0)
        rw2_m = tl.sum(tl.where(is_m, rw2, 0.0), axis=0)
        u2_m = tl.sum(tl.where(is_m, u2, 0.0), axis=0)
        rw3_m = tl.sum(tl.where(is_m, rw3, 0.0), axis=0)
        u3_m = tl.sum(tl.where(is_m, u3, 0.0), axis=0)
        alpha_m = tl.sum(tl.where(is_m, alpha_vec, 0.0), axis=0)
        if m < n_blocks:
            b_base = block_states_ptr + t * block_row_stride + m * block_stride
            x_lo = tl.load(b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        else:
            p_base = partial_ptr + t * hidden
            x_lo = tl.load(p_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            x_hi = tl.load(p_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        dx_lo = (
            rw0_m * g0_lo
            + u0_m * q0_lo
            + rw1_m * g1_lo
            + u1_m * q1_lo
            + rw2_m * g2_lo
            + u2_m * q2_lo
            + rw3_m * g3_lo
            + u3_m * q3_lo
            - alpha_m * x_lo
        )
        dx_hi = (
            rw0_m * g0_hi
            + u0_m * q0_hi
            + rw1_m * g1_hi
            + u1_m * q1_hi
            + rw2_m * g2_hi
            + u2_m * q2_hi
            + rw3_m * g3_hi
            + u3_m * q3_hi
            - alpha_m * x_hi
        )
        if m < n_blocks:
            ob = (t * n_blocks + m) * hidden
            tl.store(d_block_states_ptr + ob + c_lo, dx_lo.to(d_block_states_ptr.dtype.element_ty), mask=m_lo)
            tl.store(d_block_states_ptr + ob + c_hi, dx_hi.to(d_block_states_ptr.dtype.element_ty), mask=m_hi)
        else:
            ob = t * hidden
            tl.store(d_partial_ptr + ob + c_lo, dx_lo.to(d_partial_ptr.dtype.element_ty), mask=m_lo)
            tl.store(d_partial_ptr + ob + c_hi, dx_hi.to(d_partial_ptr.dtype.element_ty), mask=m_hi)


class BlockResidualRms:
    """One finished-stack RMS entry, scoped to one decoder forward (including a single capture)."""

    def __init__(self):
        self.blocks = None
        self.key = None
        self.inv = None

    def lookup(self, blocks: torch.Tensor, eps: float, inv: torch.Tensor) -> torch.Tensor | None:
        if blocks.is_inference() or not blocks.shape[-2]:
            return None
        key = (blocks._version, eps, torch.cuda.is_current_stream_capturing(), torch.cuda.current_stream(blocks.device))
        if self.blocks is blocks and self.key == key:
            return self.inv
        self.blocks, self.key, self.inv = blocks, key, inv
        return None


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        last: torch.Tensor | None = None,
        rms: BlockResidualRms | None = None,
        with_skip: bool = False,
    ):
        lead, n_tokens, n_blocks, num_queries, hidden = _validate_inputs(block_states, partial_block_states, queries)
        if last is not None:
            n_blocks += 1
        block_flat = _flatten_block_states(block_states)
        partial_flat = partial_block_states.contiguous().view(n_tokens, hidden)
        queries_contig = queries.contiguous()
        out = torch.empty(n_tokens, num_queries, hidden, device=partial_flat.device, dtype=torch.float32)
        weights = torch.empty(n_tokens, n_blocks + 1, num_queries, device=partial_flat.device, dtype=torch.float32)
        inv_rms = torch.empty(n_tokens, n_blocks + 1, device=partial_flat.device, dtype=torch.float32)
        if n_tokens > 0:
            m_pad = _m_pad(n_blocks + 1)
            fwd_args = (
                block_flat,
                partial_flat,
                queries_contig,
                out,
                weights,
                inv_rms,
                n_tokens,
                n_blocks,
                hidden,
                block_flat.stride(0),
                block_flat.stride(1),
                eps,
                hidden**-0.5,
            )
            cached = None
            if rms is not None and last is None and num_queries == 1 and _SPLIT_LO_H < hidden <= _FAST_MAX_H:
                cached = rms.lookup(block_states, eps, inv_rms)
            if sm90_res_mg_cuda.try_residual(
                block_flat, partial_flat, queries_contig, last, out, weights, inv_rms, eps, cached
            ):
                pass
            elif num_queries == 1 and hidden <= _SPLIT_LO_H:
                _block_residual_fwd_q1_1pass_kernel[(n_tokens,)](
                    *fwd_args,
                    M_PAD=m_pad,
                    BLOCK_H=_fast_block_h(hidden),
                    num_warps=4 if hidden <= 1024 else 8,
                )
            elif num_queries == 1 and hidden <= _FAST_MAX_H:
                high = _split_hi_h(hidden)
                _block_residual_fwd_q1_split_kernel[(n_tokens,)](
                    *fwd_args,
                    last,
                    cached,
                    M_PAD=m_pad,
                    BLOCK_LO=_SPLIT_LO_H,
                    BLOCK_HI=high,
                    FULL_HI=hidden == _SPLIT_LO_H + high,
                    num_warps=2,
                )
            elif num_queries == 1:
                _block_residual_fwd_q1_kernel[(n_tokens,)](
                    *fwd_args,
                    M_PAD=m_pad,
                    BLOCK_H=_Q1_BLOCK_H,
                    num_warps=8,
                )
            elif num_queries == 3 and hidden <= _SPLIT_LO_H:
                _block_residual_fwd_q3_1pass_kernel[(n_tokens,)](
                    *fwd_args,
                    M_PAD=m_pad,
                    BLOCK_H=_fast_block_h(hidden),
                    num_warps=4 if hidden <= 1024 else 8,
                )
            elif num_queries == 3 and hidden <= _FAST_MAX_H:
                _block_residual_fwd_q3_split_kernel[(n_tokens,)](
                    *fwd_args,
                    M_PAD=m_pad,
                    BLOCK_LO=_SPLIT_LO_H,
                    BLOCK_HI=_split_hi_h(hidden),
                    num_warps=2,
                )
            elif num_queries == 4 and hidden <= _SPLIT_LO_H:
                _block_residual_fwd_q4_1pass_kernel[(n_tokens,)](
                    *fwd_args,
                    M_PAD=m_pad,
                    BLOCK_H=_fast_block_h(hidden),
                    num_warps=4,
                )
            elif num_queries == 4 and hidden <= _FAST_MAX_H:
                _block_residual_fwd_q4_split_kernel[(n_tokens,)](
                    *fwd_args,
                    M_PAD=m_pad,
                    BLOCK_LO=_SPLIT_LO_H,
                    BLOCK_HI=_split_hi_h(hidden),
                    num_warps=4,
                )
            else:
                _block_residual_fwd_kernel[(n_tokens,)](
                    block_flat,
                    partial_flat,
                    queries_contig,
                    out,
                    weights,
                    inv_rms,
                    n_tokens,
                    n_blocks,
                    hidden,
                    num_queries,
                    block_flat.stride(0),
                    block_flat.stride(1),
                    eps,
                    hidden**-0.5,
                    Q_PAD=_q_pad(num_queries),
                    M_PAD=m_pad,
                    BLOCK_H=_FWD_BLOCK_H,
                    num_warps=8,
                )
        if ctx is not None:
            ctx.save_for_backward(block_flat, partial_flat, queries_contig, weights, inv_rms, last)
            ctx.lead = lead
            ctx.with_skip = with_skip
            if with_skip:
                ctx.set_materialize_grads(False)
        if with_skip:
            return out.view(*lead, hidden), partial_block_states
        return out.view(*lead, num_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None, grad_skip: torch.Tensor | None = None):
        if grad_out is None:
            return None, grad_skip, None, None, None, None, None
        block_flat, partial_flat, queries_contig, weights, inv_rms, last = ctx.saved_tensors
        lead = ctx.lead
        n_tokens, n_blocks, hidden = block_flat.shape
        num_queries = queries_contig.shape[0]
        needs_dblocks, needs_dpartial, needs_dqueries = ctx.needs_input_grad[:3]
        if last is not None:
            n_blocks += 1
        write_dblocks = bool(needs_dblocks and n_blocks > 0)
        write_dpartial = bool(needs_dpartial)
        compute_dq = bool(needs_dqueries)

        d_blocks = torch.empty_like(block_flat, memory_format=torch.contiguous_format) if needs_dblocks else None
        d_partial = torch.empty_like(partial_flat) if needs_dpartial else None
        d_queries = (
            torch.zeros(num_queries, hidden, device=queries_contig.device, dtype=queries_contig.dtype)
            if compute_dq
            else None
        )
        if n_tokens == 0 or not (write_dblocks or write_dpartial or compute_dq):
            return (
                None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                None if d_partial is None else d_partial.view(*lead, hidden),
                d_queries,
                None,
            )

        grad_flat = grad_out.contiguous().view(n_tokens, num_queries, hidden)
        device = partial_flat.device
        q_pad = _q_pad(num_queries)
        m_pad = _m_pad(n_blocks + 1)

        if not compute_dq and num_queries in (1, 3, 4):
            d_last = torch.empty_like(last) if last is not None and write_dblocks else None
            skip = grad_skip.contiguous() if grad_skip is not None else None
            if sm90_res_mg_cuda.try_residual(
                block_flat, partial_flat, queries_contig, last, None, weights, inv_rms, 0.0,
                grad=grad_flat, db=d_blocks, dp=d_partial, dl=d_last, skip=skip,
            ):
                db = d_blocks.view(*lead, block_flat.shape[1], hidden) if d_blocks is not None else None
                dp = d_partial.view(*lead, hidden) if d_partial is not None else None
                if ctx.with_skip:
                    return db, dp, None, None, d_last, None, None
                return db, dp, None, None
            fused_args = (
                grad_flat,
                block_flat,
                partial_flat,
                queries_contig,
                weights,
                inv_rms,
                d_blocks if write_dblocks else block_flat,
                d_partial if write_dpartial else partial_flat,
                n_tokens,
                n_blocks,
                hidden,
                block_flat.stride(0),
                block_flat.stride(1),
                hidden**-0.5,
                0 if write_dblocks else n_blocks,
                n_blocks + int(write_dpartial),
            )
            if num_queries == 1 and hidden <= _SPLIT_LO_H:
                bh = _fast_block_h(hidden)
                _block_residual_bwd_fused_q1_reg_kernel[(n_tokens,)](
                    *fused_args,
                    M_PAD=m_pad,
                    BLOCK_H=bh,
                    num_warps=8 if bh >= 1024 else 4,
                )
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )
            if num_queries == 1 and hidden <= _FAST_MAX_H:
                high = _split_hi_h(hidden)
                # Mask elision changes rounding in the mixed FP32 partial gradient on Hopper.
                # Keep its original load masks and reductions even for exact-width vectors.
                full_bf16 = (
                    hidden == _SPLIT_LO_H + high
                    and block_flat.dtype == partial_flat.dtype == queries_contig.dtype == torch.bfloat16
                    and m_pad <= 32
                )
                _block_residual_bwd_fused_q1_split_kernel[(n_tokens,)](
                    *fused_args,
                    last,
                    d_last,
                    skip,
                    M_PAD=m_pad,
                    BLOCK_LO=_SPLIT_LO_H,
                    BLOCK_HI=high,
                    FULL_BF16=full_bf16,
                    num_warps=4,
                )
                if ctx.with_skip:
                    db = d_blocks.view(*lead, block_flat.shape[1], hidden) if d_blocks is not None else None
                    dp = d_partial.view(*lead, hidden) if d_partial is not None else None
                    return db, dp, None, None, d_last, None, None
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )
            if num_queries == 1:
                _block_residual_bwd_fused_q1_kernel[(n_tokens,)](
                    *fused_args,
                    M_PAD=m_pad,
                    BLOCK_H=_Q1_BLOCK_H,
                    num_warps=8,
                )
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )
            if num_queries == 3 and hidden <= _SPLIT_LO_H:
                bh = _fast_block_h(hidden)
                _block_residual_bwd_fused_q3_1pass_kernel[(n_tokens,)](
                    *fused_args,
                    M_PAD=m_pad,
                    BLOCK_H=bh,
                    num_warps=8 if bh >= 1024 else 4,
                )
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )
            if num_queries == 3 and hidden <= _FAST_MAX_H:
                _block_residual_bwd_fused_q3_split_kernel[(n_tokens,)](
                    *fused_args,
                    M_PAD=m_pad,
                    BLOCK_LO=_SPLIT_LO_H,
                    BLOCK_HI=_split_hi_h(hidden),
                    num_warps=4,
                )
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )
            if num_queries == 4 and hidden <= _SPLIT_LO_H:
                _block_residual_bwd_fused_q4_1pass_kernel[(n_tokens,)](
                    *fused_args,
                    M_PAD=m_pad,
                    BLOCK_H=_fast_block_h(hidden),
                    num_warps=4,
                )
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )
            if num_queries == 4 and hidden <= _FAST_MAX_H:
                _block_residual_bwd_fused_q4_split_kernel[(n_tokens,)](
                    *fused_args,
                    M_PAD=m_pad,
                    BLOCK_LO=_SPLIT_LO_H,
                    BLOCK_HI=_split_hi_h(hidden),
                    num_warps=4,
                )
                return (
                    None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
                    None if d_partial is None else d_partial.view(*lead, hidden),
                    d_queries,
                    None,
                )

        u = torch.empty(n_tokens, n_blocks + 1, num_queries, device=device, dtype=torch.float32)
        alpha = torch.empty(n_tokens, n_blocks + 1, device=device, dtype=torch.float32)
        if num_queries == 1:
            _block_residual_bwd_prep_q1_kernel[(n_tokens,)](
                grad_flat,
                block_flat,
                partial_flat,
                queries_contig,
                weights,
                inv_rms,
                u,
                alpha,
                n_tokens,
                n_blocks,
                hidden,
                block_flat.stride(0),
                block_flat.stride(1),
                hidden**-0.5,
                M_PAD=m_pad,
                BLOCK_H=_Q1_BLOCK_H,
                num_warps=8,
            )
        else:
            _block_residual_bwd_prep_kernel[(n_tokens,)](
                grad_flat,
                block_flat,
                partial_flat,
                queries_contig,
                weights,
                inv_rms,
                u,
                alpha,
                n_tokens,
                n_blocks,
                hidden,
                num_queries,
                block_flat.stride(0),
                block_flat.stride(1),
                hidden**-0.5,
                Q_PAD=q_pad,
                M_PAD=m_pad,
                BLOCK_H=_BWD_PREP_BLOCK_H,
                num_warps=8,
            )

        tensors = (
            grad_flat,
            block_flat,
            partial_flat,
            queries_contig,
            weights,
            inv_rms,
            u,
            alpha,
            d_blocks if write_dblocks else block_flat,
            d_partial if write_dpartial else partial_flat,
        )
        layout = (n_blocks, hidden, num_queries, block_flat.stride(0), block_flat.stride(1))
        hidden_tiles = triton.cdiv(hidden, _BWD_DX_BLOCK_H)
        if compute_dq:
            tokens_per_group = max(_MIN_TOKENS_PER_GROUP, triton.cdiv(n_tokens, _MAX_DQ_GROUPS))
            num_t_groups = triton.cdiv(n_tokens, tokens_per_group)
            dq_partial = torch.empty(num_t_groups, num_queries, hidden, device=device, dtype=torch.float32)
            _block_residual_bwd_dx_dq_kernel[(num_t_groups, hidden_tiles)](
                *tensors,
                dq_partial,
                n_tokens,
                *layout,
                tokens_per_group,
                Q_PAD=q_pad,
                BLOCK_H=_BWD_DX_BLOCK_H,
                WRITE_DBLOCKS=write_dblocks,
                WRITE_DPARTIAL=write_dpartial,
                COMPUTE_DQ=True,
                num_warps=8,
            )
            d_queries = dq_partial.sum(dim=0).to(queries_contig.dtype)
        elif num_queries == 1:
            q1_tiles = triton.cdiv(hidden, _Q1_BLOCK_H)
            _block_residual_bwd_dx_only_q1_kernel[(n_tokens, q1_tiles)](
                *tensors,
                n_blocks,
                hidden,
                block_flat.stride(0),
                block_flat.stride(1),
                0 if write_dblocks else n_blocks,
                n_blocks + int(write_dpartial),
                BLOCK_H=_Q1_BLOCK_H,
                num_warps=8,
            )
        else:
            _block_residual_bwd_dx_only_kernel[(n_tokens, hidden_tiles)](
                *tensors,
                *layout,
                0 if write_dblocks else n_blocks,
                n_blocks + int(write_dpartial),
                Q_PAD=q_pad,
                BLOCK_H=_BWD_DX_BLOCK_H,
                num_warps=8,
            )
        return (
            None if d_blocks is None else d_blocks.view(*lead, n_blocks, hidden),
            None if d_partial is None else d_partial.view(*lead, hidden),
            d_queries,
            None,
        )


def try_block_residual_with_skip(
    blocks: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float | None,
    last: torch.Tensor | None = None,
    rms: BlockResidualRms | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the single-query residual and its skip connection, reading a boundary block without concatenation."""
    hidden = partial.shape[-1]
    if (
        query.requires_grad
        or query.numel() != hidden
        or not _SPLIT_LO_H < hidden <= _FAST_MAX_H
        or not partial.numel()
        or not partial.requires_grad
        or not torch.is_grad_enabled()
    ):
        return None
    if last is not None and (
        last.dtype != blocks.dtype
        or last.requires_grad != blocks.requires_grad
        or last.shape != partial.shape
        or not last.is_contiguous()
        or last.device != blocks.device
    ):
        return None
    return _BlockAttentionResidual.apply(blocks, partial, query.view(1, hidden), _resolve_eps(eps), last, rms, True)


def fused_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float | None = None,
) -> torch.Tensor:
    """Fused block attention residual on CUDA: returns fp32 ``[*lead, num_queries, hidden]`` matching unweighted
    RMSNorm over ``cat([block_states, partial.unsqueeze(-2)], -2).float()`` followed by scaled dot-product attention
    with ``queries`` ``[num_queries, hidden]``."""
    eps = _resolve_eps(eps)
    return run_kernel_function(_BlockAttentionResidual, block_states, partial_block_states, queries, eps)


def warm_block_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    query_dtype: torch.dtype,
    hidden: int,
    num_queries: int = 3,
    eps: float = 1e-6,
    *,
    train_queries: bool = True,
) -> None:
    """Compile the block attention residual forward and backward kernels for one token. Rank-local."""
    block_states = torch.zeros(1, 1, 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
    partial = torch.zeros(1, 1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
    queries = torch.zeros(num_queries, hidden, device=device, dtype=query_dtype, requires_grad=train_queries)
    out = fused_block_attention_residual(block_states, partial, queries, eps)
    targets = (block_states, partial, queries) if train_queries else (block_states, partial)
    torch.autograd.grad(out, targets, torch.ones_like(out))
    if not train_queries and num_queries == 1 and _SPLIT_LO_H < hidden <= _FAST_MAX_H:
        rms = BlockResidualRms()
        last = torch.zeros_like(partial, dtype=block_dtype, requires_grad=True)
        for tail in (None, None, last):
            y, skip = try_block_residual_with_skip(block_states, partial, queries, eps, tail, rms)
            torch.autograd.grad((y, skip), targets, (torch.ones_like(y), torch.ones_like(skip)))
