"""Blackwell SM100 FlashAttention-4 (CuTe DSL) backend for Inkling 2 / Inkling-2-Mini relative-bias + sink attention.

Default-on on SM100 (opt-out via ``HALO_INKLING2_FA4=0``) for single-document unpadded batches: consumes zero-copy
``[B, S, H, D]`` views, supports factorized rank-``d_rel`` relative bias (saving 64x HBM), and writes ``dPositionBias``
lock-free in ``bfloat16`` inside ``score_mod_bwd``."""

from __future__ import annotations

import weakref
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose

_INV_LN2 = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)

_fa4_available: bool | None = None
_fa4_fwd = None
_fa4_bwd = None
_fa4_score_mod = None
_fa4_score_mod_bwd_bf16 = None
_fa4_score_mod_bwd_fp32 = None
_proj_rev_cache: dict[int, tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}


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
    out_bshd = torch.empty_like(q_bshd)
    lse = torch.empty((batch, num_heads, seq_len), device=q_bshd.device, dtype=torch.float32)
    major, _ = torch.cuda.get_device_capability(q_bshd.device)
    if major >= 10:
        bm, bn, nw, ns = 128, 128, 8, 2
    else:
        bm, bn, nw, ns = 64, 64, 4, 2
    window = 0 if window_left is None else int(window_left) + 1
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


def supports_inkling2_fa4(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor | CompactRelativeBias,
    *,
    single_document: bool,
) -> bool:
    """True when FA4 SM100 can serve this Inkling 2 attention call without extra masks or padding."""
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
    if major < 10:
        return False
    return _load_fa4()


def _as_bshd(t: torch.Tensor) -> torch.Tensor:
    """``[B, H, S, D]`` -> contiguous ``[B, S, H, D]``."""
    return t.transpose(1, 2).contiguous()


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
        pos_bias_c = _tag_contiguous_aux(rel_c @ proj)
        bwd_mod, grad_dtype = _select_bwd_mod(pos_bias_c.dtype)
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
        if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
            d_pb = d_pos_bias if d_pos_bias.dtype == rel_c.dtype else d_pos_bias.to(rel_c.dtype)
            if ctx.needs_input_grad[3]:
                d_rel = d_pb @ proj.transpose(0, 1)
            if ctx.needs_input_grad[4]:
                d_rel_dim = rel_c.shape[-1]
                extent = d_pb.shape[-1]
                d_proj = rel_c.reshape(-1, d_rel_dim).transpose(0, 1) @ d_pb.reshape(-1, extent)
        del d_pos_bias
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
    """Run SM100 FA4 relative-bias attention and apply Inkling 2 sink scaling, returning ``[B, S, H, D]``."""
    _load_fa4()
    q_bshd = _as_bshd(query)
    k_bshd = _as_bshd(key)
    v_bshd = _as_bshd(value)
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
