"""Blackwell SM100 FlashAttention-4 (CuTe DSL) backend for Inkling 2 / Inkling-2-Mini relative-bias + sink attention.

Default-on on SM100 (opt-out via ``HALO_INKLING2_FA4=0``) for single-document unpadded batches: consumes zero-copy
``[B, S, H, D]`` views, supports factorized rank-``d_rel`` relative bias (saving 64x HBM), and writes ``dPositionBias``
lock-free in ``bfloat16`` inside ``score_mod_bwd``."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose

_fa4_available: bool | None = None
_fa4_fwd = None
_fa4_bwd = None
_fa4_score_mod = None
_fa4_score_mod_bwd_bf16 = None
_fa4_score_mod_bwd_fp32 = None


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
