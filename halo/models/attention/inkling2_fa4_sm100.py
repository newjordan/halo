"""Blackwell SM100 FlashAttention-4 (CuTe DSL) backend for Inkling 2 / Inkling-2-Mini relative-bias + sink attention.

Opt-in via ``HALO_INKLING2_FA4=1`` on single-document unpadded batches: consumes zero-copy ``[B, S, H, D]`` views,
injects compact relative logits via ``aux_tensors``, and writes ``dPositionBias`` lock-free in ``score_mod_bwd``."""

from __future__ import annotations

import torch
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose

_fa4_available: bool | None = None
_fa4_fwd = None
_fa4_bwd = None
_fa4_score_mod = None
_fa4_score_mod_bwd = None


def _load_fa4():
    global _fa4_available, _fa4_fwd, _fa4_bwd, _fa4_score_mod, _fa4_score_mod_bwd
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
            safe_dist = cute.where(valid, dist, cutlass.Int32(0))
            bias_val = cutlass.Float32(pos_bias[b_i, h_i, q_i, safe_dist])
            bias_ssa = scalar_to_ssa(bias_val, cutlass.Float32).broadcast_to(score.shape)
            zero_ssa = scalar_to_ssa(cutlass.Float32(0.0), cutlass.Float32).broadcast_to(score.shape)
            return score + cute.where(valid, bias_ssa, zero_ssa)

        @cute.jit
        def _inkling2_score_mod_bwd(grad_out, score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            # aux_tensors[0] = pos_bias (read during score recompute), aux_tensors[1] = d_pos_bias (fp32, zero-init).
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
        _inkling2_score_mod_bwd.__vec_size__ = 1

        _fa4_fwd = _flash_attn_fwd
        _fa4_bwd = _flash_attn_bwd
        _fa4_score_mod = _inkling2_score_mod
        _fa4_score_mod_bwd = _inkling2_score_mod_bwd
        _fa4_available = True
    except Exception:
        _fa4_available = False
    return _fa4_available


def fa4_enabled() -> bool:
    """Whether opt-in Blackwell SM100 FA4 relative-bias attention is requested."""
    return env_flag("HALO_INKLING2_FA4", False)


def supports_inkling2_fa4(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    *,
    single_document: bool,
) -> bool:
    """True when FA4 SM100 can serve this Inkling 2 attention call without extra masks or padding."""
    if not fa4_enabled() or not single_document or torch.compiler.is_compiling():
        return False
    if not (query.is_cuda and key.is_cuda and value.is_cuda and position_bias.is_cuda):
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
    """``[B, H, S, D]`` -> contiguous ``[B, S, H, D]`` (zero-copy when already produced by projection transpose)."""
    return t.transpose(1, 2).contiguous()


class _Inkling2FA4Function(Function):
    """Differentiable SM100 FA4 attention with relative bias ``aux_tensors`` and lock-free ``dPositionBias``."""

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
        pos_bias_c = pos_bias.contiguous()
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
        d_pos_bias_fp32 = torch.zeros(pos_bias_c.shape, dtype=torch.float32, device=pos_bias_c.device)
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
            pack_gqa=True,
            score_mod=_fa4_score_mod,
            score_mod_bwd=_fa4_score_mod_bwd,
            aux_tensors=[pos_bias_c, d_pos_bias_fp32],
            dlse=dlse,
        )
        d_pos_bias = d_pos_bias_fp32.to(ctx.bias_dtype) if ctx.needs_bias_grad else None
        return dq, dk, dv, d_pos_bias, None, None


def inkling2_fa4_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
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
    if not torch.is_grad_enabled():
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
            aux_tensors=[position_bias.contiguous()],
            return_lse=True,
        )
    else:
        out_bshd, lse = _Inkling2FA4Function.apply(q_bshd, k_bshd, v_bshd, position_bias, scaling, window_left)
    # Zero-copy [B, H, S, D] view -> fused_attention_sink_scale_transpose returns contiguous [B, S, H, D].
    return fused_attention_sink_scale_transpose(out_bshd.transpose(1, 2), lse, sinks)
