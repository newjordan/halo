"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and fused Triton block residuals and dynamic short convolutions on CUDA."""

from __future__ import annotations

import functools
import math
import threading
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag, env_float, env_int
from halo.kernels.block_residual import (
    BlockResidualRms,
    fused_block_attention_residual,
    try_block_residual_with_skip,
    warm_block_residual_kernels,
)
from halo.kernels.dynamic_conv import fused_decomposed_dynamic_short_conv
from halo.kernels.fast_lora import (
    apply_fast_lora_patch,
    attention_rms_norm_fp8,
    fast_lora_enabled,
    fused_attn_qkv_ogate_enabled,
    fused_q_ogate_lora,
    fused_qkv_ogate_lora,
    prepare_sm90_fp8_frozen_attn_weights,
    supports_gate_remat,
    supports_sm90_fp8_frozen_linear,
    try_fused_gated_output_lora,
    try_sm90_fp8_frozen_linear,
    warm_sm90_fp8_attn_kernels,
)
from halo.kernels.inkling2_cudagraph import (
    cudagraph_enabled,
    get_inkling2_graph_cache,
    max_backbone_graph_tokens,
)
from halo.kernels.inkling2_elementwise import (
    fused_mixed_add,
    fused_rms_norm_cast,
    fused_scaled_l2_clip,
    fused_sigmoid_gate_mul,
    split_residual,
    supports_fused_rms_norm_cast,
    supports_fused_scaled_l2_clip,
    supports_fused_sigmoid_gate_mul,
    three_way_input,
    warm_inkling2_elementwise_kernels,
    warm_split_residual,
)
from halo.kernels.inkling2_router import warm_inkling2_router_kernels
from halo.kernels.message_gate import (
    fused_dual_rms_norm_cat,
    fused_rank64_message_gate,
    fused_rank64_message_gate_rms_norm_cast,
    fused_rank64_qkv_message_gate_rms_norm_cast,
    fused_tanh_message_blend,
    supports_fused_message_gate,
    supports_fused_rank64_qkv_message_gate,
)
from halo.kernels.sm100_frozen_moe import (
    compact_sm100_frozen_fp8_bwd_weights,
    prepare_sm100_frozen_fp8_weights,
    set_sm100_frozen_moe_remat_d1_fp8,
    set_sm100_frozen_moe_remat_w2,
    warm_sm100_frozen_moe_kernels,
)
from halo.kernels.static_conv import (
    fused_static_short_conv,
    fused_static_short_conv_k4_head_norm,
    supports_fused_static_short_conv,
    supports_fused_static_short_conv_k4_head_norm,
    warm_static_short_conv_kernels,
)
from halo.models.attention.inkling2_fa4_sm100 import (
    CompactRelativeBias,
    fa4_enabled,
    triton_rel_fa_fwd_enabled,
    warm_inkling2_fa4_kernels,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    SINGLE_DOCUMENT_VERSION_ATTR,
    warm_inkling2_message_gates,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import get_global_world_size

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, whether a
# row restarts, and the per-token restart flags for the fused dynamic short convolution.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_RESTART_MASK_ATTR = "_inkling2_restart_mask"
# Single-entry pass cache on ``Inkling2LoopMessageAttentionResidual`` for the shared stacked-state RMSNorm.
_MESSAGE_NORM_CACHE_ATTR = "_inkling2_message_norm_cache"
# Scoped flag on ``Inkling2LoopMessageAttentionResidual`` set during checkpointed ``Inkling2LoopTextModel.forward``.
_DEFER_MESSAGE_READ_ATTR = "_inkling2_defer_message_read"
_DEFERRED_MESSAGE_NORM_KEY = "_inkling2_deferred_message_norm"
_LOOP_TEXT_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "use_cache",
    "kwargs",
)


@dataclass(frozen=True, slots=True)
class _DeferredMessages:
    """Deferred message-read inputs passed into a checkpointed looped layer so fp32 messages are not saved."""

    norm: nn.Module
    block_states: torch.Tensor
    partial_block_states: torch.Tensor
    queries: torch.Tensor


class _MessageReplay:
    """Save the four message views by offset and replay their common frozen block read once in backward."""

    def __init__(self, source: _DeferredMessages, messages: torch.Tensor):
        self.source = (source.block_states.detach(), source.partial_block_states.detach(), source.queries.detach())
        self.versions = tuple(t._version for t in self.source)
        self.norm = source.norm
        self.storage = messages.untyped_storage().data_ptr()
        self.replayed = None

    def pack(self, tensor):
        if tensor.untyped_storage().data_ptr() == self.storage:
            return tensor.shape, tensor.stride(), tensor.storage_offset()
        # Saved-tensor hooks replace PyTorch's version check even for unrelated gate inputs.
        return tensor.detach(), tensor._version

    def unpack(self, saved):
        if len(saved) == 2:
            tensor, version = saved
            if tensor._version != version:
                raise RuntimeError("Inkling 2 message gate input changed in-place before backward")
            return tensor
        if self.replayed is None:
            if any(t._version != v for t, v in zip(self.source, self.versions, strict=True)):
                raise RuntimeError("Inkling 2 message source changed in-place before backward")
            with torch.no_grad():
                self.replayed = _compute_message_residual(self.norm, *self.source)
        return self.replayed.as_strided(*saved)


@dataclass(slots=True)
class _SelectiveGCState:
    """Per-forward selective activation-checkpointing plan for Inkling-2-Mini."""

    skip_calls: frozenset[int]
    mlp_only_gc_calls: frozenset[int] = frozenset()
    remat_w2_calls: frozenset[int] = frozenset()
    remat_d1_fp8: bool = False
    remat_gate: bool = False
    remat_messages: bool = False
    message_replay: _MessageReplay | None = None
    fuse_grads: bool = False
    block_chain: torch.Tensor | None = None
    message_branches: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    call_index: int = 0
    block_rms: BlockResidualRms = field(default_factory=BlockResidualRms)


_selective_gc_local = threading.local()
_mlp_gc_local = threading.local()
_selective_gc_plan_cache: dict[
    tuple[int, int, str, int, bool, bool, bool, bool, frozenset[int], bool, bool],
    tuple[frozenset[int], frozenset[int], frozenset[int]],
] = {}
_SELECTIVE_GC_SAFETY_FACTOR = 1.12
_SELECTIVE_GC_MIN_RESERVE_BYTES = 15 * 1024**3
_SELECTIVE_GC_RESERVE_FRACTION = 0.09
# When SM100 FP8 PSUM frozen experts eliminate transient BF16 MoE buffers (~3.8 GiB), a tighter reserve is safe.
_SELECTIVE_GC_FP8_MIN_RESERVE_BYTES = 12 * 1024**3
_SELECTIVE_GC_FP8_MAX_MIN_RESERVE_BYTES = 14 * 1024**3
_SELECTIVE_GC_FP8_RESERVE_FRACTION = 0.055
_SELECTIVE_GC_SM90_COMPACT_MIN_RESERVE_BYTES = 4096 * 1024**2  # 4.0 GiB
_SELECTIVE_GC_SM90_COMPACT_MID_MIN_RESERVE_BYTES = 1536 * 1024**2  # 1.5 GiB (<= 20k tokens)
_SELECTIVE_GC_SM90_MID_PEAK_BYTES = 134 * 1024**3 + 512 * 1024**2
_FUSED_SCONV_NORM_MIN_TOKENS = 16384  # Below 16k tokens, separate k4 shift + norm beats per-head sync & copy overhead.
_SELECTIVE_GC_FP8_MOE_SAFETY_FACTOR = 1.04


def _layer_has_scaled_fp8_moe(layer: nn.Module) -> bool:
    """True when ``layer.mlp`` holds SM90 ``scaled_fp8`` weights (2D channelwise forward scales)."""
    w1 = getattr(getattr(layer, "mlp", None), "_sm100_fp8_w1", None)
    return (
        w1 is not None
        and len(w1) == 2
        and len(w1[0]) == 2
        and isinstance(w1[0][1], torch.Tensor)
        and w1[0][1].ndim == 2
    )


def _layer_has_compact_scaled_fp8_moe(layer: nn.Module) -> bool:
    """True when ``layer.mlp`` holds 1-copy compacted SM90 ``scaled_fp8`` weights (``bwd`` bank released)."""
    w1 = getattr(getattr(layer, "mlp", None), "_sm100_fp8_w1", None)
    return _layer_has_scaled_fp8_moe(layer) and w1[1] is None


def _active_selective_gc() -> _SelectiveGCState | None:
    return getattr(_selective_gc_local, "state", None)


def _layer_experts_frozen(layer: nn.Module) -> bool:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return True
    params = list(mlp.parameters())
    return not any(p.requires_grad for p in params)


def _estimate_layer_part_bytes(
    config,
    num_tokens: int,
    *,
    has_messages: bool,
    experts_frozen: bool,
    factorized_bias: bool = False,
    fused_sliding_kv: bool = False,
) -> tuple[int, int]:
    """Conservative saved activation byte estimates for ``(attn_and_shell_bytes, moe_bytes)``."""
    hidden = int(getattr(config, "hidden_size", 2304))
    num_heads = int(getattr(config, "num_attention_heads", 24))
    num_kv_heads = int(getattr(config, "num_key_value_heads", 8))
    head_dim = int(getattr(config, "head_dim", 128))
    rel_dim = int(getattr(config, "d_rel", 16)) if factorized_bias else int(getattr(config, "rel_extent", 1024))
    top_k = int(getattr(config, "num_experts_per_tok", 8))
    intermediate = int(getattr(config, "moe_intermediate_size", getattr(config, "intermediate_size", 1152)))

    # Relative states/logits + Q/K/V/O + residuals/norms/short-convs/LoRA (empirically calibrated on B200/H200).
    # Fast BF16 LoRA drops fp32 input copies across all 5 attention projections; fused gated-output LoRA also drops
    # the persistent [B, S, 3072] gated saved-activation buffer (-6,144 B/tok across all 48 layer calls).
    # Absorbing sink scaling into Rel-FA LSE also drops the duplicate [B, S, 3072] out_raw buffer (-6,144 B/tok).
    shell_factor = (25 if env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True) else 28) if fast_lora_enabled() else 36
    sink_saved_delta = (
        num_heads * head_dim * 2
        if (factorized_bias and env_flag("HALO_FUSED_SINK_SCALE", True))
        else 0
    )
    attn_bytes = num_tokens * (
        num_heads * rel_dim * 2
        + (num_heads + 2 * num_kv_heads) * head_dim * 5
        - sink_saved_delta
        + hidden * shell_factor
    )
    if fused_sliding_kv and num_tokens >= _FUSED_SCONV_NORM_MIN_TOKENS:
        # Both head norms save the BSHD output already held by attention, not an extra BF16 conv output.
        kv_width = int(getattr(config, "swa_num_key_value_heads", num_kv_heads)) * int(
            getattr(config, "swa_head_dim", head_dim)
        )
        attn_bytes -= num_tokens * 2 * kv_width * 2
    # Looped passes 2+: fp32 messages [4, H]; fused gate+RMSNorm+cast drops all 4 fp32 post-gate buffers (16*H B/tok).
    fused_msg_norm = env_flag("HALO_FUSED_MESSAGE_GATE", True) and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
    msg_bytes = num_tokens * (hidden * (12 if fused_msg_norm else 24)) if has_messages else 0
    # Frozen experts retain gate_up [T*K, 2*I] + expert_out [T*K, H] + routing maps; trainable MoE/expert-LoRA also
    # keep per-projection inputs, GLU intermediates, and grouped_mm LoRA buffers.
    moe_per_tok = top_k * (2 * intermediate * 2 + hidden * 2) + hidden * 4
    if not experts_frozen:
        moe_per_tok += top_k * (2 * hidden * 2 + 3 * intermediate * 2)
    moe_bytes = num_tokens * moe_per_tok
    return (
        int((attn_bytes + msg_bytes) * _SELECTIVE_GC_SAFETY_FACTOR),
        int(moe_bytes * _SELECTIVE_GC_SAFETY_FACTOR),
    )


def _estimate_layer_saved_bytes(config, num_tokens: int, *, has_messages: bool, experts_frozen: bool) -> int:
    """Conservative estimate of saved activation bytes for one uncheckpointed Inkling-2-Mini layer call."""
    attn_b, moe_b = _estimate_layer_part_bytes(
        config, num_tokens, has_messages=has_messages, experts_frozen=experts_frozen, factorized_bias=False
    )
    return attn_b + moe_b


def _estimate_sm100_fp8_moe_tier_bytes(
    config,
    num_tokens: int,
    *,
    scaled_fp8: bool = False,
    compact_d1_fp8: bool = False,
) -> tuple[int, int]:
    """Marginal saved bytes above ``mlp_only_gc`` for ``(full_skip_bytes, remat_w2_bytes)`` on SM90/SM100 FP8 MoE."""
    hidden = int(getattr(config, "hidden_size", 2304))
    top_k = int(getattr(config, "num_experts_per_tok", 8))
    intermediate = int(getattr(config, "moe_intermediate_size", getattr(config, "intermediate_size", 1152)))
    sf_bytes = ((intermediate + 127) // 128) * 4
    if scaled_fp8:
        # SM90 adjoint d_weights never saves d2 or a2_fp8: full_skip saves BF16 d1; compact remat saves FP8 d1.
        full_per_tok = top_k * (2 * intermediate * 2 + 24)
        remat_per_tok = top_k * (2 * intermediate + 32) if compact_d1_fp8 else full_per_tok
    elif compact_d1_fp8:
        full_per_tok = top_k * (2 * intermediate * 2 + hidden * 2 + 28)
        remat_per_tok = top_k * (2 * intermediate + 32)
    else:
        full_per_tok = top_k * (2 * intermediate * 2 + hidden * 2 + 28)
        remat_per_tok = top_k * (2 * intermediate * 2 + intermediate + sf_bytes + 28)
    return (
        int(num_tokens * full_per_tok * _SELECTIVE_GC_FP8_MOE_SAFETY_FACTOR),
        int(num_tokens * remat_per_tok * _SELECTIVE_GC_FP8_MOE_SAFETY_FACTOR),
    )


def _plan_selective_gc_schedule(
    text_model: nn.Module,
    num_tokens: int,
    *,
    budget_bytes: int | None = None,
    use_mlp_only_tier: bool = True,
    masked: bool = False,
    remat_gate: bool = False,
    remat_messages: bool = False,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Choose ``(skip_full_calls, mlp_only_gc_calls, remat_w2_calls)`` for Inkling-2-Mini within HBM budget.

    First maximizes uncheckpointed attention across ALL calls (highest FLOPs/byte via ``mlp_only_gc_calls`` when
    factorized FA4 drops per-layer attention memory 64x), then promotes calls to ``remat_w2`` (saving FP8 ``a2_op``
    to skip router, sort, gather-FP8, ``w1``, SwiGLU, and unpermute recomputation) and finally to full skip.
    """
    if num_tokens <= 0 or not env_flag("HALO_INKLING2_SELECTIVE_GC", True):
        return frozenset(), frozenset(), frozenset()
    if get_global_world_size() > 1:
        return frozenset(), frozenset(), frozenset()
    layers = text_model.layers
    if not any(getattr(layer, "gradient_checkpointing", False) and layer.training for layer in layers):
        return frozenset(), frozenset(), frozenset()
    for layer in layers:
        if hasattr(layer, "_fsdp_state") or getattr(getattr(layer, "mlp", None), "ep_size", 1) > 1:
            return frozenset(), frozenset(), frozenset()

    config = text_model.config
    device = text_model.embed_tokens.weight.device
    factorized_bias = (
        fa4_enabled()
        and device.type == "cuda"
        and getattr(config, "_attn_implementation", None) == INKLING2_RELATIVE_FLEX
        and torch.cuda.get_device_capability(device)[0] >= (9 if triton_rel_fa_fwd_enabled() else 10)
    )
    has_sm100_fp8_frozen = any(
        getattr(getattr(layer, "mlp", None), "_sm100_fp8_w1", None) is not None for layer in layers
    )
    has_scaled_fp8_frozen = has_sm100_fp8_frozen and any(_layer_has_scaled_fp8_moe(layer) for layer in layers)
    has_compact_scaled_fp8 = has_scaled_fp8_frozen and any(_layer_has_compact_scaled_fp8_moe(layer) for layer in layers)
    use_compact_d1_fp8 = has_compact_scaled_fp8 and env_flag("HALO_SM90_REMAT_D1_FP8", True)
    # Do not spend the long-context margin on extra activations. Check the same frozen K/V modules as dispatch.
    fused_sliding = frozenset()
    if (
        not masked
        and _FUSED_SCONV_NORM_MIN_TOKENS <= num_tokens <= 20480
        and device.type == "cuda"
        and env_flag("HALO_FUSED_STATIC_CONV", True)
        and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
    ):
        width = config.swa_num_key_value_heads * config.swa_head_dim
        probe = text_model.embed_tokens.weight.new_empty((0, 0, width))
        fused_sliding = frozenset(
            id(layer)
            for layer in layers
            if getattr(layer, "attention_type", None) == "sliding_attention"
            and all(_supports_kv_conv_norm(p, probe, None) for p in (layer.self_attn.k_proj, layer.self_attn.v_proj))
        )
    max_skip_override = env_int("HALO_INKLING2_SELECTIVE_GC_MAX_SKIP", None)
    cache_key = None
    if budget_bytes is None and device.type == "cuda":
        cache_key = (
            id(text_model),
            num_tokens,
            str(device),
            max_skip_override if max_skip_override is not None else -1,
            factorized_bias,
            use_mlp_only_tier,
            has_sm100_fp8_frozen,
            use_compact_d1_fp8,
            fused_sliding,
            remat_gate,
            remat_messages,
        )
        cached = _selective_gc_plan_cache.get(cache_key)
        if cached is not None:
            return cached
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        available = free_bytes + cached_free
        reserve_gib = env_float("HALO_INKLING2_SELECTIVE_GC_RESERVE_GIB", None)
        hidden = int(getattr(config, "hidden_size", 2304))
        high_tok_reserve = max(0, num_tokens - 32768) * hidden * 160
        if reserve_gib is not None:
            reserve = int(reserve_gib * (1024**3)) + num_tokens * hidden * 48 + high_tok_reserve
        elif has_compact_scaled_fp8:
            if num_tokens <= 20480:
                # 1-copy / hybrid SM90 adjoint + fused K/V sconv-norm fits all 48 layers cleanly up to 20k tokens.
                reserve = _SELECTIVE_GC_SM90_COMPACT_MID_MIN_RESERVE_BYTES + num_tokens * hidden * 48
                if num_tokens >= 16384 and torch.cuda.get_device_capability(device)[0] == 9:
                    # Count the actual live banks, not a fixed estimate per layer. Keep graph pool and
                    # optimizer headroom out of the activation budget when repricing the hybrid layout.
                    available -= max(0, total_bytes - _SELECTIVE_GC_SM90_MID_PEAK_BYTES)
            else:
                # Preserve conservative transient headroom at 32k+ tokens so 32768x1 fits cleanly without OOM.
                reserve = _SELECTIVE_GC_SM90_COMPACT_MIN_RESERVE_BYTES + num_tokens * hidden * 96 + high_tok_reserve
        elif has_sm100_fp8_frozen:
            min_reserve = max(
                _SELECTIVE_GC_FP8_MIN_RESERVE_BYTES,
                min(_SELECTIVE_GC_FP8_MAX_MIN_RESERVE_BYTES, int(total_bytes * _SELECTIVE_GC_FP8_RESERVE_FRACTION)),
            )
            reserve = min_reserve + num_tokens * hidden * 48 + high_tok_reserve
        else:
            min_reserve = max(_SELECTIVE_GC_MIN_RESERVE_BYTES, int(total_bytes * _SELECTIVE_GC_RESERVE_FRACTION))
            reserve = min_reserve + num_tokens * hidden * 48 + high_tok_reserve
        budget_bytes = max(0, available - reserve)
    elif budget_bytes is None:
        return frozenset(), frozenset(), frozenset()

    if budget_bytes <= 0:
        return frozenset(), frozenset(), frozenset()

    loop_start = int(config.loop_layer_index_start)
    loop_end = int(config.loop_layer_index_end)
    num_passes = int(config.loop_num_passes)

    schedule: list[tuple[int, nn.Module, bool]] = []
    call_idx = 0
    for layer in layers[:loop_start]:
        schedule.append((call_idx, layer, False))
        call_idx += 1
    for pass_idx in range(num_passes):
        for layer in layers[loop_start:loop_end]:
            schedule.append((call_idx, layer, pass_idx > 0))
            call_idx += 1
    for layer in layers[loop_end:]:
        schedule.append((call_idx, layer, False))
        call_idx += 1

    fp8_moe_full, fp8_moe_remat = (
        _estimate_sm100_fp8_moe_tier_bytes(
            config, num_tokens, scaled_fp8=has_scaled_fp8_frozen, compact_d1_fp8=use_compact_d1_fp8
        )
        if has_sm100_fp8_frozen
        else (0, 0)
    )
    candidates: list[tuple[int, int, int, int, int, int]] = []
    for idx, layer, has_messages in schedule:
        if not (getattr(layer, "gradient_checkpointing", False) and layer.training):
            continue
        is_full = getattr(layer, "attention_type", None) == "full_attention"
        experts_frozen = _layer_experts_frozen(layer)
        attn_cost, moe_cost = _estimate_layer_part_bytes(
            config,
            num_tokens,
            # Credit only the modeled message surcharge, not all four FP32 planes.
            has_messages=has_messages and not remat_messages,
            experts_frozen=experts_frozen,
            factorized_bias=factorized_bias,
            fused_sliding_kv=id(layer) in fused_sliding,
        )
        if remat_gate:
            attn_cost -= num_tokens * layer.self_attn.o_proj.gate_proj.out_features * 2
        layer_has_fp8 = (
            has_sm100_fp8_frozen and getattr(getattr(layer, "mlp", None), "_sm100_fp8_w1", None) is not None
        )
        eff_moe_full = fp8_moe_full if layer_has_fp8 else moe_cost
        eff_moe_remat = fp8_moe_remat if layer_has_fp8 else 0
        priority = 0 if is_full else (1 if not has_messages else 2)
        candidates.append((priority, attn_cost + eff_moe_full, idx, attn_cost, eff_moe_full, eff_moe_remat))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    max_skip = max_skip_override if max_skip_override is not None else len(candidates)

    if not use_mlp_only_tier or not factorized_bias:
        chosen_full: list[int] = []
        used = 0
        for _, total_cost, idx, _, _, _ in candidates:
            if len(chosen_full) >= max_skip:
                break
            if used + total_cost <= budget_bytes:
                chosen_full.append(idx)
                used += total_cost
        plan = (frozenset(chosen_full), frozenset(), frozenset())
    elif use_compact_d1_fp8 and has_sm100_fp8_frozen:
        # SM90 compact FP8-d1 makes remat_w2 (~0.37 GiB at 20k) ~5x smaller than sliding attn+shell (~2.0 GiB)
        # while eliminating an entire MoE forward recompute (~5-7 ms/layer): preserve full-attention first, then
        # pair (attn + remat_w2) together before spending any remaining headroom on mlp_only_gc.
        full_set: set[int] = set()
        remat_set: set[int] = set()
        mlp_only_set: set[int] = set()
        used = 0
        full_attn_kept: list[tuple[int, int, int, int]] = []
        remaining: list[tuple[int, int, int, int, int, int]] = []
        for item in candidates:
            prio, _, idx, attn_cost, moe_cost, remat_cost = item
            if prio == 0 and len(full_attn_kept) < max_skip and used + attn_cost <= budget_bytes:
                full_attn_kept.append((idx, attn_cost, moe_cost, remat_cost))
                used += attn_cost
            else:
                remaining.append(item)
        for idx, _, moe_cost, remat_cost in full_attn_kept:
            if remat_cost > 0 and used + remat_cost <= budget_bytes:
                remat_set.add(idx)
                used += remat_cost
            elif remat_cost == 0 and used + moe_cost <= budget_bytes:
                full_set.add(idx)
                used += moe_cost
            else:
                mlp_only_set.add(idx)
        unscheduled: list[tuple[int, int]] = []
        kept_count = len(full_attn_kept)
        for _, _, idx, attn_cost, moe_cost, remat_cost in remaining:
            if kept_count >= max_skip:
                break
            pair_cost = attn_cost + (remat_cost if remat_cost > 0 else moe_cost)
            if used + pair_cost <= budget_bytes:
                if remat_cost > 0:
                    remat_set.add(idx)
                else:
                    full_set.add(idx)
                used += pair_cost
                kept_count += 1
            else:
                unscheduled.append((idx, attn_cost))
        for idx, attn_cost in unscheduled:
            if kept_count >= max_skip:
                break
            if used + attn_cost <= budget_bytes:
                mlp_only_set.add(idx)
                used += attn_cost
                kept_count += 1
        plan = (frozenset(full_set), frozenset(mlp_only_set), frozenset(remat_set))
    else:
        # Phase 1: keep attention uncheckpointed on as many calls as fit (huge compute/byte win).
        attn_kept: list[tuple[int, int, int, int]] = []
        used = 0
        for _, _, idx, attn_cost, moe_cost, remat_cost in candidates:
            if len(attn_kept) >= max_skip:
                break
            if used + attn_cost <= budget_bytes:
                attn_kept.append((idx, attn_cost, moe_cost, remat_cost))
                used += attn_cost
        # Phase 2: once ALL layers have uncheckpointed attention, promote MoE calls to remat_w2 or full skip.
        full_set: set[int] = set()
        remat_set: set[int] = set()
        mlp_only_set: set[int] = set()
        can_promote_moe = len(attn_kept) == len(candidates)
        if can_promote_moe and has_sm100_fp8_frozen:
            remat_order: list[tuple[int, int, int]] = []
            for idx, _, moe_cost, remat_cost in attn_kept:
                if remat_cost > 0 and used + remat_cost <= budget_bytes:
                    remat_set.add(idx)
                    remat_order.append((idx, moe_cost, remat_cost))
                    used += remat_cost
                elif remat_cost == 0 and used + moe_cost <= budget_bytes:
                    full_set.add(idx)
                    used += moe_cost
                else:
                    mlp_only_set.add(idx)
            # Upgrade remat_w2 calls to full_skip once every layer is at least remat_w2 (except SM90 compact FP8-d1,
            # where adjoint d_weights already does 0 remat GEMMs and FP8 d1 uses half the HBM & backward bandwidth).
            if not mlp_only_set and not use_compact_d1_fp8:
                for idx, moe_cost, remat_cost in remat_order:
                    delta = moe_cost - remat_cost
                    if used + delta <= budget_bytes:
                        remat_set.remove(idx)
                        full_set.add(idx)
                        used += delta
        else:
            for idx, _, moe_cost, _ in attn_kept:
                if can_promote_moe and used + moe_cost <= budget_bytes:
                    full_set.add(idx)
                    used += moe_cost
                else:
                    mlp_only_set.add(idx)
        plan = (frozenset(full_set), frozenset(mlp_only_set), frozenset(remat_set))

    if cache_key is not None:
        if len(_selective_gc_plan_cache) >= 32:
            _selective_gc_plan_cache.clear()
        _selective_gc_plan_cache[cache_key] = plan
    return plan


def _plan_selective_gc_skip_calls(
    text_model: nn.Module,
    num_tokens: int,
    *,
    budget_bytes: int | None = None,
) -> frozenset[int]:
    """Choose which dynamic layer calls (0..47 on Inkling-2-Mini) skip full gradient checkpointing within HBM."""
    skip_full, _, _ = _plan_selective_gc_schedule(
        text_model, num_tokens, budget_bytes=budget_bytes, use_mlp_only_tier=False
    )
    return skip_full


def _unweighted_rms_norm_eps(norm: nn.Module) -> tuple[bool, float | None]:
    """Return ``(True, eps)`` when ``norm`` is a weightless, bufferless, hook-free RMSNorm module."""
    if (
        isinstance(norm, nn.Module)
        and "rms" in type(norm).__name__.lower()
        and not norm._parameters
        and not norm._buffers
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
        and not norm._backward_hooks
        and not norm._backward_pre_hooks
    ):
        for attr in ("variance_epsilon", "eps"):
            if hasattr(norm, attr):
                eps = getattr(norm, attr)
                if eps is None or isinstance(eps, (int, float)):
                    return True, eps
                break
    return False, None


def _apply_unweighted_rms_norm(norm: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Fused ``F.rms_norm`` for a weightless RMSNorm module without hooks; falls back to ``norm(inputs)``."""
    is_plain, eps = _unweighted_rms_norm_eps(norm)
    if is_plain:
        return F.rms_norm(inputs, (inputs.shape[-1],), None, eps)
    return norm(inputs)


def _norm_stacked_states(
    norm: nn.Module, block_states: torch.Tensor, partial_block_states: torch.Tensor
) -> torch.Tensor:
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    return _apply_unweighted_rms_norm(norm, stacked_states)


_DEFAULT_NORM_STACKED_STATES = _norm_stacked_states


def _fused_block_residual_eps(
    norm: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> tuple[bool, float | None]:
    """Return ``(True, eps)`` when the block residual can run on the fused CUDA kernel."""
    if (
        not env_flag("HALO_FUSED_BLOCK_RESIDUAL", True)
        or torch.compiler.is_compiling()
        or _norm_stacked_states is not _DEFAULT_NORM_STACKED_STATES
        or not (block_states.is_cuda and partial_block_states.is_cuda and queries.is_cuda)
        or torch.float64 in (block_states.dtype, partial_block_states.dtype, queries.dtype)
    ):
        return False, None
    return _unweighted_rms_norm_eps(norm)


def _tensor_version(tensor: torch.Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


def _build_message_norm_evictor(module: nn.Module, cached_id: int):
    module_ref = weakref.ref(module)

    def _evict(_ref_or_grad=None) -> None:
        owner = module_ref()
        if owner is not None:
            entry = getattr(owner, _MESSAGE_NORM_CACHE_ATTR, None)
            if entry is not None and id(entry[-1]) == cached_id:
                setattr(owner, _MESSAGE_NORM_CACHE_ATTR, None)

    return _evict


def _cached_norm_stacked_states(
    module: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    loop_layer_idx: int,
) -> torch.Tensor:
    """Compute the stacked-state concat and RMSNorm once per pass across all looped layers, releasing the cache entry
    on the pass's last layer, backward, or input deallocation."""
    if torch.compiler.is_compiling() or (isinstance(module.norm, nn.Module) and module.norm._parameters):
        return _norm_stacked_states(module.norm, block_states, partial_block_states)
    num_layers = module.query.shape[0]
    is_last = loop_layer_idx == num_layers - 1 or loop_layer_idx == -1
    grad_enabled = torch.is_grad_enabled()
    inference_mode = torch.is_inference_mode_enabled()
    block_version = _tensor_version(block_states)
    partial_version = _tensor_version(partial_block_states)

    entry = getattr(module, _MESSAGE_NORM_CACHE_ATTR, None)
    if entry is not None:
        ref_block, ref_partial, ver_block, ver_partial, cached_grad, cached_inf, stacked = entry
        if (
            ref_block() is block_states
            and ref_partial() is partial_block_states
            and ver_block == block_version
            and ver_partial == partial_version
            and cached_grad == grad_enabled
            and cached_inf == inference_mode
        ):
            if is_last:
                setattr(module, _MESSAGE_NORM_CACHE_ATTR, None)
            return stacked
        setattr(module, _MESSAGE_NORM_CACHE_ATTR, None)

    stacked = _norm_stacked_states(module.norm, block_states, partial_block_states)
    if not is_last:
        evict = _build_message_norm_evictor(module, id(stacked))
        if stacked.requires_grad:
            stacked.register_hook(evict)
        setattr(
            module,
            _MESSAGE_NORM_CACHE_ATTR,
            (
                weakref.ref(block_states, evict),
                weakref.ref(partial_block_states, evict),
                block_version,
                partial_version,
                grad_enabled,
                inference_mode,
                stacked,
            ),
        )
    return stacked


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, on the fused Triton kernel on CUDA (eliminating fp32
    ``[B, S, M, H]`` stacked and normed buffers) or as two plain matmuls and a softmax on CPU / fallback."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    use_fused, eps = _fused_block_residual_eps(self.norm, block_states, partial_block_states, queries)
    if use_fused:
        return fused_block_attention_residual(block_states, partial_block_states, queries, eps).unbind(-2)
    stacked_states = _norm_stacked_states(self.norm, block_states, partial_block_states)
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype))


def _is_plain_frozen_linear(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.Linear
        and not _has_hooks(mod)
        and not mod.weight.requires_grad
        and (mod.bias is None or not mod.bias.requires_grad)
    )


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    dtype = self.down_proj.weight.dtype
    plain_norm, eps = _unweighted_rms_norm_eps(self.norm)
    use_fused = (
        plain_norm
        and torch.float64 not in (self.forget_gate_proj.weight.dtype, self.message_gate_proj.weight.dtype)
        and supports_fused_message_gate(hidden_states, message, dtype)
    )
    if (
        use_fused
        and _is_plain_frozen_linear(self.down_proj)
        and _is_plain_frozen_linear(self.forget_gate_proj)
        and _is_plain_frozen_linear(self.message_gate_proj)
    ):
        return fused_rank64_message_gate(
            hidden_states,
            message,
            eps,
            self.down_proj.weight,
            self.down_proj.bias,
            self.forget_gate_proj.weight,
            self.forget_gate_proj.bias,
            self.message_gate_proj.weight,
            self.message_gate_proj.bias,
        )
    if use_fused:
        gate_input = fused_dual_rms_norm_cat(hidden_states, message, eps, dtype)
    else:
        hidden_states, message = hidden_states.float(), message.float()
        gate_input = torch.cat(
            [_apply_unweighted_rms_norm(self.norm, hidden_states), _apply_unweighted_rms_norm(self.norm, message)],
            dim=-1,
        ).to(dtype)
    gate_hidden_states = self.down_proj(gate_input).float()
    forget_logits = _gate_projection(self.forget_gate_proj, gate_hidden_states)
    message_logits = _gate_projection(self.message_gate_proj, gate_hidden_states)
    if use_fused:
        return fused_tanh_message_blend(hidden_states, message, forget_logits, message_logits)
    return (1 - forget_logits.float().tanh()) * hidden_states + message_logits.float().tanh() * message


def _is_deferrable_message_residual(module: nn.Module) -> bool:
    """True when ``module`` runs the plain unweighted message residual with no hooks."""
    if (
        type(module).forward is not _message_attention_residual_forward
        or module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    ):
        return False
    plain, _ = _unweighted_rms_norm_eps(module.norm)
    return plain


def _compute_message_residual(
    norm: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> torch.Tensor:
    use_fused, eps = _fused_block_residual_eps(norm, block_states, partial_block_states, queries)
    if use_fused:
        return fused_block_attention_residual(block_states, partial_block_states, queries, eps)
    stacked_states = _norm_stacked_states(norm, block_states, partial_block_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, on the fused Triton kernel on CUDA or the pass-cached matmul path on CPU / fallback."""
    queries = self.query[loop_layer_idx]
    state = _active_selective_gc()
    if state is not None and state.fuse_grads:
        # Every layer reads the same two previous-pass tensors. Chain the third branch into the next
        # pair so the reverse layer order is preserved and only two pending gradients are needed.
        if loop_layer_idx == 0:
            state.message_branches = ((block_states, partial_block_states),)
        if len(state.message_branches) == 1 and loop_layer_idx + 2 == self.query.shape[0]:
            state.message_branches *= 2
        elif len(state.message_branches) == 1 and loop_layer_idx + 2 < self.query.shape[0]:
            blocks, partial = state.message_branches[0]
            state.message_branches = tuple(zip(three_way_input(blocks), three_way_input(partial), strict=True))
        if state.message_branches:
            block_states, partial_block_states = state.message_branches[0]
            state.message_branches = state.message_branches[1:]
    if state is not None and state.remat_messages:
        messages = _compute_message_residual(self.norm, block_states, partial_block_states, queries)
        source = _DeferredMessages(self.norm, block_states, partial_block_states, queries)
        state.message_replay = _MessageReplay(source, messages)
        return messages
    if (
        getattr(self, _DEFER_MESSAGE_READ_ATTR, False)
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        return _DeferredMessages(self.norm, block_states, partial_block_states, queries)
    use_fused, eps = _fused_block_residual_eps(self.norm, block_states, partial_block_states, queries)
    if use_fused:
        return fused_block_attention_residual(block_states, partial_block_states, queries, eps)
    stacked_states = _cached_norm_stacked_states(self, block_states, partial_block_states, loop_layer_idx)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _compact_loop_for_gc(
    text_model, num_tokens, total_calls, plan, *, masked, remat_messages=False, remat_gate=False, outer_only=False
):
    """Reprice after each bank, stopping once the full backbone can run without checkpoint replay."""
    if num_tokens > 20480:
        groups = (text_model,)
    else:
        cfg = text_model.config
        groups = (
            SimpleNamespace(layers=(layer,))
            for i, layer in enumerate(text_model.layers)
            if (cfg.loop_layer_index_start <= i < cfg.loop_layer_index_end) != outer_only
            if _layer_has_scaled_fp8_moe(layer) and not _layer_has_compact_scaled_fp8_moe(layer)
        )
    for group in groups:
        if compact_sm100_frozen_fp8_bwd_weights(group):
            _selective_gc_plan_cache.clear()
            plan = _plan_selective_gc_schedule(
                text_model, num_tokens, masked=masked, remat_messages=remat_messages, remat_gate=remat_gate
            )
            skip, _, remat = plan
            if len(skip) + len(remat) == total_calls:
                break
    return plan


class _AppendBlockState(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks, hidden, prefix):
        return prefix

    @staticmethod
    def backward(ctx, grad):
        return grad[..., :-1, :], grad[..., -1, :], None


class _BlockHistory:
    """Write each finished block once. Passes restart from the same prefix, not the previous pass's tail."""

    def __init__(self, x, capacity, passes, shared):
        self.shared = shared
        self.writer = x.new_empty((capacity, passes, *x.shape))
        # The append-only writer touches only unpublished slots. Readers share their own version counter
        # so an append cannot invalidate a saved prefix (and a mutation through any reader still does).
        self.reader = x.new_empty(0).set_(self.writer)

    def append(self, blocks, hidden, pass_idx):
        n = blocks.shape[-2]
        dest = self.writer[n] if n < self.shared else self.writer[n, pass_idx]
        dest.copy_(hidden.detach())
        prefix = self.reader[: n + 1, pass_idx].movedim(0, -2)
        return _AppendBlockState.apply(blocks, hidden, prefix)


def _graph_messages(module, previous, index, state):
    blocks, partial = previous
    if _is_deferrable_message_residual(module):
        query = module.query[index]
        fused, eps = _fused_block_residual_eps(module.norm, blocks, partial, query)
        if fused and (result := split_residual(blocks, partial, query, eps)) is not None:
            messages, carry, skip = result
            if state.remat_messages:
                source = _DeferredMessages(module.norm, blocks, partial, query)
                state.message_replay = _MessageReplay(source, messages[0])
            return messages, (carry, skip)
    return module(blocks, partial, index), previous


def _graph_decoder(model, inputs, positions, state):
    """Uncached, unpadded Mini decoder. Only the graph path has a fixed, entirely uncheckpointed schedule."""
    cfg = model.config
    start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
    mask_args = {"config": cfg, "inputs_embeds": inputs, "attention_mask": None, "cache": None, "position_ids": positions}
    masks = {
        "full_attention": inkling2_loop_modeling.create_causal_mask(**mask_args),
        "sliding_attention": inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_args),
    }
    conv_mask = inkling2_loop_modeling.create_recurrent_attention_mask(**mask_args)
    distances = {
        kind: inkling2_loop_modeling.get_relative_distance(inputs, None, is_sliding=kind == "sliding_attention")
        for kind in masks
    }
    shared = sum(layer.is_block_boundary for layer in model.layers[:start])
    history = _BlockHistory(inputs, sum(layer.is_block_boundary for layer in model.layers), passes, shared)
    hidden = inputs
    blocks = inputs.new_empty((*inputs.shape[:-1], 0, inputs.shape[-1]))
    prefix = blocks, hidden
    for turn in range(passes):
        if turn:
            previous = blocks[..., shared + 1 :, :], hidden
            blocks, hidden = prefix
        stop = len(model.layers) if turn == passes - 1 else end
        for index in range(start if turn else 0, stop):
            layer = model.layers[index]
            if index == start and not turn:
                prefix = blocks, hidden
            kwargs = {
                "attention_mask": masks[layer.attention_type], "relative_distance": distances[layer.attention_type],
                "conv_mask": conv_mask, "cache": None, "position_ids": positions,
            }
            messages = ()
            if turn and index < end:
                kwargs["cache_offset"] = len(model.layers) + (turn - 1) * (end - start) - start
                message, previous = _graph_messages(model.message_input, previous, index - start, state)
                messages = (message,)
            # The pre-loop prefix fans out to every pass. Leave that boundary to autograd so that
            # the BF16 sum across passes isn't reassociated with the two reads of the boundary layer.
            state.block_chain = None if index == start else blocks
            output = layer(hidden, blocks, *messages, **kwargs)
            if state.block_chain is not None:
                blocks = state.block_chain
            if layer.is_block_boundary:
                blocks = history.append(blocks, hidden, turn)
            hidden = output
    state.block_chain = None
    return model.norm(model.final_input(blocks, hidden)[0]).to(inputs.dtype)


def _loop_text_model_forward(upstream):
    """Defer looped-layer message reads into each checkpointed layer so the fp32 ``[B, S, 4, H]`` messages are not
    retained across all ``(loop_num_passes - 1) * num_loop_layers`` checkpoint boundaries, and plan budget-aware
    selective activation checkpointing when abundant HBM headroom exists."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        can_train_opt = self.training and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        # Drop a redundant all-ones 2D padding mask to None once per forward so FA4 and full-backbone CUDA Graphs
        # activate cleanly on canonical unpadded SFT batches without per-layer mask inspection.
        attn_mask = args[1] if len(args) > 1 else kwargs.get("attention_mask")
        if (
            attn_mask is not None
            and isinstance(attn_mask, torch.Tensor)
            and attn_mask.ndim == 2
            and kwargs.get("cache") is None
            and not kwargs.get("use_cache")
            and not torch.compiler.is_compiling()
            and not get_inkling2_graph_cache().is_capturing
            and bool((attn_mask != 0).all().item())
        ):
            if len(args) > 1:
                args = (args[0], None, *args[2:])
            else:
                kwargs["attention_mask"] = None

        # When uncached and neither attention_mask nor position_ids is given, the model would create a plain
        # monotonic arange(S)[None, :]; construct and pre-certify it here so short-convs and FA4 never sync to host.
        has_attn_mask = (args[1] if len(args) > 1 else kwargs.get("attention_mask")) is not None
        has_pos_ids = (args[2] if len(args) > 2 else kwargs.get("position_ids")) is not None
        # Full-backbone CUDA Graph capture on Hopper/Blackwell (SM90+) single-GPU uncheckpointed runs (eliminates ~11.5k launches).
        input_ids_arg = args[0] if args else kwargs.get("input_ids")
        inputs_embeds_arg = kwargs.get("inputs_embeds")
        use_embeds = inputs_embeds_arg is not None
        graph_input = inputs_embeds_arg if use_embeds else input_ids_arg
        graph_cache = get_inkling2_graph_cache()
        gkey = None
        if (
            can_train_opt
            and not graph_cache.is_capturing
            and cudagraph_enabled()
            and isinstance(graph_input, torch.Tensor)
            and graph_input.is_cuda
            and graph_input.ndim >= 2
            and 0 < graph_input.shape[0] * graph_input.shape[1] <= max_backbone_graph_tokens(graph_input.device)
            and torch.cuda.get_device_capability(graph_input.device)[0] >= 9
            and not has_attn_mask
            and not has_pos_ids
            and kwargs.get("cache") is None
            and not kwargs.get("use_cache")
            and not kwargs.get("output_hidden_states")
            and not kwargs.get("output_attentions")
            and not kwargs.get("output_router_logits")
            and not _has_hooks(self)
            and get_global_world_size() == 1
            and env_flag("HALO_INKLING2_SELECTIVE_GC", True)
            and all(layer.training and layer.gradient_checkpointing for layer in self.layers)
        ):
            gkey = graph_cache.make_key(id(self), -2 if use_embeds else -1, (graph_input,)) + (
                torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"),
                env_int("HALO_INKLING2_SELECTIVE_GC_BUDGET_BYTES", None),
                env_int("HALO_INKLING2_SELECTIVE_GC_MAX_SKIP", None),
            )
            # Captured graphs read live LoRA masters. No per-step traversal of the frozen expert and attention banks.
            replayed = graph_cache.try_replay(gkey, (graph_input,))
            if replayed is not None:
                return MoeModelOutputWithPast(last_hidden_state=replayed, cache=None)
        # A previous private pool cannot be counted as budget for another shape or pinned through compaction.
        if graph_cache.num_captured and not graph_cache.is_capturing:
            graph_cache.clear(count_eviction=True)

        if kwargs.get("cache") is None and not kwargs.get("use_cache") and not has_attn_mask and not has_pos_ids:
            ref_pos = graph_input
            if isinstance(ref_pos, torch.Tensor) and ref_pos.ndim >= 2:
                pos_ids = torch.arange(ref_pos.shape[1], device=ref_pos.device, dtype=torch.long).unsqueeze(0)
                ver = _tensor_version(pos_ids)
                if ver is not None:
                    setattr(pos_ids, SINGLE_DOCUMENT_VERSION_ATTR, ver)
                conv_k = int(getattr(self.config, "conv_kernel_size", 4))
                setattr(pos_ids, _CROSSING_TAPS_ATTR, {conv_k: ()})
                setattr(pos_ids, _RESTARTS_ATTR, False)
                kwargs["position_ids"] = pos_ids

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        message_input = self.message_input
        should_defer = (
            can_train_opt
            and env_flag("HALO_CHECKPOINT_MESSAGE_READ", True)
            and _is_deferrable_message_residual(message_input)
            and any(layer.gradient_checkpointing and layer.training for layer in self.layers[loop_start:loop_end])
        )
        selective_state: _SelectiveGCState | None = None
        total_dynamic_calls = len(self.layers) + (int(self.config.loop_num_passes) - 1) * (loop_end - loop_start)
        num_tokens = 0
        if can_train_opt and kwargs.get("cache") is None and not kwargs.get("use_cache"):
            ref = graph_input
            if isinstance(ref, torch.Tensor) and ref.ndim >= 2:
                num_tokens = int(ref.shape[0] * ref.shape[1])
            prepared_fp8 = prepare_sm100_frozen_fp8_weights(self, world_size=get_global_world_size())
            pack_relative = (
                0 < num_tokens <= 20480 and getattr(self.config, "_attn_implementation", None) == INKLING2_RELATIVE_FLEX
            )
            prepared_fp8 += prepare_sm90_fp8_frozen_attn_weights(self, pack_relative=pack_relative)
            if prepared_fp8 > 0:
                _selective_gc_plan_cache.clear()
            if num_tokens > 0:
                budget_override = env_int("HALO_INKLING2_SELECTIVE_GC_BUDGET_BYTES", None)
                skip_calls, mlp_only_calls, remat_w2_calls = _plan_selective_gc_schedule(
                    self, num_tokens, budget_bytes=budget_override, masked=has_attn_mask
                )
                has_gc = any(getattr(layer, "gradient_checkpointing", False) and layer.training for layer in self.layers)
                allow_compaction = (
                    has_gc
                    and total_dynamic_calls > 0
                    and budget_override is None
                    and env_flag("HALO_INKLING2_SELECTIVE_GC", True)
                    and (
                        len(mlp_only_calls) > 0
                        or len(skip_calls) + len(remat_w2_calls) < total_dynamic_calls
                        or len(remat_w2_calls) >= total_dynamic_calls // 2
                    )
                )
                outer_limit = None
                if (
                    allow_compaction and gkey is not None and 16384 <= num_tokens <= 20480
                    and torch.cuda.get_device_capability(ref.device)[0] == 9
                    and env_int("HALO_INKLING2_SELECTIVE_GC_MAX_SKIP", None) is None
                    and env_flag("HALO_SM90_REMAT_D1_FP8", True)
                ):
                    # Each Mini backward bank with its FP32 scales costs 0.951 GiB. Cap retained outer banks
                    # even when the allocator reports more room; max_layers counts only *new* releases.
                    retain = 6 if num_tokens == 16384 else 4
                    live = sum(
                        _layer_has_scaled_fp8_moe(layer) and not _layer_has_compact_scaled_fp8_moe(layer)
                        for i, layer in enumerate(self.layers) if not loop_start <= i < loop_end
                    )
                    # At least one compact layer enables FP8 d1 on all the remat_w2 calls.
                    outer_limit = max(0, live - retain)
                    if live and not any(_layer_has_compact_scaled_fp8_moe(layer) for layer in self.layers):
                        outer_limit = max(1, outer_limit)
                if allow_compaction and compact_sm100_frozen_fp8_bwd_weights(self, outer_only=True, max_layers=outer_limit):
                    _selective_gc_plan_cache.clear()
                    skip_calls, mlp_only_calls, remat_w2_calls = _plan_selective_gc_schedule(
                        self, num_tokens, masked=has_attn_mask
                    )
                remat_messages = False
                remat_gate = False
                if (
                    16384 < num_tokens <= 20480
                    and remat_w2_calls
                    and budget_override is None
                    and env_int("HALO_INKLING2_SELECTIVE_GC_MAX_SKIP", None) is None
                    and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
                    and any(_layer_has_compact_scaled_fp8_moe(layer) for layer in self.layers)
                ):
                    # Four FP32 messages per loop read cost more than all the BF16 attention gates. Their
                    # source blocks are already live. Leave the released space for the graph and head workspaces.
                    if (
                        gkey is not None and should_defer and self.config.loop_num_passes > 1
                        and env_flag("HALO_FUSED_MESSAGE_GATE", True)
                        and env_flag("HALO_FUSED_MESSAGE_GATE_RANK64_V2", True)
                        and env_flag("HALO_FUSED_BLOCK_RESIDUAL", True)
                        and not message_input.query.requires_grad
                        and all(
                            _is_plain_frozen_linear(proj)
                            for layer in self.layers[loop_start:loop_end]
                            for gate in (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate, layer.mlp_message_gate)
                            for proj in (gate.down_proj, gate.forget_gate_proj, gate.message_gate_proj)
                        )
                    ):
                        remat_messages = True
                        skip_calls, mlp_only_calls, remat_w2_calls = _plan_selective_gc_schedule(
                            self, num_tokens, masked=has_attn_mask, remat_messages=True
                        )
                    if len(skip_calls) + len(remat_w2_calls) < total_dynamic_calls:
                        probe = self.embed_tokens.weight[:1].expand(num_tokens, -1)
                        if all(supports_gate_remat(layer.self_attn.o_proj, probe) for layer in self.layers):
                            remat_gate = True
                            skip_calls, mlp_only_calls, remat_w2_calls = _plan_selective_gc_schedule(
                                self, num_tokens, masked=has_attn_mask, remat_messages=remat_messages, remat_gate=True
                            )
                # Spend the remaining single-use banks before dropping any bank read on all three loop passes.
                if outer_limit is not None and len(skip_calls) + len(remat_w2_calls) < total_dynamic_calls:
                    skip_calls, mlp_only_calls, remat_w2_calls = _compact_loop_for_gc(
                        self, num_tokens, total_dynamic_calls, (skip_calls, mlp_only_calls, remat_w2_calls),
                        masked=has_attn_mask, remat_messages=remat_messages, remat_gate=remat_gate, outer_only=True,
                    )
                    if remat_gate and len(skip_calls) + len(remat_w2_calls) == total_dynamic_calls:
                        no_gate = _plan_selective_gc_schedule(
                            self, num_tokens, masked=has_attn_mask, remat_messages=remat_messages
                        )
                        if len(no_gate[0]) + len(no_gate[2]) == total_dynamic_calls:
                            skip_calls, mlp_only_calls, remat_w2_calls = no_gate
                            remat_gate = False
                # Dropping a loop bank is irreversible. Reprice each bank with both replay credits still active.
                if allow_compaction and len(skip_calls) + len(remat_w2_calls) < total_dynamic_calls:
                    skip_calls, mlp_only_calls, remat_w2_calls = _compact_loop_for_gc(
                        self, num_tokens, total_dynamic_calls, (skip_calls, mlp_only_calls, remat_w2_calls),
                        masked=has_attn_mask, remat_messages=remat_messages, remat_gate=remat_gate,
                    )
                if (remat_messages or remat_gate) and len(skip_calls) + len(remat_w2_calls) < total_dynamic_calls:
                    # Checkpoint recomputation runs outside the replay scope; don't budget for replay there.
                    remat_messages = remat_gate = False
                    skip_calls, mlp_only_calls, remat_w2_calls = _plan_selective_gc_schedule(
                        self, num_tokens, masked=has_attn_mask
                    )
                if skip_calls or mlp_only_calls or remat_w2_calls:
                    has_compact = any(_layer_has_compact_scaled_fp8_moe(layer) for layer in self.layers)
                    selective_state = _SelectiveGCState(
                        skip_calls=skip_calls,
                        mlp_only_gc_calls=mlp_only_calls,
                        remat_w2_calls=remat_w2_calls,
                        remat_d1_fp8=has_compact and env_flag("HALO_SM90_REMAT_D1_FP8", True),
                        remat_gate=remat_gate,
                        remat_messages=remat_messages,
                    )

        if (
            gkey is not None
            and selective_state is not None
            and len(selective_state.skip_calls) + len(selective_state.remat_w2_calls) == total_dynamic_calls
        ):
            def _run_backbone(x: torch.Tensor) -> torch.Tensor:
                inner_pos = torch.arange(x.shape[1], device=x.device, dtype=torch.long).unsqueeze(0)
                v = _tensor_version(inner_pos)
                if v is not None:
                    setattr(inner_pos, SINGLE_DOCUMENT_VERSION_ATTR, v)
                conv_k = int(getattr(self.config, "conv_kernel_size", 4))
                setattr(inner_pos, _CROSSING_TAPS_ATTR, {conv_k: ()})
                setattr(inner_pos, _RESTARTS_ATTR, False)
                prev_defer = getattr(message_input, _DEFER_MESSAGE_READ_ATTR, False)
                prev_gc = _active_selective_gc()
                _selective_gc_local.state = _SelectiveGCState(
                    skip_calls=selective_state.skip_calls,
                    remat_w2_calls=selective_state.remat_w2_calls,
                    remat_d1_fp8=selective_state.remat_d1_fp8,
                    remat_gate=selective_state.remat_gate,
                    remat_messages=selective_state.remat_messages,
                    fuse_grads=num_tokens <= 20480,
                )
                setattr(message_input, _DEFER_MESSAGE_READ_ATTR, False)
                try:
                    if (
                        type(self) is inkling2_loop_modeling.Inkling2LoopTextModel and num_tokens <= 20480
                        and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
                        and not any(_has_hooks(layer) for layer in self.layers)
                    ):
                        inputs = x if use_embeds else self.embed_tokens(x)
                        return _graph_decoder(self, inputs, inner_pos, _selective_gc_local.state)
                    if use_embeds:
                        out = upstream(self, inputs_embeds=x, position_ids=inner_pos, use_cache=False)
                    else:
                        out = upstream(self, input_ids=x, position_ids=inner_pos, use_cache=False)
                    return out.last_hidden_state
                finally:
                    setattr(message_input, _DEFER_MESSAGE_READ_ATTR, prev_defer)
                    _selective_gc_local.state = prev_gc

            # Let the eager step allocate the FP8 head cache and AdamW state before trying the larger pool.
            large_graph = num_tokens > 16384
            hidden_out = graph_cache.run_or_capture(
                gkey, self, (graph_input,), _run_backbone, skip_first_step=large_graph,
                minimum_free_bytes=_SELECTIVE_GC_SM90_COMPACT_MID_MIN_RESERVE_BYTES if large_graph else 0,
            )
            return MoeModelOutputWithPast(last_hidden_state=hidden_out, cache=None)

        if not should_defer and selective_state is None:
            return upstream(self, *args, **kwargs)
        previous_defer = getattr(message_input, _DEFER_MESSAGE_READ_ATTR, False)
        previous_gc = _active_selective_gc()
        if should_defer:
            setattr(message_input, _DEFER_MESSAGE_READ_ATTR, True)
        if selective_state is not None:
            _selective_gc_local.state = selective_state
            if kwargs.get("cache") is None:
                kwargs["use_cache"] = False
        try:
            return upstream(self, *args, **kwargs)
        finally:
            if should_defer:
                setattr(message_input, _DEFER_MESSAGE_READ_ATTR, previous_defer)
            if selective_state is not None:
                _selective_gc_local.state = previous_gc

    forward._inkling2_checkpoint_message_read = True
    return forward


def _ensure_mlp_selective_gc_wrapper(layer: nn.Module) -> None:
    """Wrap ``layer.mlp.forward`` once so sub-layer MoE-only GC checkpoints only ``mlp`` when flagged."""
    module = getattr(layer, "mlp", None)
    if module is None or getattr(module.forward, "_inkling2_mlp_gc_wrapped", False):
        return
    orig_forward = module.forward

    @functools.wraps(orig_forward)
    def wrapped_forward(*args, **kwargs):
        if getattr(_mlp_gc_local, "active", False) and torch.is_grad_enabled() and not torch.compiler.is_compiling():
            return torch_checkpoint.checkpoint(orig_forward, *args, use_reentrant=False, **kwargs)
        return orig_forward(*args, **kwargs)

    wrapped_forward._inkling2_mlp_gc_wrapped = True
    module.forward = wrapped_forward


def _loop_decoder_layer_call(layer_cls: type[nn.Module]):
    """Coordinate budget-aware selective checkpointing and deferred message-read unpacking before
    ``GradientCheckpointingLayer`` checkpoints the layer."""

    def __call__(self, *args, **kwargs):
        skip_gc = False
        mlp_only_gc = False
        remat_w2 = False
        gc_state = _active_selective_gc()
        if gc_state is not None and self.training and torch.is_grad_enabled():
            call_idx = gc_state.call_index
            gc_state.call_index = call_idx + 1
            if self.gradient_checkpointing:
                if call_idx in gc_state.skip_calls:
                    skip_gc = True
                elif call_idx in gc_state.remat_w2_calls:
                    skip_gc = True
                    remat_w2 = True
                elif call_idx in gc_state.mlp_only_gc_calls:
                    skip_gc = True
                    mlp_only_gc = True

        will_checkpoint = self.gradient_checkpointing and not skip_gc and self.training and torch.is_grad_enabled()
        if len(args) >= 3 and isinstance(args[2], _DeferredMessages):
            deferred = args[2]
            if will_checkpoint:
                args = (
                    args[0],
                    args[1],
                    deferred.block_states,
                    deferred.partial_block_states,
                    deferred.queries,
                    *args[3:],
                )
                kwargs[_DEFERRED_MESSAGE_NORM_KEY] = deferred.norm
            else:
                messages = _compute_message_residual(
                    deferred.norm, deferred.block_states, deferred.partial_block_states, deferred.queries
                )
                args = (args[0], args[1], messages, *args[3:])
        elif isinstance(kwargs.get("messages"), _DeferredMessages):
            deferred = kwargs.pop("messages")
            if len(args) == 2 and will_checkpoint:
                args = (*args, deferred.block_states, deferred.partial_block_states, deferred.queries)
                kwargs[_DEFERRED_MESSAGE_NORM_KEY] = deferred.norm
            else:
                kwargs["messages"] = _compute_message_residual(
                    deferred.norm, deferred.block_states, deferred.partial_block_states, deferred.queries
                )

        if not skip_gc:
            return super(layer_cls, self).__call__(*args, **kwargs)
        prev_gc = self.gradient_checkpointing
        self.gradient_checkpointing = False
        prev_mlp_gc = getattr(_mlp_gc_local, "active", False)
        remat_d1_fp8 = bool(gc_state is not None and gc_state.remat_d1_fp8)
        prev_remat_w2 = set_sm100_frozen_moe_remat_w2(remat_w2) if remat_w2 else False
        prev_remat_d1 = set_sm100_frozen_moe_remat_d1_fp8(remat_d1_fp8) if remat_w2 else False
        if mlp_only_gc:
            _ensure_mlp_selective_gc_wrapper(self)
            _mlp_gc_local.active = True
        try:
            return super(layer_cls, self).__call__(*args, **kwargs)
        finally:
            gc_state.message_replay = None
            if remat_w2:
                set_sm100_frozen_moe_remat_d1_fp8(prev_remat_d1)
                set_sm100_frozen_moe_remat_w2(prev_remat_w2)
            _mlp_gc_local.active = prev_mlp_gc
            self.gradient_checkpointing = prev_gc

    __call__._inkling2_deferred_message_call = True
    return __call__


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids, *, relative_states=None):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        if relative_states is None:
            relative_states = self.linear(hidden_states)
        relative_states = relative_states.view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # Transpose the tiny [B, S, H, d_rel] tensor first (64x smaller than [B, S, H, rel_extent]).
        rel_bhsd = relative_states.transpose(1, 2)
        if getattr(self, "emits_factorized_logits", False):
            return CompactRelativeBias(rel_bhsd, self.proj)
        return rel_bhsd @ self.proj

    return forward


def _split_attention_grads(attention):
    state = _active_selective_gc()
    return (
        state is not None and state.fuse_grads
        and not _has_hooks(attention.relative_position_bias) and not _has_hooks(attention.sink_proj)
    )


def _apply_weighted_rms_norm_cast(
    norm: nn.Module, x: torch.Tensor, out_dtype: torch.dtype, *, attention=None, attn_kwargs=None
) -> torch.Tensor:
    """Fused RMSNorm + cast when ``norm`` is an unhooked frozen weighted RMSNorm; else ``norm(x).to(out_dtype)``."""
    if (
        env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
        and not torch.compiler.is_compiling()
        and not _has_hooks(norm)
        and hasattr(norm, "weight")
        and isinstance(norm.weight, torch.Tensor)
        and supports_fused_rms_norm_cast(x, norm.weight, out_dtype)
    ):
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        if isinstance(eps, (int, float)):
            if (
                attention is not None
                and attn_kwargs.get("cache") is None
                and not _has_hooks(attention)
                and x.shape[-1] == 2304
                and x.stride(-1) == norm.weight.stride(0) == 1
                and fused_attn_qkv_ogate_enabled()
                and fast_lora_enabled()
                and _is_plain_frozen_linear(attention.o_proj.gate_proj)
                and supports_sm90_fp8_frozen_linear(x, attention.o_proj.gate_proj.weight, input_dtype=out_dtype)
            ):
                split = _split_attention_grads(attention)
                y, q, scale = attention_rms_norm_fp8(x, norm.weight, float(eps), split=split)
                if split:
                    y, relative, sink = y
                    attn_kwargs["_attention_branches"] = (relative, sink)
                attn_kwargs["_quantized_query"] = (q, scale)
                return y
            return fused_rms_norm_cast(x, norm.weight, float(eps), out_dtype)
    return norm(x).to(out_dtype)


def _message_gate_saves():
    state = _active_selective_gc()
    if state is None or state.message_replay is None:
        return nullcontext()
    replay = state.message_replay
    return torch.autograd.graph.saved_tensors_hooks(replay.pack, replay.unpack)


def _apply_message_gate_rms_norm_cast(
    gate: nn.Module, norm: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Fuse ``norm(gate(hidden_states, message)).to(out_dtype)`` to drop the intermediate fp32 post-gate buffer."""
    if (
        env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
        and not torch.compiler.is_compiling()
        and not _has_hooks(gate)
        and not _has_hooks(norm)
        and hasattr(norm, "weight")
        and isinstance(norm.weight, torch.Tensor)
        and supports_fused_rms_norm_cast(hidden_states, norm.weight, out_dtype)
    ):
        dtype = gate.down_proj.weight.dtype
        plain_norm, gate_eps = _unweighted_rms_norm_eps(gate.norm)
        norm_eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        if (
            plain_norm
            and isinstance(norm_eps, (int, float))
            and torch.float64 not in (gate.forget_gate_proj.weight.dtype, gate.message_gate_proj.weight.dtype)
            and supports_fused_message_gate(hidden_states, message, dtype)
            and _is_plain_frozen_linear(gate.down_proj)
            and _is_plain_frozen_linear(gate.forget_gate_proj)
            and _is_plain_frozen_linear(gate.message_gate_proj)
        ):
            with _message_gate_saves():
                return fused_rank64_message_gate_rms_norm_cast(
                    hidden_states,
                    message,
                    gate_eps,
                    gate.down_proj.weight,
                    gate.down_proj.bias,
                    gate.forget_gate_proj.weight,
                    gate.forget_gate_proj.bias,
                    gate.message_gate_proj.weight,
                    gate.message_gate_proj.bias,
                    norm.weight,
                    float(norm_eps),
                    out_dtype,
                )
    return _apply_weighted_rms_norm_cast(norm, gate(hidden_states, message), out_dtype)


def _apply_qkv_message_gate_rms_norm_cast(
    q_gate: nn.Module,
    k_gate: nn.Module,
    v_gate: nn.Module,
    norm: nn.Module,
    hidden_states: torch.Tensor,
    q_message: torch.Tensor,
    k_message: torch.Tensor,
    v_message: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    kv_inputs: tuple[torch.Tensor, torch.Tensor, nn.Module, nn.Module] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse shared sliding gates or full-attention gates with independent K/V inputs and norms."""
    gates = (q_gate, k_gate, v_gate)
    k_h, v_h, k_norm, v_norm = kv_inputs or (hidden_states, hidden_states, norm, norm)
    norm_eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    if (
        env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
        and not torch.compiler.is_compiling()
        and not _has_hooks(norm)
        and hasattr(norm, "weight")
        and isinstance(norm.weight, torch.Tensor)
        and supports_fused_rms_norm_cast(hidden_states, norm.weight, out_dtype)
        and (kv_inputs is None or (
            all(g.forget_gate_proj.bias is None and g.message_gate_proj.bias is None for g in gates)
            and all(
                not _has_hooks(n)
                and isinstance(getattr(n, "weight", None), torch.Tensor)
                and n.weight.dtype == norm.weight.dtype
                and getattr(n, "variance_epsilon", getattr(n, "eps", 1e-6)) == norm_eps
                and h.dtype == hidden_states.dtype and h.stride() == hidden_states.stride()
                and supports_fused_rms_norm_cast(h, n.weight, out_dtype)
                and supports_fused_message_gate(h, m, torch.bfloat16)
                for h, n, m in ((k_h, k_norm, k_message), (v_h, v_norm, v_message))
            )
        ))
        and all(not _has_hooks(g) for g in gates)
    ):
        norm_infos = tuple(_unweighted_rms_norm_eps(g.norm) for g in gates)
        if (
            isinstance(norm_eps, (int, float))
            and all(plain for plain, _ in norm_infos)
            and norm_infos[0][1] == norm_infos[1][1] == norm_infos[2][1]
            and all(
                torch.float64 not in (g.forget_gate_proj.weight.dtype, g.message_gate_proj.weight.dtype)
                and _is_plain_frozen_linear(g.down_proj)
                and _is_plain_frozen_linear(g.forget_gate_proj)
                and _is_plain_frozen_linear(g.message_gate_proj)
                for g in gates
            )
            and supports_fused_rank64_qkv_message_gate(
                hidden_states,
                q_message,
                k_message,
                v_message,
                (q_gate.down_proj.weight, k_gate.down_proj.weight, v_gate.down_proj.weight),
            )
        ):

            def _pack(g: nn.Module):
                return (
                    g.down_proj.weight,
                    g.down_proj.bias,
                    g.forget_gate_proj.weight,
                    g.forget_gate_proj.bias,
                    g.message_gate_proj.weight,
                    g.message_gate_proj.bias,
                )

            with _message_gate_saves():
                return fused_rank64_qkv_message_gate_rms_norm_cast(
                    hidden_states,
                    q_message,
                    k_message,
                    v_message,
                    norm_infos[0][1],
                    _pack(q_gate),
                    _pack(k_gate),
                    _pack(v_gate),
                    norm.weight,
                    float(norm_eps),
                    out_dtype,
                    kv_states=(k_h, v_h) if kv_inputs is not None else None,
                    kv_norms=(k_norm.weight, v_norm.weight) if kv_inputs is not None else None,
                )
    q_in = _apply_message_gate_rms_norm_cast(q_gate, norm, hidden_states, q_message, out_dtype)
    k_in = _apply_message_gate_rms_norm_cast(k_gate, k_norm, k_h, k_message, out_dtype)
    v_in = _apply_message_gate_rms_norm_cast(v_gate, v_norm, v_h, v_message, out_dtype)
    return q_in, k_in, v_in


def _apply_post_sublayer_conv_add(
    conv: nn.Module,
    hidden_states: torch.Tensor,
    add_residual: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    cache,
    conv_mask,
    cache_offset: int = 0,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse ``post_attention_convolution`` / ``post_mlp_convolution`` with the trailing mixed-precision residual add."""
    if (
        cache is None
        and env_flag("HALO_FUSED_STATIC_CONV", True)
        and not torch.compiler.is_compiling()
        and not _has_hooks(conv)
        and not _has_hooks(conv.conv1d)
        and supports_fused_static_short_conv(hidden_states, conv.conv1d.weight, conv.conv1d.bias, add_residual)
    ):
        taps = _layer_crossing_taps(conv, hidden_states)
        restarts = _document_restarts(conv.document_positions) if taps else None
        return fused_static_short_conv(
            hidden_states,
            conv.conv1d.weight,
            conv.conv1d.bias,
            restarts=restarts,
            conv_mask=conv_mask,
            output_scale=1.0 / math.sqrt(conv.conv_kernel_size + 1),
            output_dtype=out_dtype,
            add_residual=add_residual,
        )
    conv_out = conv(
        hidden_states,
        cache=cache,
        conv_mask=conv_mask,
        cache_offset=cache_offset,
        position_ids=position_ids,
    )
    if add_residual is None:
        return conv_out.to(out_dtype)
    return fused_mixed_add(add_residual, conv_out, out_dtype)


def _loop_block_input(module, blocks, partial, last=None, *, full=False):
    state = _active_selective_gc()
    chain = state is not None and state.block_chain is not None and blocks.shape[-2] > 0
    if chain:
        blocks = state.block_chain
    if last is not None and not blocks.shape[-2] and blocks.dtype == last.dtype and not blocks.requires_grad:
        blocks, last = last.unsqueeze(-2), None
    if (
        type(module) is inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual
        and getattr(module.forward, "__func__", None) is _block_attention_residual_forward
        and not _has_hooks(module)
    ):
        use_fused, eps = _fused_block_residual_eps(module.norm, blocks, partial, module.query)
        if use_fused:
            if chain:
                query = module.query.view(-1, partial.shape[-1])
                result = split_residual(blocks, partial, query, eps, last, state.block_rms)
                if result is not None:
                    outputs, state.block_chain, skip = result
                    return (outputs if full else outputs[0]), skip
            if full:
                return module(blocks, partial), partial
            pair = try_block_residual_with_skip(
                blocks, partial, module.query, eps, last, state.block_rms if state is not None else None
            )
            if pair is not None:
                return pair
    if last is not None:
        blocks = torch.cat([blocks, last.unsqueeze(-2)], dim=-2)
    outputs = module(blocks, partial)
    return (outputs if full else outputs[0]), partial


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        deferred_norm = kwargs.pop(_DEFERRED_MESSAGE_NORM_KEY, None)
        if deferred_norm is not None:
            hidden_states, block_states, prev_block_states, prev_hidden_states, message_queries, *rest = args
            messages = _compute_message_residual(deferred_norm, prev_block_states, prev_hidden_states, message_queries)
            args = (hidden_states, block_states, messages, *rest)
        attention = self.self_attn
        is_rel_flex = attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        attention.relative_position_bias.emits_compact_logits = is_rel_flex
        attention.relative_position_bias.emits_factorized_logits = (
            is_rel_flex and fa4_enabled() and kwargs.get("cache") is None
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            if (
                isinstance(self, inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer)
                and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
                and not torch.compiler.is_compiling()
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and args[0].is_cuda
            ):
                hidden_states = args[0]
                block_states = args[1]
                messages = args[2] if len(args) >= 3 else kwargs.get("messages")
                dtype = hidden_states.dtype
                block_residual = hidden_states
                hidden_states, block_residual = _loop_block_input(self.attention_input, block_states, hidden_states)
                if messages is None:
                    qkv_in = _apply_weighted_rms_norm_cast(
                        self.input_layernorm, hidden_states, dtype, attention=attention, attn_kwargs=kwargs
                    )
                    q_in = k_in = v_in = qkv_in
                else:
                    query_message, key_message, value_message, mlp_message = (
                        messages if isinstance(messages, tuple) else messages.unbind(-2)
                    )
                    q_in, k_in, v_in = _apply_qkv_message_gate_rms_norm_cast(
                        self.q_message_gate,
                        self.k_message_gate,
                        self.v_message_gate,
                        self.input_layernorm,
                        hidden_states,
                        query_message,
                        key_message,
                        value_message,
                        dtype,
                    )
                attn_kwargs = {k: v for k, v in kwargs.items() if k != "messages"}
                hidden_states, _ = self.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    **attn_kwargs,
                )
                hidden_states = _apply_post_sublayer_conv_add(
                    self.post_attention_convolution,
                    hidden_states,
                    None if self.is_block_boundary else block_residual,
                    torch.float32,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    cache_offset=kwargs.get("cache_offset", 0),
                    position_ids=kwargs.get("position_ids"),
                )
                hidden_states, residual = _loop_block_input(
                    self.mlp_input, block_states, hidden_states, block_residual if self.is_block_boundary else None
                )
                if messages is not None:
                    mlp_in = _apply_message_gate_rms_norm_cast(
                        self.mlp_message_gate, self.post_attention_layernorm, hidden_states, mlp_message, dtype
                    )
                else:
                    mlp_in = _apply_weighted_rms_norm_cast(self.post_attention_layernorm, hidden_states, dtype)
                hidden_states = self.mlp(mlp_in)
                return _apply_post_sublayer_conv_add(
                    self.post_mlp_convolution,
                    hidden_states,
                    residual,
                    dtype,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    cache_offset=kwargs.get("cache_offset", 0),
                    position_ids=kwargs.get("position_ids"),
                )
            if (
                isinstance(self, inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer)
                and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
                and not torch.compiler.is_compiling()
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and args[0].is_cuda
            ):
                hidden_states = args[0]
                block_states = args[1]
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if self.attention_input is not None:
                    hidden_states, block_residual = _loop_block_input(self.attention_input, block_states, hidden_states)
                hidden_states, _ = self.self_attn(
                    hidden_states=_apply_weighted_rms_norm_cast(
                        self.input_layernorm, hidden_states, dtype, attention=attention, attn_kwargs=kwargs
                    ),
                    **kwargs,
                )
                hidden_states = _apply_post_sublayer_conv_add(
                    self.post_attention_convolution,
                    hidden_states,
                    None if self.is_block_boundary else block_residual,
                    torch.float32,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    position_ids=kwargs.get("position_ids"),
                )
                hidden_states, residual = _loop_block_input(
                    self.mlp_input, block_states, hidden_states, block_residual if self.is_block_boundary else None
                )
                hidden_states = self.mlp(
                    _apply_weighted_rms_norm_cast(self.post_attention_layernorm, hidden_states, dtype)
                )
                return _apply_post_sublayer_conv_add(
                    self.post_mlp_convolution,
                    hidden_states,
                    residual,
                    dtype,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    position_ids=kwargs.get("position_ids"),
                )
            if (
                isinstance(self, inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer)
                and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
                and not torch.compiler.is_compiling()
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and args[0].is_cuda
            ):
                hidden_states = args[0]
                block_states = args[1]
                messages = args[2] if len(args) >= 3 else kwargs.get("messages")
                dtype = hidden_states.dtype
                block_residual = hidden_states
                (q_h, k_h, v_h), block_residual = _loop_block_input(
                    self.attention_input, block_states, hidden_states, full=True
                )
                if messages is not None:
                    query_message, key_message, value_message, mlp_message = (
                        messages if isinstance(messages, tuple) else messages.unbind(-2)
                    )
                    q_in, k_in, v_in = _apply_qkv_message_gate_rms_norm_cast(
                        self.q_message_gate, self.k_message_gate, self.v_message_gate,
                        self.q_input_layernorm, q_h, query_message, key_message, value_message, dtype,
                        kv_inputs=(k_h, v_h, self.k_input_layernorm, self.v_input_layernorm),
                    )
                else:
                    q_in = _apply_weighted_rms_norm_cast(
                        self.q_input_layernorm, q_h, dtype, attention=attention, attn_kwargs=kwargs
                    )
                    k_in = _apply_weighted_rms_norm_cast(self.k_input_layernorm, k_h, dtype)
                    v_in = _apply_weighted_rms_norm_cast(self.v_input_layernorm, v_h, dtype)
                attn_kwargs = {k: v for k, v in kwargs.items() if k != "messages"}
                hidden_states, _ = self.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    **attn_kwargs,
                )
                hidden_states = _apply_post_sublayer_conv_add(
                    self.post_attention_convolution,
                    hidden_states,
                    None if self.is_block_boundary else block_residual,
                    torch.float32,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    cache_offset=kwargs.get("cache_offset", 0),
                    position_ids=kwargs.get("position_ids"),
                )
                hidden_states, residual = _loop_block_input(
                    self.mlp_input, block_states, hidden_states, block_residual if self.is_block_boundary else None
                )
                if messages is not None:
                    mlp_in = _apply_message_gate_rms_norm_cast(
                        self.mlp_message_gate, self.post_attention_layernorm, hidden_states, mlp_message, dtype
                    )
                else:
                    mlp_in = _apply_weighted_rms_norm_cast(self.post_attention_layernorm, hidden_states, dtype)
                hidden_states = self.mlp(mlp_in)
                return _apply_post_sublayer_conv_add(
                    self.post_mlp_convolution,
                    hidden_states,
                    residual,
                    dtype,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    cache_offset=kwargs.get("cache_offset", 0),
                    position_ids=kwargs.get("position_ids"),
                )
            if (
                isinstance(self, inkling2_loop_modeling.Inkling2LoopFullDecoderLayer)
                and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
                and not torch.compiler.is_compiling()
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and args[0].is_cuda
            ):
                hidden_states = args[0]
                block_states = args[1]
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if self.attention_input is None:
                    q_h = k_h = v_h = hidden_states
                else:
                    (q_h, k_h, v_h), block_residual = _loop_block_input(
                        self.attention_input, block_states, hidden_states, full=True
                    )
                hidden_states, _ = self.self_attn(
                    hidden_states=_apply_weighted_rms_norm_cast(
                        self.q_input_layernorm, q_h, dtype, attention=attention, attn_kwargs=kwargs
                    ),
                    key_hidden_states=_apply_weighted_rms_norm_cast(self.k_input_layernorm, k_h, dtype),
                    value_hidden_states=_apply_weighted_rms_norm_cast(self.v_input_layernorm, v_h, dtype),
                    **kwargs,
                )
                hidden_states = _apply_post_sublayer_conv_add(
                    self.post_attention_convolution,
                    hidden_states,
                    None if self.is_block_boundary else block_residual,
                    torch.float32,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    position_ids=kwargs.get("position_ids"),
                )
                hidden_states, residual = _loop_block_input(
                    self.mlp_input, block_states, hidden_states, block_residual if self.is_block_boundary else None
                )
                hidden_states = self.mlp(
                    _apply_weighted_rms_norm_cast(self.post_attention_layernorm, hidden_states, dtype)
                )
                return _apply_post_sublayer_conv_add(
                    self.post_mlp_convolution,
                    hidden_states,
                    residual,
                    dtype,
                    cache=kwargs.get("cache"),
                    conv_mask=kwargs.get("conv_mask"),
                    position_ids=kwargs.get("position_ids"),
                )
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        version = _tensor_version(position_ids)
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
        # A restart after index zero crosses at least the lag-one tap.
        if not taps and kernel_size > 1 and position_ids.shape[0] == 1 and version is not None:
            setattr(position_ids, SINGLE_DOCUMENT_VERSION_ATTR, version)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _document_restarts(position_ids: torch.Tensor) -> torch.Tensor:
    """Per-token document-start flags on a one-row ``position_ids``, cached on the tensor."""
    mask = getattr(position_ids, _RESTART_MASK_ATTR, None)
    if mask is None:
        positions = position_ids[0]
        mask = torch.zeros(positions.shape[0], dtype=torch.bool, device=positions.device)
        if mask.numel() > 0:
            mask[0] = True
            mask[1:] = positions[1:] == 0
        setattr(position_ids, _RESTART_MASK_ATTR, mask)
    return mask


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _short_convolution_forward(upstream):
    """Fused causal static depthwise short convolution on CUDA when uncached (isolating packed documents when
    ``position_ids`` restarts); on CPU or with a KV cache, falls back to upstream or the masked eager form."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and env_flag("HALO_FUSED_STATIC_CONV", True)
            and not torch.compiler.is_compiling()
            and not _has_hooks(self.conv1d)
            and supports_fused_static_short_conv(hidden_states, self.conv1d.weight, self.conv1d.bias)
        ):
            restarts = _document_restarts(self.document_positions) if taps else None
            return fused_static_short_conv(
                hidden_states,
                self.conv1d.weight,
                self.conv1d.bias,
                restarts=restarts,
                conv_mask=conv_mask,
                output_scale=1.0 / math.sqrt(self.conv_kernel_size + 1),
                output_dtype=hidden_states.dtype,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _gated_output_projection_forward(upstream):
    """Fuse the fp32 sigmoid gate multiply on CUDA while keeping ``gate_proj`` and ``linear`` module hooks intact."""

    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor, *, gate_logits=None) -> torch.Tensor:
        fused = env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True) and not torch.compiler.is_compiling()
        if gate_logits is None:
            if not fused:
                return upstream(self, attn_output, hidden_states)
            gate_logits = try_sm90_fp8_frozen_linear(self.gate_proj, hidden_states)
            if gate_logits is None:
                gate_logits = self.gate_proj(hidden_states)
        if fused and supports_fused_sigmoid_gate_mul(attn_output, gate_logits):
            state = _active_selective_gc()
            gate_source = None
            if state is not None and state.remat_gate and supports_gate_remat(self, hidden_states):
                gate_source = (hidden_states, self.gate_proj.weight)
            fused_out = try_fused_gated_output_lora(self.linear, attn_output, gate_logits, gate_source=gate_source)
            if fused_out is not None:
                return fused_out
            return self.linear(fused_sigmoid_gate_mul(attn_output, gate_logits))
        return self.linear((attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype))

    return forward


def _loop_input_projections(
    attn, hidden_states, key_hidden_states, value_hidden_states, quantized=None, relative_distance=None
):
    q, k, v, o = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
    if (
        not hidden_states.is_cuda
        or not fused_attn_qkv_ogate_enabled()
        or type(q) is not inkling2_loop_modeling.Inkling2LoopQueryProjection
        or type(k) is not inkling2_loop_modeling.Inkling2LoopKeyValueProjection
        or type(v) is not inkling2_loop_modeling.Inkling2LoopKeyValueProjection
        or type(o) is not inkling2_loop_modeling.Inkling2LoopGatedOutputProjection
        or any(_has_hooks(m) for m in (attn, q, k, v, o))
    ):
        return None
    bias = attn.relative_position_bias
    relative = None
    if (
        type(bias) is inkling2_loop_modeling.Inkling2LoopRelativePositionBias
        and getattr(bias, "emits_compact_logits", False)
        and relative_distance is not None and relative_distance.shape[-1] == relative_distance.shape[-2]
        and not _has_hooks(bias) and hasattr(bias.linear, "base_layer")
        and _is_plain_frozen_linear(o.gate_proj)
        and hidden_states.numel() // hidden_states.shape[-1] <= 20480
        and supports_sm90_fp8_frozen_linear(hidden_states, o.gate_proj.weight)
    ):
        relative = bias.linear
    # Only pass views to the patched consumers. A hook or trainable convolution can retain its input.
    views = (
        hidden_states.numel() // hidden_states.shape[-1] <= 20480
        and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
        and type(q.norm) in (
            inkling2_loop_modeling.Inkling2LoopScaledL2Clip, inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip
        )
        and not any(_has_hooks(m) for m in q.norm.modules())
        and (relative is None or not any(_has_hooks(m) for m in bias.norm.modules()))
        and q.head_dim <= 1024
    )
    if key_hidden_states is hidden_states and value_hidden_states is hidden_states:
        views = views and all(
            isinstance(proj.sconv, inkling2_loop_modeling.Inkling2LoopShortConvolution)
            and not _has_hooks(proj.sconv)
            and not _has_hooks(proj.sconv.conv1d)
            and not proj.sconv.conv1d.weight.requires_grad
            for proj in (k, v)
        )
        return fused_qkv_ogate_lora(
            hidden_states, q.linear, k.linear, v.linear, o.gate_proj,
            quantized=quantized, return_views=views, relative=relative,
        )
    return fused_q_ogate_lora(
        hidden_states, q.linear, o.gate_proj, quantized=quantized, return_views=views, relative=relative
    )


def _supports_kv_conv_norm(proj, states, conv_mask):
    conv, norm = proj.sconv, proj.norm
    return (
        conv_mask is None
        and isinstance(conv, inkling2_loop_modeling.Inkling2LoopShortConvolution)
        and isinstance(
            norm, (inkling2_loop_modeling.Inkling2LoopL2Clip, inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm)
        )
        and not _has_hooks(conv)
        and not _has_hooks(conv.conv1d)
        and not _has_hooks(norm)
        and supports_fused_static_short_conv_k4_head_norm(
            states, conv.conv1d.weight, conv.conv1d.bias, proj.head_dim, conv_mask
        )
    )


def _loop_key_or_value(proj, states, inputs, cache, conv_mask, cache_offset, **kwargs):
    conv, norm = proj.sconv, proj.norm
    if (
        cache is None
        and states.shape[0] * states.shape[1] >= _FUSED_SCONV_NORM_MIN_TOKENS
        and env_flag("HALO_FUSED_STATIC_CONV", True)
        and env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
        and _supports_kv_conv_norm(proj, states, conv_mask)
    ):
        taps = _layer_crossing_taps(conv, states)
        clip = isinstance(norm, inkling2_loop_modeling.Inkling2LoopL2Clip)
        return fused_static_short_conv_k4_head_norm(
            states,
            conv.conv1d.weight,
            conv.conv1d.bias,
            restarts=_document_restarts(conv.document_positions) if taps else None,
            conv_mask=conv_mask,
            output_scale=1.0 / math.sqrt(conv.conv_kernel_size + 1),
            head_dim=proj.head_dim,
            norm_mode="l2_clip" if clip else "rms_norm",
            threshold_or_eps=norm.threshold if clip else norm.eps,
        ).transpose(1, 2)
    states = conv(states, inputs, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    return norm(states.view(*states.shape[:-1], -1, proj.head_dim)).transpose(1, 2)


@takes_legacy_cache_names
def _loop_key_value_projection_forward(self, hidden_states, cache=None, conv_mask=None, cache_offset=0, **kwargs):
    return _loop_key_or_value(
        self, self.linear(hidden_states), hidden_states, cache, conv_mask, cache_offset, **kwargs
    )


def _loop_attention_forward(upstream, *, sliding: bool):
    """Uncached Mini attention. Sliding and full attention take different positional arguments."""

    def forward(
        self,
        hidden_states,
        key_hidden_states,
        value_hidden_states,
        attention_mask,
        relative_distance,
        conv_mask=None,
        cache=None,
        cache_offset=0,
        **kwargs,
    ):
        projected = None
        quantized = kwargs.pop("_quantized_query", None)
        branches = kwargs.pop("_attention_branches", None)
        if cache is None and not torch.compiler.is_compiling():
            primary = hidden_states
            if branches is not None:
                relative_input, sink_input = branches
            elif _split_attention_grads(self):
                primary, relative_input, sink_input = three_way_input(hidden_states)
            else:
                relative_input = sink_input = hidden_states
            projected = _loop_input_projections(
                self, primary, primary if key_hidden_states is hidden_states else key_hidden_states,
                primary if value_hidden_states is hidden_states else value_hidden_states, quantized, relative_distance,
            )
        if projected is None:
            return upstream(
                self,
                hidden_states,
                key_hidden_states=key_hidden_states,
                value_hidden_states=value_hidden_states,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                **kwargs,
            )
        position_ids = kwargs["position_ids"]
        q, gate_logits, *kv = projected
        # The shared prefix includes the relative projection even when K/V have separate inputs.
        bias_kwargs = {"relative_states": kv.pop(0)} if len(kv) % 2 else {}
        q = q.view(*q.shape[:-1], -1, self.q_proj.head_dim)
        if not q.is_contiguous() and not supports_fused_scaled_l2_clip(q, self.q_proj.norm.scale, position_ids):
            q = q.contiguous()
        query = self.q_proj.norm(q, position_ids).transpose(1, 2)

        def key_or_value(proj, inputs, index):
            if not kv:
                return proj(inputs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
            return _loop_key_or_value(proj, kv[index], inputs, None, conv_mask, cache_offset, **kwargs)

        key = key_or_value(self.k_proj, key_hidden_states, 0)
        value = key_or_value(self.v_proj, value_hidden_states, 1)
        attention = inkling2_loop_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, inkling2_loop_modeling.eager_attention_forward
        )
        output, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_bias=self.relative_position_bias(relative_input, relative_distance, position_ids, **bias_kwargs),
            sinks=self.sink_proj(sink_input).transpose(1, 2).unsqueeze(-1),
            **kwargs,
        )
        output = output.reshape(*hidden_states.shape[:-1], -1)
        return self.o_proj(output, hidden_states, gate_logits=gate_logits), weights

    def sliding_forward(
        self,
        hidden_states,
        attention_mask,
        relative_distance,
        conv_mask=None,
        cache=None,
        key_hidden_states=None,
        value_hidden_states=None,
        cache_offset=0,
        **kwargs,
    ):
        return forward(
            self,
            hidden_states,
            hidden_states if key_hidden_states is None else key_hidden_states,
            hidden_states if value_hidden_states is None else value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask,
            cache,
            cache_offset,
            **kwargs,
        )

    return takes_legacy_cache_names(functools.wraps(upstream)(sliding_forward if sliding else forward))


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
            and not torch.compiler.is_compiling()
            and supports_fused_scaled_l2_clip(hidden_states, self.scale)
        ):
            return fused_scaled_l2_clip(hidden_states, self.scale, self.threshold)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
            and not torch.compiler.is_compiling()
            and not _has_hooks(self.l2_clip)
            and not _has_hooks(self.log_scale)
            and supports_fused_scaled_l2_clip(hidden_states, self.scale, position_ids)
        ):
            return fused_scaled_l2_clip(
                hidden_states,
                self.scale,
                self.l2_clip.threshold,
                position_ids=position_ids,
                log_scaling_alpha=self.log_scale.log_scaling_alpha,
                log_scaling_n_floor=self.log_scale.log_scaling_n_floor,
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
            and not torch.compiler.is_compiling()
            and supports_fused_scaled_l2_clip(hidden_states, None)
        ):
            return fused_scaled_l2_clip(hidden_states, None, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _unweighted_rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
            and not torch.compiler.is_compiling()
            and hidden_states.dtype != torch.float64
        ):
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)
        return upstream(self, hidden_states)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused causal dynamic short convolution on CUDA when uncached (isolating packed documents when ``position_ids``
    restarts); on CPU or with a KV cache, falls back to upstream or the masked eager form."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and env_flag("HALO_FUSED_DYNAMIC_CONV", True)
            and not torch.compiler.is_compiling()
            and hidden_states.is_cuda
            and dynamic_input.is_cuda
            and self.static_weight.is_cuda
            and torch.float64 not in (hidden_states.dtype, dynamic_input.dtype, self.static_weight.dtype)
        ):
            kernel_size = self.conv_kernel_size
            batch_size, seq_len, _ = hidden_states.shape
            dynamic_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, kernel_size)
            restarts = _document_restarts(self.document_positions) if taps else None
            if conv_mask is None:
                context = hidden_states
                residual = None
                add_self_residual = True
            else:
                context = inkling2_modeling.apply_mask_to_padding_states(hidden_states.float(), conv_mask)
                residual = hidden_states
                add_self_residual = False
            return fused_decomposed_dynamic_short_conv(
                context,
                self.static_weight,
                dynamic_weights,
                restarts=restarts,
                residual=residual,
                add_self_residual=add_self_residual,
                output_scale=1.0 / math.sqrt(2 * kernel_size + 1),
                output_dtype=hidden_states.dtype,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
        "l2_clip": cls("L2Clip").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    if modeling is inkling2_loop_modeling:
        patch_layer_forward(cls("KeyValueProjection"), _loop_key_value_projection_forward)
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def _forward_dtypes(embedding_dtype: torch.dtype) -> tuple[torch.dtype, ...]:
    # Before FSDP wraps fp32 masters, the embedding does not reveal the forward dtype.
    return (torch.float32, torch.bfloat16, torch.float16) if embedding_dtype == torch.float32 else (embedding_dtype,)


def _warm_single_rank_message_gates(model: nn.Module) -> None:
    """Warm Mini's gates on one rank. Distributed loads warm them behind the attention warm-up barrier."""
    if get_global_world_size() > 1 or not env_flag("HALO_FUSED_MESSAGE_GATE", True) or not torch.cuda.is_available():
        return
    for text in model.modules():
        if isinstance(text, inkling2_loop_modeling.Inkling2LoopTextModel):
            weight = text.embed_tokens.weight
            device = weight.device if weight.is_cuda else torch.device("cuda", torch.cuda.current_device())
            for dtype in _forward_dtypes(weight.dtype):
                warm_inkling2_message_gates(text, device, dtype)


def _warm_frozen_query_residuals(model: nn.Module) -> None:
    """Warm the frozen-query backward at load, before PEFT freezes the queries."""
    if not env_flag("HALO_FUSED_BLOCK_RESIDUAL", True) or not torch.cuda.is_available():
        return
    signatures = set()
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        embedding_dtype = text.embed_tokens.weight.dtype
        dtypes = _forward_dtypes(embedding_dtype)
        residuals = [(text.final_input, False)]
        if isinstance(text, inkling2_loop_modeling.Inkling2LoopTextModel):
            residuals.append((text.message_input, False))
        for layer in text.layers:
            residuals.extend(((layer.attention_input, False), (layer.mlp_input, True)))
        for module, fp32_partial in residuals:
            if module is None:
                continue
            plain, eps = _unweighted_rms_norm_eps(module.norm)
            query = module.query
            if not plain or torch.float64 in (embedding_dtype, query.dtype):
                continue
            device = query.device if query.is_cuda else torch.device("cuda", torch.cuda.current_device())
            num_queries = query.shape[-2] if query.ndim > 1 else 1
            for dtype in dtypes:
                partial_dtype = torch.float32 if fp32_partial else dtype
                for query_dtype in (query.dtype, dtype):
                    signatures.add((device, dtype, partial_dtype, query_dtype, query.shape[-1], num_queries, eps))
    for signature in sorted(signatures, key=str):
        warm_block_residual_kernels(*signature, train_queries=False)
        if signature[1] == torch.bfloat16 and signature[4] == 2304:
            warm_split_residual(signature[0])


def _warm_static_short_convs(model: nn.Module) -> None:
    """Warm static short-convolution binaries at load so step 1 takes no Triton compile stall."""
    if not env_flag("HALO_FUSED_STATIC_CONV", True) or not torch.cuda.is_available():
        return
    signatures = set()
    fuse_norm = env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True)
    conv_classes = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        embedding_dtype = text.embed_tokens.weight.dtype
        dtypes = _forward_dtypes(embedding_dtype)
        head_convs = {
            proj.sconv
            for proj in text.modules()
            if fuse_norm
            and isinstance(proj, inkling2_loop_modeling.Inkling2LoopKeyValueProjection)
            and proj.head_dim == 128
        }
        for mod in text.modules():
            if not isinstance(mod, conv_classes):
                continue
            w = mod.conv1d.weight
            if torch.float64 in (embedding_dtype, w.dtype):
                continue
            device = w.device if w.is_cuda else torch.device("cuda", torch.cuda.current_device())
            for dtype in dtypes:
                sig = (device, dtype, w.dtype, w.shape[0], mod.conv_kernel_size, mod.conv1d.bias is not None)
                signatures.add((*sig, mod in head_convs))
    for device, dtype, w_dtype, hidden, ksize, has_bias, head_norm in sorted(signatures, key=str):
        warm_static_short_conv_kernels(device, dtype, w_dtype, hidden, ksize, has_bias=has_bias, head_norm=head_norm)


def _warm_inkling2_elementwise(model: nn.Module) -> None:
    """Warm gated output multiply, RMSNorm+cast, and per-head L2-clip kernels at load."""
    if not env_flag("HALO_FUSED_INKLING2_ELEMENTWISE", True) or not torch.cuda.is_available():
        return
    scaled_classes = (inkling2_modeling.Inkling2ScaledL2Clip, inkling2_loop_modeling.Inkling2LoopScaledL2Clip)
    log_classes = (inkling2_modeling.Inkling2LogScaledL2Clip, inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip)
    groups: dict[tuple[torch.device, torch.dtype, torch.dtype], set[tuple[int, int, bool, bool]]] = {}
    rms_groups: dict[tuple[torch.device, torch.dtype], set[tuple[int, torch.dtype]]] = {}
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        embedding_dtype = text.embed_tokens.weight.dtype
        dtypes = _forward_dtypes(embedding_dtype)
        hidden = int(getattr(text.config, "hidden_size", text.embed_tokens.weight.shape[-1]))
        emb_w = text.embed_tokens.weight
        device_emb = emb_w.device if emb_w.is_cuda else torch.device("cuda", torch.cuda.current_device())
        for dtype in dtypes:
            rms_groups.setdefault((device_emb, dtype), set()).add((hidden, dtype))
            rms_groups.setdefault((device_emb, dtype), set()).add((hidden, torch.float32))
        for mod in text.modules():
            if isinstance(mod, (scaled_classes, log_classes)):
                s = mod.scale
                if torch.float64 in (embedding_dtype, s.dtype):
                    continue
                device = s.device if s.is_cuda else torch.device("cuda", torch.cuda.current_device())
                has_log = isinstance(mod, log_classes)
                for dtype in dtypes:
                    groups.setdefault((device, dtype, s.dtype), set()).add((s.shape[0], s.shape[1], True, has_log))
    for (device, dtype, scale_dtype), head_shapes in sorted(groups.items(), key=str):
        warm_inkling2_elementwise_kernels(
            device, dtype, scale_dtype, head_shapes, rms_widths=rms_groups.get((device, dtype))
        )


def _warm_inkling2_routers(model: nn.Module) -> None:
    """Pre-compile the single-kernel Triton Inkling 2 router before step 1."""
    if not env_flag("HALO_FUSED_INKLING2_ROUTER", True) or not torch.cuda.is_available():
        return
    signatures = set()
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        emb_w = text.embed_tokens.weight
        embedding_dtype = emb_w.dtype
        dtypes = _forward_dtypes(embedding_dtype)
        cfg = text.config
        hidden = int(getattr(cfg, "hidden_size", 2304))
        num_experts = int(getattr(cfg, "n_routed_experts", getattr(cfg, "num_local_experts", 128)))
        top_k = int(getattr(cfg, "num_experts_per_tok", 8))
        device = emb_w.device if emb_w.is_cuda else torch.device("cuda", torch.cuda.current_device())
        for dtype in dtypes:
            if dtype in (torch.bfloat16, torch.float16):
                signatures.add((device, dtype, dtype, hidden, num_experts, top_k))
    for sig in sorted(signatures, key=str):
        warm_inkling2_router_kernels(*sig)


def _warm_inkling2_fa4(model: nn.Module) -> None:
    """Pre-probe CuTe FA4 backward and warm Triton relative-FA kernels on default stream before CUDA Graph capture."""
    if not fa4_enabled() or not torch.cuda.is_available():
        return
    signatures = set()
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        emb_w = text.embed_tokens.weight
        dtypes = _forward_dtypes(emb_w.dtype)
        cfg = text.config
        device = emb_w.device if emb_w.is_cuda else torch.device("cuda", torch.cuda.current_device())
        head_pairs = {
            (
                int(getattr(cfg, "num_attention_heads", 24)),
                int(getattr(cfg, "num_key_value_heads", 8)),
                int(getattr(cfg, "head_dim", 128)),
            ),
            (
                int(getattr(cfg, "swa_num_attention_heads", getattr(cfg, "num_attention_heads", 24))),
                int(getattr(cfg, "swa_num_key_value_heads", getattr(cfg, "num_key_value_heads", 8))),
                int(getattr(cfg, "swa_head_dim", getattr(cfg, "head_dim", 128))),
            ),
        }
        for h, hkv, hd in head_pairs:
            if hd == 128:
                for dt in dtypes:
                    if dt in (torch.bfloat16, torch.float16):
                        signatures.add((device, dt, h, hkv))
    for sig in sorted(signatures, key=str):
        warm_inkling2_fa4_kernels(*sig)


def _warm_sm100_frozen_moe(model: nn.Module) -> None:
    """Pre-compile SM90/SM100+ frozen-expert MoE Triton kernels before step 1 and CUDA Graph capture."""
    if not torch.cuda.is_available():
        return
    signatures = set()
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        emb_w = text.embed_tokens.weight
        cfg = text.config
        device = emb_w.device if emb_w.is_cuda else torch.device("cuda", torch.cuda.current_device())
        hidden = int(getattr(cfg, "hidden_size", 2304))
        inter = int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 1152)))
        num_experts = int(getattr(cfg, "n_routed_experts", getattr(cfg, "num_local_experts", 128)))
        top_k = int(getattr(cfg, "num_experts_per_tok", 8))
        signatures.add((device, hidden, inter, num_experts, top_k))
    for sig in sorted(signatures, key=str):
        warm_sm100_frozen_moe_kernels(*sig)
    attn_sigs = set()
    for text in model.modules():
        if not isinstance(text, (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)):
            continue
        emb_w = text.embed_tokens.weight
        cfg = text.config
        device = emb_w.device if emb_w.is_cuda else torch.device("cuda", torch.cuda.current_device())
        hidden = int(getattr(cfg, "hidden_size", 2304))
        attn_dim = int(getattr(cfg, "num_attention_heads", 24)) * int(getattr(cfg, "head_dim", 128))
        attn_sigs.add((device, hidden, attn_dim))
    for sig in sorted(attn_sigs, key=str):
        warm_sm90_fp8_attn_kernels(*sig)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    apply_fast_lora_patch(patch_layer_forward)
    register_kernel_warmup(_warm_frozen_query_residuals)
    register_kernel_warmup(_warm_single_rank_message_gates)
    register_kernel_warmup(_warm_static_short_convs)
    register_kernel_warmup(_warm_inkling2_elementwise)
    register_kernel_warmup(_warm_inkling2_routers)
    register_kernel_warmup(_warm_inkling2_fa4)
    register_kernel_warmup(_warm_sm100_frozen_moe)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        sliding = inkling2_loop_modeling.Inkling2LoopSlidingAttention
        full = inkling2_loop_modeling.Inkling2LoopFullAttention
        verify_upstream_parameters(
            inkling2_loop_modeling.Inkling2LoopQueryProjection.forward,
            ("self", "hidden_states", "position_ids"),
            "_loop_attention_forward",
        )
        verify_upstream_parameters(
            inkling2_loop_modeling.Inkling2LoopKeyValueProjection.forward,
            ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs"),
            "_loop_attention_forward",
        )
        verify_upstream_parameters(
            sliding.forward,
            (
                "self",
                "hidden_states",
                "attention_mask",
                "relative_distance",
                "conv_mask",
                "cache",
                "key_hidden_states",
                "value_hidden_states",
                "cache_offset",
                "kwargs",
            ),
            "_loop_attention_forward",
        )
        verify_upstream_parameters(
            full.forward,
            (
                "self",
                "hidden_states",
                "key_hidden_states",
                "value_hidden_states",
                "attention_mask",
                "relative_distance",
                "conv_mask",
                "cache",
                "cache_offset",
                "kwargs",
            ),
            "_loop_attention_forward",
        )
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(sliding, _loop_attention_forward(sliding.forward, sliding=True))
        patch_layer_forward(full, _loop_attention_forward(full.forward, sliding=False))
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if not getattr(loop_text_model.forward, "_inkling2_checkpoint_message_read", False):
        verify_upstream_parameters(loop_text_model.forward, _LOOP_TEXT_PARAMETERS, "_loop_text_model_forward")
        patch_layer_forward(loop_text_model, _loop_text_model_forward(loop_text_model.forward))
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        layer_cls = getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
        setattr(layer_cls, FP32_INTERLAYER_RESIDUAL_ATTR, True)
    for name in ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        layer_cls = getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
        if not getattr(layer_cls.__call__, "_inkling2_deferred_message_call", False):
            layer_cls.__call__ = _loop_decoder_layer_call(layer_cls)
