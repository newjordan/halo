"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.expert_lora import ExpertLoraTarget
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2_router import fused_inkling2_topk_router, supports_fused_inkling2_router
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, build_frozen_banks, frozen_bank_grouped_mm
from halo.kernels.sm100_frozen_moe import (
    restore_sm100_frozen_bf16_weights,
    sm100_frozen_moe_forward,
    supports_sm100_frozen_moe,
)
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# This layer's buffers per frozen projection: packed data, block scales, NVFP4's per-expert global scale.
_FROZEN_PARTS = ("_frozen_data", "_frozen_scales", "_frozen_global")


def _require_softcap(act_fn: nn.Module, attr: str) -> float:
    """Read a softcap bound off ``Inkling2SoftcappedSwiGLU`` / ``Inkling2LoopSoftcappedSwiGLU``, failing loud if
    upstream renamed or dropped it."""
    cap = getattr(act_fn, attr)
    value = cap.softcap if hasattr(cap, "softcap") else cap
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"EPInkling2MoELayer expected a numeric softcap at {type(act_fn).__name__}.{attr}, "
            f"got {type(value).__name__} ({value!r})."
        )
    return float(value)


class EPInkling2MoELayer(EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    is latched as :meth:`GluCombine.softcapped_silu`. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    SUPPORTS_FROZEN_BANKS = True
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-kernel Triton sigmoid+bias+top-k+renorm router with sparse-K backward when frozen and unhooked."""
        if (
            self._forced_topk_indices is None
            and self._transient_balancing_bias(flat) is None
            and not self.gate._forward_hooks
            and not self.gate._forward_pre_hooks
            and not self.gate._backward_hooks
            and not self.gate._backward_pre_hooks
        ):
            target = self._native_balancing_target()
            bias = getattr(*target) if target is not None else None
            if bias is not None and supports_fused_inkling2_router(
                flat,
                self.gate.weight,
                bias,
                top_k=self.top_k,
                n_group=self.n_group,
                norm_topk_prob=self.norm_topk_prob,
            ):
                return fused_inkling2_topk_router(
                    flat,
                    self.gate.weight,
                    bias,
                    top_k=self.top_k,
                    route_scale=self.routed_scaling_factor,
                )
        return super()._route_hidden_states(flat, **kwargs)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """Latch :meth:`GluCombine.softcapped_silu` with the block's gate and up softcaps; attribute reads fail loud
        if upstream renames ``act_fn`` or its softcap bounds."""
        self.act_fn = experts.act_fn
        gate_softcap = _require_softcap(self.act_fn, "gate_softcap")
        up_softcap = _require_softcap(self.act_fn, "up_softcap")
        self._fused_glu_mul = GluCombine.softcapped_silu(gate_softcap, up_softcap)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        slots = self.FAMILY.frozen_expert_slots
        # The frozen loader registers every slot's scales; a bf16 container holds none.
        if slots[0].scale not in experts._buffers:
            super()._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
            return
        banks = build_frozen_banks(
            experts, slots, self.expert_start, self.expert_end, already_sharded=weights_already_sharded
        )
        self._frozen_formats = {name: bank.quant_format for name, bank in banks.items()}
        for name, bank in banks.items():
            # Not persistent: a bank reloads from the release, and no checkpoint of this layer may carry it.
            for part, tensor in zip(_FROZEN_PARTS, (bank.data, bank.scales, bank.global_scale), strict=True):
                if tensor is not None:
                    self.register_buffer(f"{name}{part}", tensor, persistent=False)

    @property
    def has_frozen_banks(self) -> bool:
        return bool(getattr(self, "_frozen_formats", None))

    def build_frozen_bank(self, name: str) -> FrozenExpertBank:
        """The bank over this layer's current buffers, so a device move is seen."""
        data, scales, global_scale = (getattr(self, f"{name}{part}", None) for part in _FROZEN_PARTS)
        return FrozenExpertBank(self._frozen_formats[name], data, scales, global_scale)

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        return tuple(self.build_frozen_bank(name) for name in getattr(self, "_frozen_formats", ()))

    def frozen_bank_weight_count(self) -> int:
        return sum(bank.num_experts * bank.out_features * bank.in_features for bank in self.frozen_expert_banks())

    def start_gather_expert_state_dict(self, **kwargs):
        if self.has_frozen_banks:
            raise ValueError(
                f"{type(self).__name__} holds frozen quantized expert banks, which no gather, merged save or weight "
                f"sync exports. Save the adapters, or train from a bf16 checkpoint without frozen_quantized_experts."
            )
        return super().start_gather_expert_state_dict(**kwargs)

    @property
    def _stores_fused_glu(self) -> bool:
        return self.has_frozen_banks or super()._stores_fused_glu

    def _expert_intermediate_width(self) -> int:
        if not self.has_frozen_banks:
            return super()._expert_intermediate_width()
        return self.build_frozen_bank("down_proj").in_features

    _sm100_fp8_warmed_keys: set[tuple[int, int, int, int, torch.dtype, torch.device]] = set()

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """Warm the SM100 FP8 PSUM frozen path (instead of BF16 grouped_mm) when FP8 banks replaced BF16 storage."""
        w1_fp8 = getattr(self, "_sm100_fp8_w1", None)
        w2_fp8 = getattr(self, "_sm100_fp8_w2", None)
        if w1_fp8 is not None and w2_fp8 is not None:
            key = (self.experts_per_rank, hidden, self._expert_intermediate_width(), self.top_k, dtype, device)
            if (
                key not in EPInkling2MoELayer._sm100_fp8_warmed_keys
                and not torch.cuda.is_current_stream_capturing()
                and isinstance(self._fused_glu_mul, GluCombine)
            ):
                EPInkling2MoELayer._sm100_fp8_warmed_keys.add(key)
                tokens = torch.zeros((self.top_k, hidden), device=device, dtype=dtype, requires_grad=True)
                experts = (
                    torch.arange(self.top_k * self.top_k, device=device, dtype=torch.long) % self.experts_per_rank
                ).view(self.top_k, self.top_k)
                weights = torch.full(
                    (self.top_k, self.top_k), 1.0 / self.top_k, device=device, dtype=torch.float32, requires_grad=True
                )
                out = sm100_frozen_moe_forward(
                    tokens,
                    experts,
                    weights,
                    self.gate_up_proj,
                    self.down_proj,
                    self._fused_glu_mul,
                    self.experts_per_rank,
                    dtype,
                    w1_fp8=w1_fp8,
                    w2_fp8=w2_fp8,
                )
                torch.autograd.grad(out.sum(), (tokens, weights), allow_unused=True)
            return
        super()._warm_expert_gemm(device, dtype, hidden)

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if (
            recv_counts is None
            and not self.has_frozen_banks
            and self._stores_fused_glu
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and (self._lowp is None or not self._lowp.enabled)
            and isinstance(self._fused_glu_mul, GluCombine)
            and supports_sm100_frozen_moe(tokens.to(output_dtype), self.gate_up_proj, self.down_proj)
        ):
            return sm100_frozen_moe_forward(
                tokens,
                experts,
                weights,
                self.gate_up_proj,
                self.down_proj,
                self._fused_glu_mul,
                self.experts_per_rank,
                output_dtype,
                recv_counts=recv_counts,
                w1_fp8=getattr(self, "_sm100_fp8_w1", None),
                w2_fp8=getattr(self, "_sm100_fp8_w2", None),
            )
        restore_sm100_frozen_bf16_weights(self)
        return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.has_frozen_banks:
            restore_sm100_frozen_bf16_weights(self)
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return frozen_bank_grouped_mm(x.to(out_dtype), self.build_frozen_bank(weight_attr), offs=offs)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        if not self.has_frozen_banks:
            restore_sm100_frozen_bf16_weights(self)
            return super()._expert_base_proj_single(idx, x, weight_attr)
        with torch.no_grad():
            weight = self.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0]
        return x @ weight.to(x.dtype).t()

    def _expert_lora_targets(self) -> Iterator[ExpertLoraTarget]:
        """A bank's adapters take its matmul-convention ``[E, K, N]`` shape in bf16, in the family's root order so the
        adapter inits draw the RNG as the bf16 path does."""
        if not self.has_frozen_banks:
            yield from super()._expert_lora_targets()
            return
        for name in (root for root in self.FAMILY.expert_weight_roots if root in self._frozen_formats):
            bank = self.build_frozen_bank(name)
            yield ExpertLoraTarget(
                name, (bank.num_experts, bank.in_features, bank.out_features), torch.bfloat16, bank.data.device
            )


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
