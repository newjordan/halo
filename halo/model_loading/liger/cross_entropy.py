"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.softcap_flce import align64_softcap_flce_sum, supports_align64_softcap_flce
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


# Transient logits cap per chunk (~1.6 GiB) so large-vocab heads do not fragment into dozens of tiny chunks.
_FLCE_TARGET_CHUNK_BYTES = 1600 * 1024 * 1024


def _optimal_flce_chunk_mem_const(num_rows: int, vocab_size: int, hidden_size: int, elem_bytes: int) -> int:
    if num_rows <= 0 or vocab_size <= 0 or hidden_size <= 0:
        return 1
    max_chunk_rows = max(256, _FLCE_TARGET_CHUNK_BYTES // max(1, vocab_size * max(1, elem_bytes)))
    target_chunks = max(1, (num_rows + max_chunk_rows - 1) // max_chunk_rows)
    return max(1, (vocab_size + target_chunks * hidden_size - 1) // (target_chunks * hidden_size))


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
    return_predicted_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    if supports_align64_softcap_flce(fused_hidden, head.weight, head.bias, transform.vocab_size):
        weight_full = head.weight.detach() if frozen_head else head.weight
        return align64_softcap_flce_sum(
            fused_hidden,
            weight_full,
            targets,
            valid_vocab=transform.vocab_size,
            softcap=transform.softcap,
            ignore_index=LABEL_IGNORE_INDEX,
            return_predicted_tokens=return_predicted_tokens,
        )
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    chunk_mem_const = _optimal_flce_chunk_mem_const(
        fused_hidden.shape[0], weight.shape[0], weight.shape[1], fused_hidden.element_size()
    )
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=chunk_mem_const,
    )
    return result.loss, result.predicted_tokens


def _require_fused_head(model: nn.Module, head: object, transform: HeadTransform | None = None) -> nn.Linear:
    """``head`` as a plain ``nn.Linear`` the fused kernel can reproduce, else :class:`FusedHeadLossUnavailable`."""
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(model).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if isinstance(model, nn.Module) and any(getattr(module, "base_layer", None) is head for module in model.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(model).__name__}'s output embedding, whose delta the kernel would drop"
        )
    if transform is not None and transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(model).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return head


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits:
        _require_fused_head(model, model.lm_head, transform)
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _precompute_supervised_targets(
    transform: HeadTransform,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    logits_to_keep: int | torch.Tensor,
    skip_logits: bool,
    has_multimodal: bool,
    kwargs: dict,
) -> tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Compute ``(target_shape, flat_targets, valid, valid_count, valid_idx)`` before queueing the backbone forward so
    ``torch.nonzero(valid)`` never synchronizes the CUDA stream between forward and backward."""
    if not skip_logits or has_multimodal or torch.compiler.is_compiling():
        return None
    if transform.softcap is None and transform.vocab_size is None:
        return None
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return None
    if kwargs.get("use_token_scaling") or kwargs.get("ignore_index", LABEL_IGNORE_INDEX) != LABEL_IGNORE_INDEX:
        return None
    src = shift_labels if shift_labels is not None else labels
    if not isinstance(src, torch.Tensor) or not src.is_cuda:
        return None
    shifted_targets = (labels[..., 1:] if shift_labels is None else shift_labels).contiguous()
    flat_targets = shifted_targets.reshape(-1).to(device=shifted_targets.device, dtype=torch.long)
    valid = flat_targets != LABEL_IGNORE_INDEX
    valid_count = valid.sum()
    # A graph cannot capture a data-dependent allocation. The CE kernel masks ignored rows itself.
    compact = flat_targets.numel() > 0 and not torch.cuda.is_current_stream_capturing()
    valid_idx = torch.nonzero(valid, as_tuple=True)[0] if compact else None
    return shifted_targets.shape, flat_targets, valid, valid_count, valid_idx


def _fused_transformed_causal_lm_loss(
    head: nn.Linear,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    kwargs: dict,
    *,
    precomputed_targets: tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal LM loss and optional token accuracy via :func:`fused_head_ce_sum`, for heads with a softcap or
    vocabulary cut."""
    if kwargs.get("use_token_scaling"):
        raise ValueError(
            "Liger fused_linear_cross_entropy with softcap or vocabulary truncation does not support "
            "use_token_scaling. Set fused_linear_cross_entropy: false in liger_kernel_config."
        )
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    if ignore_index != LABEL_IGNORE_INDEX:
        raise ValueError(
            f"Liger fused_linear_cross_entropy with softcap or vocabulary truncation supports "
            f"ignore_index={LABEL_IGNORE_INDEX} only, got {ignore_index}. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    shifted_hidden = (hidden_states[..., :-1, :] if shift_labels is None else hidden_states).contiguous()
    flat_hidden = shifted_hidden.reshape(-1, shifted_hidden.shape[-1])
    if (
        precomputed_targets is not None
        and shifted_hidden.shape[:-1] == precomputed_targets[0]
        and precomputed_targets[1].device == shifted_hidden.device
    ):
        _, flat_targets, valid, valid_count, pre_valid_idx = precomputed_targets
    else:
        shifted_targets = (labels[..., 1:] if shift_labels is None else shift_labels).contiguous()
        flat_targets = shifted_targets.reshape(-1).to(device=shifted_hidden.device, dtype=torch.long)
        valid = flat_targets != LABEL_IGNORE_INDEX
        valid_count = valid.sum()
        pre_valid_idx = None

    want_accuracy = bool(kwargs.get("return_token_accuracy", False))
    # Compact to supervised rows on CUDA so masked prompt tokens skip the vocab GEMM and CE kernel entirely.
    if flat_targets.numel() == 0:
        loss_sum = head(flat_hidden).sum().float() * 0.0
        predicted = flat_targets.new_empty((0,))
        score_targets = flat_targets
        score_valid = valid
    elif flat_hidden.is_cuda and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing():
        valid_idx = pre_valid_idx if pre_valid_idx is not None else torch.nonzero(valid, as_tuple=True)[0]
        if valid_idx.numel() == 0:
            loss_sum = head(flat_hidden[:0]).sum().float() * 0.0
            predicted = flat_targets.new_empty((0,))
            score_targets = flat_targets[:0]
            score_valid = valid[:0]
        elif valid_idx.numel() < flat_targets.numel():
            score_targets = flat_targets.index_select(0, valid_idx)
            loss_sum, predicted = fused_head_ce_sum(
                head,
                transform,
                flat_hidden.index_select(0, valid_idx),
                score_targets,
                return_predicted_tokens=want_accuracy,
            )
            score_valid = torch.ones_like(score_targets, dtype=torch.bool)
        else:
            loss_sum, predicted = fused_head_ce_sum(
                head, transform, flat_hidden, flat_targets, return_predicted_tokens=want_accuracy
            )
            score_targets = flat_targets
            score_valid = valid
    else:
        loss_sum, predicted = fused_head_ce_sum(
            head, transform, flat_hidden, flat_targets, return_predicted_tokens=want_accuracy
        )
        score_targets = flat_targets
        score_valid = valid

    num_items_in_batch = kwargs.get("num_items_in_batch")
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype).clamp(min=1)
            if isinstance(num_items_in_batch, torch.Tensor)
            else max(num_items_in_batch, 1)
        )
        loss = loss_sum / denom
    else:
        # Clamp rather than branching on valid_count > 0: reading a 0-dim CUDA tensor syncs the step.
        loss = loss_sum / valid_count.to(loss_sum.dtype).clamp(min=1)

    token_accuracy = (
        ((predicted == score_targets) & score_valid).sum().float() / valid_count.clamp(min=1).float()
        if kwargs.get("return_token_accuracy", False)
        else None
    )
    return loss, token_accuracy


def _fused_causal_lm_loss(
    model: nn.Module,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    *,
    precomputed_targets: tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, applying ``transform``."""
    head = _require_fused_head(model, model.lm_head, transform)
    if transform.softcap is not None or transform.vocab_size is not None:
        return _fused_transformed_causal_lm_loss(
            head,
            transform,
            hidden_states,
            labels,
            shift_labels,
            kwargs,
            precomputed_targets=precomputed_targets,
        )
    if head.bias is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut routes
    through :func:`fused_head_ce_sum`. ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would
    add that term to the objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own
    head does. The backbone takes and returns the cache under the name its forward declares, since remote code keeps the
    legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        has_multimodal = (
            kwargs.get("pixel_values") is not None
            or kwargs.get("pixel_values_videos") is not None
            or kwargs.get("input_features") is not None
        )
        precomputed_targets = _precompute_supervised_targets(
            transform,
            labels,
            shift_labels,
            logits_to_keep=logits_to_keep,
            skip_logits=skip_logits,
            has_multimodal=has_multimodal,
            kwargs=kwargs,
        )

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self,
                transform,
                kept_hidden_states,
                labels,
                shift_labels,
                kwargs,
                precomputed_targets=precomputed_targets,
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = _require_fused_head(base, base.get_output_embeddings())
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    return functools.partial(fused_head_ce_sum, _require_fused_head(base, head, transform), transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
