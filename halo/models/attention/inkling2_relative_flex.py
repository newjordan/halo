"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per forward. A KV-cache
decode step runs the eager attention."""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose
from halo.kernels.message_gate import warm_message_gate_kernels
from halo.models.attention.inkling2_fa4_sm100 import (
    CompactRelativeBias,
    inkling2_fa4_attention,
    supports_inkling2_fa4,
)

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"
SINGLE_DOCUMENT_VERSION_ATTR = "_inkling2_single_document_version"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_MASK_LAYOUT_ATTR = "_inkling2_relative_flex_mask_layout"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every sequence spans more than one tile; shorter rows pad to this length.
_MIN_ROW_LENGTH = _TILE + 1
# Bounded LRU for pure causal/sliding broadcast block masks reused across steps.
_MAX_CAUSAL_MASK_CACHE = 32

# Separate compiled graphs keep Dynamo's size-1 guards isolated across batch/mask regimes (B=1, uniform B>=2 with
# broadcast B_mask=1, and per-row masked B>=2 with B_mask=B) without hitting cache_size_limit.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
_compiled_flex_batched = torch.compile(flex_attention, dynamic=True)
_compiled_flex_batched_masked = torch.compile(flex_attention, dynamic=True)
# Fallback for non-contiguous padding masks: fuses the mask function into the block reduction.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)
_causal_block_mask_cache: OrderedDict[tuple[int | None, int, torch.device], BlockMask] = OrderedDict()


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


class _MaskLayout(NamedTuple):
    """Per-forward summary of ``position_ids`` and ``padding_mask`` so sliding and full layers share one host sync."""

    doc_start: torch.Tensor | None
    index: torch.Tensor
    no_restart: bool
    uniform_pos: bool
    all_valid: bool
    contiguous: bool
    uniform_pad: bool
    valid_lo: torch.Tensor | None
    valid_hi: torch.Tensor | None
    valid_bool: torch.Tensor | None


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def _inspect_mask_layout(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    batch: int,
    length: int,
    versions: tuple[int | None, int | None],
) -> _MaskLayout:
    """Summarize ``position_ids`` and ``padding_mask`` in a single host sync, cached on ``position_ids``."""
    cached = getattr(position_ids, _MASK_LAYOUT_ATTR, None)
    if cached is not None and cached[0] is padding_mask and cached[1] == (batch, length, versions):
        return cached[2]

    with torch.no_grad():
        device = position_ids.device
        flags: list[torch.Tensor] = [~(position_ids[:, 1:] == 0).any()]
        has_multi_pos = batch > 1 and position_ids.shape[0] > 1
        if has_multi_pos:
            zeros = position_ids == 0
            flags.append((zeros == zeros[:1]).all())

        valid_bool: torch.Tensor | None = None
        count: torch.Tensor | None = None
        first_valid: torch.Tensor | None = None
        has_multi_pad = False
        if padding_mask is not None:
            valid_bool = padding_mask.bool()
            has_multi_pad = batch > 1 and valid_bool.shape[0] > 1
            flags.append(valid_bool.all())
            count = valid_bool.sum(dim=-1, dtype=torch.int32)
            first_valid = valid_bool.to(torch.uint8).argmax(dim=-1).to(torch.int32)
            runs = valid_bool[:, 0].to(torch.int32) + (valid_bool[:, 1:] & ~valid_bool[:, :-1]).sum(
                dim=-1, dtype=torch.int32
            )
            flags.append((runs <= 1).all())
            if has_multi_pad:
                flags.append((valid_bool == valid_bool[:1]).all())

        synced = torch.stack(flags).tolist()

        idx = 0
        no_restart = bool(synced[idx])
        idx += 1
        uniform_pos = True if not has_multi_pos else bool(synced[idx])
        if has_multi_pos:
            idx += 1
        if padding_mask is None:
            all_valid, contiguous, uniform_pad = True, True, True
            valid_lo = valid_hi = None
        else:
            all_valid = bool(synced[idx])
            contiguous = bool(synced[idx + 1])
            idx += 2
            uniform_pad = True if not has_multi_pad else bool(synced[idx])
            if contiguous and not all_valid:
                assert count is not None and first_valid is not None
                empty = count == 0
                valid_lo = torch.where(empty, length, first_valid)
                valid_hi = torch.where(empty, -1, first_valid + count - 1)
            else:
                valid_lo = valid_hi = None

        index = torch.arange(length, device=device, dtype=torch.int32)
        doc_start: torch.Tensor | None = None
        if not no_restart:
            pos_rows = position_ids[:1] if uniform_pos else position_ids
            doc_start = torch.where(pos_rows == 0, index, 0).cummax(dim=-1).values

    layout = _MaskLayout(
        doc_start=doc_start,
        index=index,
        no_restart=no_restart,
        uniform_pos=uniform_pos,
        all_valid=all_valid,
        contiguous=contiguous,
        uniform_pad=uniform_pad,
        valid_lo=valid_lo,
        valid_hi=valid_hi,
        valid_bool=valid_bool,
    )
    setattr(position_ids, _MASK_LAYOUT_ATTR, (padding_mask, (batch, length, versions), layout))
    return layout


def _interval_block_mask(first: torch.Tensor, last: torch.Tensor, padded_len: int) -> BlockMask:
    """Analytical ``BlockMask`` in ``O((L/128)^2)`` over contiguous per-query key intervals ``[first, last]``
    (int32 ``[B_mask, padded_len]``)."""
    mask_batch = first.shape[0]
    first, last = first.to(torch.int32), last.to(torch.int32)
    q_pad = padded_len + _pad_to_tile(padded_len)
    tile_pad = q_pad - padded_len
    if tile_pad:
        first = torch.nn.functional.pad(first, (0, tile_pad), value=q_pad)
        last = torch.nn.functional.pad(last, (0, tile_pad), value=-1)
    else:
        first = first.contiguous()
        last = last.contiguous()
    tile_first = first.view(mask_batch, -1, _TILE)
    tile_last = last.view(mask_batch, -1, _TILE)
    starts = torch.arange(0, q_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + (_TILE - 1)
    full = (tile_first.amax(dim=-1, keepdim=True) <= starts) & (tile_last.amin(dim=-1, keepdim=True) >= ends)
    reached = (tile_first.amin(dim=-1, keepdim=True) <= ends) & (tile_last.amax(dim=-1, keepdim=True) >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[:, None], indices[:, None]

    if mask_batch == 1:
        row_first, row_last = first.squeeze(0), last.squeeze(0)

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx >= row_first[q_idx]) & (kv_idx <= row_last[q_idx])
    else:

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx >= first[b, q_idx]) & (kv_idx <= last[b, q_idx])

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return BlockMask.from_kv_blocks(
            *blocks(partial),
            *blocks(full),
            BLOCK_SIZE=_TILE,
            mask_mod=mask_mod,
            seq_lengths=(padded_len, padded_len),
        )


def _fallback_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """Compiled ``BlockMask`` for non-contiguous padding masks. ``first`` and ``valid`` are int32 ``[B_mask, seq]``:
    a bool tensor captured in ``mask_mod`` rounds the fp32 kernel's products to ~1e-3 over several tiles."""
    mask_batch, length = first.shape
    first, valid = first.contiguous(), valid.contiguous()
    if mask_batch == 1:
        row_first, row_valid = first.squeeze(0), valid.squeeze(0)

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (kv_idx >= row_first[q_idx]) & (row_valid[kv_idx] > 0)
    else:

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=mask_batch, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _causal_block_mask(window: int | None, length: int, device: torch.device) -> BlockMask:
    """Broadcast ``B=1`` analytical mask for pure causal or sliding-window batches, cached across steps."""
    cache_key = (window, length, device)
    cached = _causal_block_mask_cache.get(cache_key)
    if cached is not None:
        _causal_block_mask_cache.move_to_end(cache_key)
        return cached
    padded_len = max(length, _MIN_ROW_LENGTH)
    index = torch.arange(length, device=device, dtype=torch.int32)
    first = torch.zeros(1, length, device=device, dtype=torch.int32)
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    last = index.unsqueeze(0)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=device, dtype=torch.int32).unsqueeze(0)
        first = torch.cat([first, tail], dim=-1)
        last = torch.cat([last, tail], dim=-1)
    block_mask = _interval_block_mask(first, last, padded_len)
    _causal_block_mask_cache[cache_key] = block_mask
    if len(_causal_block_mask_cache) > _MAX_CAUSAL_MASK_CACHE:
        _causal_block_mask_cache.popitem(last=False)
    return block_mask


def _block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """One ``BlockMask`` over ``max(length, _MIN_ROW_LENGTH)`` tokens (``B=1`` broadcast when all rows agree,
    ``B=batch`` otherwise); padding tokens past ``length`` reach themselves alone."""
    version = None if position_ids.is_inference() else position_ids._version
    if (
        padding_mask is None
        and version is not None
        and version == getattr(position_ids, SINGLE_DOCUMENT_VERSION_ATTR, None)
    ):
        return _causal_block_mask(window, length, position_ids.device)
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    versions = (version, None if padding_mask is None or padding_mask.is_inference() else padding_mask._version)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask and entry[1] == versions:
        return entry[2]

    with torch.no_grad():
        layout = _inspect_mask_layout(position_ids, padding_mask, batch, length, versions)
        if layout.no_restart and layout.all_valid:
            block_mask = _causal_block_mask(window, length, position_ids.device)
        else:
            padded_len = max(length, _MIN_ROW_LENGTH)
            q_pad = padded_len + _pad_to_tile(padded_len)
            mask_batch = 1 if (batch == 1 or (layout.uniform_pos and layout.uniform_pad)) else batch
            if layout.doc_start is None:
                first = torch.zeros(mask_batch, length, device=position_ids.device, dtype=torch.int32)
            elif layout.doc_start.shape[0] == mask_batch:
                first = layout.doc_start
            else:
                first = layout.doc_start.expand(mask_batch, -1)
            if window is not None:
                first = torch.maximum(first, layout.index - (window - 1))
            if layout.contiguous:
                last = layout.index.unsqueeze(0).expand(mask_batch, -1)
                if not layout.all_valid:
                    assert layout.valid_lo is not None and layout.valid_hi is not None
                    row_lo = layout.valid_lo[:mask_batch, None]
                    row_hi = layout.valid_hi[:mask_batch, None]
                    first = torch.maximum(first, row_lo)
                    last = torch.minimum(last, row_hi)
                    empty = first > last
                    first = torch.where(empty, q_pad, first)
                    last = torch.where(empty, -1, last)
                if length < _MIN_ROW_LENGTH:
                    tail = (
                        torch.arange(length, _MIN_ROW_LENGTH, device=position_ids.device, dtype=torch.int32)
                        .unsqueeze(0)
                        .expand(mask_batch, -1)
                    )
                    first = torch.cat([first, tail], dim=-1)
                    last = torch.cat([last, tail], dim=-1)
                block_mask = _interval_block_mask(first, last, padded_len)
            else:
                assert layout.valid_bool is not None
                valid = layout.valid_bool
                valid = valid.expand(mask_batch, -1) if valid.shape[0] == 1 and mask_batch > 1 else valid[:mask_batch]
                valid = valid.to(torch.int32)
                if length < _MIN_ROW_LENGTH:
                    tail = (
                        torch.arange(length, _MIN_ROW_LENGTH, device=position_ids.device, dtype=torch.int32)
                        .unsqueeze(0)
                        .expand(mask_batch, -1)
                    )
                    first = torch.cat([first, tail], dim=-1)
                    valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
                block_mask = _fallback_block_mask(first, valid)

    cache[key] = (padding_mask, versions, block_mask)
    return block_mask


def _flex_kernel(batch: int, mask_batch: int):
    if batch == 1:
        return _compiled_flex
    return _compiled_flex_batched if mask_batch == 1 else _compiled_flex_batched_masked


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | CompactRelativeBias | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    if isinstance(position_bias, CompactRelativeBias):
        rel_bhsd, proj = position_bias
        extent = proj.shape[-1]
        if rel_bhsd.shape[:3] != (batch, query.shape[1], length):
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} reads compact [batch, heads, q_len, d_rel] factorized relative states, "
                f"got {tuple(rel_bhsd.shape)}."
            )
    else:
        extent = position_bias.shape[-1]
        if position_bias.shape != (batch, query.shape[1], length, extent):
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
                f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
            )
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    certified_single_doc = False
    if attention_mask is None:
        if position_ids is None or (
            position_ids.ndim == 2
            and position_ids.shape[1] == length
            and not position_ids.is_inference()
            and getattr(position_ids, SINGLE_DOCUMENT_VERSION_ATTR, None) == position_ids._version
        ):
            certified_single_doc = True
        elif position_ids.ndim == 2 and position_ids.shape[1] == length:
            versions = (None if position_ids.is_inference() else position_ids._version, None)
            layout = _inspect_mask_layout(position_ids, None, batch, length, versions)
            if layout.no_restart and layout.all_valid:
                certified_single_doc = True
                if not position_ids.is_inference():
                    setattr(position_ids, SINGLE_DOCUMENT_VERSION_ATTR, position_ids._version)
    elif position_ids is None or (position_ids.ndim == 2 and position_ids.shape[1] == length):
        pos_check = (
            position_ids if position_ids is not None else torch.arange(length, device=query.device).unsqueeze(0)
        )
        versions = (
            None if pos_check.is_inference() else pos_check._version,
            None if attention_mask.is_inference() else attention_mask._version,
        )
        layout = _inspect_mask_layout(pos_check, attention_mask, batch, length, versions)
        if layout.no_restart and layout.all_valid:
            certified_single_doc = True
    if supports_inkling2_fa4(query, key, value, position_bias, single_document=certified_single_doc):
        return (
            inkling2_fa4_attention(
                query,
                key,
                value,
                position_bias,
                sinks,
                scaling=scaling,
                sliding_window=sliding_window,
            ),
            None,
        )
    if isinstance(position_bias, CompactRelativeBias):
        position_bias = position_bias.rel_bhsd @ position_bias.proj
    if position_ids is None and attention_mask is None:
        block_mask = _causal_block_mask(sliding_window, length, query.device)
    else:
        if position_ids is None:
            position_ids = torch.arange(length, device=query.device).unsqueeze(0)
        block_mask = _block_mask(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        if not position_bias.transpose(1, 2).is_contiguous():
            position_bias = position_bias.transpose(1, 2).contiguous().transpose(1, 2)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    compiled = _flex_kernel(batch, block_mask.kv_num_blocks.shape[0])
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out, aux = compiled(
            query,
            key,
            value,
            score_mod=_relative_score_mod(position_bias),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=key.shape[1] != query.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
        )
    out = out[:, :, :length]
    lse = aux.lse[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    if out.dtype == query.dtype:
        return fused_attention_sink_scale_transpose(out, lse, sinks), None
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_message_gates(model: torch.nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    """Warm Mini's gate kernels for each projection dtype the run can use. Rank-local."""
    signatures = {
        (gate.down_proj.in_features // 2, gate.norm.eps, weight_dtype)
        for gate in model.modules()
        if isinstance(gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
        and type(gate.norm) is inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm
        for weight_dtype in (gate.down_proj.weight.dtype, dtype)
    }
    for width, eps, weight_dtype in sorted(signatures, key=str):
        warm_message_gate_kernels(device, width, eps, dtype, weight_dtype)


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs per attention signature (single-row, uniform batched, and per-row
    masked batched), and the Mini message gates. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if (device is None and torch.cuda.is_available()) or (device is not None and device.type == "cuda"):
        warm_inkling2_message_gates(model, device or torch.device("cuda", torch.cuda.current_device()), dtype)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        packed_positions = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        sequential_positions = torch.arange(seq, device=device).unsqueeze(0)
        padded_mask = torch.ones(2, seq, device=device, dtype=torch.long)
        padded_mask[1, :7] = 0
        variants = (
            (1, packed_positions, None),
            (2, sequential_positions, None),
            (2, sequential_positions, padded_mask),
        )
        for batch, position_ids, attention_mask in variants:
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(batch, call.heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    attention_mask,
                    call.scaling,
                    # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                    position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=position_ids,
                )
                if records_grad:
                    out.sum().backward()
        if device.type == "cuda":
            with torch.enable_grad():
                x = torch.zeros(1, call.heads, 2, call.head_dim, device=device, dtype=dtype, requires_grad=True)
                lse = torch.zeros(x.shape[:-1], device=device, dtype=torch.float32, requires_grad=True)
                for sink_dtype in dict.fromkeys((dtype, torch.float32)):
                    for train_sinks in (False, True):
                        sinks = torch.zeros(x.shape[:-1], device=device, dtype=sink_dtype, requires_grad=train_sinks)
                        fused_attention_sink_scale_transpose(x, lse, sinks).sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
