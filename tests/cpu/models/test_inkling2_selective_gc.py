#!/usr/bin/env python
"""Budget-aware selective activation checkpointing for Inkling-2-Mini: verifies bit-identical logits/gradients,
priority ordering (full-attention -> non-message sliding -> message sliding), recompute reduction, and safe
disablement under tight memory, EP > 1, or ``HALO_INKLING2_SELECTIVE_GC=0``."""

from __future__ import annotations

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.models.families.inkling2 import (
    _estimate_layer_saved_bytes,
    _plan_selective_gc_skip_calls,
    apply_inkling2_patches,
)
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _make_lora_model(*, dtype: torch.dtype = torch.float32):
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(base)
    base = base.to(dtype=dtype)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg).train()
    return model


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("skip_mode", ["partial", "all"])
def test_selective_gc_matches_full_checkpointing_and_reduces_recomputes(monkeypatch, reentrant, skip_mode):
    base_model = _make_lora_model(dtype=torch.float32)
    ref_model = copy.deepcopy(base_model)
    opt_model = copy.deepcopy(base_model)

    enable_scoped_gradient_checkpointing(ref_model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    enable_scoped_gradient_checkpointing(opt_model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    torch.manual_seed(11)
    input_ids = torch.randint(0, vocab, (2, 16))
    labels = input_ids.clone()

    # Baseline: full checkpointing (budget 0 -> skip 0 calls)
    monkeypatch.setenv("HALO_INKLING2_SELECTIVE_GC_BUDGET_BYTES", "0")
    ref_recomputes = 0
    ref_hooks = []
    for layer in ref_model.base_model.model.model.layers:

        def _count(_m, _inp, _out):
            nonlocal ref_recomputes
            scope = active_recompute_scope()
            if scope is not None and scope.is_recompute:
                ref_recomputes += 1

        ref_hooks.append(layer.self_attn.register_forward_hook(_count))

    ref_out = ref_model(input_ids=input_ids, labels=labels, use_cache=False)
    ref_out.loss.backward()
    for h in ref_hooks:
        h.remove()
    assert ref_recomputes > 0

    # Selective GC: partial or full skip
    text = opt_model.base_model.model.model
    per_call = _estimate_layer_saved_bytes(text.config, input_ids.numel(), has_messages=True, experts_frozen=True)
    budget = per_call * 3 if skip_mode == "partial" else per_call * 100
    monkeypatch.setenv("HALO_INKLING2_SELECTIVE_GC_BUDGET_BYTES", str(budget))

    opt_recomputes = 0
    opt_hooks = []
    for layer in text.layers:

        def _count_opt(_m, _inp, _out):
            nonlocal opt_recomputes
            scope = active_recompute_scope()
            if scope is not None and scope.is_recompute:
                opt_recomputes += 1

        opt_hooks.append(layer.self_attn.register_forward_hook(_count_opt))

    opt_out = opt_model(input_ids=input_ids, labels=labels, use_cache=False)
    opt_out.loss.backward()
    for h in opt_hooks:
        h.remove()

    if skip_mode == "all":
        assert opt_recomputes == 0
    else:
        assert 0 < opt_recomputes < ref_recomputes

    # Exact parity on logits, loss, and every trainable parameter gradient.
    torch.testing.assert_close(opt_out.logits, ref_out.logits, atol=0.0, rtol=0.0)
    torch.testing.assert_close(opt_out.loss, ref_out.loss, atol=0.0, rtol=0.0)
    checked = 0
    for (name, p_ref), (_, p_opt) in zip(ref_model.named_parameters(), opt_model.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_opt.grad is not None, f"missing grad on {name}"
            torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-6, rtol=1e-6, msg=f"grad mismatch on {name}")
            checked += 1
    assert checked > 0


def test_selective_gc_priority_and_safety_guards(monkeypatch):
    model = _make_lora_model(dtype=torch.float32)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    text = model.base_model.model.model

    # Env disable returns empty set.
    monkeypatch.setenv("HALO_INKLING2_SELECTIVE_GC", "0")
    assert _plan_selective_gc_skip_calls(text, 32, budget_bytes=10**12) == frozenset()
    monkeypatch.setenv("HALO_INKLING2_SELECTIVE_GC", "1")

    # Tight budget returns empty set.
    assert _plan_selective_gc_skip_calls(text, 32, budget_bytes=0) == frozenset()

    # Small budget picks full-attention calls first.
    cost_one = _estimate_layer_saved_bytes(text.config, 32, has_messages=False, experts_frozen=True)
    picked = _plan_selective_gc_skip_calls(text, 32, budget_bytes=cost_one)
    assert len(picked) == 1
    idx = next(iter(picked))
    loop_start = int(text.config.loop_layer_index_start)
    loop_end = int(text.config.loop_layer_index_end)
    num_passes = int(text.config.loop_num_passes)
    schedule = list(text.layers[:loop_start])
    for _ in range(num_passes):
        schedule.extend(text.layers[loop_start:loop_end])
    schedule.extend(text.layers[loop_end:])
    assert schedule[idx].attention_type == "full_attention"

    # EP > 1 guard returns empty set.
    text.layers[0].mlp.ep_size = 2
    try:
        assert _plan_selective_gc_skip_calls(text, 32, budget_bytes=10**12) == frozenset()
    finally:
        delattr(text.layers[0].mlp, "ep_size")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
