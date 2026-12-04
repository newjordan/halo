#!/usr/bin/env python
"""Inkling-2-Mini (``inkling2_loop``): Inkling 2's family with a span of layers looped. Its classes are transformers'
copies of Inkling 2's, so the family's patches are checked to reach them; a looped layer runs once per pass, so the
expert calls, the expert-load counts, the FLOPs and the attention layout are checked to count every pass; and the
axes Inkling 2 refuses are refused for it by name."""

from __future__ import annotations

import gc
import re
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from transformers.core_model_loading import Inkling2LoopMergeMessageQueries

from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.model_flops import _linear_flops_per_token, estimate_rank_flops
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP, frozen_bank_families
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.distributed.tensor_parallel.parallelize_attention import reject_unshardable_tp_model
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.lazy_safetensors.conversion import MergeMessageQueries
from halo.models.attention import inkling2_relative_flex
from halo.models.attention.layout import attention_layout, attention_layout_from_config
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    UPSTREAM_LOOP_GET_RELATIVE_DISTANCE,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    _router_forward,
    apply_inkling2_patches,
)
from halo.models.introspection.loops import layer_passes, parameter_calls
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP, find_moe_family_spec
from halo.models.mtp.spec import require_mtp_head_spec
from tests.common.ep_reference import ep_layers
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
TOP_K = TINY_INKLING2_LOOP_TEXT["num_experts_per_tok"]
EXPECTED_PASSES = tuple(PASSES if START <= index < END else 1 for index in range(DEPTH))
BATCH, SEQ = 1, 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _tiny(passes: int = PASSES, *, composite: bool = False):
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family, overrides={"loop_num_passes": passes})
    excite_messages(model)
    return model.train()


def _input_ids() -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))


def test_the_family_claims_minis_spellings_and_block():
    assert find_moe_family_spec("inkling2_loop") is INKLING2_LOOP
    assert find_moe_family_spec("inkling2_loop_text") is INKLING2_LOOP
    assert MOE_LAYER_MAP["Inkling2LoopSparseMoeBlock"] is EPInkling2LoopMoELayer
    assert INKLING2_LOOP in frozen_bank_families()
    assert INKLING2_LOOP.frozen_expert_slots == INKLING2.frozen_expert_slots
    # No engine run serves Mini's adapters, and a replayed selection would need one per pass.
    assert INKLING2_LOOP.adapter_sync_backends == ()
    assert not INKLING2_LOOP.supports_routing_replay


def test_the_patches_reach_minis_copies():
    assert loop_modeling.Inkling2LoopTopKRouter.forward is _router_forward
    assert loop_modeling.Inkling2LoopBlockAttentionResidual.forward is _block_attention_residual_forward
    assert loop_modeling.Inkling2LoopMessageAttentionResidual.forward is _message_attention_residual_forward
    assert loop_modeling.get_relative_distance is not UPSTREAM_LOOP_GET_RELATIVE_DISTANCE


@pytest.mark.parametrize("embedding_dtype", [torch.bfloat16, torch.float32])
def test_single_rank_finalization_warms_message_gate_dtypes(monkeypatch, embedding_dtype):
    model = _tiny().to(torch.bfloat16)
    model.model.embed_tokens.to(embedding_dtype)
    for gate in model.modules():
        if isinstance(gate, loop_modeling.Inkling2LoopMessageGate):
            gate.down_proj.float()
    monkeypatch.setenv("HALO_FUSED_BLOCK_RESIDUAL", "0")
    monkeypatch.setenv("HALO_FUSED_STATIC_CONV", "0")
    monkeypatch.setenv("HALO_FUSED_INKLING2_ELEMENTWISE", "0")
    monkeypatch.setenv("HALO_FUSED_INKLING2_ROUTER", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with mock.patch.object(inkling2_relative_flex, "warm_message_gate_kernels") as warm:
        monkeypatch.setattr(inkling2_family, "get_global_world_size", lambda: 2)
        finalize_loaded_model(model)
        warm.assert_not_called()
        monkeypatch.setattr(inkling2_family, "get_global_world_size", lambda: 1)
        finalize_loaded_model(model)
    dtypes = [call.args[-2:] for call in warm.call_args_list]
    expected = {(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)}
    if embedding_dtype == torch.float32:
        expected.update(
            {(torch.float32, torch.float32), (torch.float16, torch.float16), (torch.float16, torch.float32)}
        )
    assert set(dtypes) == expected
    assert len(dtypes) == len(expected)


def test_the_message_residual_matches_upstreams_attention():
    """The matmul form against upstream's eager attention over the same block states, every looped layer's queries.
    Both run in fp32 whatever the input, so they agree to fp32 rounding."""
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).double()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=generator, dtype=torch.float64))
    hidden = config.hidden_size
    block_states = torch.randn(2, 5, 3, hidden, generator=generator, dtype=torch.float64)
    partial = torch.randn(2, 5, hidden, generator=generator, dtype=torch.float64)
    for loop_layer in range(END - START):
        upstream = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(module, block_states, partial, loop_layer)
        patched = _message_attention_residual_forward(module, block_states, partial, loop_layer)
        assert patched.shape == (2, 5, 4, hidden)
        torch.testing.assert_close(patched, upstream, rtol=1e-6, atol=1e-6)


def test_message_residual_deduplicates_norm_per_pass_with_exact_gradients_and_no_leak():
    """All looped layers in a pass share one stacked-state concat and RMSNorm, produce exact forward outputs and
    gradients on ``block_states``, ``partial_block_states`` and ``query``, and release the cached tensor once the
    pass or backward completes."""
    num_loop_layers = 4
    config = loop_modeling.Inkling2LoopTextConfig(
        **{**TINY_INKLING2_LOOP_TEXT, "loop_layer_index_end": START + num_loop_layers}
    )
    config._attn_implementation = "eager"
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=generator))
    hidden = config.hidden_size
    base_blocks = torch.randn(2, 5, 3, hidden, generator=generator)
    base_partial = torch.randn(2, 5, hidden, generator=generator)
    probes = [torch.randn(2, 5, 4, hidden, generator=generator) for _ in range(num_loop_layers)]

    # Reference: upstream forward called independently for each looped layer.
    ref_blocks = base_blocks.clone().requires_grad_(True)
    ref_partial = base_partial.clone().requires_grad_(True)
    module.query.grad = None
    ref_outs = [
        UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(module, ref_blocks, ref_partial, idx)
        for idx in range(num_loop_layers)
    ]
    sum((out * probe).sum() for out, probe in zip(ref_outs, probes, strict=True)).backward()
    ref_grads = (ref_blocks.grad.clone(), ref_partial.grad.clone(), module.query.grad.clone())

    # Patched full pass: _norm_stacked_states runs once, gradients match, and weakref dies after backward.
    refs: list[weakref.ReferenceType] = []
    real_norm_stacked = inkling2_family._norm_stacked_states

    def recording_norm_stacked(norm, b, p):
        result = real_norm_stacked(norm, b, p)
        refs.append(weakref.ref(result))
        return result

    blocks = base_blocks.clone().requires_grad_(True)
    partial = base_partial.clone().requires_grad_(True)
    module.query.grad = None
    with mock.patch.object(inkling2_family, "_norm_stacked_states", side_effect=recording_norm_stacked):
        outs = [_message_attention_residual_forward(module, blocks, partial, idx) for idx in range(num_loop_layers)]
    assert len(refs) == 1, f"expected 1 stacked norm for {num_loop_layers} layers, got {len(refs)}"
    for got, want in zip(outs, ref_outs, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    loss = sum((out * probe).sum() for out, probe in zip(outs, probes, strict=True))
    loss.backward()
    for got, want in zip((blocks.grad, partial.grad, module.query.grad), ref_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    del outs, loss
    gc.collect()
    assert refs[0]() is None, "cached stacked_normed tensor leaked after backward"

    # Partial pass (stops before last looped layer): backward hook still evicts the cache cleanly.
    refs.clear()
    blocks_p = base_blocks.clone().requires_grad_(True)
    partial_p = base_partial.clone().requires_grad_(True)
    module.query.grad = None
    with mock.patch.object(inkling2_family, "_norm_stacked_states", side_effect=recording_norm_stacked):
        part_outs = [_message_attention_residual_forward(module, blocks_p, partial_p, idx) for idx in range(2)]
    assert len(refs) == 1
    loss = (part_outs[0] + part_outs[1]).sum()
    loss.backward()
    del part_outs, loss
    gc.collect()
    assert refs[0]() is None, "partial-pass cached stacked_normed tensor leaked after backward"

    # no_grad pass: deduplicates once and frees on input release even if stopped early.
    refs.clear()
    ng_blocks = base_blocks.clone()
    ng_partial = base_partial.clone()
    with (
        torch.no_grad(),
        mock.patch.object(inkling2_family, "_norm_stacked_states", side_effect=recording_norm_stacked),
    ):
        _message_attention_residual_forward(module, ng_blocks, ng_partial, 0)
        _message_attention_residual_forward(module, ng_blocks, ng_partial, 1)
    assert len(refs) == 1
    del ng_blocks, ng_partial
    gc.collect()
    assert refs[0]() is None, "no_grad cached stacked_normed tensor leaked after inputs were freed"


def test_a_looped_model_forward_norms_message_states_once_per_later_pass():
    """With ``PASSES == 3``, ``message_input`` runs on passes 2 and 3, so its stacked-state norm runs ``PASSES - 1``
    times rather than ``(PASSES - 1) * (END - START)``."""
    model = _tiny()
    message_norm = model.model.message_input.norm
    real_norm_stacked = inkling2_family._norm_stacked_states
    message_norm_calls = 0

    def counting(norm, b, p):
        nonlocal message_norm_calls
        if norm is message_norm:
            message_norm_calls += 1
        return real_norm_stacked(norm, b, p)

    with mock.patch.object(inkling2_family, "_norm_stacked_states", side_effect=counting):
        model(input_ids=_input_ids(), use_cache=False).logits.sum().backward()
    assert message_norm_calls == PASSES - 1


def _count_block_calls(model) -> dict[int, int]:
    calls = dict.fromkeys(range(DEPTH), 0)
    for index, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(lambda *_, index=index: calls.__setitem__(index, calls[index] + 1))
    return calls


@pytest.mark.parametrize("passes", [PASSES, 1])
def test_a_forward_calls_each_looped_block_once_per_pass(passes):
    model = _tiny(passes)
    calls = _count_block_calls(model)
    with torch.no_grad():
        model(input_ids=_input_ids())
    assert tuple(calls.values()) == tuple(passes if START <= i < END else 1 for i in range(DEPTH))


@pytest.mark.parametrize("reentrant", [True, False])
def test_a_checkpointed_backward_recomputes_each_pass_once(reentrant):
    """Each call is its own checkpoint frame, so the backward replays the three calls of a looped layer, once each."""
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    calls = _count_block_calls(model)
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)
    gates = [
        param.grad for name, param in model.named_parameters() if "_message_gate." in name or "message_input." in name
    ]
    assert gates and all(grad is not None and grad.abs().sum() > 0 for grad in gates), "a later pass took no gradient"


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("freeze_queries", [False, True], ids=["trainable_queries", "frozen_queries"])
def test_checkpointed_message_read_matches_outer_read_and_saves_no_message_tensors(
    monkeypatch, reentrant, freeze_queries
):
    """Deferring ``message_input`` into each checkpointed looped layer matches outer message reads on logits, loss and
    every parameter gradient while keeping zero ``[B, S, 4, H]`` fp32 message tensors saved across checkpoint frames."""
    input_ids = _input_ids()

    def run_once(defer: bool):
        monkeypatch.setenv("HALO_CHECKPOINT_MESSAGE_READ", "1" if defer else "0")
        model = _tiny()
        if freeze_queries:
            model.model.message_input.query.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        produced_messages: list[torch.Tensor] = []
        saved_ids: set[int] = set()

        real_compute = inkling2_family._compute_message_residual
        real_outer = inkling2_family._message_attention_residual_forward

        def record_compute(*args, **kwargs):
            out = real_compute(*args, **kwargs)
            produced_messages.append(out)
            return out

        def record_outer(*args, **kwargs):
            out = real_outer(*args, **kwargs)
            if isinstance(out, torch.Tensor):
                produced_messages.append(out)
            return out

        def pack_hook(tensor):
            saved_ids.add(id(tensor))
            return tensor

        with (
            mock.patch.object(inkling2_family, "_compute_message_residual", side_effect=record_compute),
            mock.patch.object(
                loop_modeling.Inkling2LoopMessageAttentionResidual,
                "forward",
                record_outer,
            )
            if not defer
            else mock.MagicMock(),
            torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t),
        ):
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        retained_messages = sum(id(t) in saved_ids for t in produced_messages)
        produced_count = len(produced_messages)
        out.loss.backward()
        grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        return out.logits.detach(), out.loss.detach(), grads, produced_count, retained_messages

    ref_logits, ref_loss, ref_grads, ref_produced, ref_retained = run_once(False)
    got_logits, got_loss, got_grads, got_produced, got_retained = run_once(True)

    expected_calls = (PASSES - 1) * (END - START)
    assert ref_produced == expected_calls and ref_retained == expected_calls
    assert got_produced == expected_calls and got_retained == 0
    assert torch.equal(got_logits, ref_logits)
    assert torch.equal(got_loss, ref_loss)
    assert got_grads.keys() == ref_grads.keys()
    for name in sorted(ref_grads):
        torch.testing.assert_close(got_grads[name], ref_grads[name], rtol=1e-5, atol=1e-6, msg=name)


def test_checkpointed_message_read_falls_back_when_message_input_has_hooks(monkeypatch):
    """A forward hook on ``message_input`` disables deferral cleanly rather than exposing a deferred sentinel."""
    monkeypatch.setenv("HALO_CHECKPOINT_MESSAGE_READ", "1")
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    seen_tensors = []
    handle = model.model.message_input.register_forward_hook(lambda _mod, _inp, out: seen_tensors.append(out))
    try:
        model(input_ids=_input_ids(), labels=_input_ids(), use_cache=False).loss.backward()
    finally:
        handle.remove()
    assert len(seen_tensors) == (PASSES - 1) * (END - START)
    assert all(isinstance(t, torch.Tensor) for t in seen_tensors)


def test_layer_passes_and_parameter_calls():
    model = _tiny(composite=True)
    assert layer_passes(model.config) == EXPECTED_PASSES
    calls = parameter_calls(model)
    named = {name: calls.get(id(param), 1) for name, param in model.named_parameters()}
    text = "model.language_model"
    assert named[f"{text}.layers.{START}.self_attn.q_proj.linear.weight"] == PASSES
    assert named[f"{text}.layers.{START}.mlp.experts.gate_up_proj"] == PASSES
    # The message gates and the message read run in the passes after the first.
    assert named[f"{text}.layers.{START}.q_message_gate.down_proj.weight"] == PASSES - 1
    assert named[f"{text}.message_input.query"] == PASSES - 1
    assert named[f"{text}.layers.0.self_attn.q_proj.linear.weight"] == 1
    assert all(count == 1 for name, count in named.items() if "vision_tower" in name)


def test_the_attention_layout_counts_every_pass():
    model = _tiny()
    looped = attention_layout(model)
    assert len(looped.layers) == sum(EXPECTED_PASSES)
    assert len(attention_layout_from_config(model.config).layers) == sum(EXPECTED_PASSES)
    once = attention_layout(_tiny(1))
    assert len(once.layers) == DEPTH
    assert looped.flops_per_token(SEQ) > once.flops_per_token(SEQ)


def _calls_by_name(name: str) -> int:
    """A parameter's calls per forward, read off its name and the tiny config alone: a looped layer's run once per
    pass, its message gates and the backbone's message read once per later pass."""
    if "message_input." in name:
        return PASSES - 1
    match = re.search(r"\.layers\.(\d+)\.", name)
    if match is None or not START <= int(match.group(1)) < END:
        return 1
    return PASSES - 1 if "_message_gate." in name else PASSES


# The attention projections everywhere and the message gates' projections in the looped layers.
_LORA_TARGETS = r".*(self_attn\.(q_proj|o_proj)\.linear|_message_gate\.(forget_gate_proj|message_gate_proj))"


def _is_expert_by_name(name: str) -> bool:
    """A routed expert's weight, read off its name alone: the sparsity factor scales these."""
    return ".mlp.experts." in name and "shared" not in name


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_the_flops_count_a_parameter_once_per_call(lora):
    """The 6N term over the trainable parameters and the 4N term over the frozen ones, each as many times as it runs:
    the looped layers' three times, their message gates twice, a looped adapter as often as its base."""
    model = _tiny()
    if lora:
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_LORA_TARGETS))
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    named = dict(model.named_parameters())
    expected = sum(
        param.numel() * _calls_by_name(name) * (6.0 if param.requires_grad else 4.0) for name, param in named.items()
    )
    if lora:
        looped_adapters = [name for name in named if "lora_" in name and _calls_by_name(name) > 1]
        assert any("_message_gate." in name for name in looped_adapters), "premise: an adapter runs twice"
        assert any("self_attn." in name for name in looped_adapters), "premise: an adapter runs three times"
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)
    # The parameter counts stay counts: each parameter once.
    assert flops.local_params == sum(param.numel() for param in named.values())


def test_the_active_flops_thin_every_call_of_an_expert_weight():
    """Each call of a routed expert's weight runs only ``top_k`` of the experts, the looped layers' later passes as
    much as their first."""
    model = _tiny()
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    duty = TOP_K / TINY_INKLING2_LOOP_TEXT["n_routed_experts"]
    named = dict(model.named_parameters())
    assert any(_is_expert_by_name(name) and _calls_by_name(name) > 1 for name in named), "premise: a looped expert"
    expected = sum(
        6.0 * param.numel() * _calls_by_name(name) * (duty if _is_expert_by_name(name) else 1.0)
        for name, param in named.items()
    )
    assert flops.active_model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


# Stands in for the weights of one EP layer's frozen quantized banks (Mini at EP >= 2), which no parameter holds.
_BANK_WEIGHTS = 1_000_003


def test_a_frozen_bank_counts_once_per_call(monkeypatch):
    """A frozen bank's weights are buffers, so no parameter count carries their repeats: the 4N term takes each
    layer's bank once per call of that layer."""
    model = _tiny()
    apply_ep_layers(model, single_process_ep_config())
    monkeypatch.setattr(EPInkling2LoopMoELayer, "frozen_bank_weight_count", lambda self: _BANK_WEIGHTS)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    layers = [name for name, module in model.named_modules() if isinstance(module, EPInkling2LoopMoELayer)]
    assert any(_calls_by_name(f"{name}.") > 1 for name in layers), "premise: a looped layer holds a bank"
    expected = sum(6.0 * param.numel() * _calls_by_name(name) for name, param in model.named_parameters())
    expected += sum(4.0 * _BANK_WEIGHTS * _calls_by_name(f"{name}.") for name in layers)
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


def test_a_model_without_parameters_counts_each_call_of_a_layer():
    """The 12·d²·L stand-in a meta model takes counts L as the layer calls, a looped layer once per pass."""
    shell = torch.nn.Module()
    shell.config = _tiny().config
    hidden = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    assert _linear_flops_per_token(shell, 0.0, 0.0) == 6.0 * 12 * hidden * hidden * sum(EXPECTED_PASSES)


def test_an_adapter_on_each_message_gate_projection_takes_a_gradient():
    """The message gate's three projections run through each module's own call, which a PEFT adapter wraps: an adapter
    on any of them trains, where a forward reading the projection's weight directly would skip it. A target list naming
    ``down_proj`` matches the gate's own ``down_proj`` too."""
    projections = {"down_proj", "forget_gate_proj", "message_gate_proj"}
    targets = rf".*_message_gate\.({'|'.join(sorted(projections))})"
    model = get_peft_model(_tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    adapters = {name: param.grad for name, param in model.named_parameters() if "lora_B" in name}
    adapted = {name.split("_message_gate.")[1].split(".")[0] for name in adapters}
    assert adapted == projections, f"premise: adapters on every gate projection, got {sorted(adapted)}"
    untrained = sorted(name for name, grad in adapters.items() if grad is None or not grad.abs().sum() > 0)
    assert not untrained, untrained


def test_the_balancer_records_each_layers_passes():
    """``BalancingBiasCallback`` reads the passes off the EP layers it balances, so its counts record names them as
    the metrics callback's does."""
    model = apply_ep_layers(_tiny(), single_process_ep_config())
    for layer in ep_layers(model):
        assert layer.enable_bias_balancing()
    callback = BalancingBiasCallback()
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    assert callback._layer_passes == list(EXPECTED_PASSES)


@pytest.mark.parametrize("reentrant", [None, True])
def test_the_counts_record_names_each_layers_passes(reentrant):
    """A looped layer's row holds tokens x top_k x its passes, and the record says how many passes; a checkpoint
    recompute adds nothing."""
    model = _tiny()
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert record["passes_per_layer"] == list(EXPECTED_PASSES)
    assert [sum(layer) for layer in record["counts"]] == [BATCH * SEQ * TOP_K * count for count in EXPECTED_PASSES]


def test_a_model_that_loops_nothing_records_no_passes():
    model = _tiny(1)
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert "passes_per_layer" not in record


def test_pp_refuses_mini_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2LoopTextModel is refused for pipeline parallelism"):
        reject_unsupported_pp_structure(model)


def test_cp_refuses_minis_convolutions_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(CPConfigError, match="Inkling2Loop(Dynamic)?ShortConvolution"):
        reject_unsupported_ulysses_model(model, 2)


def test_tp_refuses_minis_attention():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2Loop(Sliding|Full)Attention"):
        reject_unshardable_tp_model(model, 2)


@pytest.mark.parametrize("composite", [False, True])
def test_mtp_refuses_mini_by_name(composite):
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    with torch.device("meta"):
        model = tiny_family_model(family)
    with pytest.raises(ValueError, match="mtp_loss_weight cannot train 'inkling2_loop.*three-layer draft head"):
        require_mtp_head_spec(model.config)


def test_the_message_query_fan_in_matches_transformers():
    generator = torch.Generator().manual_seed(3)
    loop_layers, hidden = END - START, TINY_INKLING2_LOOP_TEXT["hidden_size"]
    queries = torch.randn(2 * loop_layers, hidden, generator=generator)
    key_value = torch.randn(2 * loop_layers, hidden, generator=generator)
    sources = ["middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"]
    expected = Inkling2LoopMergeMessageQueries().convert(
        {sources[0]: queries, sources[1]: key_value}, sources, ["message_input.query"]
    )["message_input.query"]
    merged = MergeMessageQueries(siblings=(sources[1],)).combine(queries, [key_value])
    assert merged.shape == (loop_layers, 4, hidden)
    assert torch.equal(merged, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
