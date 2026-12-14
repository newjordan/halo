"""Inkling-2-Mini attention input fusion: packed layouts, PEFT gradients and CUDA graph replay."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.kernels import fast_lora as kernels
from halo.models.families import inkling2
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _lora(base, rank=16, master=torch.bfloat16):
    module = LoraLinear(
        base.requires_grad_(False), "default", LoraConfig(lora_dropout=0.0), r=rank, lora_alpha=2 * rank
    )
    module.lora_A.to(master)
    module.lora_B.to(master)
    with torch.no_grad():
        module.lora_B["default"].weight.normal_(std=0.04)
    return module


def _modules(hidden=128, query=96, kv=32, master=torch.bfloat16):
    def base(width):
        return nn.Linear(hidden, width, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)

    return *(_lora(base(width), master=master) for width in (query, kv, kv)), base(query)


def _project(x, modules, shared):
    q, k, v, gate = modules
    if shared:
        return kernels.fused_qkv_ogate_lora(x, q, k, v, gate)
    return kernels.fused_q_ogate_lora(x, q, gate)


def _parameters(modules):
    return [p for mod in modules for p in mod.parameters() if p.requires_grad]


def _assert_bf16_close(actual, expected):
    # cuBLAS rounds a fused reduction once, whereas PEFT rounds each intermediate result.
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    error = actual.float() - expected.float()
    assert error.norm() <= 0.01 * expected.float().norm()
    assert error.abs().amax() <= 0.02 * expected.float().abs().amax()


@pytest.mark.parametrize("fused_bwd", [False, True])
def test_fp8_pack_layout_and_lifetime(monkeypatch, fused_bwd):
    torch.manual_seed(5)
    if fused_bwd:
        monkeypatch.setenv("HALO_SM90_FUSED_QKV_BWD_FP8", "1")
    else:
        monkeypatch.setenv("HALO_SM90_FUSED_QKV_BWD_FP8", "0")
    weights = tuple(torch.randn(n, 64, dtype=torch.bfloat16) for n in (96, 96, 32, 32))
    index = (id(weights[0]), id(weights[1]), True)
    pack = kernels._get_attention_pack(weights, True)
    assert kernels._get_attention_pack(weights[:2], True) is pack
    assert pack.weight.shape == (64, 256) and pack.weight.stride() == (1, 64)
    assert pack.scale.shape == (1, 256) and pack.scale.is_contiguous()
    assert pack.weight[:, :192].t().is_contiguous()
    assert pack.weight[:, :192].data_ptr() == pack.weight.data_ptr()
    assert (*index[:2], False) not in kernels._attention_packs
    start = 0
    for w in weights:
        end = start + w.shape[0]
        (wf, sf), bwd = kernels._get_fp8_frozen_linear_weights(w)
        assert wf.data_ptr() == pack.weight[:, start:end].data_ptr()
        assert sf.data_ptr() == pack.scale[:, start:end].data_ptr()
        expected, expected_bwd = kernels._quantize_fp8_linear_pair(w)
        assert torch.equal(wf.float(), expected[0].float()) and torch.equal(sf, expected[1])
        assert torch.equal(bwd[0].float(), expected_bwd[0].float()) and torch.equal(bwd[1], expected_bwd[1])
        start = end
    if fused_bwd:
        _, expected = kernels._quantize_fp8_linear_pair(torch.cat(weights))
        assert torch.equal(pack.backward[0].float(), expected[0].float())
        assert torch.equal(pack.backward[1], expected[1])
    else:
        assert pack.backward is None
    weights[2].zero_()
    new_pack = kernels._get_attention_pack(weights, True)
    assert new_pack is not pack and not new_pack.weight[:, 192:224].float().any()
    del weights
    assert index not in kernels._attention_packs


@_CUDA
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("master", [torch.bfloat16, torch.float32])
def test_fused_projections_vs_peft(monkeypatch, shared, master):
    torch.manual_seed(7)
    modules = _modules(2304, 3072, 1024, master)
    q, k, v, gate = modules
    x = torch.randn(2, 512, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = [x, *_parameters((q, k, v) if shared else (q,))]
    monkeypatch.setenv("HALO_FAST_LORA", "0")
    reference = (q(x), gate(x), k(x), v(x)) if shared else (q(x), gate(x))
    grads = [torch.randn_like(y.transpose(0, 1).contiguous()).transpose(0, 1) * 0.1 for y in reference]
    expected = torch.autograd.grad(reference, params, grads)
    monkeypatch.setenv("HALO_FAST_LORA", "1")
    monkeypatch.setenv("HALO_SM90_FP8_ATTN_LINEAR", "0")
    with patch.object(kernels.F, "linear", wraps=kernels.F.linear) as linear:
        result = _project(x, modules, shared)
        assert [c.args[1].shape for c in linear.call_args_list] == [
            (8192 if shared else 6144, 2304),
            (48 if shared else 16, 2304),
        ]
    assert all(t.is_contiguous() for t in result)
    for actual, ref in zip(result, reference, strict=True):
        _assert_bf16_close(actual, ref)
    got = torch.autograd.grad(result, params, grads)
    for actual, ref in zip(got, expected, strict=True):
        _assert_bf16_close(actual, ref)


@_CUDA
@pytest.mark.parametrize("shared", [False, True])
def test_capture_replays_updated_inputs_and_adapters(shared):
    torch.manual_seed(11)
    modules = _modules(master=torch.float32)
    x = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = [x, *_parameters(modules[:3] if shared else modules[:1])]
    grads = [torch.randn_like(y) for y in _project(x, modules, shared)]

    def run():
        with kernels.capture_cast_scope():
            y = _project(x, modules, shared)
            return (*y, *torch.autograd.grad(y, params, grads))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    for _ in range(2):
        with torch.no_grad():
            x.normal_()
            for p in params[1:]:
                p.normal_(std=0.05)
        expected = run()
        graph.replay()
        for got, ref in zip(captured, expected, strict=True):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)


@_CUDA
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("fused_bwd", [False, True])
def test_sm90_dispatch_with_emulated_scaled_mm(monkeypatch, shared, fused_bwd):
    torch.manual_seed(17)
    modules = _modules()
    q, k, v, gate = modules
    weights = (q.weight, gate.weight, k.weight, v.weight)
    attn = nn.Module()
    for name, module in zip(("q_proj", "k_proj", "v_proj", "o_proj"), modules, strict=True):
        proj = nn.Module()
        setattr(proj, "gate_proj" if module is gate else "linear", module)
        setattr(attn, name, proj)
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    monkeypatch.setenv("HALO_SM90_FUSED_QKV_BWD_FP8", str(int(fused_bwd)))
    monkeypatch.setenv("HALO_SM90_FP8_ATTN_MIN_M", "16")
    monkeypatch.setattr(kernels, "_supports_sm90_weight", lambda w: not w.requires_grad)
    assert kernels.prepare_sm90_fp8_frozen_attn_weights(model) == 4
    assert kernels.prepare_sm90_fp8_frozen_attn_weights(model) == 0
    pack = kernels._get_attention_pack(weights, True)
    x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    calls = []

    def quantize(x):
        w, s = kernels._quantize_fp8_weight(x)
        return w.t(), s.t()

    def mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
        assert out_dtype == torch.bfloat16 and use_fast_accum
        assert a.is_contiguous() and b.stride(0) == 1
        calls.append((a.shape, b.shape, b.data_ptr()))
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(kernels, "quant_rowwise_fp8_2d", quantize)
    monkeypatch.setattr(torch, "_scaled_mm", mm)
    with patch.object(kernels, "_quantize_fp8_weight", wraps=kernels._quantize_fp8_weight) as quant:
        y = _project(x, modules, shared)
        width = 256 if shared else 192
        assert calls == [((32, 128), (128, width), pack.weight.data_ptr())]
        assert quant.call_count == 1
        grads = [torch.randn_like(t) for t in y]
        dx = torch.autograd.grad(y, x, grads)[0]
        assert len(calls) == quant.call_count == 1 + (1 if fused_bwd else len(y))
    assert (id(q.weight), id(gate.weight), False) not in kernels._attention_packs
    expected_dx = torch.zeros_like(x.flatten(0, 1))
    for i, (out, grad, w, mod) in enumerate(zip(y, grads, weights[: len(y)], (q, gate, k, v)[: len(y)], strict=True)):
        ref = kernels._sm90_fp8_linear_fwd(x.flatten(0, 1), w, None)
        if not fused_bwd:
            expected_dx.add_(kernels._sm90_fp8_linear_bwd_dx(grad.flatten(0, 1), w))
        if i != 1:
            ref.addmm_(mod.lora_A["default"](x.flatten(0, 1)), mod.lora_B["default"].weight.t(), alpha=2.0)
        torch.testing.assert_close(out.flatten(0, 1), ref, rtol=0, atol=0)
    if fused_bwd:
        dy, sy = quantize(torch.cat(grads, dim=-1).flatten(0, 1))
        wb, sb = pack.backward
        expected_dx = mm(dy, wb[:width], scale_a=sy, scale_b=sb, out_dtype=x.dtype, use_fast_accum=True)
    adapters = (q, k, v) if shared else (q,)
    dh = torch.cat(
        [g.flatten(0, 1) @ p.lora_B["default"].weight for g, p in zip((grads[0], *grads[2:]), adapters, strict=True)],
        dim=1,
    )
    expected_dx.addmm_(dh * 2, torch.cat([p.lora_A["default"].weight for p in adapters]))
    torch.testing.assert_close(dx.flatten(0, 1), expected_dx, rtol=0, atol=0)


def _attention(sliding):
    inkling2.apply_inkling2_patches()
    cfg = loop.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT, attn_implementation="eager")
    cls = loop.Inkling2LoopSlidingAttention if sliding else loop.Inkling2LoopFullAttention
    attn = cls(cfg, cfg.layer_types.index("hybrid_sliding" if sliding else "hybrid"))
    attn.to(device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    attn.relative_position_bias.proj.normal_(std=0.05)
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, attn.relative_position_bias):
        proj.linear = _lora(proj.linear, master=torch.float32)
    return attn


@_CUDA
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("shared", [True, False])
def test_loop_attention_matches_unfused(monkeypatch, sliding, shared):
    torch.manual_seed(23)
    attn = _attention(sliding)
    inputs = [
        torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(1 if shared else 3)
    ]
    params = [*inputs, *_parameters((attn,))]
    pos = torch.arange(32, device="cuda")[None]
    distance = pos.t() - pos
    mask = torch.zeros_like(distance, dtype=torch.bfloat16).masked_fill_(distance < 0, -torch.inf)
    conv_mask = torch.ones(2, 32, device="cuda")
    conv_mask[0, :3] = 0
    args = (inputs[0], mask, distance) if sliding else (*(inputs * 3 if shared else inputs), mask, distance)
    kwargs = {"position_ids": pos, "conv_mask": conv_mask, "cache_offset": 3}
    if sliding and not shared:
        kwargs.update(key_hidden_states=inputs[1], value_hidden_states=inputs[2])
    monkeypatch.setenv("HALO_FUSED_ATTN_QKV_OGATE", "0")
    ref, probs = attn(*args, **kwargs)
    grad = torch.randn_like(ref) * 0.1
    expected = torch.autograd.grad(ref, params, grad)
    monkeypatch.delenv("HALO_FUSED_ATTN_QKV_OGATE")
    name = "fused_qkv_ogate_lora" if shared else "fused_q_ogate_lora"
    with (
        patch.object(inkling2, name, wraps=getattr(inkling2, name)) as project,
        patch.object(attn.o_proj.gate_proj, "forward", side_effect=AssertionError("gate recomputed")),
        patch.object(inkling2, "try_sm90_fp8_frozen_linear", side_effect=AssertionError("gate recomputed")),
    ):
        result, weights = attn(*args, **kwargs)
        project.assert_called_once()
    _assert_bf16_close(weights, probs)
    _assert_bf16_close(result, ref)
    for got, want in zip(torch.autograd.grad(result, params, grad), expected, strict=True):
        _assert_bf16_close(got, want)


@_CUDA
@pytest.mark.parametrize("elementwise", [True, False])
def test_precomputed_gate_exact(monkeypatch, elementwise):
    torch.manual_seed(41)
    proj = _attention(True).o_proj
    monkeypatch.setenv("HALO_FUSED_INKLING2_ELEMENTWISE", str(int(elementwise)))
    x, a = [torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    params = [a, x, *_parameters((proj,))]
    y = proj(a, x)
    grad = torch.randn_like(y)
    expected = torch.autograd.grad(y, params, grad)
    gate = proj.gate_proj(x)
    with patch.object(proj.gate_proj, "forward", side_effect=AssertionError("gate recomputed")):
        result = proj(a, x, gate_logits=gate)
    torch.testing.assert_close(result, y, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(result, params, grad), expected, atol=0, rtol=0)


@_CUDA
def test_ineligible_projections_and_hooks(monkeypatch):
    modules = _modules()
    q, k, v, gate = modules
    x = torch.randn(1, 16, 128, device="cuda", dtype=torch.bfloat16)
    assert _project(x, modules, True) is not None
    for module in (q, k, v, gate, q.base_layer, q.lora_A["default"], k.lora_B["default"], v.lora_dropout["default"]):
        with module.register_forward_pre_hook(lambda *_: None):
            assert _project(x, modules, True) is None
    assert _project(x, (q, _lora(k.base_layer, 8), v, gate), True) is None
    with monkeypatch.context() as mp:
        mp.setitem(v.scaling, "default", 3.0)
        assert _project(x, modules, True) is None
    v.lora_dropout["default"] = nn.Dropout(0.2)
    assert _project(x, modules, True) is None
    gate.weight.requires_grad_(True)
    assert _project(x, modules, False) is None
    attn = _attention(True)
    for module in (attn, attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        with module.register_forward_hook(lambda *_: None):
            assert inkling2._loop_input_projections(attn, x, x, x) is None


@pytest.mark.parametrize("sliding", [False, True])
def test_cache_and_compile_call_upstream(sliding):
    def upstream(self, hidden_states, **kwargs):
        return kwargs["cache"], kwargs["cache_offset"]

    forward = inkling2._loop_attention_forward(upstream, sliding=sliding)
    cache = object()
    args = (object(), None, None, None) if sliding else (object(), None, None, None, None, None)
    with patch.object(inkling2, "_loop_input_projections", side_effect=AssertionError("must use upstream")):
        for name in ("cache", "past_key_values", "cache_params"):
            assert forward(*args, cache_offset=7, **{name: cache}) == (cache, 7)
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            assert forward(*args) == (None, 0)
