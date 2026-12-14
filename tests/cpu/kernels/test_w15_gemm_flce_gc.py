"""Inkling Mini saved storage, Hopper projections, split-tail FLCE and graph pool safety."""

import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels import fast_lora as lora
from halo.kernels import inkling2_cudagraph as cg
from halo.kernels import inkling2_elementwise as ew
from halo.kernels import softcap_flce as flce
from halo.kernels.inkling2_elementwise import fused_rms_norm_cast
from halo.models.families import inkling2 as ink

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("tokens", [16383, 16384, 20480, 32768])
def test_sliding_kv_savings(tokens):
    cfg = loop.Inkling2LoopTextConfig()
    args = {"has_messages": True, "experts_frozen": True, "factorized_bias": True}
    full, moe = ink._estimate_layer_part_bytes(cfg, tokens, **args)
    sliding, same_moe = ink._estimate_layer_part_bytes(cfg, tokens, fused_sliding_kv=True, **args)
    assert moe == same_moe
    delta = tokens * 4096 if tokens >= 16384 else 0
    assert abs(full - sliding - delta * ink._SELECTIVE_GC_SAFETY_FACTOR) <= 1


@_cuda
def test_selective_budget_and_long_context(monkeypatch):
    cfg = loop.Inkling2LoopTextConfig(attn_implementation=ink.INKLING2_RELATIVE_FLEX)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(ink, "triton_rel_fa_fwd_enabled", lambda: True)
    monkeypatch.setattr(ink, "fa4_enabled", lambda: True)
    conv = loop.Inkling2LoopShortConvolution(1024, 4, layer_idx=0, conv_idx=0).cuda().requires_grad_(False)
    kv = SimpleNamespace(sconv=conv, head_dim=128, norm=loop.Inkling2LoopL2Clip(1.0))
    attn = SimpleNamespace(k_proj=kv, v_proj=kv, o_proj=SimpleNamespace(gate_proj=SimpleNamespace(out_features=3072)))
    layers = []
    for i in range(24):
        mlp = nn.Module()
        mlp._sm100_fp8_w1 = ((torch.empty(0), torch.empty(0, 0)), None)
        layers.append(
            SimpleNamespace(
                self_attn=attn,
                gradient_checkpointing=True,
                training=True,
                mlp=mlp,
                attention_type="full_attention" if i % 4 == 3 else "sliding_attention",
            )
        )
    text = SimpleNamespace(
        config=cfg, layers=layers, embed_tokens=nn.Embedding(1, 2304, device="cuda", dtype=torch.bfloat16)
    )
    t = 20480
    a, b = (
        ink._estimate_layer_part_bytes(cfg, t, has_messages=m, experts_frozen=True, factorized_bias=True)[0]
        for m in (False, True)
    )
    _, cost = ink._estimate_sm100_fp8_moe_tier_bytes(cfg, t, scaled_fp8=True, compact_d1_fp8=True)
    budget = 24 * a + 21 * b + 45 * cost
    baseline = ink._plan_selective_gc_schedule(text, t, budget_bytes=budget, masked=True)
    assert len(baseline[2]) == 45
    # Even without taking credit for fused K/V, replaying the message reads covers the last two calls.
    tight = budget + b + cost
    assert len(ink._plan_selective_gc_schedule(text, t, budget_bytes=tight, masked=True)[2]) == 46
    assert 24 * (b - a) <= 24 * t * 4 * cfg.hidden_size * 4
    plan = ink._plan_selective_gc_schedule(text, t, budget_bytes=tight, masked=True, remat_messages=True)
    assert plan == (frozenset(), frozenset(), frozenset(range(48)))
    assert len(ink._plan_selective_gc_schedule(text, t, budget_bytes=budget)[2]) > 45
    assert ink._plan_selective_gc_schedule(text, t, budget_bytes=budget, remat_gate=True)[2] == frozenset(range(48))
    with conv.register_forward_hook(lambda *_: None):
        assert ink._plan_selective_gc_schedule(text, t, budget_bytes=budget) == baseline
    long = ink._plan_selective_gc_schedule(text, 32768, budget_bytes=budget)
    assert long == ink._plan_selective_gc_schedule(text, 32768, budget_bytes=budget, masked=True)
    assert len(long[2]) < 48


def test_progressive_compaction_stops_at_fit(monkeypatch):
    layers = [SimpleNamespace(mlp=SimpleNamespace(_sm100_fp8_w1=((None, torch.empty(1, 1)), ()))) for _ in range(6)]
    model = SimpleNamespace(config=SimpleNamespace(loop_layer_index_start=1, loop_layer_index_end=5), layers=layers)
    seen = []

    def compact(group):
        seen.extend(id(layer) for layer in group.layers)
        return len(group.layers)

    def plan(*args, **kwargs):
        return frozenset(), frozenset(), frozenset(range(46 + len(seen)))

    monkeypatch.setattr(ink, "compact_sm100_frozen_fp8_bwd_weights", compact)
    monkeypatch.setattr(ink, "_plan_selective_gc_schedule", plan)
    result = ink._compact_loop_for_gc(model, 16384, 48, plan(), masked=False)
    assert len(result[2]) == 48
    assert seen == [id(layers[1]), id(layers[2])]


@_cuda
@pytest.mark.parametrize(("tokens", "replay"), [(16384, False), (20480, True)])
def test_hopper_live_bank_budget(monkeypatch, tokens, replay):
    cfg = loop.Inkling2LoopTextConfig(attn_implementation=ink.INKLING2_RELATIVE_FLEX)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(ink, "triton_rel_fa_fwd_enabled", lambda: True)
    monkeypatch.setattr(ink, "fa4_enabled", lambda: True)
    monkeypatch.setattr(ink, "_supports_kv_conv_norm", lambda *args: True)
    attn = SimpleNamespace(k_proj=None, v_proj=None, o_proj=SimpleNamespace(gate_proj=SimpleNamespace(out_features=3072)))
    layers = []
    for kind in cfg.layer_types:
        mlp = nn.Module()
        mlp._sm100_fp8_w1 = ((torch.empty(0), torch.empty(0, 0)), None)
        layers.append(SimpleNamespace(
            self_attn=attn, gradient_checkpointing=True, training=True, mlp=mlp,
            attention_type="full_attention" if kind == "hybrid" else "sliding_attention",
        ))
    model = SimpleNamespace(
        config=cfg, layers=layers, embed_tokens=nn.Embedding(1, 2304, device="cuda", dtype=torch.bfloat16)
    )
    # Reprice the real 48-call schedule on either side of the 134.5 GiB cutoff, not the device capacity.
    h, i = cfg.hidden_size, cfg.moe_intermediate_size
    bank = cfg.n_routed_experts * (3 * h * i + 4 * (h + i))
    total = 141 << 30
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    for fits in (False, True):
        live = ((42 if replay else 44) << 30) + (0 if fits else bank)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _, used=live: (total - used, total))
        monkeypatch.setattr(ink, "_selective_gc_plan_cache", {})
        plan = ink._plan_selective_gc_schedule(model, tokens, remat_messages=replay, remat_gate=replay)
        assert (len(plan[2]) == 48) == fits
        if replay:
            assert len(ink._plan_selective_gc_schedule(model, tokens, remat_messages=True)[2]) < 48


@_cuda
@pytest.mark.parametrize(
    ("tokens", "required", "expected_compact"),
    [
        (16384, "outer", 6), (16384, "outer", 7), (20480, "messages", 8), (20480, "gate", 9),
        (20480, "messages", 12), (20480, "gate", 12), (20480, "partial", 14), (32768, "long", 24),
    ],
)
def test_replay_precedes_irreversible_compaction(monkeypatch, tokens, required, expected_compact):
    cfg = loop.Inkling2LoopTextConfig()
    gate = SimpleNamespace(down_proj=None, forget_gate_proj=None, message_gate_proj=None)
    layers = [
        SimpleNamespace(
            mlp=SimpleNamespace(_sm100_fp8_w1=((None, torch.empty(1, 1)), ())),
            gradient_checkpointing=True, training=True, self_attn=SimpleNamespace(o_proj=None),
            q_message_gate=gate, k_message_gate=gate, v_message_gate=gate, mlp_message_gate=gate,
        )
        for _ in range(24)
    ]
    model = nn.Module()
    model.config, model.layers = cfg, layers
    model.message_input = SimpleNamespace(query=torch.empty(1))
    model.embed_tokens = nn.Embedding(1, 2304, device="cuda", dtype=torch.bfloat16)
    cache = cg.StaticLayerGraphCache()
    seen = []
    priced = 0

    def compact(group, *, outer_only=False, max_layers=None):
        before = len(seen)
        for i, layer in enumerate(group.layers):
            if max_layers is not None and len(seen) - before == max_layers:
                break
            if not (outer_only and 6 <= i < 18) and not ink._layer_has_compact_scaled_fp8_moe(layer):
                if any(layer is core for core in layers[6:18]):
                    assert len(seen) >= 12
                seen.append(layer)
                layer.mlp._sm100_fp8_w1 = (layer.mlp._sm100_fp8_w1[0], None)
        return len(seen) - before

    def plan(*args, remat_messages=False, remat_gate=False, **kwargs):
        nonlocal priced
        if required in ("outer", "long"):
            assert not remat_messages and not remat_gate
        if len(seen) > 12 and len(seen) != priced and required != "long":
            assert remat_messages and remat_gate
        priced = len(seen)
        fit = priced >= expected_compact and (
            required == "outer" or (remat_messages and (required == "messages" or remat_gate))
        )
        return frozenset(), frozenset(), frozenset(range(48 if fit else 46))

    monkeypatch.setattr(ink, "get_inkling2_graph_cache", lambda: cache)
    monkeypatch.setattr(ink, "max_backbone_graph_tokens", lambda device: 20480)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(ink, "_is_deferrable_message_residual", lambda m: True)
    monkeypatch.setattr(ink, "_is_plain_frozen_linear", lambda m: True)
    monkeypatch.setattr(ink, "supports_gate_remat", lambda *args: True)
    monkeypatch.setattr(ink, "prepare_sm100_frozen_fp8_weights", lambda *a, **kw: 0)
    monkeypatch.setattr(ink, "prepare_sm90_fp8_frozen_attn_weights", lambda m, **kw: 0)
    monkeypatch.setattr(ink, "compact_sm100_frozen_fp8_bwd_weights", compact)
    monkeypatch.setattr(ink, "_plan_selective_gc_schedule", plan)
    states = []

    def upstream(self, input_ids, **kwargs):
        states.append(ink._active_selective_gc())
        return SimpleNamespace(last_hidden_state=input_ids)

    run = ink._loop_text_model_forward(upstream)
    with patch.object(cache, "run_or_capture", wraps=cache.run_or_capture) as capture:
        run(model, input_ids=torch.zeros(1, tokens, device="cuda", dtype=torch.long))
        assert capture.call_count == int(required != "long")
        if capture.called:
            assert capture.call_args.kwargs["minimum_free_bytes"] == (1536 << 20 if tokens > 16384 else 0)
        if tokens == 20480:
            # The eager step must not cause another batch of outer releases at capture time.
            run(model, input_ids=torch.zeros(1, tokens, device="cuda", dtype=torch.long))
    assert len(seen) == expected_compact
    assert states[0].remat_messages == (required not in ("outer", "long"))
    assert states[0].remat_gate == (required in ("gate", "partial"))
    assert ink._active_selective_gc() is None


@_cuda
def test_hopper_fp8_attention_default(monkeypatch):
    monkeypatch.delenv("HALO_SM90_FP8_ATTN_MIN_M", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    w = torch.empty(1024, 2304, device="cuda", dtype=torch.bfloat16)
    assert not lora.supports_sm90_fp8_frozen_linear(w[:1008], w)
    assert lora.supports_sm90_fp8_frozen_linear(w, w)
    monkeypatch.setenv("HALO_SM90_FP8_ATTN_MIN_M", "2048")
    assert not lora.supports_sm90_fp8_frozen_linear(w, w)


def test_graph_hbm_ceiling(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_CUDAGRAPH_MAX_TOKENS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for sm, gib, limit in ((9, 141, 20480), (9, 80, 8192), (10, 183, 12288), (10, 275, 16384)):
        with (
            patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=gib << 30)),
            patch.object(torch.cuda, "get_device_capability", return_value=(sm, 0)),
        ):
            assert cg.max_backbone_graph_tokens("cuda") == limit
    monkeypatch.setenv("HALO_INKLING2_CUDAGRAPH_MAX_TOKENS", "0")
    assert not cg.max_backbone_graph_tokens("cuda")


@_cuda
def test_graph_filters_frozen_edges_but_reads_live_weights():
    mod = nn.Linear(16, 8, device="cuda")
    mod.weight.requires_grad_(False)
    x = torch.randn(32, 16, device="cuda", requires_grad=True)
    cache = cg.StaticLayerGraphCache(warmup_iters=1)
    graph = cache._capture(mod, (x,), mod, release_warmup=True)
    assert list(graph.parameters()) == [mod.bias]
    for _ in range(2):
        with torch.no_grad():
            mod.weight.normal_()
            mod.bias.normal_()
            x.normal_()
        out, ref = graph(x), mod(x)
        assert torch.equal(out, ref)
        grad = torch.randn_like(out)
        inputs = (x, mod.bias)
        torch.testing.assert_close(
            torch.autograd.grad(out, inputs, grad), torch.autograd.grad(ref, inputs, grad), rtol=0, atol=0
        )


@_cuda
def test_loop_adapter_prefix_shares_cast_storage():
    weights = tuple(
        torch.randn(*shape, device="cuda")
        for width in (3072, 384, 1024, 1024)
        for shape in ((16, 2304), (width, 16))
    )
    with lora.capture_cast_scope():
        full = lora._cast_adapters(weights, torch.bfloat16)
        prefix = lora._cast_adapters(weights[:4], torch.bfloat16)
    assert prefix[0].data_ptr() == full[0].data_ptr()
    assert torch.equal(prefix[0], torch.cat(weights[:4:2]).bfloat16())
    assert prefix[1] is full[1] and prefix[2] is full[2]


@_cuda
def test_grouped_adapter_cast_replays_live_masters(monkeypatch):
    torch.manual_seed(49)
    monkeypatch.setenv("HALO_SHORT_SEQ_FP32_LORA", "0")
    modules = []
    for width in (128, 64, 64):
        base = nn.Linear(128, width, bias=False, dtype=torch.bfloat16, device="cuda").requires_grad_(False)
        mod = LoraLinear(base, "default", LoraConfig(lora_dropout=0.0), r=16, lora_alpha=32)
        mod.lora_A.float()
        mod.lora_B.float()
        modules.append(mod)
    gate = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16, device="cuda").requires_grad_(False)
    x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = (x, *(p for m in modules for p in m.parameters() if p.requires_grad))
    dy = tuple(torch.randn_like(y) for y in lora.fused_qkv_ogate_lora(x, *modules, gate))

    def run():
        y = lora.fused_qkv_ogate_lora(x, *modules, gate)
        return *y, *torch.autograd.grad(y, params, dy)

    with lora.capture_cast_scope():
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), lora.capture_cast_scope():
        captured = run()
    for _ in range(2):
        with torch.no_grad():
            for tensor in params:
                tensor.normal_()
        graph.replay()
        torch.testing.assert_close(captured, run(), rtol=0, atol=0)


@_cuda
@pytest.mark.parametrize("failure", ["capture", "reserve", "replay"])
def test_pool_oom_releases_before_eager(monkeypatch, failure):
    mod = nn.Linear(8, 4, device="cuda")
    x = torch.ones(4, 8, device="cuda", requires_grad=True)
    cache = cg.StaticLayerGraphCache()
    key = cache.make_key(id(mod), -1, (x,))
    refs = []

    def fail(*args, **kwargs):
        temporary = torch.empty_like(x)
        refs.append(weakref.ref(temporary))
        if failure == "reserve":
            return lambda y: mod(y + temporary)
        raise torch.cuda.OutOfMemoryError("test graph pool exhausted")

    if failure == "replay":
        cache._graphs[key] = fail
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fail)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 1))

    def eager(y):
        assert not cache.is_capturing and cache.num_failed == 1 and cache.num_captured == 0
        assert refs[0]() is None
        return mod(y)

    for _ in range(2):
        out = cache.run_or_capture(key, mod, (x,), eager, minimum_free_bytes=1)
        out.sum().backward()
        torch.testing.assert_close(x.grad, mod.weight.sum(0).expand_as(x))
        x.grad = None
        mod.zero_grad(set_to_none=True)
    assert len(refs) == 1


@_cuda
def test_backbone_replay_bypasses_weight_prep(monkeypatch):
    mod = nn.Module()
    mod.config = SimpleNamespace(loop_layer_index_start=0, loop_layer_index_end=1, loop_num_passes=1)
    mod.layers = nn.ModuleList([nn.Linear(8, 8, device="cuda")])
    mod.layers[0].gradient_checkpointing = True
    mod.message_input = nn.Identity()
    cache = cg.StaticLayerGraphCache(warmup_iters=1)
    monkeypatch.setattr(ink, "get_inkling2_graph_cache", lambda: cache)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setenv("HALO_INKLING2_SELECTIVE_GC_BUDGET_BYTES", "1000000000")
    monkeypatch.setattr(
        ink, "_plan_selective_gc_schedule", lambda *a, **kw: (frozenset({0}), frozenset(), frozenset())
    )
    monkeypatch.setattr(ink, "prepare_sm100_frozen_fp8_weights", lambda *a, **kw: 0)

    def upstream(self, inputs_embeds, **kwargs):
        return SimpleNamespace(last_hidden_state=self.layers[0](inputs_embeds))

    run = ink._loop_text_model_forward(upstream)
    with patch.object(ink, "prepare_sm90_fp8_frozen_attn_weights", return_value=0) as prepare:
        for _ in range(2):
            x = torch.randn(1, 16, 8, device="cuda", requires_grad=True)
            y = run(mod, inputs_embeds=x).last_hidden_state
            y.sum().backward()
            torch.testing.assert_close(y, mod.layers[0](x))
            torch.testing.assert_close(x.grad, mod.layers[0].weight.sum(0).expand_as(x))
            mod.zero_grad(set_to_none=True)
            with torch.no_grad():
                mod.layers[0].weight.add_(0.1)
        assert cache.num_captured == 1 and prepare.call_count == 1
    cache.clear()


@pytest.mark.parametrize(("kv", "rel"), [(1024, 0), (0, 384), (1024, 384)])
def test_packed_gradient_hopper_codegen(kv, rel):
    src = ASTSource(
        fn=lora._packed_grad_quant_kernel,
        signature={
            "dq": "*bf16",
            "dg": "*bf16",
            "dk": "*bf16",
            "dv": "*bf16",
            "out": "*fp8e4nv",
            "scale": "*fp32",
            "dr": "*bf16",
        },
        constexprs={"Q": 3072, "KV": kv, "REL": rel, "REL_FIRST": bool(rel)},
    )
    asm = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 8}).asm
    assert asm["cubin"] and "e4m3x2" in asm["ptx"]


def test_split_tail_fp8_padding_and_invalidation():
    w = torch.randn(122, 64).bfloat16()
    fwd, bwd = flce._fp8_lm_head_weights(w, 128)
    assert fwd[0].shape == (64, 128) and bwd[0].shape == (128, 64)
    assert fwd[1].shape == (1, 128) and bwd[1].shape == (1, 64)
    assert fwd[0].t().is_contiguous() and bwd[0].t().is_contiguous()
    padded = F.pad(w, (0, 0, 0, 6))
    for (q, scale), expected in zip((fwd, bwd), (padded.t(), padded), strict=True):
        torch.testing.assert_close(q.float() * scale, expected.float(), rtol=0.063, atol=1e-5)
    assert flce._fp8_lm_head_weights(w, 128)[0][0] is fwd[0]
    w.zero_()
    assert not flce._fp8_lm_head_weights(w, 128)[1][0].float().any()


def _quant(x):
    q, s = flce._quantize_lm_head_weight(x)
    return q.t(), s.t()


def _scaled_mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum, out=None):
    assert a.is_contiguous() and b.t().is_contiguous()
    assert a.dtype == b.dtype == torch.float8_e4m3fn
    y = (a.float() @ b.float()).mul_(scale_a).mul_(scale_b).to(out_dtype)
    return out.copy_(y) if out is not None else y


class _EmulateFP8Store:
    """SM86 can exercise the Triton arithmetic, but needs PyTorch to encode the final E4M3 store."""

    def __init__(self, kernel, arg):
        self.kernel = kernel
        self.arg = arg

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            args = list(args)
            tensors = args if isinstance(self.arg, int) else kwargs
            q = tensors[self.arg]
            tensors[self.arg] = torch.empty_like(q, dtype=torch.float32)
            self.kernel[grid](*args, **kwargs)
            q[: grid[0]].copy_(tensors[self.arg][: grid[0]])

        return launch


@_cuda
@pytest.mark.parametrize(("rows", "padded"), [(1023, 1024), (1024, 1024), (4095, 4096)])
def test_fp8_split_tail_loss_and_dh(monkeypatch, rows, padded):
    torch.manual_seed(42)
    monkeypatch.delenv("HALO_SM90_FP8_LM_HEAD_MIN_ROWS", raising=False)
    cfg = loop.Inkling2LoopTextConfig()
    valid = 32768 - 6
    h = torch.randn(rows, cfg.hidden_size, device="cuda").bfloat16().requires_grad_()
    w = h.new_empty(valid, cfg.hidden_size).normal_(std=cfg.initializer_range)
    y = torch.randint(valid, (len(h),), device="cuda")
    y[0], y[-1] = -100, valid - 1

    def run():
        loss, _ = flce.align64_softcap_flce_sum(
            h, w, y, valid_vocab=valid, softcap=30.0, return_predicted_tokens=False
        )
        return loss / (len(h) - 1), torch.autograd.grad(loss, h)[0].float().flatten()

    monkeypatch.setenv("HALO_SM90_FP8_LM_HEAD", "0")
    ref, grad = run()
    monkeypatch.setenv("HALO_SM90_FP8_LM_HEAD", "1")
    if torch.cuda.get_device_capability()[0] != 9:
        monkeypatch.setattr(flce, "get_device_capability", lambda _: (9, 0))
        monkeypatch.setattr(flce, "quant_rowwise_fp8_2d", _quant)
        monkeypatch.setattr(
            flce, "_masked_softcap_ce_kernel", _EmulateFP8Store(flce._masked_softcap_ce_kernel, "grad_fp8_ptr")
        )
        monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    with patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as mm:
        got, dh = run()
        assert mm.call_count == 2
        assert mm.call_args_list[0].args[0].shape == (padded, 2304)
        assert mm.call_args_list[0].args[1].shape == (2304, 32768)
    rel = (got / ref - 1).abs().item()
    cosine = F.cosine_similarity(grad, dh, dim=0).item()
    print(f"BF16 {ref.item():.8f} FP8 {got.item():.8f} relative error {rel:.6%} d_h cosine {cosine:.8f}")
    assert rel < 0.0005 and cosine > 0.9995


@_cuda
def test_pitched_residual_rms_saves_only_one_plane():
    torch.manual_seed(51)
    x = torch.randn(2, 17, 3, 2304, device="cuda")[:, :, 1].requires_grad_()
    w = torch.randn(2304, device=x.device, dtype=torch.bfloat16)
    ref = fused_rms_norm_cast(x.contiguous(), w, 1e-6, w.dtype)
    y = fused_rms_norm_cast(x, w, 1e-6, w.dtype)
    saved = y.grad_fn.saved_tensors[0]
    assert saved.is_contiguous() and saved.untyped_storage().nbytes() == x.nbytes
    assert torch.equal(saved.view_as(x), x) and torch.equal(y, ref)
    with torch.no_grad():
        assert torch.equal(fused_rms_norm_cast(x, w, 1e-6, w.dtype), ref)
    dy = torch.randn_like(y)
    torch.testing.assert_close(torch.autograd.grad(y, x, dy), torch.autograd.grad(ref, x, dy), rtol=0, atol=0)


@_cuda
def test_aligned_ce_masks_nonfinite_padding():
    valid, pad = 4099, 4160
    logits = torch.randn(5, pad, device="cuda", dtype=torch.bfloat16)
    targets = torch.tensor([0, 4095, 4096, valid - 1, -100], device="cuda")
    loss = torch.empty(len(targets), device="cuda")
    pred = torch.empty_like(targets)
    logits[:, valid:] = float("nan")
    ref = logits[:, :valid].float().requires_grad_()
    expected = F.cross_entropy(ref, targets, reduction="none")
    flce._masked_softcap_ce_inplace_kernel[(len(targets),)](
        logits, targets, loss, pred, pad, len(targets), valid, pad, -100, 1.0, 1.0, False, True, True,
        flce._BLOCK_V, num_warps=8,
    )
    torch.testing.assert_close(loss, expected)
    assert torch.equal(pred, torch.where(targets == -100, -1, ref.argmax(1)))
    assert logits[:, valid:].count_nonzero() == 0
    torch.testing.assert_close(logits[:, :valid], torch.autograd.grad(expected.sum(), ref)[0].bfloat16())


@_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rms_quant_matches_separate(monkeypatch, dtype):
    torch.manual_seed(41)
    x = torch.randn(2, 16, 3, 2304, device="cuda", dtype=dtype)[:, :, 1].requires_grad_()
    w = torch.randn(2304, device="cuda", dtype=torch.bfloat16)
    ref = fused_rms_norm_cast(x, w, 1e-6, torch.bfloat16)
    if torch.cuda.get_device_capability() < (8, 9):
        monkeypatch.setattr(lora, "_rms_cast_quant_kernel", _EmulateFP8Store(lora._rms_cast_quant_kernel, 3))
    y, q, sc = lora.attention_rms_norm_fp8(x, w, 1e-6)
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=1e-2)
    assert not q.requires_grad and not sc.requires_grad
    expected, scale = _quant(y.detach().flatten(0, 1))
    torch.testing.assert_close(q.float(), expected.float(), rtol=0.15, atol=1e-2)
    torch.testing.assert_close(sc, scale, rtol=1e-2, atol=1e-5)
    grad = torch.randn_like(y)
    torch.testing.assert_close(torch.autograd.grad(y, x, grad)[0], torch.autograd.grad(ref, x, grad)[0], rtol=1e-2, atol=1e-2)


@_cuda
@pytest.mark.parametrize("tail", [(), (1024, 1024), (384,), (1024, 1024, 384), (384, 1024, 1024)])
def test_packed_gradient_single_scale(monkeypatch, tail):
    widths = (3072, 3072, *tail)
    grads = [torch.randn(16, w, device="cuda", dtype=torch.bfloat16) for w in widths]
    grads[-1][1, -1] = 64
    for g in grads:
        g[0].zero_()
    if torch.cuda.get_device_capability() < (8, 9):
        monkeypatch.setattr(lora, "_packed_grad_quant_kernel", _EmulateFP8Store(lora._packed_grad_quant_kernel, 4))
    with patch.object(lora, "quant_rowwise_fp8_2d", side_effect=AssertionError("materialized gradient pack")):
        q, scale = lora._quant_attention_grads(grads)
    expected, sc = _quant(torch.cat(grads, dim=1))
    assert torch.equal(q.float(), expected.float())
    torch.testing.assert_close(scale, sc)


@_cuda
@pytest.mark.parametrize("shared", [True, False])
def test_relative_projection_pack_and_replay(monkeypatch, shared):
    torch.manual_seed(42)
    ink.apply_inkling2_patches()
    cfg = loop.Inkling2LoopTextConfig(attn_implementation=ink.INKLING2_RELATIVE_FLEX)
    attn = loop.Inkling2LoopSlidingAttention(cfg, 0).to(device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    bias = attn.relative_position_bias
    bias.emits_compact_logits = bias.emits_factorized_logits = True
    bias.proj.normal_(std=cfg.initializer_range)
    if not shared:
        bias.linear.bias = nn.Parameter(torch.randn_like(bias.linear.weight[:, 0]), requires_grad=False)
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, bias):
        proj.linear = LoraLinear(proj.linear, "default", LoraConfig(lora_dropout=0.0), r=16, lora_alpha=32)
        proj.linear.lora_A.float()
        proj.linear.lora_B.float()
    if torch.cuda.get_device_capability()[0] != 9:
        monkeypatch.setattr(lora, "_supports_sm90_weight", lambda w: min(w.shape) >= 1024 and not w.requires_grad)
        monkeypatch.setattr(lora, "quant_rowwise_fp8_2d", _quant)
        monkeypatch.setattr(lora, "_packed_grad_quant_kernel", _EmulateFP8Store(lora._packed_grad_quant_kernel, 4))

        def scaled(a, b, **kwargs):
            assert b.stride(0) == 1  # The Q-only backward reads a column-major prefix.
            return _scaled_mm(a, b.t().contiguous().t(), **kwargs)

        monkeypatch.setattr(torch, "_scaled_mm", scaled)
    monkeypatch.setenv("HALO_SHORT_SEQ_FP32_LORA", "0")
    x = torch.randn(1, 1024, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv = x if shared else x.detach()
    pos = torch.arange(x.shape[1], device=x.device)[None]
    dist = pos.t() - pos
    params = (x, bias.linear.lora_A["default"].weight, bias.linear.lora_B["default"].weight)
    targets = torch.randint(bias.rel_extent, (x.shape[1] * bias.num_heads,), device=x.device)

    def project():
        quantized = _quant(x.detach().flatten(0, 1)) if shared else None
        return ink._loop_input_projections(attn, x, kv, kv, quantized, dist)

    def loss(rel):
        return F.cross_entropy((rel @ bias.proj).flatten(0, 2).float(), targets)

    with torch.no_grad(), bias.register_forward_hook(lambda *_: None):
        assert len(project()) == (4 if shared else 2)
        reference = bias(x, dist, pos).rel_bhsd
        baseline = loss(reference)
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    lora.prepare_sm90_fp8_frozen_attn_weights(model, pack_relative=True)
    pack = lora._attention_packs[id(attn.q_proj.linear.weight), id(attn.o_proj.gate_proj.weight), True]
    assert pack.weight.shape == (2304, 8576)
    assert not lora.supports_sm90_fp8_frozen_linear(x, bias.linear.weight)

    def run():
        with lora.capture_cast_scope():
            q, gate, relative, *rest = project()
            assert len(rest) == (2 if shared else 0)
            rel = bias(x, dist, pos, relative_states=relative).rel_bhsd
            value = loss(rel)
            return rel.detach(), value.detach(), *torch.autograd.grad(value, params)

    with (
        patch.object(bias.linear, "forward", side_effect=AssertionError("duplicate projection")),
        patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as mm,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        rel, value, *grads = run()
        width = 8576 if shared else 6528
        assert [c.args[1].shape for c in mm.call_args_list] == [(2304, width), (width, 2304)]
        assert mm.call_args_list[0].args[1].data_ptr() == pack.weight.data_ptr()
        assert [c.args[1].shape for c in linear.call_args_list] == [(64 if shared else 32, 2304)]
    cosine = F.cosine_similarity(reference.float().flatten(), rel.float().flatten(), dim=0)
    delta = (value / baseline - 1).abs()
    print(f"relative width {width} cosine {cosine.item():.8f} CE {baseline.item():.8f} -> {value.item():.8f} ({delta:.6%})")
    assert cosine > 0.999 and delta < 0.0005
    assert grads[-1].abs().sum() > 0
    # Don't keep a default-stream autograd graph alive while capturing on a side stream.
    del mm, linear
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    with torch.no_grad():
        x.normal_()
        params[-1].normal_(std=cfg.initializer_range)
    graph.replay()
    assert captured[-2].abs().sum() > 0
    torch.testing.assert_close(captured, run(), rtol=0, atol=0)


@_cuda
def test_prequantized_qkv_and_gate_remat(monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setattr(lora, "_supports_sm90_weight", lambda w: not w.requires_grad)
    monkeypatch.setenv("HALO_SM90_FP8_ATTN_MIN_M", "16")
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    monkeypatch.setattr(lora, "quant_rowwise_fp8_2d", _quant)

    def gated_fp8(a, g):
        y = lora.sigmoid_gate_mul_fwd_raw(a, g).flatten(0, 1)
        return y, *_quant(y)

    if torch.cuda.get_device_capability() < (8, 9):
        monkeypatch.setattr(lora, "sigmoid_gate_mul_fwd_with_fp8_raw", gated_fp8)

    def linear():
        return nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)

    q, k, v, out = [
        LoraLinear(linear(), "default", LoraConfig(lora_dropout=0.0), r=16, lora_alpha=32) for _ in range(4)
    ]
    gate = linear()
    x, a = [torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    args = (x, q, k, v, gate)
    expected = lora.fused_qkv_ogate_lora(*args)
    with patch.object(lora, "quant_rowwise_fp8_2d", side_effect=AssertionError("quantized twice")):
        projected = lora.fused_qkv_ogate_lora(*args, quantized=_quant(x.detach().flatten(0, 1)))
    for got, ref in zip(projected, expected, strict=True):
        assert torch.equal(got, ref)
    logits = projected[1]
    proj = nn.Module()
    proj.gate_proj, proj.linear = gate, out
    assert lora.supports_gate_remat(proj, x)
    ref = lora.try_fused_gated_output_lora(out, a, logits)
    got = lora.try_fused_gated_output_lora(out, a, logits, gate_source=(x, gate.weight))
    assert torch.equal(ref, got)
    assert got.grad_fn.saved_tensors[1].data_ptr() == x.data_ptr()
    grad = torch.randn_like(ref)
    params = (a, logits, *[p for p in out.parameters() if p.requires_grad])
    torch.testing.assert_close(
        torch.autograd.grad(got, params, grad), torch.autograd.grad(ref, params, grad), rtol=0, atol=0
    )


def test_rms_quant_hopper_codegen():
    src = ASTSource(
        fn=lora._rms_cast_quant_kernel,
        signature={
            "x": "*fp32",
            "w": "*bf16",
            "y": "*bf16",
            "q": "*fp8e4nv",
            "scale": "*fp32",
            "rstd": "*fp32",
            "stride": "i32",
            "eps": "fp32",
        },
        constexprs={"H": 2304, "BLOCK": 4096},
    )
    asm = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 8}).asm
    assert asm["cubin"] and "e4m3x2" in asm["ptx"]


def test_physical_head_padding_does_not_set_gradient_scales():
    w = torch.randn(192, 64).bfloat16()
    w[122:] = 1024
    unmasked = flce._fp8_lm_head_weights(w, 128)
    masked = flce._fp8_lm_head_weights(w, 128, 122)
    assert not torch.equal(unmasked[1][1], masked[1][1])
    ref = flce._fp8_lm_head_weights(w[:122], 128)
    for (q, s), (qr, sr) in zip(masked, ref, strict=True):
        assert torch.equal(q.float(), qr.float()) and torch.equal(s, sr)


@_cuda
@pytest.mark.parametrize("width", [128, 3072])
def test_pitched_query_and_gate_do_not_retain_pack(monkeypatch, width):
    torch.manual_seed(43)
    pack = torch.randn(2, 16, 2 * width + 2048, device="cuda", dtype=torch.bfloat16)
    q, g, _, _ = pack.split((width, width, 1024, 1024), -1)
    q = q.view(2, 16, -1, 128).requires_grad_()
    scale = torch.randn(q.shape[-2:], device=q.device, requires_grad=True)
    pos = torch.arange(16, device=q.device)[None]
    kwargs = {"position_ids": pos, "log_scaling_alpha": 0.1, "log_scaling_n_floor": 4.0}
    y = ew.fused_scaled_l2_clip(q, scale, 4.0, **kwargs)
    ref = ew.fused_scaled_l2_clip(q.contiguous(), scale, 4.0, **kwargs)
    assert torch.equal(y, ref) and y.is_contiguous()
    raw = y.grad_fn.saved_tensors[0]
    assert torch.equal(raw, q) and raw.untyped_storage().nbytes() == q.nbytes
    dy = torch.randn_like(y)
    torch.testing.assert_close(
        torch.autograd.grad(y, (q, scale), dy), torch.autograd.grad(ref, (q, scale), dy), rtol=0, atol=0
    )
    a = torch.randn_like(g, requires_grad=True)
    gated = ew.fused_sigmoid_gate_mul(a, g)
    saved = gated.grad_fn.saved_tensors[1]
    assert torch.equal(saved, g) and saved.untyped_storage().nbytes() == g.nbytes
    assert torch.equal(gated, ew.sigmoid_gate_mul_fwd_raw(a, g.contiguous()))
    if torch.cuda.get_device_capability() < (8, 9):
        name = "_sigmoid_gate_mul_fp8_split_fwd_kernel" if width == 3072 else "_sigmoid_gate_mul_fp8_fwd_kernel"
        monkeypatch.setattr(ew, name, _EmulateFP8Store(getattr(ew, name), 3))
    saved = torch.empty_like(a)
    actual = ew.sigmoid_gate_mul_fwd_with_fp8_raw(a, g, saved)
    expected = ew.sigmoid_gate_mul_fwd_with_fp8_raw(a, g.contiguous())
    assert torch.equal(saved, g)
    for lhs, rhs in zip(actual, expected, strict=True):
        assert torch.equal(lhs.float(), rhs.float())


def test_pitched_fp8_gate_hopper_codegen():
    src = ASTSource(
        fn=ew._sigmoid_gate_mul_fp8_split_fwd_kernel,
        signature={
            "a_ptr": "*bf16", "g_ptr": "*bf16", "out_bf16_ptr": "*bf16", "out_fp8_ptr": "*fp8e4nv",
            "scale_ptr": "*fp32", "saved_g": "*bf16", "stride": "i32", "cols": "i32",
        },
        constexprs={"BLOCK_LO": 2048, "BLOCK_HI": 1024},
    )
    asm = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4}).asm
    assert asm["cubin"] and "e4m3x2" in asm["ptx"]


@_cuda
def test_attention_branch_accumulation(monkeypatch):
    torch.manual_seed(44)
    if torch.cuda.get_device_capability() < (8, 9):
        monkeypatch.setattr(lora, "_rms_cast_quant_kernel", _EmulateFP8Store(lora._rms_cast_quant_kernel, 3))
    x = torch.randn(1, 2048, 2304, device="cuda", requires_grad=True)
    w = torch.randn(2304, device=x.device, dtype=torch.bfloat16)
    y, _, _ = lora.attention_rms_norm_fp8(x, w, 1e-6)
    branches, _, _ = lora.attention_rms_norm_fp8(x, w, 1e-6, split=True)
    assert all(torch.equal(t, y) and t.data_ptr() == branches[0].data_ptr() for t in branches)
    grads = tuple(torch.randn_like(y) for _ in branches)
    total = (grads[2] + grads[1]) + grads[0]
    assert torch.equal(torch.autograd.grad(ew.three_way_input(y), y, grads)[0], total)
    expected = torch.autograd.grad(y, x, total)[0]
    assert torch.equal(torch.autograd.grad(branches, x, grads)[0], expected)
    branches, _, _ = lora.attention_rms_norm_fp8(x, w, 1e-6, split=True)
    y, _, _ = lora.attention_rms_norm_fp8(x, w, 1e-6)
    expected = torch.autograd.grad(y, x, grads[2] + grads[0])[0]
    assert torch.equal(torch.autograd.grad(branches[::2], x, grads[::2])[0], expected)


@_cuda
@pytest.mark.parametrize("layers", [1, 2, 3, 12])
def test_message_branch_order(monkeypatch, layers):
    torch.manual_seed(46)
    b = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p = torch.randn_like(b[:, :, 0], requires_grad=True)
    m = SimpleNamespace(norm=loop.Inkling2LoopUnweightedRMSNorm(eps=1e-6), query=torch.randn(layers, 4, 128, device=b.device))
    state = ink._SelectiveGCState(frozenset())
    monkeypatch.setattr(ink._selective_gc_local, "state", state, raising=False)
    outputs = tuple(ink._message_attention_residual_forward(m, b, p, i) for i in range(layers))
    grads = tuple(torch.randn_like(msg) for msg in outputs)
    expected = torch.autograd.grad(outputs, (b, p), grads)
    state.fuse_grads = True
    actual = tuple(ink._message_attention_residual_forward(m, b, p, i) for i in range(layers))
    assert not state.message_branches
    torch.testing.assert_close(torch.autograd.grad(actual, (b, p), grads), expected, rtol=0, atol=0)


@_cuda
def test_message_replay_graph_and_gradients(monkeypatch):
    torch.manual_seed(45)
    norm = loop.Inkling2LoopUnweightedRMSNorm(eps=1e-6)
    blocks = torch.randn(2, 16, 3, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    partial = torch.randn_like(blocks[:, :, 0], requires_grad=True)
    query = torch.randn(4, 128, device="cuda")
    cache = cg.StaticLayerGraphCache(warmup_iters=1)
    key = cache.make_key(id(norm), 0, (blocks, partial))
    state = ink._SelectiveGCState(frozenset())
    monkeypatch.setattr(ink._selective_gc_local, "state", state, raising=False)

    def read(b, p, replay=True):
        msg = ink._compute_message_residual(norm, b, p, query)
        if replay:
            state.message_replay = ink._MessageReplay(ink._DeferredMessages(norm, b, p, query), msg)
        with ink._message_gate_saves():
            q, k, v, m = msg.unbind(-2)
            out = q * k + v * m
        state.message_replay = None
        return out

    for step in range(3):
        with torch.no_grad():
            partial.normal_()
        ref = read(blocks, partial, replay=False)
        got = cache.run_or_capture(key, norm, (blocks, partial), read, skip_first_step=True, minimum_free_bytes=1)
        assert cache.num_captured == int(step > 0) and torch.equal(got, ref)
        dy = torch.randn_like(ref)
        torch.testing.assert_close(
            torch.autograd.grad(got, (blocks, partial), dy), torch.autograd.grad(ref, (blocks, partial), dy), rtol=0, atol=0
        )
    cache.clear()


def _block_history_gradients(inputs, grads, *, append):
    x = inputs[0]
    blocks = x.new_empty((*x.shape[:-1], 0, x.shape[-1]))
    history = ink._BlockHistory(x, len(inputs), 1, 0) if append else None
    outputs = []
    for hidden in inputs:
        blocks = history.append(blocks, hidden, 0) if append else torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
        # Every earlier prefix must stay live and unchanged through all subsequent appends.
        outputs.append(blocks.square())
    return *outputs, *torch.autograd.grad(outputs, inputs, grads)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_cuda)])
def test_eight_block_history_exact_and_graph_replay(device):
    torch.manual_seed(47)
    xs = [torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(8)]
    grads = [xs[0].new_empty(2, 16, i + 1, 128).normal_() for i in range(8)]

    def run(append=True):
        return _block_history_gradients(xs, grads, append=append)

    torch.testing.assert_close(run(), run(False), rtol=0, atol=0)
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for _ in range(2):
            with torch.no_grad():
                for tensor in (*xs, *grads):
                    tensor.normal_()
            graph.replay()
            torch.testing.assert_close(captured, run(False), rtol=0, atol=0)


@_cuda
@pytest.mark.parametrize(("q", "dtype"), [(1, torch.float32), (1, torch.bfloat16), (3, torch.bfloat16), (4, torch.bfloat16)])
def test_split_residual_exact_and_graph_replay(q, dtype):
    torch.manual_seed(48)
    b = torch.randn(2, 16, 3, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p = torch.randn(2, 16, 2304, device="cuda", dtype=dtype, requires_grad=True)
    query = torch.randn(q, 2304, device="cuda", dtype=torch.bfloat16)
    carry = b.new_empty(2, 16, 4, 2304).normal_()[..., :3, :]
    skip = torch.randn_like(p)
    dy = tuple(torch.randn_like(p, dtype=torch.float32) for _ in range(q))
    if ew.warm_split_residual(b.device) is None:
        pytest.skip("Native residual kernel requires nvcc on SM86/90")

    def run(split):
        if split:
            outputs, chain, residual = ew.split_residual(b, p, query, 1e-6)
            db, dp = torch.autograd.grad((*outputs, chain, residual), (b, p), (*dy, carry, skip))
        else:
            outputs = ink.fused_block_attention_residual(b, p, query, 1e-6).unbind(-2)
            db, dp = torch.autograd.grad(outputs, (b, p), dy)
            db, dp = db + carry, dp + skip
        return *outputs, db, dp

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(True)
    for _ in range(2):
        with torch.no_grad():
            for tensor in (b, p, query, carry, skip, *dy):
                tensor.normal_()
        graph.replay()
        torch.testing.assert_close(captured, run(False), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
