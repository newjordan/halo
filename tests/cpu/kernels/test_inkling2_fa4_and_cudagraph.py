#!/usr/bin/env python
"""Unit tests for Blackwell SM100 FA4 attention (Pillar 3) and static-shape CUDA Graph capture (Pillar 4)."""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels.inkling2_cudagraph import StaticLayerGraphCache, cudagraph_enabled
from halo.models.attention import inkling2_fa4_sm100 as fa
from halo.models.attention.inkling2_fa4_sm100 import (
    _as_bshd,
    _load_fa4,
    _triton_rel_fa_bwd_impl,
    fa4_enabled,
    supports_inkling2_fa4,
    triton_rel_fa_fwd,
)
from halo.models.attention.inkling2_relative_flex import (
    SINGLE_DOCUMENT_VERSION_ATTR,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import (
    _CROSSING_TAPS_ATTR,
    _RESTARTS_ATTR,
    _tensor_version,
    apply_inkling2_patches,
)


def test_fa4_env_and_guards(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FA4", raising=False)
    assert fa4_enabled()

    monkeypatch.setenv("HALO_INKLING2_FA4", "0")
    assert not fa4_enabled()

    monkeypatch.setenv("HALO_INKLING2_FA4", "1")
    assert fa4_enabled()

    # FA4 CuTe DSL module loads cleanly inside the Blackwell container image (absent by design on Hopper image).
    installed = importlib.util.find_spec("flash_attn") is not None and importlib.util.find_spec("flash_attn.cute") is not None
    assert _load_fa4() == installed

    # CPU tensors must cleanly fall back to FlexAttention.
    q = torch.randn(1, 24, 16, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 16, 128, dtype=torch.bfloat16)
    pos_bias = torch.randn(1, 24, 16, 32, dtype=torch.bfloat16)
    assert not supports_inkling2_fa4(q, k, v, pos_bias, single_document=True)
    assert not supports_inkling2_fa4(q, k, v, pos_bias, single_document=False)

    # Zero-copy [B, S, H, D] layout helper preserves exact values.
    q_bshd_src = torch.randn(1, 16, 24, 128, dtype=torch.bfloat16)
    q_bhsd_view = q_bshd_src.transpose(1, 2)
    q_back = _as_bshd(q_bhsd_view)
    assert q_back.shape == (1, 16, 24, 128)
    assert q_back.is_contiguous()
    assert q_back.data_ptr() == q_bshd_src.data_ptr()


def test_cudagraph_cache_guards_and_eager_fallback(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_CUDAGRAPH", raising=False)
    assert cudagraph_enabled()

    monkeypatch.setenv("HALO_INKLING2_CUDAGRAPH", "0")
    assert not cudagraph_enabled()

    cache = StaticLayerGraphCache(max_entries=4, warmup_iters=2)
    mod = nn.Linear(8, 8)
    x = torch.randn(2, 8, requires_grad=True)
    key = cache.make_key(id(mod), 0, (x,))

    # Disabled -> eager execution with exact gradients.
    y = cache.run_or_capture(key, mod, (x,), lambda t: mod(t))
    y.sum().backward()
    assert cache.num_captured == 0
    assert x.grad is not None

    # Enabled on CPU -> cleanly falls back to eager without failing or recording failure.
    monkeypatch.setenv("HALO_INKLING2_CUDAGRAPH", "1")
    assert cudagraph_enabled()
    x2 = torch.randn(2, 8, requires_grad=True)
    y2 = cache.run_or_capture(cache.make_key(id(mod), 1, (x2,)), mod, (x2,), lambda t: mod(t))
    y2.sum().backward()
    assert cache.num_captured == 0
    assert cache.num_failed == 0
    assert x2.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flex_attention_wave3_full_backbone_cudagraph_capture_and_parity():
    """Verify Inkling-2 looped backbone with FlexAttention + Wave 2/3 kernels captures and replays via CUDA Graph."""
    register_inkling2_relative_flex()
    apply_inkling2_patches()
    device = torch.device("cuda")
    torch.manual_seed(7)
    cfg = inkling2_loop_modeling.Inkling2LoopTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=128,
        num_hidden_layers=6,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=64,
        rel_extent=64,
        d_rel=16,
        num_local_experts=8,
        num_experts_per_tok=2,
        routed_scaling_factor=4.0,
        layer_types=["hybrid_sliding", "full_attention"] * 3,
        attn_implementation="inkling2_relative_flex",
        use_cache=False,
    )
    model = inkling2_loop_modeling.Inkling2LoopForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    # Replace stock non-SM90 MoE (which syncs offs to CPU on SM86) with Identity so this test isolates FlexAttention
    # + Wave 2/3 fused kernels under CUDA Graph capture on any CUDA GPU.
    for layer in model.model.layers:
        layer.mlp = nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.model.layers[2].self_attn.q_proj.parameters():
        p.requires_grad_(True)
    model.train()

    x = torch.randint(0, 256, (1, 128), device=device)

    def _call(ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long).unsqueeze(0)
        v = _tensor_version(pos)
        if v is not None:
            setattr(pos, SINGLE_DOCUMENT_VERSION_ATTR, v)
        setattr(pos, _CROSSING_TAPS_ATTR, {4: ()})
        setattr(pos, _RESTARTS_ATTR, False)
        return model.model(input_ids=ids, position_ids=pos, use_cache=False).last_hidden_state

    y_eager_out = _call(x)
    y_eager_out.sum().backward()
    y_eager = y_eager_out.detach().clone()
    del y_eager_out
    grad_eager = [p.grad.detach().clone() for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)

    cache = StaticLayerGraphCache(max_entries=1, warmup_iters=2)
    key = cache.make_key(id(model.model), -1, (x,))
    y_graph = cache.run_or_capture(key, model.model, (x,), _call)
    y_graph.sum().backward()
    grad_graph = [p.grad.detach().clone() for p in model.parameters() if p.requires_grad]
    assert cache.num_captured == 1
    assert cache.num_failed == 0
    assert (y_graph.float() - y_eager.float()).abs().max().item() <= 1e-4
    for g_g, g_e in zip(grad_graph, grad_eager, strict=True):
        assert (g_g.float() - g_e.float()).abs().max().item() <= 1e-4
    cache.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("length", "extent", "window", "wide_grad", "expect_replay"),
    [(384, 128, 128, False, True), (128, 512, 512, False, True), (256, 127, 127, False, False),
     (257, 128, 128, False, False), (256, 128, 64, False, False), (256, 128, 128, True, False)],
)
def test_rel_fa_private_bias_replay(monkeypatch, length, extent, window, wide_grad, expect_replay):
    """Caller-owned bias is immutable; only scratch projections may hold the band for dK and dV."""
    torch.manual_seed(1754)

    def rand(heads):
        return torch.randn(2, length, heads, 128, dtype=torch.bfloat16, device="cuda")

    q, k, v, do = rand(6), rand(2), rand(2), rand(6)
    bias = torch.randn(2, 6, length, extent, dtype=torch.bfloat16, device="cuda") * 0.25
    original = bias.clone()
    scaling = 128**-0.5
    out, lse = triton_rel_fa_fwd(q, k, v, bias, scaling, window - 1)
    dlse = torch.randn_like(lse) * 0.1
    # Select Hopper launch geometry without changing the CUDA device or Triton's compilation target.
    monkeypatch.setattr(fa, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setenv("HALO_SM90_REL_FA_REPLAY", "1")

    def run(private):
        return _triton_rel_fa_bwd_impl(
            q, k, v, bias, out, do, lse, dlse, scaling, window - 1,
            allow_split_gqa=False, dpb_dtype=torch.float32 if wide_grad else None, private_bias=private,
        )

    expected = run(False)
    assert torch.equal(original, bias)
    actual = run(True)
    assert torch.equal(original, bias) != expect_replay
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    ("batch", "length", "window_left", "hybrid", "expected"),
    [
        (1, 1024, 511, False, (False, True, True, True)),
        (1, 1024, None, False, (False, True, True, True)),
        (2, 512, 511, False, (False, True, True, True)),
        (1, 1025, 511, False, (False, False, False, False)),
        (16, 1024, 511, False, (False, False, False, False)),
        (16, 1024, None, False, (False, True, True, True)),
        (1, 2048, 511, False, (False, False, False, False)),
        (8, 2048, None, False, (False, True, True, False)),
        (5, 4096, None, False, (False, False, True, False)),
        (5, 4096, 511, False, (False, False, False, False)),
        (2, 8192, None, True, (False, False, False, False)),
        (1, 16384, None, True, (False, False, False, False)),
    ],
)
def test_sm90_relative_dispatch(monkeypatch, batch, length, window_left, hybrid, expected):
    names = ("REPLAY", "FUSED_BIAS", "FUSED_DREL", "FUSED_BWD_BIAS")

    def flags():
        return fa._sm90_rel_fa_replay(batch, length), *fa._sm90_rel_fa_fusions(batch, length, window_left, hybrid)

    for name in names:
        monkeypatch.delenv(f"HALO_SM90_REL_FA_{name}", raising=False)
    assert flags() == expected
    for i, name in enumerate(names):
        with monkeypatch.context() as mp:
            mp.setenv(f"HALO_SM90_REL_FA_{name}", "0" if expected[i] else "1")
            assert flags() == (*expected[:i], not expected[i], *expected[i + 1 :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("window_left", [511, None])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("wide,split", [(False, False), (False, True), (True, False), (True, True)])
def test_sm90_zero_bias_backward(monkeypatch, window_left, replay, wide, split):
    """Only P may allocate an extent-sized band. Compare all gradients to the materialized path."""
    torch.manual_seed(545)
    length, heads, extent = 1024, 24, 4096 if window_left is None else window_left + 1

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    q, k, v, do = (rand(1, length, h, 128).detach() for h in (heads, 8, 8, heads))
    rel = rand(1, length, heads, 16).transpose(1, 2).detach().requires_grad_()
    original = rel.detach().clone()
    sink = rand(1, heads, length)
    proj = rand(16, extent).detach() * 0.1
    for tensor in (q, k, v):
        tensor.requires_grad_()
    monkeypatch.setenv("HALO_SM90_SPLIT_GQA_DKDV", str(int(split)))
    monkeypatch.setenv("HALO_SHORT_SEQ_FP32_DPB", "0")
    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "1")
    monkeypatch.setenv("HALO_SM90_REL_FA_FUSED_BM64", str(int(wide)))

    def run(fused):
        for flag in ("FUSED_BIAS", "FUSED_DREL", "FUSED_BWD_BIAS"):
            monkeypatch.setenv(f"HALO_SM90_REL_FA_{flag}", str(int(fused)))
        monkeypatch.setenv("HALO_SM90_REL_FA_REPLAY", str(int(fused and replay)))
        out = fa._Inkling2FA4FactorizedSinkFunction.apply(q, k, v, rel, proj, sink, 128**-0.5, window_left)
        # Both backwards need the same split-GQA reduction (BF16 partials before the FP32 sum).
        monkeypatch.setattr(fa, "get_device_capability", lambda device: (9, 0))
        return out.detach(), *torch.autograd.grad(out, (q, k, v, rel, sink), do)

    bands = []

    class RecordBands(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            # Include flattened mm results, not just 4-D empty() allocations.
            if isinstance(result, torch.Tensor) and result.numel() >= heads * length * min(length, extent):
                bands.append((func, result.shape, result.dtype))
            return result

    expected = run(False)
    with RecordBands():
        actual = run(True)
    probability = (torch.ops.aten.new_empty.default, (1, heads, length, min(length, extent)), torch.float32)
    assert bands == ([probability] if replay else [])
    assert torch.equal(rel, original)
    for name, got, want in zip(("out", "dq", "dk", "dv", "drel", "dsink"), actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-2, atol=1.6e-2, msg=lambda m: name + m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("replay", [False, True])
def test_sm90_factorized_sink_gradcheck(monkeypatch, replay):
    """Check five independent derivatives of a score with two causal keys and a sink."""
    monkeypatch.setattr(fa, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setenv("HALO_SM90_REL_FA_REPLAY", str(int(replay)))
    monkeypatch.setenv("HALO_SHORT_SEQ_FP32_DPB", "0")
    q = torch.zeros((1, 128, 1, 128), device="cuda", dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[0, 1, 0, :8] = k[0, 0, 0, :8] = v[0, 0, 0, 0] = 1
    rel = torch.zeros((1, 1, 128, 16), device="cuda", dtype=q.dtype)
    proj = torch.zeros((16, 128), device="cuda", dtype=q.dtype)
    rel[0, 0, 1, 0] = 1
    proj[0, 1] = 0.5
    sink = torch.ones((1, 1, 128), device="cuda", dtype=q.dtype)

    def score(a, b, c, d, e):
        out = fa._Inkling2FA4FactorizedSinkFunction.apply(
            q * a, k * b, v * c, rel * d, proj, sink * e, 128**-0.5, None
        )
        return out[0, 1, 0, 0].double()

    inputs = tuple(torch.ones((), device="cuda", dtype=torch.float64, requires_grad=True) for _ in range(5))
    # Both perturbations must be representable after casting the inputs and output to BF16.
    assert torch.autograd.gradcheck(score, inputs, eps=0.125, atol=1.6e-2, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("split", "compact", "replay"), [
    (False, False, True), (True, False, True), (False, True, False), (False, True, True), (True, True, True),
])
def test_replay_factorized_sink_graph(monkeypatch, split, compact, replay):
    """Run the real kernels and replay with changed inputs: P must be regenerated, not saved across calls."""
    torch.manual_seed(545)
    length, extent = 384, 128

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    q, k, v = (rand(2, length, h, 128) for h in (6, 2, 2))
    rel = rand(2, length, 6, 16).transpose(1, 2).detach().requires_grad_()
    proj = rand(16, extent).detach() * 0.1
    sink = rand(2, 6, length)
    do = rand(2, 6, length, 128).detach().transpose(1, 2)
    inputs = (q, k, v, rel, sink)
    monkeypatch.setenv("HALO_SM90_SPLIT_GQA_DKDV", str(int(split)))
    monkeypatch.setenv("HALO_SHORT_SEQ_FP32_DPB", "0")
    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "1")
    # Use the native forward tile (128x128 exceeds Ampere's shared memory) and Hopper's backward grid.
    native = fa.get_device_capability

    def run(optimized):
        fused = optimized and compact
        monkeypatch.setenv("HALO_SM90_REL_FA_FUSED_BIAS", str(int(fused)))
        monkeypatch.setenv("HALO_SM90_REL_FA_FUSED_DREL", str(int(fused)))
        monkeypatch.setenv("HALO_SM90_REL_FA_FUSED_BWD_BIAS", str(int(fused)))
        if optimized and replay:
            monkeypatch.delenv("HALO_SM90_REL_FA_REPLAY", raising=False)
        else:
            monkeypatch.setenv("HALO_SM90_REL_FA_REPLAY", "0")
        monkeypatch.setattr(fa, "get_device_capability", (lambda device: (9, 0)) if fused else native)
        out = fa._Inkling2FA4FactorizedSinkFunction.apply(q, k, v, rel, proj, sink, 128**-0.5, extent - 1)
        monkeypatch.setattr(fa, "get_device_capability", lambda device: (9, 0))
        return out.detach(), *torch.autograd.grad(out, inputs, do)

    def compare(actual, expected):
        for name, got, want in zip(("out", "dq", "dk", "dv", "drel", "dsink"), actual, expected, strict=True):
            if compact:  # Different reduction tiles, and dK may use rounded P instead of stored dS.
                assert (got.float() - want.float()).norm() / want.float().norm() < 0.005, name
            else:
                torch.testing.assert_close(got, want, rtol=0, atol=0, msg=lambda m: name + m)

    expected = run(False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = run(True)
    torch.cuda.current_stream().wait_stream(stream)
    compare(eager, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run(True)
    for _ in range(2):
        with torch.no_grad():
            q.normal_()
            rel.normal_()
            do.normal_()
        expected = run(True)
        graph.replay()
        for got, want in zip(captured, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fp8", [False, True])
def test_far_fa3_precision_and_merge(monkeypatch, fp8):
    """Use a dense far attention oracle at the FA3 boundary, preserving the real near and merge kernels."""
    torch.manual_seed(7)
    batch, length, extent = 2, 192, 64
    q, k, v = (torch.randn(batch, length, h, 128, device="cuda", dtype=torch.bfloat16) for h in (6, 2, 2))
    pb = torch.randn(batch, 6, length, extent, device="cuda", dtype=q.dtype) * 0.1
    sink = torch.randn(batch, 6, length, device="cuda")
    scale = 128**-0.5
    monkeypatch.delenv("HALO_SM90_FA3_FP8_FWD", raising=False)
    monkeypatch.delenv("HALO_SM90_FA3_PACK_GQA", raising=False)
    if fp8:
        monkeypatch.setenv("HALO_SM90_FA3_FP8_FWD", "1")
        monkeypatch.setenv("HALO_SM90_FA3_PACK_GQA", "1")

    def far(qf, kf, vf, *args, **kwargs):
        assert kwargs["causal"] and args[-1] == scale
        assert kwargs["pack_gqa"] is (True if fp8 else None)
        for x, src, descale in zip((qf, kf, vf), (q[:, extent:], k[:, :-extent], v[:, :-extent]), args[-4:-1], strict=True):
            if fp8:
                assert x.dtype == torch.float8_e4m3fn
                torch.testing.assert_close(descale, torch.ones((batch, 2), device="cuda"))
                assert torch.equal(x.float(), src.to(torch.float8_e4m3fn).float())
            else:
                assert descale is None and x.data_ptr() == src.data_ptr()
        scores = (qf.float().transpose(1, 2) @ kf.float().transpose(1, 2).repeat_interleave(3, 1).transpose(2, 3)) * scale
        mask = torch.ones(scores.shape[-2:], device="cuda", dtype=torch.bool).triu(1)
        scores.masked_fill_(mask, -torch.inf)
        out = torch.softmax(scores, -1) @ vf.float().transpose(1, 2).repeat_interleave(3, 1)
        return out.transpose(1, 2).to(q.dtype), scores.logsumexp(-1)

    monkeypatch.setattr(fa, "_fa3_fwd", far)
    actual = fa._fa3_disjoint_rel_fa_fwd(q, k, v, pb, scale, sinks=sink, sink_strides=sink.stride())
    reference = triton_rel_fa_fwd(q, k, v, pb, scale, None, sinks=sink, sink_strides=sink.stride())
    # The prefix has only near keys: merge rescales the already-rounded BF16 near output.
    near, lse = triton_rel_fa_fwd(q, k, v, pb, scale, extent - 1)
    weight = torch.sigmoid(lse[..., :extent] - sink[..., :extent]).transpose(1, 2).unsqueeze(-1)
    torch.testing.assert_close(actual[0][:, :extent], (near[:, :extent] * weight).to(q.dtype), rtol=0, atol=0)
    torch.testing.assert_close(actual[1][..., :extent], torch.logaddexp(lse, sink)[..., :extent])
    for got, want in zip(actual, reference, strict=True):
        error = (got.float() - want.float()).norm() / want.float().norm()
        assert error < (0.05 if fp8 else 0.005)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_local_ab(monkeypatch):
    torch.manual_seed(14)
    native = fa.get_device_capability
    for n in (2048,):
        monkeypatch.setattr(fa, "get_device_capability", native)

        def rand(*dims):
            return torch.randn(*dims, device="cuda", dtype=torch.bfloat16)

        q, k, v, do = (rand(1, n, h, 128) for h in (24, 8, 8, 24))
        rel = rand(1, 24, n, 16)
        proj = rand(16, 1024) * 0.1
        scale = 128**-0.5

        def fwd():
            return fa.triton_rel_fa_fwd(q, k, v, rel @ proj, scale, 1023)

        out, lse = fwd()

        def measure(name, fn):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = fn()
            graph.replay()
            ms = []
            for _ in range(3):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(6):
                    graph.replay()
                end.record()
                end.synchronize()
                ms.append(round(start.elapsed_time(end) * 1000 / 6, 1))
            print(n, name, ms, "us")
            return tuple(x.clone() for x in result)

        measure("forward plus projection", fwd)
        monkeypatch.setattr(fa, "get_device_capability", lambda device: (9, 0))
        fused = measure("forward fused", lambda: fa.triton_rel_fa_fwd(q, k, v, rel, scale, 1023, factor_proj=proj))
        print("fwd error", float((out.float() - fused[0].float()).norm() / out.float().norm()))
        for replay, fuse in [(False, False), (True, False), (True, True)]:
            monkeypatch.setenv("HALO_SM90_REL_FA_REPLAY", str(int(replay)))

            def bwd():
                dr = torch.empty_like(rel) if fuse else None
                dq, dk, dv, ds, d = fa._triton_rel_fa_bwd_impl(
                    q,
                    k,
                    v,
                    rel @ proj,
                    out,
                    do,
                    lse,
                    None,
                    scale,
                    1023,
                    private_bias=True,
                    rel_grad=(proj, dr) if fuse else None,
                )
                return dq, dk, dv, dr if fuse else ds @ proj.T, d

            results = measure(("bwd", replay, fuse), bwd)
            if not replay:
                expected = results
            else:
                print(
                    "errors",
                    [
                        float((a.float() - b.float()).norm() / b.float().norm())
                        for a, b in zip(results, expected, strict=False)
                    ],
                )
                if not fuse:
                    assert all(torch.equal(a, b) for a, b in zip(results, expected, strict=False))
    for kernel in (
        fa._inkling2_rel_fa_fwd_kernel,
        fa._rel_fa_bwd_dq_dpb_kernel,
        fa._rel_fa_bwd_dkdv_kernel,
        fa._rel_fa_bwd_replay_kernel,
    ):
        for k in kernel.device_caches[0][0].values():
            print(kernel.__name__, k.n_regs, k.n_spills, k.metadata.shared)
