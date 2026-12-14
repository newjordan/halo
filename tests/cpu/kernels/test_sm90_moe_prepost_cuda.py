"""Dense Hopper expert transforms: bitwise Triton parity, graph replay, and local bandwidth."""

from __future__ import annotations

import itertools
import statistics
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from halo.kernels import sm90_moe_prepost_cuda as native
from halo.kernels import sm100_frozen_moe as moe
from halo.kernels.fused_glu import GluCombine

_H, _I, _K, _E = 2304, 1152, 8, 128


def test_partial_compaction(monkeypatch):
    monkeypatch.setenv("HALO_SM90_COMPACT_FP8_BWD", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layers = []
    for _ in range(24):
        mlp = SimpleNamespace()
        for name in ("_sm100_fp8_w1", "_sm100_fp8_w2"):
            bank = torch.zeros((2, 8, 8), dtype=torch.float8_e4m3fn), torch.ones(2, 8)
            setattr(mlp, name, (bank, bank))
        layers.append(SimpleNamespace(mlp=mlp))
    model = SimpleNamespace(layers=layers, config=SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18))
    compact = moe.compact_sm100_frozen_fp8_bwd_weights
    assert compact(model, max_layers=0) == 0
    assert compact(model, outer_only=True) == 12
    assert compact(model, max_layers=4) == 4
    for index, layer in enumerate(layers):
        for name in ("_sm100_fp8_w1", "_sm100_fp8_w2"):
            fwd, bwd = getattr(layer.mlp, name)
            assert (bwd is not None) == (10 <= index < 18)
            if bwd is None:
                assert getattr(layer.mlp, name + "_sf") is fwd[1]
    assert compact(model, outer_only=True, max_layers=2) == 0
    assert compact(model, max_layers=1) == 1
    assert compact(model) == 7
    assert compact(model) == 0
    with pytest.raises(ValueError, match="max_layers"):
        compact(model, max_layers=-1)


@pytest.mark.parametrize("tokens,flags", [
    (1024, (False, False)), (2048, (False, True)), (4096, (False, True)), (8192, (True, True)),
])
def test_explicit_accumulation_forward_and_backward(monkeypatch, tokens, flags):
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM", "1")
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", "1")
    monkeypatch.setattr(moe, "_scaled_grouped_mm_fast_accum_supported", None)
    calls = []

    def record(*_args, offs, out_dtype, use_fast_accum):
        assert out_dtype == torch.bfloat16
        calls.append(use_fast_accum)

    monkeypatch.setattr(torch, "_scaled_grouped_mm", record, raising=False)
    w1, w2 = moe._sm90_fp8_fast_accum_flags(tokens, tma=True)
    assert (w1, w2) == flags
    mm = moe._run_scaled_grouped_mm
    for flag in (w1, w2):
        mm(None, None, None, None, None, fast_accum=flag)
    for flag in (w2, w1):
        moe._backward_mm(mm, None, None, None, None, (None, None), flag)
    assert calls == [w1, w2, w2, w1]
    assert moe._sm90_fp8_fast_accum_flags(16384) == (True, True)
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", str(tokens + 1))
    assert moe._sm90_fp8_fast_accum_flags(tokens, tma=True) == (False, False)
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", "1")
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM", "0")
    assert moe._sm90_fp8_fast_accum_flags(4096) == (False, False)


def test_hybrid_compact_dgrad_uses_forward_bank(monkeypatch):
    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "1")
    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "sm90_fp8_hybrid")
    monkeypatch.delenv("HALO_SM90_MOE_W4", raising=False)
    mode = moe.sm100_frozen_moe_mode()
    assert mode == "sm90_fp8_hybrid"
    fwd = (object(), object())
    bwd = (object(), object())
    with patch.object(moe, "grouped_fp8_mm") as tma, patch.object(moe, "_run_scaled_grouped_mm") as scaled:
        for tokens in (1024, 2048, 4096, 16384, 20480):
            mm = moe._ragged_mm(mode, tokens)
            assert mm is (tma if tokens <= 2048 else scaled)
            moe._backward_mm(mm, None, None, None, None, bwd, False)
            mm.assert_called_with(None, bwd[0], None, bwd[1], None, fast_accum=False)
            compact = moe._ragged_mm(mode, tokens, compact=True)
            moe._backward_mm(compact, None, None, None, fwd, None, True)
            tma.assert_called_with(None, fwd[0], None, fwd[1], None, fast_accum=True, transpose=True)
            assert moe._ragged_mm("scaled_fp8", tokens, compact=True) is scaled


@pytest.mark.parametrize("tokens", [1024, 2048, 4096, 4097, 8192, 16384, 20480, 32768])
@pytest.mark.parametrize("compact_w1, compact_w2", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("enabled,min_tokens", [(True, 1), (False, 1), (True, 8192)])
def test_default_layer_dispatch(monkeypatch, tokens, compact_w1, compact_w2, enabled, min_tokens):
    """Compaction changes only the dgrad that lost its bank, not either forward product."""
    monkeypatch.setenv("HALO_SM90_REMAT_D1_FP8", "1")
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM", str(int(enabled)))
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", str(min_tokens))
    rows = tokens * _K
    routes = (None, None, None, None, rows, None, None)
    monkeypatch.setattr(moe, "_build_direct_ragged_routing_impl", Mock(return_value=routes))
    monkeypatch.setattr(moe, "_gather_cast_rowwise_fp8", Mock(return_value=(None, None)))
    monkeypatch.setattr(moe, "_weighted_unpermute_psum_fwd", Mock())
    glu = Mock(return_value=(None, None, None, None))
    monkeypatch.setattr(moe, "_fused_softcapped_glu_cast_rowwise_fp8", glu)
    bank = (object(), object())
    w1 = (bank, None if compact_w1 else bank)
    w2 = (bank, None if compact_w2 else bank)
    ctx = Mock()
    with patch.object(moe, "_tma_scaled_mm") as tma, patch.object(moe, "_run_scaled_grouped_mm") as scaled:
        moe._ScaledGroupedMMDirectFrozenMoE.forward(
            ctx, torch.empty(tokens, 1), torch.empty(tokens, _K), None, w1, w2, None, _E, True, True, "scaled_fp8"
        )
        allowed = enabled and tokens >= min_tokens
        fast = allowed and tokens > 1024
        scaled.assert_not_called()
        assert tma.call_count == 2
        assert all(c.kwargs["fast_accum"] is fast for c in tma.call_args_list)
        assert tma.call_args_list[0].kwargs.get("scale_a_first", False) is (tokens == 2048 or 4096 < tokens <= 8192)
        assert (ctx.w1_mm is scaled) == compact_w1
        assert (ctx.w2_mm is scaled) == compact_w2
        assert (ctx.fa_w1, ctx.fa_w2) == (allowed, fast)
        assert glu.call_args.kwargs["save_d1_fp8"]
        assert glu.call_args.kwargs["dense_routes"]


def test_cold_capture_never_builds(monkeypatch):
    monkeypatch.setattr(native, "_libraries", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with patch.object(native, "_build", return_value=None) as build:
        assert native.get_moe_prepost_cuda(torch.device("cuda")) is None
        build.assert_not_called()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        for _ in range(2):
            assert native.get_moe_prepost_cuda(torch.device("cuda")) is None
        build.assert_called_once_with((9, 0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_e4m3_rounding_without_nvcc(monkeypatch):
    """On SM86 also check software E4M3 against PyTorch, independent of the native conversion."""
    monkeypatch.setattr(native, "get_moe_prepost_cuda", lambda device: None)
    codes = torch.arange(127, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).float()
    ties = (codes[1:] + codes[:-1]) / 2
    values = torch.cat((codes, ties, -codes, -ties)).to(torch.bfloat16)
    src = values.repeat(_H // values.numel() + 1)[:_H].view(1, _H)
    route = torch.zeros(1, dtype=torch.int32, device="cuda")
    got, scale = moe._gather_cast_rowwise_fp8(src, route, _H, dense_routes=True)
    assert torch.equal(scale, torch.ones_like(scale))
    assert torch.equal(got.view(torch.uint8), src.float().to(torch.float8_e4m3fn).view(torch.uint8))
    zero, scale = moe._gather_cast_rowwise_fp8(
        torch.zeros_like(src), route, _H, dense_routes=True, floor=moe.GRADIENT_AMAX_FLOOR
    )
    assert scale.item() == 0 and (zero.float() == 448).all()


@pytest.fixture(scope="module")
def cuda_stream():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((8, 6), (9, 0)):
        pytest.skip("SM86 or SM90 CUDA required")
    if native.get_moe_prepost_cuda(torch.device("cuda")) is None:
        pytest.skip("Native CUDA build tools unavailable")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        yield stream


def _exact(actual, expected):
    assert len(actual) == len(expected)
    for got, ref in zip(actual, expected, strict=True):
        if ref is None:
            assert got is None
            continue
        assert got.dtype == ref.dtype and got.shape == ref.shape
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
        if got.dtype == torch.bfloat16 or (got.dtype == torch.float32 and got.ndim == 2 and got.shape[1] == _K):
            cosine = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0)
            assert cosine > 0.9999


def _capture(fn):
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    outputs = fn()
    graph.capture_end()
    return graph, outputs


def _time_replay(graph):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    begin = time.perf_counter()
    for _ in range(5):
        graph.replay()
    end.record()
    end.synchronize()
    return (time.perf_counter() - begin) * 1e6 / 5, start.elapsed_time(end) * 1000 / 5


def _compare(label, fn, traffic):
    # Both sides use the same dense routing and allocations. Only the native loader is disabled for the reference.
    with patch.object(native, "get_moe_prepost_cuda", return_value=None):
        reference = fn()
        triton_graph, triton_outputs = _capture(fn)
    dispatch = native.launch

    def require_launch(*args):
        launched = dispatch(*args)
        assert launched, label
        return launched

    with patch.object(native, "launch", side_effect=require_launch) as launch:
        actual = fn()
        cuda_graph, captured = _capture(fn)
        assert launch.call_count == 2
        # Mock call histories otherwise keep previous graph pools alive across large batches.
        launch.reset_mock()
    _exact(actual, reference)
    triton_graph.replay()
    cuda_graph.replay()
    _exact(captured, reference)
    _exact(triton_outputs, reference)
    # Interleave measurements, including one warm replay above, on the same stream and unchanged data.
    timings = [[], []]
    for i in range(3):
        for side in (i % 2, 1 - i % 2):
            timings[side].append(_time_replay((triton_graph, cuda_graph)[side]))
    (tw, tg), (cw, cg) = [tuple(map(statistics.median, zip(*samples, strict=True))) for samples in timings]
    print(
        f"{label} Triton/CUDA wall {tw:.1f}/{cw:.1f} us ({tw / cw:.2f}x), GPU {tg:.1f}/{cg:.1f} us "
        f"({tg / cg:.2f}x), logical {traffic / tg / 1000:.0f}/{traffic / cg / 1000:.0f} GB/s"
    )
    return actual


@pytest.mark.parametrize("tokens", [1024, 2048, 4096, 16384, 20480])
def test_dense_prepost(cuda_stream, tokens):
    # A new capture cannot reclaim cached private pools from the previous parameter size.
    torch.cuda.empty_cache()
    torch.manual_seed(421)
    n = tokens * _K
    experts = torch.randint(_E, (tokens, _K), device="cuda")
    weights = torch.randn((tokens, _K), device="cuda")
    weights[0, 0] = 0
    _, src, w, inv, _, exp, slot = moe._build_direct_ragged_routing_impl(
        experts, weights, _E, with_src_exp=True, with_src_slot=True
    )
    glu = GluCombine.softcapped_silu(10.0, 8.0)
    d1 = torch.randn((n, _H), device="cuda", dtype=torch.bfloat16)
    d1[0].zero_()
    d1[1].mul_(1e-8)
    dy = torch.randn((n, _I), device="cuda", dtype=torch.bfloat16)
    dy[2].zero_()
    ws = torch.rand((_E, _H), device="cuda")
    for save in (False, True):

        def forward(save=save):
            return moe._fused_softcapped_glu_cast_rowwise_fp8(d1, src, glu, dense_routes=True, save_d1_fp8=save)

        _, _, saved, sf = _compare(
            f"{tokens} GLU save={save}",
            forward,
            n * (2 * _H + _I + 4 + save * (_H + 8)),

        )
        for scale, dw in itertools.product((False, True), repeat=2):

            def backward(scale=scale, dw=dw):
                grad = torch.empty_like(weights, dtype=torch.float32 if save else torch.bfloat16) if dw else None
                outputs = moe._fused_softcapped_glu_bwd_cast_rowwise_fp8(
                    saved if save else d1,
                    dy,
                    src,
                    glu,
                    dense_routes=True,
                    d1_scale=sf,
                    src_exp=exp if scale else None,
                    w_scale=ws if scale else None,
                    weights_sorted=w,
                    src_slot=slot if dw else None,
                    d_weights=grad,
                )
                return *outputs, grad

            traffic = n * ((3 - save) * _H + 2 * _I + save * 8 + 8 + scale * (4 * _H + 2) + dw * (8 if save else 6))
            _compare(f"{tokens} backward fp8={save} scale={scale} dw={dw}", backward, traffic)
    for scale, weighted in ((False, False), (True, False), (True, True)):

        def gather(scale=scale, weighted=weighted):
            return moe._gather_cast_rowwise_fp8(
                d1[:tokens],
                src,
                _H,
                dense_routes=True,
                packed_inv=inv,
                weights_sorted=w if weighted else None,
                src_exp=exp if scale else None,
                w_scale=ws if scale else None,
                floor=moe.GRADIENT_AMAX_FLOOR if scale else moe.REFERENCE_AMAX_FLOOR,
            )

        traffic = n * (_H + 8) + (n if scale else tokens) * 2 * _H + n * (scale * (4 * _H + 2) + weighted * 4)
        _compare(f"{tokens} gather scale={scale} weight={weighted}", gather, traffic)
    traffic = n * (2 * _H + 4) + tokens * 2 * _H
    _compare(
        f"{tokens} weighted",
        lambda: (moe._weighted_unpermute_psum_fwd(d1, w, inv, dense_routes=True, k_bits=moe._DIRECT_K_BITS),),
        traffic + 4 * n,
    )
    _compare(f"{tokens} reduce", lambda: (moe._reduce_topk_psum(d1, inv),), traffic)


@pytest.mark.parametrize("n", [1, 6, 7, 1024 * _K])
def test_saved_glu_replay_with_new_inputs(cuda_stream, n):
    """Replay the FP8 save/restore pair in one graph after changing both activations and route weights."""
    src = torch.arange(n, device="cuda", dtype=torch.int32) // _K
    slot = torch.randperm(n, device="cuda", dtype=torch.int32)
    d1 = torch.randn((n, _H), device="cuda", dtype=torch.bfloat16)
    grad = torch.randn((n, _I), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(n, device="cuda")
    glu = GluCombine.softcapped_silu(10.0, 10.0)

    def pair():
        out, scale, saved, sf = moe._fused_softcapped_glu_cast_rowwise_fp8(
            d1, src, glu, dense_routes=True, save_d1_fp8=True
        )
        dw = torch.empty_like(weights)
        dx, dx_scale = moe._fused_softcapped_glu_bwd_cast_rowwise_fp8(
            saved, grad, src, glu, dense_routes=True, d1_scale=sf, weights_sorted=weights, src_slot=slot, d_weights=dw
        )
        return out, scale, dx, dx_scale, dw

    pair()
    graph, outputs = _capture(pair)
    for _ in range(2):
        d1.normal_()
        weights.normal_()
        # Give the last vector in each subwarp a different peak, including in a short CTA.
        d1[:, _I - 1] = torch.arange(n, device="cuda") % 4 + 5
        d1[:, -1] = 12 - d1[:, _I - 1]
        graph.replay()
        with patch.object(native, "get_moe_prepost_cuda", return_value=None):
            _exact(outputs, pair())


@pytest.mark.parametrize("width", [_H, _I])
def test_transpose(cuda_stream, width):
    bank = torch.randint(256, (_E, _H, width), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
    (actual,) = _compare(f"transpose {width}", lambda: (moe._fp8_transpose_3d(bank),), 2 * bank.numel())
    assert torch.equal(actual.view(torch.uint8), bank.view(torch.uint8).transpose(1, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
