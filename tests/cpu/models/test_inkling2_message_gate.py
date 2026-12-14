"""Inkling-2-Mini message gate projections and norm hooks survive the patch."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels import message_gate, sm90_res_mg_cuda
from halo.models.families import inkling2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_message_gate_calls_each_projection_and_preserves_norm_hooks(dtype):
    config = SimpleNamespace(hidden_size=11, loop_gate_rank=5, rms_norm_eps=1e-6)
    gate = Inkling2LoopMessageGate(config).to(dtype)
    h = torch.randn(2, 3, 11, dtype=dtype, requires_grad=True)
    message = torch.randn_like(h, requires_grad=True)
    calls = []

    def record_projection(module, inputs):
        calls.append(module)

    def shift_norm(module, inputs, out):
        calls.append(module)
        return out + 0.125

    linears = (gate.down_proj, gate.forget_gate_proj, gate.message_gate_proj)
    for linear in linears:
        linear.register_forward_pre_hook(record_projection)
    gate.norm.register_forward_hook(shift_norm)

    with mock.patch.object(inkling2, "supports_fused_message_gate", return_value=True) as supports:
        actual = inkling2._message_gate_forward(gate, h, message)
    supports.assert_not_called()
    assert calls == [gate.norm, gate.norm, *linears]

    h32, m32 = h.float(), message.float()
    z = gate.down_proj(torch.cat((gate.norm(h32), gate.norm(m32)), -1).to(dtype))
    fg, mg = (linear(z.to(linear.weight.dtype)).float().tanh() for linear in linears[1:])
    expected = (1 - fg) * h32 + mg * m32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    inputs = (h, message, *gate.parameters())
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad), atol=0, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shared", [False, True])
def test_sm90_gate_projection_strides_and_saved_rms(shared):
    if sm90_res_mg_cuda.load_kernels(torch.device("cuda")) is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(419)
    rows, width, rank = 35, 2304, 64
    h = torch.randn(rows, 4, width, device="cuda").unbind(1)[: 1 if shared else 3]
    m = torch.randn(rows, 4, width, device="cuda", dtype=torch.bfloat16).unbind(1)[:3]
    wh, wm = torch.randn(2, 3, width, rank, device="cuda", dtype=torch.bfloat16) * width**-0.5
    bias = torch.randn(3, rank, device="cuda", dtype=torch.bfloat16)
    ih = torch.empty(len(h), rows, device="cuda")
    im = torch.empty(3, rows, device="cuda")
    uh, um = torch.empty(2, 3, rows, rank, device="cuda")
    gh = torch.empty_like(uh, dtype=torch.bfloat16)
    kwargs = {} if shared else {"messages": m, "wm": wm, "bias": bias, "im": im, "um": um, "gh": gh}
    assert sm90_res_mg_cuda.try_down(h, wh, 1e-6, ih, uh, **kwargs)
    for group, w, inv, u in [(h, wh, ih, uh)] + ([] if shared else [(m, wm, im, um)]):
        x = torch.stack(group).float()
        rms = torch.rsqrt(x.square().mean(-1) + 1e-6)
        torch.testing.assert_close(inv, rms, rtol=1e-6, atol=1e-6)
        # MMA rounds inputs to BF16 only after the FP32 sum of squares.
        proj = x.bfloat16().float() @ w.float()
        torch.testing.assert_close(u, proj * rms.unsqueeze(-1), rtol=1e-4, atol=3e-5)
    if shared:
        # Q/K/V may be slices of different projections, with distinct strides.
        m = tuple(torch.randn(rows, stride, device="cuda")[:, :width] for stride in (width, 2 * width, 4 * width))
        saved_h = uh.clone()
        assert sm90_res_mg_cuda.try_down(h, wh, 1e-6, ih, uh, messages=m, wm=wm, bias=bias, im=im, um=um, gh=gh)
        torch.testing.assert_close(uh, saved_h, rtol=0, atol=0)
        x = torch.stack(m).float()
        inv = torch.rsqrt(x.square().mean(-1) + 1e-6)
        torch.testing.assert_close(im, inv, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(um, (x.bfloat16().float() @ wm.float()) * inv.unsqueeze(-1), rtol=1e-4, atol=3e-5)
    assert torch.equal(gh, (uh + um + bias[:, None].float()).bfloat16())
    if shared:
        assert sm90_res_mg_cuda.try_down(h, wh, 1e-6, None, uh, messages=m, wm=wm, gh=gh)
        assert torch.equal(gh, (uh + um).bfloat16())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm90_gate_starts_at_1024_rows_and_replays():
    device = torch.device("cuda")
    if sm90_res_mg_cuda.load_kernels(device) is None:
        pytest.skip("Native Inkling kernels unavailable")
    sm90_res_mg_cuda.warm_kernels(device)
    width = 2304
    h = torch.ones(1024, width, device=device, dtype=torch.bfloat16)
    w = torch.ones(width, device=device, dtype=h.dtype)
    logits = torch.zeros(3, 1024, 2 * width, device=device, dtype=h.dtype)
    out = tuple(torch.empty_like(h) for _ in range(3))
    assert not sm90_res_mg_cuda.try_gate(
        (h[:-1],), (h[:-1],) * 3, (w,), logits[:, :-1].contiguous(), None, None, out=tuple(y[:-1] for y in out),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert sm90_res_mg_cuda.try_gate((h,), (h,) * 3, (w,), logits, None, None, eps=1e-6, out=out)
    h.neg_()
    graph.replay()
    for y in out:
        torch.testing.assert_close(y, h, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shared", [None, True, False])
def test_rank64_gate_strided_output_gradients_match_triton(shared, monkeypatch):
    torch.manual_seed(557)
    rows, width, rank = 1024, 2304, 64
    branches = 1 if shared is None else 3
    states = tuple(torch.randn(1, rows, width, device="cuda", requires_grad=True) for _ in range(1 if shared else branches))
    messages = torch.randn(1, rows, 4, width, device="cuda", requires_grad=True).unbind(2)[:branches]
    norms = tuple(torch.ones(width, device="cuda", dtype=torch.bfloat16) for _ in states)
    grads = tuple(
        torch.randn(1, rows, width + 8 * (i + 1), device="cuda", dtype=torch.bfloat16)[..., :width]
        for i in range(branches)
    )

    def weight(n, k):
        return torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5

    weights = tuple(
        (weight(rank, 2 * width), None, weight(width, rank), None, weight(width, rank), None) for _ in messages
    )

    def evaluate(dy):
        if branches == 1:
            out = (message_gate.fused_rank64_message_gate_rms_norm_cast(
                states[0], messages[0], 1e-6, *weights[0], norms[0], 1e-6, torch.bfloat16,
            ),)
        else:
            out = message_gate.fused_rank64_qkv_message_gate_rms_norm_cast(
                states[0], *messages, 1e-6, *weights, norms[0], 1e-6, torch.bfloat16,
                kv_states=None if shared else states[1:], kv_norms=None if shared else norms[1:],
            )
        return (*out, *torch.autograd.grad(out, (*states, *messages), dy))

    native = sm90_res_mg_cuda.load_kernels(states[0].device) is not None
    with mock.patch.object(sm90_res_mg_cuda, "try_gate", wraps=sm90_res_mg_cuda.try_gate) as launch:
        actual = evaluate(grads)
    if native:
        assert len(launch.call_args_list) == 3
        for call in launch.call_args_list[1:]:
            assert [t.data_ptr() for t in call.kwargs["dy"]] == [t.data_ptr() for t in grads]
    monkeypatch.setattr(sm90_res_mg_cuda, "load_kernels", lambda device: None)
    expected = evaluate(tuple(g.contiguous() for g in grads))
    for got, ref in zip(actual, expected, strict=True):
        a, b = got.float().flatten(), ref.float().flatten()
        assert torch.nn.functional.cosine_similarity(a, b, dim=0) > 0.9999
        torch.testing.assert_close(a.norm(), b.norm(), rtol=1e-3, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
