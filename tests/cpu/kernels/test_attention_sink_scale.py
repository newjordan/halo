"""Attention sink layout, eager fallback and fp64 checks of the fused derivatives."""

import pytest
import torch

from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose


@pytest.mark.parametrize("shared", [True, False])
def test_sink_analytical_backward(shared):
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(2, 3, 2, 4, dtype=torch.float64, generator=generator)
    lse = torch.randn(x.shape[:-1], dtype=torch.float64, generator=generator)
    sink = torch.randn((1, 3, 1) if shared else lse.shape, dtype=torch.float64, generator=generator)
    dy = torch.randn(2, 2, 3, 4, dtype=torch.float64, generator=generator)
    s = (lse - sink).sigmoid()
    grad = dy.transpose(1, 2)
    dlse = (grad * x).sum(-1) * ((1 - s) * s)
    grads = (grad * s.unsqueeze(-1), dlse, -dlse.sum((0, 2), keepdim=True) if shared else -dlse)

    def loss():
        return ((x * (lse - sink).sigmoid().unsqueeze(-1)).transpose(1, 2) * dy).sum()

    error = 0.0
    step = 1e-5
    for tensor, expected in zip((x, lse, sink), grads, strict=True):
        for i, derivative in enumerate(expected.flatten()):
            cell = tensor.view(-1)[i]
            original = cell.item()
            cell.fill_(original + step)
            plus = loss()
            cell.fill_(original - step)
            minus = loss()
            cell.fill_(original)
            error = max(error, abs(((plus - minus) / (2 * step) - derivative).item()))
    print(f"{'shared' if shared else 'dense'} sink finite-difference max error: {error:.3e}")
    assert error < 1e-8


@pytest.mark.parametrize("sink_shape", [(3,), (3, 1), (1, 3, 1), (2, 3, 5), (2, 3, 5, 1)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("train_sinks", [True, False])
def test_cpu_sink_scale_matches_eager(sink_shape, dtype, train_sinks):
    x = torch.randn(2, 7, 3, 4, dtype=dtype).transpose(1, 2)[:, :, :5].requires_grad_()
    lse = torch.randn(2, 3, 7)[:, :, :5]
    lse[:, :, 0] = -torch.inf
    lse.requires_grad_()
    sinks = torch.randn(sink_shape, dtype=dtype).requires_grad_(train_sinks)
    actual = fused_attention_sink_scale_transpose(x, lse, sinks)
    heads = x.shape[1]
    sink_logits = sinks.reshape(1, heads, 1) if sinks.numel() == heads else sinks.reshape_as(lse)
    expected = (x.float() * (lse - sink_logits.float()).sigmoid().unsqueeze(-1)).to(dtype).transpose(1, 2)
    assert actual.is_contiguous()
    assert not torch.count_nonzero(actual[:, 0])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, lse, sinks) if train_sinks else (x, lse)
    dy = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy), rtol=0, atol=0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
