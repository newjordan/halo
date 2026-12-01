"""Inkling-2-Mini message gate projections and norm hooks survive the patch."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
