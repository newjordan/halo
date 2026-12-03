#!/usr/bin/env python
"""Unit tests for ``halo/kernels/fast_lora.py``: env toggle, exact forward/backward parity of
``_FastFrozenBaseLoRAFunction`` against reference fp32/bf16 LoRA linear, and safe CPU fallback."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.fast_lora import _FastFrozenBaseLoRAFunction, fast_lora_enabled


def test_fast_lora_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_FAST_LORA", raising=False)
    assert fast_lora_enabled()
    monkeypatch.setenv("HALO_FAST_LORA", "0")
    assert not fast_lora_enabled()
    monkeypatch.setenv("HALO_FAST_LORA", "1")
    assert fast_lora_enabled()


@pytest.mark.parametrize("with_bias", [False, True])
def test_fast_frozen_base_lora_parity(with_bias):
    torch.manual_seed(13)
    in_f, out_f, r = 32, 48, 8
    scaling = 2.0
    x_ref = torch.randn(2, 5, in_f, dtype=torch.bfloat16, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    base_w = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    base_b = torch.randn(out_f, dtype=torch.bfloat16) if with_bias else None
    a_ref = torch.randn(r, in_f, dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn(out_f, r, dtype=torch.float32, requires_grad=True)
    a_opt = a_ref.detach().clone().requires_grad_(True)
    b_opt = b_ref.detach().clone().requires_grad_(True)

    y_ref = (
        F.linear(x_ref, base_w, base_b)
        + F.linear(F.linear(x_ref, a_ref.to(torch.bfloat16)), b_ref.to(torch.bfloat16)) * scaling
    )
    y_opt = _FastFrozenBaseLoRAFunction.apply(x_opt, base_w, base_b, a_opt, b_opt, scaling)
    torch.testing.assert_close(y_opt, y_ref, atol=2e-2, rtol=2e-2)

    grad = torch.randn_like(y_ref)
    y_ref.backward(grad)
    y_opt.backward(grad)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(a_opt.grad, a_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(b_opt.grad, b_ref.grad, atol=5e-2, rtol=5e-2)
    assert a_opt.grad.dtype == torch.float32
    assert b_opt.grad.dtype == torch.float32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
