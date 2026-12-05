"""Message gate fallback parity and fp64 checks of the fused derivative formulas."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.message_gate import fused_dual_rms_norm_cat, fused_tanh_message_blend


def _finite_difference_error(fn, inputs, derivatives):
    output = fn(*inputs)
    dy = torch.arange(1, output.numel() + 1, dtype=torch.float64).reshape(output.shape) / 10

    def loss():
        return (fn(*inputs) * dy).sum()

    step = 1e-5
    errors = []
    for x, expected in zip(inputs, derivatives, strict=True):
        numerical = torch.empty_like(x)
        for idx in range(x.numel()):
            cell = x.view(-1)[idx]
            original = cell.item()
            cell.fill_(original + step)
            plus = loss()
            cell.fill_(original - step)
            minus = loss()
            cell.fill_(original)
            numerical.view(-1)[idx] = (plus - minus) / (2 * step)
        errors.append((numerical - expected).abs().max().item())
    return max(errors)


def test_dual_rms_analytical_backward():
    eps = 1e-6
    inputs = tuple(
        torch.randn(2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)) for seed in (1, 2)
    )
    dy = torch.arange(1, 21, dtype=torch.float64).reshape(2, 10) / 10

    def norm(x):
        return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()

    def dual(h, m):
        return torch.cat((norm(h), norm(m)), -1)

    grads = []
    for x, grad in zip(inputs, dy.chunk(2, -1), strict=True):
        inv = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
        y = x * inv
        grads.append(inv * (grad - y * (grad * y).mean(-1, keepdim=True)))
    error = _finite_difference_error(dual, inputs, grads)
    print(f"dual RMSNorm finite-difference max error: {error:.3e}")
    assert error < 1e-8


def test_tanh_blend_analytical_backward():
    inputs = tuple(
        torch.randn(2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)) for seed in range(4)
    )
    h, m, fg, mg = inputs
    f, g = fg.tanh(), mg.tanh()
    dy = torch.arange(1, 11, dtype=torch.float64).reshape(2, 5) / 10

    def blend(h, m, fg, mg):
        return (1 - fg.tanh()) * h + mg.tanh() * m

    grads = (dy * (1 - f), dy * g, (-dy * h) * (1 - f.square()), (dy * m) * (1 - g.square()))
    error = _finite_difference_error(blend, inputs, grads)
    print(f"tanh blend finite-difference max error: {error:.3e}")
    assert error < 1e-8


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("eps", [None, 1e-6])
def test_cpu_gate_forward_and_backward_match_eager(dtype, eps):
    h = torch.randn(2, 3, 7, dtype=dtype).requires_grad_()
    m = torch.randn(2, 3, 4, 7, dtype=dtype)[:, :, 2].requires_grad_()
    fg, mg = (torch.randn_like(h).requires_grad_() for _ in range(2))
    inputs = (h, m, fg, mg)
    dual = fused_dual_rms_norm_cat(h, m, eps, dtype)
    ref_dual = torch.cat([F.rms_norm(x.float(), (7,), None, eps) for x in (h, m)], -1).to(dtype)
    blend = fused_tanh_message_blend(*inputs)
    ref_blend = (1 - fg.float().tanh()) * h.float() + mg.float().tanh() * m.float()
    for actual, expected, targets in ((dual, ref_dual, inputs[:2]), (blend, ref_blend, inputs)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, targets, grad), torch.autograd.grad(expected, targets, grad), rtol=0, atol=0
        )


def test_packed_up_proj_cache_handles_none_to_tensor_bias():
    from halo.kernels.message_gate import _get_packed_qkv_mg_weights, _get_packed_up_proj  # noqa: PLC0415

    fw = torch.randn(16, 4, dtype=torch.float32)
    mw = torch.randn(16, 4, dtype=torch.float32)
    fb = torch.randn(16, dtype=torch.float32)
    mb = torch.randn(16, dtype=torch.float32)
    pw0, pb0 = _get_packed_up_proj(fw, None, mw, None, torch.bfloat16)
    assert pb0 is None and pw0.shape == (32, 4)
    pw1, pb1 = _get_packed_up_proj(fw, fb, mw, mb, torch.bfloat16)
    assert pb1 is not None and pb1.shape == (32,) and pw1.shape == (32, 4)

    dw = tuple(torch.randn(4, 32, dtype=torch.float32) for _ in range(3))
    fgw = tuple(torch.randn(16, 4, dtype=torch.float32) for _ in range(3))
    mgw = tuple(torch.randn(16, 4, dtype=torch.float32) for _ in range(3))
    none3 = (None, None, None)
    _get_packed_qkv_mg_weights(dw, none3, fgw, none3, mgw, none3)
    fb3 = tuple(torch.randn(16, dtype=torch.float32) for _ in range(3))
    mb3 = tuple(torch.randn(16, dtype=torch.float32) for _ in range(3))
    packed = _get_packed_qkv_mg_weights(dw, none3, fgw, fb3, mgw, mb3)
    assert packed[-1] is not None and packed[-1].shape == (3, 32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
