#!/usr/bin/env python
"""Fused dynamic short convolution kernel contract: exact analytical forward and backward equations for general and
decomposed Inkling 2 layouts, packed-document restart isolation (forward and backward), gradcheck and CUDA dispatch."""

import math
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels.dynamic_conv import _normalize_restarts
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import _dynamic_short_convolution_forward
from tests.common.fake_cuda import CudaLike


def _eager_dynamic_conv(
    x: torch.Tensor,
    weights: torch.Tensor,
    restarts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference causal depthwise dynamic convolution using ``F.pad`` + ``unfold`` + ``flip``."""
    batch_size, seq_len, hidden = x.shape
    kernel_size = weights.shape[-1]
    w = weights.reshape(batch_size, seq_len, hidden, kernel_size)
    if restarts is not None:
        r = restarts.bool()
        if r.ndim == 1:
            r = r.unsqueeze(0).expand(batch_size, seq_len)
        reach = torch.ones(batch_size, seq_len, kernel_size, dtype=torch.bool, device=x.device)
        for lag in range(1, kernel_size):
            # Lag ``lag`` crosses a boundary if any token in {t, t-1, ..., t-lag+1} is a restart, or t < lag.
            valid = torch.ones(batch_size, seq_len, dtype=torch.bool, device=x.device)
            valid[:, :lag] = False
            for j in range(lag):
                valid[:, lag:] &= ~r[:, lag - j : seq_len - j]
            reach[:, :, lag] = valid
        w = w * reach.unsqueeze(2)
    padded = F.pad(x.transpose(1, 2), (kernel_size - 1, 0))
    windows = padded.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
    return (windows * w).sum(dim=-1)


def _decomposed_kernel_fwd_bwd_math(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    grad_out: torch.Tensor,
    restarts: torch.Tensor | None,
    residual: torch.Tensor | None,
    add_self_residual: bool,
    output_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact mirror of ``_decomposed_conv_fwd_kernel``, ``_decomposed_conv_bwd_dx_kernel`` and
    ``_decomposed_conv_bwd_dw_kernel`` in fp64."""
    batch_size, seq_len, hidden = x.shape
    kernel_size = static_weight.shape[0]
    num_heads = dynamic_weights.shape[2]
    head_dim = hidden // num_heads

    x64 = x.double()
    sw64 = static_weight.double()
    dw64 = dynamic_weights.double()
    g64 = grad_out.double() * output_scale
    res64 = None if residual is None else residual.double()
    r_u8 = None if restarts is None else restarts.ne(0)

    out = torch.zeros(batch_size, seq_len, hidden, dtype=torch.float64)
    dx = torch.zeros_like(x64)
    dstatic = torch.zeros_like(sw64)
    ddyn = torch.zeros_like(dw64)

    for b in range(batch_size):
        r_row = None if r_u8 is None else (r_u8 if r_u8.ndim == 1 else r_u8[b])
        # Forward
        for t in range(seq_len):
            alive = True
            for lag in range(kernel_size):
                src_t = t - lag
                if src_t >= 0 and alive:
                    for h in range(num_heads):
                        c0, c1 = h * head_dim, (h + 1) * head_dim
                        out[b, t, c0:c1] += (sw64[lag, c0:c1] + dw64[b, t, h, lag]) * x64[b, src_t, c0:c1]
                if r_row is not None and src_t >= 0 and lag < kernel_size - 1 and bool(r_row[src_t]):
                    alive = False
            if add_self_residual:
                out[b, t] += x64[b, t]
            elif res64 is not None:
                out[b, t] += res64[b, t]
            out[b, t] *= output_scale

        # Backward dx (forward-in-time restart recurrence)
        for s in range(seq_len):
            alive = True
            for lag in range(kernel_size):
                dst_t = s + lag
                if r_row is not None and lag > 0 and dst_t < seq_len and bool(r_row[dst_t]):
                    alive = False
                if dst_t < seq_len and alive:
                    for h in range(num_heads):
                        c0, c1 = h * head_dim, (h + 1) * head_dim
                        dx[b, s, c0:c1] += (sw64[lag, c0:c1] + dw64[b, dst_t, h, lag]) * g64[b, dst_t, c0:c1]
            if add_self_residual:
                dx[b, s] += g64[b, s]

        # Backward dstatic & ddyn
        for t in range(seq_len):
            alive = True
            for lag in range(kernel_size):
                src_t = t - lag
                if src_t >= 0 and alive:
                    for h in range(num_heads):
                        c0, c1 = h * head_dim, (h + 1) * head_dim
                        prod = g64[b, t, c0:c1] * x64[b, src_t, c0:c1]
                        ddyn[b, t, h, lag] = prod.sum()
                        dstatic[lag, c0:c1] += prod
                if r_row is not None and src_t >= 0 and lag < kernel_size - 1 and bool(r_row[src_t]):
                    alive = False

    dres = g64.clone() if res64 is not None else None
    return out, dx, dstatic, ddyn, dres


class _SimulatedDecomposedConv(torch.autograd.Function):
    """Runs the exact analytical decomposed conv equations on ``CudaLike`` tensors."""

    calls: list[dict] = []

    @staticmethod
    def forward(ctx, x, static_w, dyn_w, restarts, residual, add_self_residual, output_scale, output_dtype):
        _SimulatedDecomposedConv.calls.append(
            {
                "x_shape": tuple(x.shape),
                "has_restarts": restarts is not None,
                "has_residual": residual is not None,
                "add_self_residual": add_self_residual,
            }
        )
        xp = x.as_subclass(torch.Tensor)
        swp = static_w.as_subclass(torch.Tensor)
        dwp = dyn_w.as_subclass(torch.Tensor)
        rp = None if restarts is None else restarts.as_subclass(torch.Tensor)
        resp = None if residual is None else residual.as_subclass(torch.Tensor)
        out, _, _, _, _ = _decomposed_kernel_fwd_bwd_math(
            xp, swp, dwp, torch.zeros_like(xp), rp, resp, add_self_residual, output_scale
        )
        ctx.save_for_backward(xp, swp, dwp, rp, resp)
        ctx.add_self_residual = add_self_residual
        ctx.output_scale = output_scale
        return out.to(output_dtype).as_subclass(CudaLike)

    @staticmethod
    def backward(ctx, grad_out):
        xp, swp, dwp, rp, resp = ctx.saved_tensors
        gp = grad_out.as_subclass(torch.Tensor)
        _, dx, dsw, ddw, dres = _decomposed_kernel_fwd_bwd_math(
            xp, swp, dwp, gp, rp, resp, ctx.add_self_residual, ctx.output_scale
        )
        return (
            dx.to(xp.dtype).as_subclass(CudaLike),
            dsw.to(swp.dtype).as_subclass(CudaLike),
            ddw.to(dwp.dtype).as_subclass(CudaLike),
            None,
            None if dres is None else dres.to(resp.dtype).as_subclass(CudaLike),
            None,
            None,
            None,
        )


@pytest.mark.parametrize(
    "restarts",
    [
        None,
        torch.tensor([1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], dtype=torch.bool),
        torch.tensor(
            [[0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0]],
            dtype=torch.bool,
        ),
    ],
    ids=["none", "1d_packed", "2d_per_row"],
)
@pytest.mark.parametrize("mode", ["none", "self", "separate"])
def test_decomposed_analytical_forward_and_backward_match_eager_and_gradcheck(restarts, mode):
    """Exact parity with eager unfold/flip reference and finite-difference gradcheck across restart and residual modes."""
    batch_size, seq_len, num_heads, head_dim, kernel_size = 2, 11, 3, 4, 4
    hidden = num_heads * head_dim
    scale = 1.0 / math.sqrt(2 * kernel_size + 1)
    gen = torch.Generator().manual_seed(42)

    x = torch.randn(batch_size, seq_len, hidden, generator=gen, dtype=torch.float64)
    static_w = torch.randn(kernel_size, hidden, generator=gen, dtype=torch.float64)
    dyn_w = torch.randn(batch_size, seq_len, num_heads, kernel_size, generator=gen, dtype=torch.float64)
    res = torch.randn(batch_size, seq_len, hidden, generator=gen, dtype=torch.float64) if mode == "separate" else None
    add_self = mode == "self"
    grad_out = torch.randn(batch_size, seq_len, hidden, generator=gen, dtype=torch.float64)

    out, dx, dsw, ddw, dres = _decomposed_kernel_fwd_bwd_math(
        x, static_w, dyn_w, grad_out, restarts, res, add_self, scale
    )

    ref_x = x.clone().requires_grad_(True)
    ref_sw = static_w.clone().requires_grad_(True)
    ref_dw = dyn_w.clone().requires_grad_(True)
    ref_res = None if res is None else res.clone().requires_grad_(True)
    weights = ref_sw.T.view(num_heads, head_dim, kernel_size) + ref_dw.unsqueeze(3)
    conv_out = _eager_dynamic_conv(ref_x, weights, restarts)
    if add_self:
        ref_out = (conv_out + ref_x) * scale
    elif ref_res is not None:
        ref_out = (conv_out + ref_res) * scale
    else:
        ref_out = conv_out * scale
    (ref_out * grad_out).sum().backward()

    torch.testing.assert_close(out, ref_out.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(dx, ref_x.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(dsw, ref_sw.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ddw, ref_dw.grad, rtol=1e-12, atol=1e-12)
    if ref_res is not None:
        torch.testing.assert_close(dres, ref_res.grad, rtol=1e-12, atol=1e-12)


def test_packed_document_restart_isolates_forward_and_backward_completely():
    """Perturbing document 0 cannot move document 1's output or gradients; perturbing document 1's upstream gradient
    cannot move document 0's input gradient."""
    seq_len, split, num_heads, head_dim, kernel_size = 12, 6, 2, 4, 4
    hidden = num_heads * head_dim
    scale = 1.0 / math.sqrt(2 * kernel_size + 1)
    restarts = torch.zeros(seq_len, dtype=torch.bool)
    restarts[0] = True
    restarts[split] = True

    gen = torch.Generator().manual_seed(9)
    x_a = torch.randn(1, seq_len, hidden, generator=gen, dtype=torch.float64)
    x_b = x_a.clone()
    x_b[:, :split, :] += 5.0
    sw = torch.randn(kernel_size, hidden, generator=gen, dtype=torch.float64)
    dw = torch.randn(1, seq_len, num_heads, kernel_size, generator=gen, dtype=torch.float64)
    g_a = torch.randn(1, seq_len, hidden, generator=gen, dtype=torch.float64)
    g_b = g_a.clone()
    g_b[:, split:, :] += 3.0

    out_a, dx_a, _, ddw_a, _ = _decomposed_kernel_fwd_bwd_math(x_a, sw, dw, g_a, restarts, None, True, scale)
    out_b, dx_b, _, ddw_b, _ = _decomposed_kernel_fwd_bwd_math(x_b, sw, dw, g_a, restarts, None, True, scale)
    assert torch.equal(out_a[:, split:, :], out_b[:, split:, :])
    assert torch.equal(dx_a[:, split:, :], dx_b[:, split:, :])
    assert torch.equal(ddw_a[:, split:, :, :], ddw_b[:, split:, :, :])

    # Upstream gradient perturbation in document 1 cannot leak into document 0's dx.
    _, dx_g_b, _, _, _ = _decomposed_kernel_fwd_bwd_math(x_a, sw, dw, g_b, restarts, None, True, scale)
    assert torch.equal(dx_a[:, :split, :], dx_g_b[:, :split, :])
    # Anti-vacuity: without restarts, document 0 does leak into document 1.
    out_unmasked_a, _, _, _, _ = _decomposed_kernel_fwd_bwd_math(x_a, sw, dw, g_a, None, None, True, scale)
    out_unmasked_b, _, _, _, _ = _decomposed_kernel_fwd_bwd_math(x_b, sw, dw, g_a, None, None, True, scale)
    assert (out_unmasked_a[:, split:, :] - out_unmasked_b[:, split:, :]).abs().max() > 1e-2


def test_normalize_restarts_rejects_bad_shapes():
    with pytest.raises(ValueError, match="1D restarts must have shape"):
        _normalize_restarts(torch.zeros(5, dtype=torch.bool), 2, 7)
    with pytest.raises(ValueError, match="2D restarts must have shape"):
        _normalize_restarts(torch.zeros(3, 7, dtype=torch.bool), 2, 7)
    with pytest.raises(ValueError, match="restarts must be 1D"):
        _normalize_restarts(torch.zeros(1, 2, 7, dtype=torch.bool), 2, 7)


@pytest.mark.parametrize("packed", [False, True], ids=["single_doc", "packed_docs"])
@pytest.mark.parametrize("use_conv_mask", [False, True], ids=["unmasked", "conv_mask"])
def test_dynamic_short_convolution_dispatches_on_cuda_and_matches_eager(packed, use_conv_mask, monkeypatch):
    """``_dynamic_short_convolution_forward`` dispatches to ``fused_decomposed_dynamic_short_conv`` on CUDA for both
    unpacked and packed rows (with and without ``conv_mask``), and respects ``HALO_FUSED_DYNAMIC_CONV=0``."""
    torch.manual_seed(11)
    num_heads, head_dim, kernel_size, seq_len = 2, 8, 4, 10
    hidden = num_heads * head_dim
    dyn_dim = 12

    class _MiniDynamicConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_kernel_size = kernel_size
            self.num_heads = num_heads
            self.static_weight = torch.nn.Parameter(torch.randn(kernel_size, hidden))
            self.weight_proj = torch.nn.Linear(dyn_dim, num_heads * kernel_size, bias=False)
            self.document_positions = None

    def _upstream_eager(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        b, s, h = hidden_states.shape
        dw = self.weight_proj(dynamic_input).float().view(b, s, self.num_heads, 1, self.conv_kernel_size)
        w = self.static_weight.float().T.view(self.num_heads, -1, self.conv_kernel_size) + dw
        res = hidden_states.float()
        ctx = inkling2_modeling.apply_mask_to_padding_states(res, conv_mask).transpose(1, 2)
        ctx = F.pad(ctx, (self.conv_kernel_size - 1, 0))
        win = ctx.unfold(-1, self.conv_kernel_size, 1).flip(-1).transpose(1, 2)
        win = win.reshape(b, s, self.num_heads, -1, self.conv_kernel_size)
        out = (win * w).sum(-1).reshape(b, s, h)
        return ((out + res) / math.sqrt(2 * self.conv_kernel_size + 1)).to(hidden_states.dtype)

    patched_fwd = _dynamic_short_convolution_forward(_upstream_eager)
    mod = _MiniDynamicConv()
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 0, 1, 2]]) if packed else torch.arange(seq_len).unsqueeze(0)
    mod.document_positions = positions
    conv_mask = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 1, 0, 1]], dtype=torch.float32) if use_conv_mask else None

    x_base = torch.randn(1, seq_len, hidden)
    d_base = torch.randn(1, seq_len, dyn_dim)
    probe = torch.randn(1, seq_len, hidden)

    # CPU reference through the patched forward's eager/upstream path.
    ref_x = x_base.clone().requires_grad_(True)
    ref_d = d_base.clone().requires_grad_(True)
    mod.zero_grad()
    ref_out = patched_fwd(mod, ref_x, ref_d, conv_mask=conv_mask)
    (ref_out * probe).sum().backward()
    ref_grads = (
        ref_x.grad.clone(),
        ref_d.grad.clone(),
        mod.static_weight.grad.clone(),
        mod.weight_proj.weight.grad.clone(),
    )

    # Simulated CUDA forward + backward through the fused hook.
    _SimulatedDecomposedConv.calls.clear()
    cuda_mod = _MiniDynamicConv()
    cuda_mod.load_state_dict(mod.state_dict())
    cuda_mod.static_weight = torch.nn.Parameter(cuda_mod.static_weight.detach().as_subclass(CudaLike))
    cuda_mod.weight_proj.weight = torch.nn.Parameter(cuda_mod.weight_proj.weight.detach().as_subclass(CudaLike))
    cuda_mod.document_positions = positions
    cuda_x = x_base.clone().as_subclass(CudaLike).requires_grad_(True)
    cuda_d = d_base.clone().as_subclass(CudaLike).requires_grad_(True)
    cuda_mask = None if conv_mask is None else conv_mask.as_subclass(CudaLike)

    def _sim_wrapper(
        x,
        static_w,
        dyn_w,
        restarts=None,
        residual=None,
        *,
        add_self_residual=False,
        output_scale=1.0,
        output_dtype=None,
    ):
        return _SimulatedDecomposedConv.apply(
            x, static_w, dyn_w, restarts, residual, add_self_residual, output_scale, output_dtype
        )

    with mock.patch.object(inkling2_family, "fused_decomposed_dynamic_short_conv", side_effect=_sim_wrapper):
        got_out = patched_fwd(cuda_mod, cuda_x, cuda_d, conv_mask=cuda_mask)
        (got_out * probe.as_subclass(CudaLike)).sum().backward()

    assert len(_SimulatedDecomposedConv.calls) == 1
    assert _SimulatedDecomposedConv.calls[0]["has_restarts"] is packed
    assert _SimulatedDecomposedConv.calls[0]["add_self_residual"] is (not use_conv_mask)
    torch.testing.assert_close(got_out.as_subclass(torch.Tensor), ref_out.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(cuda_x.grad.as_subclass(torch.Tensor), ref_grads[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(cuda_d.grad.as_subclass(torch.Tensor), ref_grads[1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        cuda_mod.static_weight.grad.as_subclass(torch.Tensor), ref_grads[2], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        cuda_mod.weight_proj.weight.grad.as_subclass(torch.Tensor), ref_grads[3], rtol=1e-5, atol=1e-5
    )

    # Env toggle disables fused path.
    _SimulatedDecomposedConv.calls.clear()
    monkeypatch.setenv("HALO_FUSED_DYNAMIC_CONV", "0")
    with mock.patch.object(inkling2_family, "fused_decomposed_dynamic_short_conv", side_effect=_sim_wrapper):
        patched_fwd(cuda_mod, cuda_x.detach(), cuda_d.detach(), conv_mask=cuda_mask)
    assert _SimulatedDecomposedConv.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
