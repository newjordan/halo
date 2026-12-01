#!/usr/bin/env python
"""Softcapped SwiGLU (Inkling 2 / Inkling-2-Mini) fused-GLU contract: exact upstream formula, analytical backward
derivatives, packed/unpacked dispatch plumbing and EP layer latching."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
from tests.common.fake_cuda import CudaLike
from tests.common.parallelism import single_process_ep_config

# Asymmetric caps so swapping gate and up diverges everywhere; production Inkling 2 is (4.0, 25.0).
CAPS = ((4.0, 25.0), (0.5, 0.3))
E, H, M, K = 4, 16, 8, 2


def _grid(dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """Positive, negative, zero, near-zero and deep tanh-saturation tails."""
    values = torch.tensor(
        [-100.0, -25.0, -4.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 4.0, 25.0, 100.0],
        dtype=dtype,
    )
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


def _kernel_math(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact mirror of the Triton forward/backward body in ``_glu_fwd_kernel`` / ``_glu_bwd_kernel``."""
    gate, up, dout = gate.double(), up.double(), dout.double()
    tanh_gate = torch.tanh(gate / gate_softcap)
    tanh_up = torch.tanh(up / up_softcap)
    gate_c = tanh_gate * gate_softcap
    up_c = tanh_up * up_softcap
    s = torch.sigmoid(gate)
    activated = gate_c * s
    out = activated * up_c
    dgate = dout * up_c * (s * ((1.0 - tanh_gate * tanh_gate) + gate_c * (1.0 - s)))
    dup = dout * activated * (1.0 - tanh_up * tanh_up)
    return out, dgate, dup


@pytest.mark.parametrize(("gate_cap", "up_cap"), CAPS)
def test_analytical_forward_and_backward_match_eager_and_stay_finite_at_saturation(gate_cap, up_cap):
    """Exact analytical derivatives must match autograd across signs, zero and [-100, +100] saturation with no NaNs."""
    gate, up = _grid(torch.float64)
    dout = torch.linspace(-1.5, 1.5, gate.numel(), dtype=torch.float64)
    out, dgate, dup = _kernel_math(gate, up, gate_cap, up_cap, dout)

    eager_gate = gate.clone().requires_grad_(True)
    eager_up = up.clone().requires_grad_(True)
    eager_out = softcapped_silu_mul_eager(eager_gate, eager_up, gate_cap, up_cap)
    (eager_out * dout).sum().backward()

    assert torch.isfinite(out).all() and torch.isfinite(dgate).all() and torch.isfinite(dup).all()
    torch.testing.assert_close(out, eager_out.detach(), rtol=0, atol=1e-13)
    torch.testing.assert_close(dgate, eager_gate.grad, rtol=0, atol=1e-13)
    torch.testing.assert_close(dup, eager_up.grad, rtol=0, atol=1e-13)


@pytest.mark.parametrize(("gate_cap", "up_cap"), CAPS)
def test_eager_softcapped_silu_passes_finite_difference_gradcheck(gate_cap, up_cap):
    gate = torch.tensor([-12.0, -1.5, 0.0, 1.5, 12.0], dtype=torch.float64, requires_grad=True)
    up = torch.tensor([-20.0, -0.8, 0.0, 0.8, 20.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda g, u: softcapped_silu_mul_eager(g, u, gate_cap, up_cap), (gate, up), eps=1e-6, atol=1e-6
    )


def test_sigmoid_sees_raw_gate_not_softcapped_gate():
    """Anti-vacuity: applying sigmoid to the softcapped gate would diverge materially on positive gates."""
    gate, up = torch.tensor([4.0, -4.0], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)
    gate_cap, up_cap = 4.0, 25.0
    got = softcapped_silu_mul_eager(gate, up, gate_cap, up_cap)
    gate_c = torch.tanh(gate / gate_cap) * gate_cap
    up_c = torch.tanh(up / up_cap) * up_cap
    wrong_sigmoid_of_capped = gate_c * torch.sigmoid(gate_c) * up_c
    assert (got - wrong_sigmoid_of_capped).abs().min() > 0.05


@pytest.mark.parametrize(
    ("config_cls", "act_cls"),
    [
        (Inkling2TextConfig, Inkling2SoftcappedSwiGLU),
        (Inkling2LoopTextConfig, Inkling2LoopSoftcappedSwiGLU),
    ],
    ids=["inkling2", "inkling2_loop"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("gate_cap", "up_cap"), CAPS)
def test_softcapped_combine_matches_upstream_modules_in_forward_and_backward(
    config_cls, act_cls, dtype, gate_cap, up_cap
):
    """Both Inkling 2 and Inkling-2-Mini upstream modules compute fp32 softcapped SwiGLU and cast back."""
    upstream = act_cls(config_cls(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap))
    combine = GluCombine.softcapped_silu(gate_cap, up_cap)
    gate, up = _grid(dtype)
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=dtype)

    ref_gate, ref_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    ref_out = upstream(ref_gate, ref_up)
    ref_out.backward(dout)

    got_gate, got_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    got_out = combine(got_gate, got_up)
    got_out.backward(dout)

    packed_in = torch.cat([gate.unsqueeze(0), up.unsqueeze(0)], dim=-1).requires_grad_(True)
    packed_out = combine.packed(packed_in)
    packed_out.backward(dout.unsqueeze(0))

    assert got_out.dtype == dtype and packed_out.dtype == dtype
    assert torch.equal(got_out, ref_out)
    assert torch.equal(got_gate.grad, ref_gate.grad)
    assert torch.equal(got_up.grad, ref_up.grad)
    assert torch.equal(packed_out.squeeze(0), ref_out)
    assert torch.equal(packed_in.grad.squeeze(0), torch.cat([ref_gate.grad, ref_up.grad], dim=-1))


class _RecordedFunction(torch.autograd.Function):
    """Exercises both forward and backward through the exact analytical kernel equations on ``CudaLike`` inputs."""

    calls: list[GluCombine] = []

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        _RecordedFunction.calls.append(combine)
        assert combine.activation == fused_glu._SOFTCAPPED_SILU
        g, u = gate.as_subclass(torch.Tensor), up.as_subclass(torch.Tensor)
        ctx.save_for_backward(g, u)
        ctx.combine = combine
        out, _, _ = _kernel_math(g, u, combine.gate_softcap, combine.up_softcap, torch.ones_like(g))
        return out.to(g.dtype).as_subclass(CudaLike)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        dout = grad_out.as_subclass(torch.Tensor)
        _, dgate, dup = _kernel_math(g, u, ctx.combine.gate_softcap, ctx.combine.up_softcap, dout)
        return dgate.to(g.dtype).as_subclass(CudaLike), dup.to(u.dtype).as_subclass(CudaLike), None


class _RecordedPackedFunction(torch.autograd.Function):
    calls: list[GluCombine] = []

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        _RecordedPackedFunction.calls.append(combine)
        assert combine.activation == fused_glu._SOFTCAPPED_SILU
        gu = gate_up.as_subclass(torch.Tensor)
        g, u = gu.chunk(2, dim=-1)
        ctx.save_for_backward(g, u)
        ctx.combine = combine
        out, _, _ = _kernel_math(g, u, combine.gate_softcap, combine.up_softcap, torch.ones_like(g))
        return out.to(gu.dtype).as_subclass(CudaLike)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        dout = grad_out.as_subclass(torch.Tensor)
        _, dgate, dup = _kernel_math(g, u, ctx.combine.gate_softcap, ctx.combine.up_softcap, dout)
        return torch.cat([dgate, dup], dim=-1).to(g.dtype).as_subclass(CudaLike), None


@pytest.mark.parametrize(("gate_cap", "up_cap"), CAPS)
def test_cuda_dispatch_routes_packed_and_unpacked_to_fused_autograd_functions(gate_cap, up_cap, monkeypatch):
    _RecordedFunction.calls = []
    _RecordedPackedFunction.calls = []
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    monkeypatch.setattr(fused_glu, "_FusedGLU", _RecordedFunction)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", _RecordedPackedFunction)

    combine = GluCombine.softcapped_silu(gate_cap, up_cap)
    assert combine.name == "softcapped_silu"
    assert fused_glu._kernel_args(combine) == {
        "alpha": 1.0,
        "limit": 0.0,
        "gate_softcap": gate_cap,
        "up_softcap": up_cap,
        "ACTIVATION": fused_glu._SOFTCAPPED_SILU,
        "CLAMP_ACTIVATED": False,
        "UP_PLUS_ONE": False,
    }

    gate, up = _grid(torch.float64)
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=torch.float64)

    g_cuda = gate.clone().as_subclass(CudaLike).requires_grad_(True)
    u_cuda = up.clone().as_subclass(CudaLike).requires_grad_(True)
    out_sep = combine(g_cuda, u_cuda)
    out_sep.backward(dout.as_subclass(CudaLike))

    gu_cuda = torch.cat([gate.unsqueeze(0), up.unsqueeze(0)], dim=-1).as_subclass(CudaLike).requires_grad_(True)
    out_packed = combine.packed(gu_cuda)
    out_packed.backward(dout.unsqueeze(0).as_subclass(CudaLike))

    assert _RecordedFunction.calls == [combine]
    assert _RecordedPackedFunction.calls == [combine]
    torch.testing.assert_close(
        out_packed.as_subclass(torch.Tensor).squeeze(0), out_sep.as_subclass(torch.Tensor), rtol=0, atol=0
    )
    torch.testing.assert_close(
        gu_cuda.grad.as_subclass(torch.Tensor).squeeze(0),
        torch.cat([g_cuda.grad.as_subclass(torch.Tensor), u_cuda.grad.as_subclass(torch.Tensor)], dim=-1),
        rtol=0,
        atol=0,
    )


def test_fused_glu_switch_off_runs_softcapped_eagerly_on_cuda(monkeypatch):
    def fail(*_args):
        raise AssertionError("softcapped_silu reached a fused kernel with HALO_FUSED_GLU=0")

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    monkeypatch.setattr(fused_glu._FusedGLU, "apply", fail)
    monkeypatch.setattr(fused_glu._FusedPackedGLU, "apply", fail)

    combine = GluCombine.softcapped_silu(4.0, 25.0)
    gate, up = _grid(torch.float32)
    expected = softcapped_silu_mul_eager(gate, up, 4.0, 25.0)
    got_sep = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike)).as_subclass(torch.Tensor)
    got_packed = combine.packed(torch.cat([gate.unsqueeze(0), up.unsqueeze(0)], dim=-1).as_subclass(CudaLike))
    assert torch.equal(got_sep, expected)
    assert torch.equal(got_packed.as_subclass(torch.Tensor).squeeze(0), expected)


@pytest.mark.parametrize(
    ("gate_cap", "up_cap"),
    [(0.0, 25.0), (-4.0, 25.0), (4.0, 0.0), (4.0, -1.0), (float("nan"), 25.0), (4.0, float("inf"))],
)
def test_softcapped_silu_rejects_non_positive_or_non_finite_caps(gate_cap, up_cap):
    with pytest.raises(ValueError, match="finite positive"):
        GluCombine.softcapped_silu(gate_cap, up_cap)


def _inkling2_block(block_cls, config_cls, gate_cap: float, up_cap: float):
    torch.manual_seed(0)
    block = block_cls(
        config_cls(
            hidden_size=H,
            moe_intermediate_size=M,
            n_routed_experts=E,
            num_experts_per_tok=K,
            route_scale=2.5,
            mlp_gate_softcap=gate_cap,
            mlp_up_softcap=up_cap,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
    )
    for param in block.parameters():
        nn.init.normal_(param, std=0.2)
    return block


@pytest.mark.parametrize(
    ("wrapper_cls", "block_cls", "config_cls"),
    [
        (EPInkling2MoELayer, Inkling2SparseMoeBlock, Inkling2TextConfig),
        (EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig),
    ],
    ids=["inkling2", "inkling2_loop"],
)
@pytest.mark.parametrize(("gate_cap", "up_cap"), CAPS)
def test_inkling2_ep_layers_latch_fused_softcapped_silu(
    wrapper_cls, block_cls, config_cls, gate_cap, up_cap, monkeypatch
):
    block = _inkling2_block(block_cls, config_cls, gate_cap, up_cap)
    layer = wrapper_cls(block, single_process_ep_config(E)).cpu()

    expected_combine = GluCombine.softcapped_silu(gate_cap, up_cap)
    assert layer._fused_glu_mul == expected_combine
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    assert layer._glu_combine_name() == "softcapped_silu"
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    assert layer._glu_combine_name() == "eager"
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)

    packed_calls: list[GluCombine] = []
    real_packed = GluCombine.packed
    monkeypatch.setattr(GluCombine, "packed", lambda self, gu: packed_calls.append(self) or real_packed(self, gu))

    gate_up = torch.randn(7, 2 * M, dtype=torch.bfloat16)
    got = layer._glu_combine_packed(gate_up)
    expected = block.experts.act_fn(*gate_up.chunk(2, dim=-1))
    assert packed_calls == [expected_combine]
    assert torch.equal(got, expected)


@pytest.mark.parametrize("missing", ("gate_softcap", "up_softcap"))
def test_inkling2_ep_layer_fails_loud_when_softcap_attribute_is_missing(missing):
    block = _inkling2_block(Inkling2SparseMoeBlock, Inkling2TextConfig, 4.0, 25.0)
    delattr(block.experts.act_fn, missing)
    with pytest.raises(AttributeError, match=missing):
        EPInkling2MoELayer(block, single_process_ep_config(E))


@pytest.mark.parametrize("bad_value", (None, True, nn.Identity(), SimpleNamespace()))
def test_inkling2_ep_layer_fails_loud_on_non_numeric_softcap(bad_value):
    block = _inkling2_block(Inkling2SparseMoeBlock, Inkling2TextConfig, 4.0, 25.0)
    delattr(block.experts.act_fn, "gate_softcap")
    block.experts.act_fn.gate_softcap = bad_value
    with pytest.raises(TypeError, match="numeric softcap"):
        EPInkling2MoELayer(block, single_process_ep_config(E))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
