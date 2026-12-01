"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls;
``apply_inkling2_patches`` installs it."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _apply_unweighted_rms_norm,
    _block_attention_residual_forward,
    _document_restarts,
    _fused_block_residual_eps,
    apply_inkling2_patches,
)
from tests.common.fake_cuda import CudaLike

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_apply_installs_the_residual_patch():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward


def test_unweighted_rms_norm_uses_fused_functional_rms_norm():
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=1)
    inputs = torch.randn(2, 7, 3, HIDDEN, requires_grad=True)
    probe = torch.randn_like(inputs)

    expected = module.norm(inputs)
    (expected * probe).sum().backward()
    expected_grad = inputs.grad.clone()

    inputs.grad = None
    with mock.patch.object(F, "rms_norm", wraps=F.rms_norm) as fused:
        actual = _apply_unweighted_rms_norm(module.norm, inputs)
    assert fused.call_count == 1
    (actual * probe).sum().backward()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(inputs.grad, expected_grad, rtol=1e-6, atol=1e-6)


def test_fused_block_residual_guard_respects_device_dtype_hooks_and_env(monkeypatch):
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=3)
    cpu_b = torch.randn(1, 4, 2, HIDDEN)
    cpu_p = torch.randn(1, 4, HIDDEN)
    cpu_q = module.query.view(-1, HIDDEN)
    assert _fused_block_residual_eps(module.norm, cpu_b, cpu_p, cpu_q) == (False, None)

    cuda_b = cpu_b.as_subclass(CudaLike)
    cuda_p = cpu_p.as_subclass(CudaLike)
    cuda_q = cpu_q.as_subclass(CudaLike)
    enabled, eps = _fused_block_residual_eps(module.norm, cuda_b, cuda_p, cuda_q)
    assert enabled and isinstance(eps, (int, float))

    assert _fused_block_residual_eps(module.norm, cuda_b.double().as_subclass(CudaLike), cuda_p, cuda_q) == (
        False,
        None,
    )
    monkeypatch.setenv("HALO_FUSED_BLOCK_RESIDUAL", "0")
    assert _fused_block_residual_eps(module.norm, cuda_b, cuda_p, cuda_q) == (False, None)
    monkeypatch.delenv("HALO_FUSED_BLOCK_RESIDUAL")

    with mock.patch.object(inkling2_family, "_norm_stacked_states", wraps=inkling2_family._norm_stacked_states):
        assert _fused_block_residual_eps(module.norm, cuda_b, cuda_p, cuda_q) == (False, None)


def test_document_restarts_caches_zero_positions():
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 0, 0, 1]])
    restarts = _document_restarts(position_ids)
    assert restarts.dtype == torch.bool
    assert restarts.tolist() == [True, False, False, True, False, True, True, False]
    assert _document_restarts(position_ids) is restarts


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
