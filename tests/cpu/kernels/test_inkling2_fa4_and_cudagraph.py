#!/usr/bin/env python
"""Unit tests for Blackwell SM100 FA4 attention (Pillar 3) and static-shape CUDA Graph capture (Pillar 4)."""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.inkling2_cudagraph import StaticLayerGraphCache, cudagraph_enabled
from halo.models.attention.inkling2_fa4_sm100 import _as_bshd, _load_fa4, fa4_enabled, supports_inkling2_fa4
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
    assert _load_fa4() == (importlib.util.find_spec("flash_attn.cute") is not None)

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
