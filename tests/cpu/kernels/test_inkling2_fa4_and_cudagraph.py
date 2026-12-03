#!/usr/bin/env python
"""Unit tests for Blackwell SM100 FA4 attention (Pillar 3) and static-shape CUDA Graph capture (Pillar 4)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.kernels.inkling2_cudagraph import StaticLayerGraphCache, cudagraph_enabled
from halo.models.attention.inkling2_fa4_sm100 import _as_bshd, _load_fa4, fa4_enabled, supports_inkling2_fa4


def test_fa4_env_and_guards(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FA4", raising=False)
    assert fa4_enabled()

    monkeypatch.setenv("HALO_INKLING2_FA4", "0")
    assert not fa4_enabled()

    monkeypatch.setenv("HALO_INKLING2_FA4", "1")
    assert fa4_enabled()

    # FA4 CuTe DSL module loads cleanly inside the Blackwell container image.
    assert _load_fa4()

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
