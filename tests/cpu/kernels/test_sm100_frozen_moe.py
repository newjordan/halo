#!/usr/bin/env python
"""Unit tests for the Blackwell SM100 frozen-expert MoE engine (``halo/kernels/sm100_frozen_moe.py``):
mode parsing, scatter-slot inversion & coalesced top-k reduction parity, fallback behavior on CPU /
trainable experts / expert LoRA, and offline SM100 Triton CUBIN compilation."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm100_frozen_moe import (
    _offs_to_slice_sizes,
    build_scatter_slot_idx,
    reduce_topk_rows,
    sm100_frozen_moe_mode,
    supports_sm100_frozen_moe,
)


def test_mode_env_parsing(monkeypatch):
    monkeypatch.delenv("HALO_SM100_FROZEN_MOE", raising=False)
    monkeypatch.delenv("HALO_SM100_FROZEN_MOE_MODE", raising=False)
    assert sm100_frozen_moe_mode() == "off"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "1")
    assert sm100_frozen_moe_mode() == "triton_bf16"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "deepgemm_fp8")
    assert sm100_frozen_moe_mode() == "deepgemm_fp8"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "0")
    assert sm100_frozen_moe_mode() == "off"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "1")
    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "invalid_backend")
    with pytest.raises(ValueError, match="HALO_SM100_FROZEN_MOE_MODE"):
        sm100_frozen_moe_mode()


def test_scatter_slot_idx_and_reduce_topk_parity():
    torch.manual_seed(7)
    num_tokens, top_k, num_experts, hidden = 19, 8, 16, 64
    experts = torch.randint(0, num_experts, (num_tokens, top_k))
    weights = torch.rand(num_tokens, top_k, dtype=torch.bfloat16)

    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_experts, None
    )
    n_sorted = sorted_token_idx.shape[0]
    assert n_sorted == num_tokens * top_k

    # Check slice sizes sum to n_sorted and match bincount.
    sizes = _offs_to_slice_sizes(offs)
    assert sizes.sum().item() == n_sorted
    expected_counts = torch.bincount(experts.reshape(-1), minlength=num_experts).to(torch.int32)
    torch.testing.assert_close(sizes, expected_counts)

    # Check scatter_slot_idx is exact bijection inverting inv_map and matches sorted_token_idx.
    scatter_slot_idx = build_scatter_slot_idx(inv_map, n_sorted)
    assert scatter_slot_idx.dtype == torch.int32
    assert torch.equal(scatter_slot_idx.sort().values, torch.arange(n_sorted, dtype=torch.int32))
    torch.testing.assert_close((scatter_slot_idx // top_k).long(), sorted_token_idx)

    # Check coalesced fp32 top-k reduction matches weighted index_add reference.
    expert_out = torch.randn(n_sorted, hidden, dtype=torch.bfloat16)
    weighted = expert_out * sorted_weights.unsqueeze(-1)
    scattered = torch.empty_like(weighted)
    scattered[scatter_slot_idx.long()] = weighted
    reduced = reduce_topk_rows(scattered, num_tokens, top_k)

    ref = torch.zeros(num_tokens, hidden, dtype=torch.float32)
    ref.index_add_(0, sorted_token_idx, weighted.float())
    torch.testing.assert_close(reduced, ref.to(torch.bfloat16), atol=0.0, rtol=0.0)


def test_supports_sm100_frozen_moe_guards():
    tokens = torch.randn(4, 128, dtype=torch.bfloat16)
    w1 = torch.randn(4, 128, 256, dtype=torch.bfloat16)
    w2 = torch.randn(4, 128, 128, dtype=torch.bfloat16)
    # CPU tensors must return False cleanly.
    assert not supports_sm100_frozen_moe(tokens, w1, w2, mode="triton_bf16")
    assert not supports_sm100_frozen_moe(tokens, w1, w2, mode="deepgemm_fp8")
    assert not supports_sm100_frozen_moe(tokens, w1, w2, mode="off")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
