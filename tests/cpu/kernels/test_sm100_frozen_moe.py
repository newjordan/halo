#!/usr/bin/env python
"""Unit tests for the Blackwell SM100 frozen-expert MoE engine (``halo/kernels/sm100_frozen_moe.py``):
mode parsing, scatter-slot inversion & coalesced top-k reduction parity, zero-sync GPU PSUM layout & fused
GLU/unpermute/gather-FP8 cast parity on CUDA, fallback guards, and offline SM100 Triton CUBIN compilation."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels import sm100_frozen_moe as moe
from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2_router import fused_inkling2_topk_router
from halo.kernels.lowp.deepgemm_cast_triton import GRADIENT_AMAX_FLOOR, REFERENCE_AMAX_FLOOR, TILE, cast_rows_to_fp8
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm90_grouped_fp8_gemm import (
    _grouped_glu_kernel,
    _grouped_kernel,
    _grouped_tile,
    _tile_ends,
    grouped_fp8_glu,
    grouped_fp8_mm,
    pack_mxfp4_bank,
    restore_mxfp4_bank,
)
from halo.kernels.sm100_frozen_moe import (
    _DIRECT_K_BITS,
    _PSUM_ALIGN,
    _PSUM_DW_H,
    _PSUM_GLU_ROWS,
    _PSUM_UNPERM_H,
    _build_psum_meta_kernel,
    _fp8_transpose_3d_kernel,
    _fused_softcapped_glu_bwd_cast_fp8_psum,
    _fused_softcapped_glu_bwd_cast_rowwise_fp8,
    _fused_softcapped_glu_cast_fp8_psum,
    _fused_softcapped_glu_cast_rowwise_fp8,
    _gather_cast_fp8_psum_fwd_kernel,
    _gather_cast_rowwise_fp8,
    _gather_cast_rowwise_fp8_kernel,
    _gather_cast_rowwise_fp8_split_kernel,
    _map_inv_to_psum_kernel,
    _offs_to_slice_sizes,
    _psum_place_kernel,
    _psum_scan_kernel,
    _reduce_topk_psum_kernel,
    _scatter_psum_src_kernel,
    _softcapped_glu_bwd_cast_fp8_psum_kernel,
    _softcapped_glu_bwd_cast_rowwise_fp8_kernel,
    _softcapped_glu_bwd_cast_rowwise_fp8_split_kernel,
    _softcapped_glu_cast_fp8_psum_kernel,
    _softcapped_glu_cast_rowwise_fp8_kernel,
    _softcapped_glu_cast_rowwise_fp8_split_kernel,
    _weighted_gather_cast_fp8_psum_kernel,
    _weighted_unpermute_psum_bwd_dw_direct_kernel,
    _weighted_unpermute_psum_bwd_dw_kernel,
    _weighted_unpermute_psum_fwd,
    _weighted_unpermute_psum_fwd_kernel,
    build_direct_ragged_routing_gpu,
    build_psum_layout_gpu,
    build_scatter_slot_idx,
    prepare_sm100_frozen_fp8_weights,
    reduce_topk_rows,
    restore_sm100_frozen_bf16_weights,
    set_sm100_frozen_moe_remat_w2,
    sm100_frozen_moe_forward,
    sm100_frozen_moe_mode,
    supports_sm100_frozen_moe,
)


def test_mode_env_parsing(monkeypatch):
    monkeypatch.delenv("HALO_SM100_FROZEN_MOE", raising=False)
    monkeypatch.delenv("HALO_SM100_FROZEN_MOE_MODE", raising=False)
    assert sm100_frozen_moe_mode() == "deepgemm_fp8"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "1")
    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "triton_bf16")
    assert sm100_frozen_moe_mode() == "triton_bf16"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "deepgemm_fp8")
    assert sm100_frozen_moe_mode() == "deepgemm_fp8"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "scaled_fp8")
    assert sm100_frozen_moe_mode() == "scaled_fp8"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "0")
    assert sm100_frozen_moe_mode() == "off"

    monkeypatch.setenv("HALO_SM100_FROZEN_MOE", "1")
    monkeypatch.setenv("HALO_SM100_FROZEN_MOE_MODE", "invalid_backend")
    with pytest.raises(ValueError, match="HALO_SM100_FROZEN_MOE_MODE"):
        sm100_frozen_moe_mode()


@pytest.mark.parametrize("first,last,w1,dx1,w2", [
    (1, 1024, (64, 2), (128, 2), (64, 2)),
    (1025, 2048, (64, 2), (128, 4), (128, 4)),
    (2049, 4096, (128, 2), (128, 2), (128, 4)),
    (4097, 8192, (128, 4), (128, 4), (128, 4)),
    (8193, 16384, (128, 2), None, (128, 4)),
    (16385, 32768, (128, 4), (128, 4), (128, 4)),
])
def test_scaled_fp8_two_copy_dispatch(first, last, w1, dx1, w2, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    a = torch.empty(8, 128, dtype=torch.float8_e4m3fn)
    b = torch.empty(2, 256, 128, dtype=a.dtype).transpose(1, 2)
    sa, sb = torch.ones(8), torch.ones(2, 256)
    offs = torch.tensor([0, 8], dtype=torch.int32)
    with patch.object(moe, "grouped_fp8_mm") as tma, patch.object(moe, "_run_scaled_grouped_mm") as scaled:
        dx = torch.empty(8, 256, dtype=a.dtype)
        bt = b.contiguous().transpose(1, 2)
        for tokens in (first, last):
            for second, forward, backward in ((False, w1, dx1), (True, w2, w2)):
                mm = moe._ragged_mm("scaled_fp8", tokens, w2=second)
                dgrad = moe._ragged_mm("scaled_fp8", tokens, w2=second, backward=True)
                assert moe._ragged_mm("scaled_fp8", tokens, w2=second, backward=True, compact=True) is scaled
                mm(a, b, sa, sb, offs, fast_accum=True)
                row_first = not second and last in (2048, 8192)
                assert tma.call_args.kwargs["scale_a_first"] is row_first
                moe._backward_mm(dgrad, dx, sa, offs, None, (bt, torch.ones(2, 128)), False)
                products = [(forward, b, True), (backward, bt, False)]
                for impl in (tma, scaled):
                    expected = [p for p in products if (p[0] is not None) == (impl is tma)]
                    for call, (tile, bank, fast) in zip(impl.call_args_list, expected, strict=True):
                        assert call.args[1] is bank and call.kwargs["fast_accum"] is fast
                        if tile:
                            assert not call.kwargs["transpose"]
                            assert (call.kwargs["block_m"], call.kwargs["group_m"]) == tile
                    impl.reset_mock()
                if backward is None:
                    moe._backward_mm(dgrad, dx, sa, offs, None, (bt, torch.ones(2, 128)), True)
                    assert tma.call_args.kwargs["scale_a_first"]
                    assert tma.call_args.kwargs["group_m"] == 4
                    tma.reset_mock()
                if row_first:
                    mm(a, b, sa, sb, offs, fast_accum=False)
                    scaled.assert_called_once_with(a, b, sa, sb, offs, fast_accum=False)
                    scaled.reset_mock()


def test_short_scaled_fp8_requires_aligned_hopper_layout(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    mm = moe._ragged_mm("scaled_fp8", 4096)
    a = torch.empty(8, 128, dtype=torch.float8_e4m3fn)
    b = torch.empty(2, 128, 128, dtype=a.dtype).transpose(1, 2)
    sa, sb, offs = torch.ones(8), torch.ones(2, 128), torch.tensor([3, 8], dtype=torch.int32)
    with patch.object(moe, "grouped_fp8_mm") as tma, patch.object(moe, "_run_scaled_grouped_mm") as scaled:
        mm(a, b.contiguous(), sa, sb, offs, fast_accum=True)
        mm(torch.empty(8, 256, dtype=a.dtype)[:, ::2], b, sa, sb, offs, fast_accum=True)
        narrow = torch.empty(2, 112, 128, dtype=a.dtype).transpose(1, 2)
        mm(a, narrow, sa, sb[:, :112].contiguous(), offs, fast_accum=True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
        mm(a, b, sa, sb, offs, fast_accum=True)
        tma.assert_not_called()
        assert scaled.call_count == 4


def test_scaled_fp8_warm_both_accumulators_and_directions(monkeypatch):
    monkeypatch.setattr(moe, "_fp8_frozen_cache", {})
    w1 = torch.zeros(2, 256, 256, dtype=torch.bfloat16)
    w2 = torch.zeros(2, 128, 256, dtype=torch.bfloat16)
    with patch.object(moe, "grouped_fp8_mm") as tma, patch.object(moe, "_run_scaled_grouped_mm") as scaled:
        moe._warm_scaled_products(w1, w2, rows=32, num_experts=256)
        for impl in (tma, scaled):
            assert {(c.args[1].shape[1:], c.kwargs["fast_accum"]) for c in impl.call_args_list} == {
                (shape, fast) for shape in ((256, 256), (128, 256), (256, 128)) for fast in (False, True)
            }
        assert all(not c.kwargs["transpose"] and c.kwargs["expert_capacity"] == 256 for c in tma.call_args_list)
        assert [(c.kwargs["block_m"], c.kwargs["group_m"], c.kwargs["fast_accum"])
                for c in tma.call_args_list if c.kwargs.get("scale_a_first")] == [
            (64, 2, True), (128, 4, True), (128, 4, True),
        ]
        assert {(c.args[1].shape[1:], c.kwargs["fast_accum"], c.kwargs["block_m"], c.kwargs["group_m"])
                for c in tma.call_args_list} == {
            (shape, fast, bm, group) for shape in ((256, 256), (128, 256), (256, 128))
            for fast in (False, True) for bm, group in ((64, 2), (128, 2), (128, 4))
        }


def test_warm_forced_sm90_products(monkeypatch):
    monkeypatch.setattr(moe, "_fp8_frozen_cache", {})
    monkeypatch.setenv("HALO_SM90_COMPACT_FP8_BWD", "1")
    w1 = torch.zeros(2, 256, 256, dtype=torch.bfloat16)
    w2 = torch.zeros(2, 128, 256, dtype=torch.bfloat16)
    with patch.object(moe, "grouped_fp8_mm") as tma, patch.object(moe, "_run_scaled_grouped_mm") as scaled:
        moe._warm_scaled_products(w1, w2, rows=32, num_experts=256, backend="sm90_fp8")
        scaled.assert_not_called()
        shapes = {(c.args[0].shape[1], c.args[1].shape[2], c.kwargs.get("block_m", 64),
                   c.kwargs.get("group_m", 2), c.kwargs["fast_accum"])
                  for c in tma.call_args_list if not c.kwargs["transpose"]}
        assert shapes == {(k, n, bm, group, fast) for k, n in ((256, 256), (128, 256), (256, 128))
                          for bm, group in ((64, 2), (128, 4)) for fast in (False, True)}
        assert {(c.args[1].shape[1:], c.kwargs["fast_accum"]) for c in tma.call_args_list if c.kwargs["transpose"]} == {
            (shape, fast) for shape in ((256, 256), (128, 256)) for fast in (False, True)
        }
        assert all(c.kwargs["expert_capacity"] == 256 for c in tma.call_args_list)


@pytest.mark.parametrize("tokens,backend,bm,group", [
    (4096, "sm90_fp8", 64, 2), (8192, "sm90_fp8", 128, 4), (8192, "scaled_fp8", 128, 4),
    (20480, "sm90_fp8", 128, 4), (20480, "scaled_fp8", 128, 4),
])
def test_sm90_grouped_launch(monkeypatch, tokens, backend, bm, group):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    rows = tokens * 8
    a = torch.empty(rows, 128, dtype=torch.float8_e4m3fn)
    b = torch.empty(2, 256, 128, dtype=a.dtype).transpose(1, 2)
    sa, sb = torch.empty(rows), torch.empty(2, 256)
    offs = torch.tensor([1, rows], dtype=torch.int32)
    with patch.object(torch.cuda, "get_device_properties") as props, patch.object(_grouped_kernel, "run") as run:
        props.return_value.multi_processor_count = 132
        mm = moe._ragged_mm(backend, tokens, w2=True)
        mm(a, b, sa, sb, offs, fast_accum=True)
        args, opts = run.call_args
        assert opts["grid"] == (264,)
        assert args[0].block_shape == [bm, 128]
        assert (opts["BM"], opts["GROUP_M"], opts["num_warps"], opts["num_stages"]) == (bm, group, bm // 16, 3)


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

    sizes = _offs_to_slice_sizes(offs)
    assert sizes.sum().item() == n_sorted
    expected_counts = torch.bincount(experts.reshape(-1), minlength=num_experts).to(torch.int32)
    torch.testing.assert_close(sizes, expected_counts)

    scatter_slot_idx = build_scatter_slot_idx(inv_map, n_sorted)
    assert scatter_slot_idx.dtype == torch.int32
    assert torch.equal(scatter_slot_idx.sort().values, torch.arange(n_sorted, dtype=torch.int32))
    torch.testing.assert_close((scatter_slot_idx // top_k).long(), sorted_token_idx)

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
    assert not supports_sm100_frozen_moe(tokens, w1, w2, mode="triton_bf16")
    assert not supports_sm100_frozen_moe(tokens, w1, w2, mode="deepgemm_fp8")
    assert not supports_sm100_frozen_moe(tokens, w1, w2, mode="off")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_psum_layout_and_bf16_kernels_cuda_parity():
    """Verify zero-sync PSUM layout (incl. empty experts & unsorted router top-k), fused weighted unpermute
    (fwd + d_sorted_weights -> weights.grad via _CountingSort), and top-k reduction against an independent
    per-token eager MoE reference on any CUDA GPU."""
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    num_tokens, top_k, num_experts, hidden = 37, 8, 16, 256
    # Leave experts 3 and 7 deliberately empty, and pick distinct unsorted experts per token.
    pool = torch.tensor([e for e in range(num_experts) if e not in (3, 7)], device=device)
    experts = torch.stack([pool[torch.randperm(pool.numel(), device=device)[:top_k]] for _ in range(num_tokens)])
    tokens = torch.randn((num_tokens, hidden), device=device, dtype=torch.bfloat16)
    weights = torch.rand((num_tokens, top_k), device=device, dtype=torch.bfloat16, requires_grad=True)
    expert_w = torch.randn((num_experts, hidden, hidden), device=device, dtype=torch.bfloat16) * (hidden**-0.5)

    sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_experts, None
    )
    psum_ends, src_tok_psum, weights_psum, psum_inv_map, m_cap = build_psum_layout_gpu(
        offs, sorted_token_idx, sorted_expert_ids, sorted_weights, inv_map, num_experts
    )

    counts = torch.diff(offs.cpu(), prepend=torch.zeros(1, dtype=offs.dtype)).tolist()
    pe_cpu = psum_ends.cpu().tolist()
    prev = 0
    seg_bounds: list[tuple[int, int]] = []
    for e, c in enumerate(counts):
        start = 0 if e == 0 else ((prev + 127) // 128) * 128
        assert pe_cpu[e] == start + c, f"expert {e}: expected end {start + c}, got {pe_cpu[e]}"
        seg_bounds.append((start, pe_cpu[e]))
        prev = pe_cpu[e]
    assert prev <= m_cap

    # Critical bijection invariant: psum_inv_map[t, k] MUST map back to token t and its exact sorted expert weight!
    expected_tok = torch.arange(num_tokens, device=device, dtype=torch.int32)[:, None].expand(num_tokens, top_k)
    assert torch.equal(src_tok_psum[psum_inv_map.long()], expected_tok)
    torch.testing.assert_close(weights_psum[psum_inv_map.long()], sorted_weights[inv_map].float(), atol=0.0, rtol=0.0)

    # Populate d2_psum per expert (leaving padding rows poisoned with NaN to prove padding is never read!).
    d2_psum = torch.full((m_cap, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    for e, (start, end) in enumerate(seg_bounds):
        if end > start:
            tok_e = src_tok_psum[start:end].long()
            d2_psum[start:end] = tokens[tok_e] @ expert_w[e]

    out = _weighted_unpermute_psum_fwd(d2_psum, weights_psum, psum_inv_map)

    # Independent eager PyTorch reference in original unsorted router order.
    tokens_ref = tokens.detach().clone().requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)
    ref_out = torch.zeros((num_tokens, hidden), device=device, dtype=torch.float32)
    for t in range(num_tokens):
        for k in range(top_k):
            e = int(experts[t, k].item())
            ref_out[t] = ref_out[t] + weights_ref[t, k].float() * (tokens_ref[t] @ expert_w[e]).float()
    ref_out_bf16 = ref_out.to(torch.bfloat16)
    torch.testing.assert_close(out, ref_out_bf16, atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(out)
    (ref_out_bf16 * grad_out).sum().backward()

    # Verify d_sorted_weights -> _CountingSort.backward -> weights.grad matches router-order weights_ref.grad!
    n_sorted = int(sorted_weights.shape[0])
    d_sorted_weights = torch.zeros_like(sorted_weights)
    _weighted_unpermute_psum_bwd_dw_kernel[(num_tokens,)](
        grad_out,
        d2_psum,
        inv_map.contiguous(),
        psum_inv_map.contiguous(),
        d_sorted_weights,
        num_tokens,
        n_sorted,
        hidden,
        TOP_K=top_k,
        K_PAD=triton.next_power_of_2(top_k),
        BLOCK_H=_PSUM_DW_H,
        num_warps=4,
    )
    (d_weights_ours,) = torch.autograd.grad(sorted_weights, weights, grad_outputs=d_sorted_weights)
    assert (d_weights_ours.float() - weights_ref.grad.float()).norm() / weights_ref.grad.float().norm().clamp(
        min=1e-6
    ) < 1e-2
    torch.testing.assert_close(d_weights_ours, weights_ref.grad, atol=1.5e-1, rtol=3e-2)

    # Verify d_tokens reduction over PSUM slots matches tokens_ref.grad.
    d_tok_psum = torch.full((m_cap, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    for e, (start, end) in enumerate(seg_bounds):
        if end > start:
            tok_e = src_tok_psum[start:end].long()
            g_e = (grad_out[tok_e].float() * weights_psum[start:end, None]).to(torch.bfloat16)
            d_tok_psum[start:end] = g_e @ expert_w[e].t()
    d_tokens = torch.empty((num_tokens, hidden), device=device, dtype=torch.bfloat16)
    _reduce_topk_psum_kernel[(num_tokens, triton.cdiv(hidden, _PSUM_UNPERM_H))](
        d_tok_psum, psum_inv_map, d_tokens, num_tokens, hidden, TOP_K=top_k, BLOCK_H=_PSUM_UNPERM_H, num_warps=4
    )
    torch.testing.assert_close(d_tokens, tokens_ref.grad, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="FP8 e4m3fn requires SM90+",
)
def test_psum_fp8_fused_kernels_cuda_parity():
    """Verify fused softcapped SwiGLU+FP8 (fwd & bwd) and weighted gather+FP8 cast on SM90+."""
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    num_tokens, top_k, num_experts, hidden, inter = 37, 8, 16, 256, 256
    pool = torch.tensor([e for e in range(num_experts) if e not in (3, 7)], device=device)
    experts = pool[torch.randint(0, pool.numel(), (num_tokens, top_k), device=device)]
    weights = torch.rand((num_tokens, top_k), device=device, dtype=torch.bfloat16)
    sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_experts, None
    )
    _psum_ends, src_tok_psum, weights_psum, _psum_inv_map, m_cap = build_psum_layout_gpu(
        offs, sorted_token_idx, sorted_expert_ids, sorted_weights, inv_map, num_experts
    )
    valid_mask = src_tok_psum >= 0

    glu = GluCombine.softcapped_silu(4.0, 25.0)
    d1_psum = torch.randn((m_cap, 2 * inter), device=device, dtype=torch.bfloat16)
    a2_fp8, a2_sf = _fused_softcapped_glu_cast_fp8_psum(d1_psum, src_tok_psum, glu)
    ref_glu = torch.where(valid_mask[:, None], glu.packed(d1_psum), 0.0)
    ref_a2_fp8, ref_a2_sf = cast_rows_to_fp8(
        ref_glu, torch.where(valid_mask, torch.arange(m_cap, device=device, dtype=torch.int32), -1), inter
    )
    deq_ours = (a2_fp8.float() * a2_sf.repeat_interleave(TILE, dim=1))[valid_mask]
    deq_ref = (ref_a2_fp8.float() * ref_a2_sf.repeat_interleave(TILE, dim=1))[valid_mask]
    assert (deq_ours - deq_ref).norm() / deq_ref.norm().clamp(min=1e-6) < 2e-2

    d_glu_psum = torch.randn((m_cap, inter), device=device, dtype=torch.bfloat16)
    dgu_fp8, dgu_sf = _fused_softcapped_glu_bwd_cast_fp8_psum(d1_psum, d_glu_psum, src_tok_psum, glu)
    d1_req = d1_psum.detach().clone().requires_grad_(True)
    (glu.packed(d1_req) * torch.where(valid_mask[:, None], d_glu_psum, 0.0)).sum().backward()
    ref_dgu = torch.where(valid_mask[:, None], d1_req.grad, 0.0)
    ref_dgu_fp8, ref_dgu_sf = cast_rows_to_fp8(
        ref_dgu,
        torch.where(valid_mask, torch.arange(m_cap, device=device, dtype=torch.int32), -1),
        2 * inter,
        GRADIENT_AMAX_FLOOR,
    )
    deq_bwd_ours = (dgu_fp8.float() * dgu_sf.repeat_interleave(TILE, dim=1))[valid_mask]
    deq_bwd_ref = (ref_dgu_fp8.float() * ref_dgu_sf.repeat_interleave(TILE, dim=1))[valid_mask]
    assert (deq_bwd_ours - deq_bwd_ref).norm() / deq_bwd_ref.norm().clamp(min=1e-6) < 2e-2

    grad_out = torch.randn((num_tokens, hidden), device=device, dtype=torch.bfloat16)
    gd2_fp8 = torch.empty((m_cap, hidden), device=device, dtype=torch.float8_e4m3fn)
    gd2_sf = torch.empty((m_cap, hidden // TILE), device=device, dtype=torch.float32)
    _weighted_gather_cast_fp8_psum_kernel[(triton.cdiv(m_cap, _PSUM_GLU_ROWS), hidden // TILE)](
        grad_out,
        src_tok_psum,
        weights_psum,
        gd2_fp8,
        gd2_sf,
        m_cap,
        hidden,
        ROWS=_PSUM_GLU_ROWS,
        TILE=TILE,
        FLOOR=GRADIENT_AMAX_FLOOR,
        FMAX=E4M3_MAX,
        num_warps=1,
    )
    safe_tok = src_tok_psum.clamp(min=0).long()
    ref_gd2 = torch.where(valid_mask[:, None], grad_out[safe_tok].float() * weights_psum[:, None], 0.0)
    deq_gd2 = (gd2_fp8.float() * gd2_sf.repeat_interleave(TILE, dim=1))[valid_mask]
    assert (deq_gd2 - ref_gd2[valid_mask]).norm() / ref_gd2[valid_mask].norm().clamp(min=1e-6) < 5e-2


def test_psum_triton_kernels_compile_for_sm100():
    """Verify every PSUM DeepGEMM FP8 Triton helper compiles offline to a real Blackwell SM100 cubin."""
    target = GPUTarget("cuda", 100, 32)
    specs = [
        ASTSource(
            fn=_build_psum_meta_kernel,
            signature={"offs_ptr": "*i32", "psum_ends_ptr": "*i32", "shifts_ptr": "*i32", "num_experts": "i32"},
            constexprs={"E_PAD": 128, "ALIGN": _PSUM_ALIGN},
        ),
        ASTSource(
            fn=_scatter_psum_src_kernel,
            signature={
                "sorted_tok_ptr": "*i64",
                "sorted_exp_ptr": "*i32",
                "sorted_w_ptr": "*bf16",
                "shifts_ptr": "*i32",
                "src_tok_psum_ptr": "*i32",
                "weights_psum_ptr": "*fp32",
                "n_sorted": "i32",
            },
            constexprs={"BLOCK": 1024},
        ),
        ASTSource(
            fn=_map_inv_to_psum_kernel,
            signature={
                "inv_map_ptr": "*i64",
                "sorted_exp_ptr": "*i64",
                "shifts_ptr": "*i32",
                "psum_inv_ptr": "*i32",
                "n_slots": "i32",
                "n_sorted": "i32",
            },
            constexprs={"BLOCK": 1024},
        ),
        ASTSource(
            fn=_softcapped_glu_cast_fp8_psum_kernel,
            signature={
                "gate_up_ptr": "*bf16",
                "src_tok_psum_ptr": "*i32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_sf_ptr": "*fp32",
                "m_cap": "i32",
                "inter": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            },
            constexprs={"ROWS": _PSUM_GLU_ROWS, "TILE": TILE, "FLOOR": REFERENCE_AMAX_FLOOR, "FMAX": E4M3_MAX},
        ),
        ASTSource(
            fn=_softcapped_glu_bwd_cast_fp8_psum_kernel,
            signature={
                "gate_up_ptr": "*bf16",
                "d_glu_ptr": "*bf16",
                "src_tok_psum_ptr": "*i32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_sf_ptr": "*fp32",
                "m_cap": "i32",
                "inter": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            },
            constexprs={"ROWS": _PSUM_GLU_ROWS, "TILE": TILE, "FLOOR": GRADIENT_AMAX_FLOOR, "FMAX": E4M3_MAX},
        ),
        ASTSource(
            fn=_weighted_unpermute_psum_fwd_kernel,
            signature={
                "d2_psum_ptr": "*bf16",
                "weights_psum_ptr": "*fp32",
                "psum_inv_ptr": "*i32",
                "out_ptr": "*bf16",
                "num_tokens": "i32",
                "hidden": "i32",
            },
            constexprs={"TOP_K": 8, "BLOCK_H": _PSUM_UNPERM_H, "K_BITS": _DIRECT_K_BITS},
        ),
        ASTSource(
            fn=_psum_scan_kernel,
            signature={
                "hist_ptr": "*i32",
                "psum_ends_ptr": "*i32",
                "shift_ptr": "*i32",
                "n_blocks": "i32",
                "n_local": "i32",
            },
            constexprs={"E_PAD": 128, "CHUNK": 16, "ALIGN": _PSUM_ALIGN},
        ),
        ASTSource(
            fn=_psum_place_kernel,
            signature={
                "experts_ptr": "*i64",
                "weights_ptr": "*fp32",
                "shift_ptr": "*i32",
                "src_tok_psum_ptr": "*i32",
                "weights_psum_ptr": "*fp32",
                "psum_packed_inv_ptr": "*i32",
                "src_exp_ptr": "*i16",
                "src_slot_ptr": "*i32",
                "n_rows": "i32",
                "n_local": "i32",
                "m_cap": "i32",
            },
            constexprs={
                "TOP_K": 8,
                "K_PAD": 8,
                "ROWS": 128,
                "E_PAD": 128,
                "LANE_BITS": 10,
                "K_BITS": _DIRECT_K_BITS,
                "ROUND_BF16": True,
                "WRITE_SRC_EXP": False,
                "WRITE_SRC_SLOT": False,
            },
        ),
        ASTSource(
            fn=_gather_cast_fp8_psum_fwd_kernel,
            signature={
                "tokens_ptr": "*bf16",
                "src_tok_psum_ptr": "*i32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_sf_ptr": "*fp32",
                "m_cap": "i32",
                "hidden": "i32",
            },
            constexprs={"ROWS": _PSUM_GLU_ROWS, "TILE": TILE, "FLOOR": REFERENCE_AMAX_FLOOR, "FMAX": E4M3_MAX},
        ),
        ASTSource(
            fn=_weighted_unpermute_psum_bwd_dw_direct_kernel,
            signature={
                "grad_out_ptr": "*bf16",
                "d2_psum_ptr": "*bf16",
                "psum_packed_inv_ptr": "*i32",
                "d_weights_ptr": "*fp32",
                "num_tokens": "i32",
                "hidden": "i32",
            },
            constexprs={
                "TOP_K": 8,
                "K_PAD": 8,
                "BLOCK_H": _PSUM_DW_H,
                "K_BITS": _DIRECT_K_BITS,
                "ROUND_BF16": True,
            },
        ),
        ASTSource(
            fn=_weighted_unpermute_psum_bwd_dw_kernel,
            signature={
                "grad_out_ptr": "*bf16",
                "d2_psum_ptr": "*bf16",
                "inv_map_ptr": "*i64",
                "psum_inv_ptr": "*i32",
                "d_sorted_weights_ptr": "*bf16",
                "num_tokens": "i32",
                "n_sorted": "i32",
                "hidden": "i32",
            },
            constexprs={"TOP_K": 8, "K_PAD": 8, "BLOCK_H": _PSUM_DW_H},
        ),
        ASTSource(
            fn=_weighted_gather_cast_fp8_psum_kernel,
            signature={
                "grad_out_ptr": "*bf16",
                "src_tok_psum_ptr": "*i32",
                "weights_psum_ptr": "*fp32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_sf_ptr": "*fp32",
                "m_cap": "i32",
                "hidden": "i32",
            },
            constexprs={"ROWS": _PSUM_GLU_ROWS, "TILE": TILE, "FLOOR": GRADIENT_AMAX_FLOOR, "FMAX": E4M3_MAX},
        ),
        ASTSource(
            fn=_reduce_topk_psum_kernel,
            signature={
                "d_tok_psum_ptr": "*bf16",
                "psum_inv_ptr": "*i32",
                "d_tokens_ptr": "*bf16",
                "num_tokens": "i32",
                "hidden": "i32",
            },
            constexprs={"TOP_K": 8, "BLOCK_H": _PSUM_UNPERM_H, "K_BITS": 0},
        ),
    ]
    for src in specs:
        compiled = triton_compile(src, target=target)
        assert compiled.asm.get("cubin")


def test_sm90_rowwise_fp8_triton_kernels_compile_to_cubin():
    """Offline compile all SM90 Hopper rowwise FP8 and 1-copy transpose Triton kernels to real SM90 CUBINs."""
    target = GPUTarget("cuda", 90, 64)
    specs = [
        ASTSource(
            fn=_fp8_transpose_3d_kernel,
            signature={"src_ptr": "*u8", "dst_ptr": "*u8", "R": "i32", "C": "i32"},
            constexprs={"BLOCK_R": 128, "BLOCK_C": 64, "FULL": True},
        ),
        ASTSource(
            fn=_gather_cast_rowwise_fp8_kernel,
            signature={
                "src_ptr": "*bf16",
                "src_tok_ptr": "*i32",
                "weights_ptr": "*fp32",
                "src_exp_ptr": "*i16",
                "w_scale_ptr": "*fp32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_scale_ptr": "*fp32",
                "m_cap": "i32",
                "cols": "i32",
            },
            constexprs={
                "FLOOR": REFERENCE_AMAX_FLOOR,
                "FMAX": E4M3_MAX,
                "BLOCK_C": 4096,
                "HAS_WEIGHT": True,
                "HAS_W_SCALE": True,
                "SINGLE_PASS": True,
            },
        ),
        ASTSource(
            fn=_gather_cast_rowwise_fp8_split_kernel,
            signature={
                "src_ptr": "*bf16",
                "route_ptr": "*i32",
                "weights_ptr": "*fp32",
                "src_exp_ptr": "*i16",
                "w_scale_ptr": "*fp32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_scale_ptr": "*fp32",
                "m_cap": "i32",
                "cols": "i32",
            },
            constexprs={
                "FLOOR": REFERENCE_AMAX_FLOOR,
                "FMAX": E4M3_MAX,
                "BLOCK_LO": 2048,
                "BLOCK_HI": 256,
                "HAS_WEIGHT": True,
                "HAS_W_SCALE": True,
                "FANOUT": 0,
                "K_BITS": _DIRECT_K_BITS,
                "DENSE_FULL": True,
            },
        ),
        ASTSource(
            fn=_softcapped_glu_cast_rowwise_fp8_kernel,
            signature={
                "gate_up_ptr": "*bf16",
                "src_tok_ptr": "*i32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_scale_ptr": "*fp32",
                "d1_fp8_ptr": "*fp8e4nv",
                "d1_scale_ptr": "*fp32",
                "m_cap": "i32",
                "inter": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            },
            constexprs={
                "FLOOR": REFERENCE_AMAX_FLOOR,
                "FMAX": E4M3_MAX,
                "BLOCK_I": 2048,
                "SINGLE_PASS": True,
                "SAVE_D1_FP8": True,
            },
        ),
        ASTSource(
            fn=_softcapped_glu_cast_rowwise_fp8_split_kernel,
            signature={
                "gate_up_ptr": "*bf16",
                "src_tok_ptr": "*i32",
                "out_fp8_ptr": "*fp8e4nv",
                "out_scale_ptr": "*fp32",
                "d1_fp8_ptr": "*fp8e4nv",
                "d1_scale_ptr": "*fp32",
                "m_cap": "i32",
                "inter": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            },
            constexprs={
                "FLOOR": REFERENCE_AMAX_FLOOR,
                "FMAX": E4M3_MAX,
                "BLOCK_LO": 1024,
                "BLOCK_HI": 128,
                "DENSE_FULL": True,
                "SAVE_D1_FP8": True,
            },
        ),
        ASTSource(
            fn=_softcapped_glu_bwd_cast_rowwise_fp8_kernel,
            signature={
                "gate_up_ptr": "*fp8e4nv",
                "d_glu_ptr": "*bf16",
                "src_tok_ptr": "*i32",
                "d1_scale_ptr": "*fp32",
                "src_exp_ptr": "*i16",
                "w_scale_ptr": "*fp32",
                "weights_sorted_ptr": "*fp32",
                "src_slot_ptr": "*i32",
                "d_weights_ptr": "*bf16",
                "out_fp8_ptr": "*fp8e4nv",
                "out_scale_ptr": "*fp32",
                "m_cap": "i32",
                "inter": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            },
            constexprs={
                "FLOOR": GRADIENT_AMAX_FLOOR,
                "FMAX": E4M3_MAX,
                "BLOCK_I": 2048,
                "SINGLE_PASS": True,
                "D1_IS_FP8": True,
                "HAS_W_SCALE": True,
                "MUL_ROUTER_W": True,
                "COMPUTE_DW": True,
                "ROUND_DW_BF16": True,
                "D1_BLOCK": 0,
            },
        ),
        ASTSource(
            fn=_softcapped_glu_bwd_cast_rowwise_fp8_split_kernel,
            signature={
                "gate_up_ptr": "*fp8e4nv",
                "d_glu_ptr": "*bf16",
                "src_tok_ptr": "*i32",
                "d1_scale_ptr": "*fp32",
                "src_exp_ptr": "*i16",
                "w_scale_ptr": "*fp32",
                "weights_sorted_ptr": "*fp32",
                "src_slot_ptr": "*i32",
                "d_weights_ptr": "*bf16",
                "out_fp8_ptr": "*fp8e4nv",
                "out_scale_ptr": "*fp32",
                "m_cap": "i32",
                "inter": "i32",
                "gate_cap": "fp32",
                "inv_gate_cap": "fp32",
                "up_cap": "fp32",
                "inv_up_cap": "fp32",
            },
            constexprs={
                "FLOOR": GRADIENT_AMAX_FLOOR,
                "FMAX": E4M3_MAX,
                "BLOCK_LO": 1024,
                "BLOCK_HI": 128,
                "DENSE_FULL": True,
                "D1_IS_FP8": True,
                "HAS_W_SCALE": True,
                "MUL_ROUTER_W": True,
                "COMPUTE_DW": True,
                "ROUND_DW_BF16": True,
                "D1_BLOCK": 0,
            },
        ),
    ]
    for src in specs:
        compiled = triton_compile(src, target=target)
        assert compiled.asm.get("cubin")


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 9
        and hasattr(torch, "_scaled_grouped_mm")
    ),
    reason="SM90+ CUDA with torch._scaled_grouped_mm required",
)
def test_sm90_scaled_fp8_frozen_moe_parity_remat_and_cudagraph():
    """Verify SM90+ ragged scaled_fp8 frozen MoE (no_grad, full skip, remat_w2, BF16 weight release/restore, and
    CUDA Graph capture) against BF16 reference on asymmetric Inkling-2-like shapes."""
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    num_tokens, top_k, num_experts, hidden, inter = 41, 8, 16, 256, 128
    pool = torch.tensor([e for e in range(num_experts) if e not in (2, 11)], device=device)
    experts = torch.stack([pool[torch.randperm(pool.numel(), device=device)[:top_k]] for _ in range(num_tokens)])
    tokens_base = torch.randn((num_tokens, hidden), device=device, dtype=torch.bfloat16) * 0.25
    weights_base = torch.rand((num_tokens, top_k), device=device, dtype=torch.bfloat16)
    weights_base = (weights_base / weights_base.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    w1 = torch.randn((num_experts, hidden, 2 * inter), device=device, dtype=torch.bfloat16) * (hidden**-0.5)
    w2 = torch.randn((num_experts, inter, hidden), device=device, dtype=torch.bfloat16) * (inter**-0.5)
    dout = torch.randn((num_tokens, hidden), device=device, dtype=torch.bfloat16) * 0.2
    glu = GluCombine.softcapped_silu(10.0, 10.0)

    # Eager BF16 reference
    tok_ref = tokens_base.detach().clone().requires_grad_(True)
    wt_ref = weights_base.detach().clone().requires_grad_(True)
    acc = torch.zeros((num_tokens, hidden), device=device, dtype=torch.float32)
    for t in range(num_tokens):
        for k in range(top_k):
            e = int(experts[t, k].item())
            gu = tok_ref[t : t + 1] @ w1[e]
            g_out = glu.packed(gu)
            y = g_out @ w2[e]
            acc[t] = acc[t] + wt_ref[t, k].float() * y[0].float()
    ref_out = acc.to(torch.bfloat16)
    ref_out.backward(dout)

    # 0) Verify direct ALIGN=1 ragged routing produces exact cumulative offs and zero padding rows
    offs_r, src_tok_r, weights_r, packed_inv_r, m_cap_r = build_direct_ragged_routing_gpu(
        experts, weights_base, num_experts, round_bf16=True
    )
    assert m_cap_r == num_tokens * top_k
    assert int(offs_r[-1].item()) == num_tokens * top_k
    assert int((src_tok_r >= 0).sum().item()) == num_tokens * top_k
    assert weights_r.shape == (m_cap_r,)
    assert packed_inv_r.shape == (num_tokens, top_k)

    # 1) no_grad forward
    with torch.no_grad():
        out_ng = sm100_frozen_moe_forward(
            tokens_base, experts, weights_base, w1, w2, glu, num_experts, torch.bfloat16, mode="scaled_fp8"
        )
    rel_ng = (out_ng.float() - ref_out.float()).norm() / ref_out.float().norm()
    assert rel_ng.item() < 0.08

    # 2) Full-skip & remat_w2 parity (remat_w2 must match full-skip bit-for-bit!)
    results = {}
    for remat in (False, True):
        tok_q = tokens_base.detach().clone().requires_grad_(True)
        wt_q = weights_base.detach().clone().requires_grad_(True)
        prev = set_sm100_frozen_moe_remat_w2(remat)
        try:
            out_q = sm100_frozen_moe_forward(
                tok_q, experts, wt_q, w1, w2, glu, num_experts, torch.bfloat16, mode="scaled_fp8"
            )
            out_q.backward(dout)
        finally:
            set_sm100_frozen_moe_remat_w2(prev)
        assert ((out_q.float() - ref_out.float()).norm() / ref_out.float().norm()).item() < 0.08
        assert ((tok_q.grad.float() - tok_ref.grad.float()).norm() / tok_ref.grad.float().norm()).item() < 0.10
        assert ((wt_q.grad.float() - wt_ref.grad.float()).norm() / wt_ref.grad.float().norm()).item() < 0.10
        results[remat] = (out_q.detach(), tok_q.grad.detach(), wt_q.grad.detach())

    assert torch.equal(results[False][0], results[True][0])
    assert torch.equal(results[False][1], results[True][1])
    assert torch.equal(results[False][2], results[True][2])

    # 3) prepare_sm100_frozen_fp8_weights + BF16 storage release + restore_sm100_frozen_bf16_weights
    class _DummyMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(w1.clone(), requires_grad=False)
            self.down_proj = torch.nn.Parameter(w2.clone(), requires_grad=False)

    class _DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _DummyMLP()

    class _DummyText(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer()])

    dummy = _DummyText()
    assert prepare_sm100_frozen_fp8_weights(dummy, world_size=1) == 1
    mlp = dummy.layers[0].mlp
    assert mlp.gate_up_proj.untyped_storage().size() == 0
    assert mlp.down_proj.untyped_storage().size() == 0
    out_prepped = sm100_frozen_moe_forward(
        tokens_base,
        experts,
        weights_base,
        mlp.gate_up_proj,
        mlp.down_proj,
        glu,
        num_experts,
        torch.bfloat16,
        mode="scaled_fp8",
        w1_fp8=mlp._sm100_fp8_w1,
        w2_fp8=mlp._sm100_fp8_w2,
    )
    assert torch.equal(out_prepped, results[False][0])
    assert restore_sm100_frozen_bf16_weights(mlp)
    assert mlp.gate_up_proj.untyped_storage().size() > 0
    assert ((mlp.gate_up_proj.float() - w1.float()).norm() / w1.float().norm()).item() < 0.06

    # 4) CUDA Graph capture + replay exact bit-parity
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.no_grad():
        _ = sm100_frozen_moe_forward(
            tokens_base, experts, weights_base, w1, w2, glu, num_experts, torch.bfloat16, mode="scaled_fp8"
        )
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g, stream=s), torch.no_grad():
        g_out = sm100_frozen_moe_forward(
            tokens_base, experts, weights_base, w1, w2, glu, num_experts, torch.bfloat16, mode="scaled_fp8"
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_ng)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9, reason="SM90+ required")
@pytest.mark.parametrize("width,top_k", [(2304, 8), (2336, 3), (3072, 4)])
@pytest.mark.parametrize("floor", [REFERENCE_AMAX_FLOOR, GRADIENT_AMAX_FLOOR])
def test_ragged_cast_fanout_matches_gather(width, top_k, floor):
    """Repeated experts, zero rows and partial vectors must preserve FP8 bits and FP32 scales."""
    torch.manual_seed(731)
    experts = torch.randint(0, 13, (87, top_k), device="cuda")
    weights = torch.rand(experts.shape, device="cuda")
    _, src_tok, _, packed_inv, _ = build_direct_ragged_routing_gpu(experts, weights, 16)
    x = torch.randn((87, width), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].mul_(1e-8)
    expected, scales = _gather_cast_rowwise_fp8(x, src_tok, width, floor=floor)
    actual, fanout_scales = _gather_cast_rowwise_fp8(x, src_tok, width, packed_inv=packed_inv, floor=floor)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(fanout_scales, scales)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9, reason="SM90+ required")
@pytest.mark.parametrize("inter", [1152, 1168])
@pytest.mark.parametrize("save", [False, True])
def test_sm90_dense_glu_matches_masked(inter: int, save: bool):
    """Direct routes may omit guards only for a full high tile. Include FP8 saves and out-of-order router gradients."""
    torch.manual_seed(453)
    rows = 79
    src = torch.arange(rows, device="cuda", dtype=torch.int32) // 3
    slots = torch.randperm(rows, device="cuda", dtype=torch.int32)
    d1 = torch.randn((rows, 2 * inter), device="cuda", dtype=torch.bfloat16)
    d1[0].zero_()
    grad = torch.randn((rows, inter), device="cuda", dtype=d1.dtype)
    weights = torch.rand(rows, device="cuda")
    glu = GluCombine.softcapped_silu(10.0, 8.0)

    def run(dense):
        out, scale, saved, scales = _fused_softcapped_glu_cast_rowwise_fp8(
            d1, src, glu, dense_routes=dense, save_d1_fp8=save
        )
        dw = torch.full_like(weights, float("nan"))
        dx, dx_scale = _fused_softcapped_glu_bwd_cast_rowwise_fp8(
            saved if save else d1, grad, src, glu, dense_routes=dense, d1_scale=scales,
            weights_sorted=weights, src_slot=slots, d_weights=dw,
        )
        assert torch.isfinite(dw).all()
        return out, scale, saved, scales, dx, dx_scale, dw

    for expected, actual in zip(run(False), run(True), strict=True):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_router_top8_ties_and_sparse_adjoint():
    torch.manual_seed(572)
    x = torch.zeros(19, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 2304, device="cuda", dtype=x.dtype)
    bias = torch.zeros(128, device="cuda")
    bias[11] = 1
    indices, weights = fused_inkling2_topk_router(x, w, bias, top_k=8, route_scale=8.0)
    expected = torch.tensor([11, 0, 1, 2, 3, 4, 5, 6], device="cuda")
    assert torch.equal(indices, expected.expand_as(indices))
    assert torch.equal(weights, torch.ones_like(weights))
    with torch.no_grad():
        ids, probs = fused_inkling2_topk_router(x, w, bias, top_k=8, route_scale=8.0)
        assert torch.equal(ids, indices) and torch.equal(probs, weights)
    dw = torch.randn_like(weights)
    weights.backward(dw)
    expected_dx = (dw - dw.mean(1, keepdim=True)) * 0.5 @ w[expected].float()
    torch.testing.assert_close(x.grad.float(), expected_dx, rtol=0.005, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="SM90 required")
def test_sm90_compact_transpose_and_fused_glu():
    """Exercise empty experts, partial tiles, unequal K/N and the final register-resident GLU stripe."""
    torch.manual_seed(613)
    rows, k, n = 193, 256, 2304
    offs = torch.tensor([0, 13, 13, rows], device="cuda", dtype=torch.int32)
    bank = torch.randint(-1, 2, (4, n, k), device="cuda").to(torch.float8_e4m3fn)
    sb = torch.full((4, n), 0.5, device="cuda")
    sa = torch.full((rows,), 0.25, device="cuda")
    x = torch.randint(-1, 2, (rows, n), device="cuda").to(bank.dtype)
    dx = grouped_fp8_mm(x, bank.transpose(1, 2), sa, sb, offs, transpose=True, fast_accum=True)
    expected = torch.cat((x[:13].float() @ bank[1].float(), x[13:].float() @ bank[3].float()))
    # The input already folds in sb. Applying it again would halve the adjoint.
    assert torch.equal(dx, (expected * sa[:, None]).bfloat16())

    glu = GluCombine.softcapped_silu(10.0, 8.0)
    args = (x[:, :k].contiguous(), bank.transpose(1, 2), sa, sb, offs)
    d1 = grouped_fp8_mm(*args, fast_accum=True)
    src = torch.arange(rows, device="cuda", dtype=torch.int32)
    ref, scale, _, _ = _fused_softcapped_glu_cast_rowwise_fp8(d1, src, glu, dense_routes=True)
    for save, compact in ((False, False), (True, False), (True, True)):
        out, sf, saved, saved_sf = grouped_fp8_glu(*args, glu, fast_accum=True, save=save, compact=compact)
        assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)) and torch.equal(sf, scale)
        if compact:
            blocks = d1.float().view(rows, -1, 128)
            peak = blocks.abs().amax(-1).clamp_min(REFERENCE_AMAX_FLOOR)
            torch.testing.assert_close(saved_sf, peak / E4M3_MAX)
            q = (blocks * (E4M3_MAX / peak).unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
            assert torch.equal(saved.view(torch.uint8), q.to(saved.dtype).view(rows, n).view(torch.uint8))
        elif save:
            assert torch.equal(saved, d1) and saved_sf is None
        else:
            assert saved is None and saved_sf is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="SM90 required")
@pytest.mark.parametrize("tokens,backward", [(2048, False), (8192, False), (16384, True)])
def test_sm90_w1_cutlass_epilogue(tokens, backward):
    """Non-power-of-two scales exercise both FP32 rounding steps before the BF16 store."""
    torch.manual_seed(613)
    rows, k, n = 641, 2304, 2304
    a = torch.randn(rows, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(4, n, k, device="cuda").to(a.dtype).transpose(1, 2)
    sa, sb = torch.rand(rows, device="cuda"), torch.rand(4, n, device="cuda")
    offs = torch.tensor([0, 13, 13, rows], device="cuda", dtype=torch.int32)
    ref = moe._run_scaled_grouped_mm(a, b, sa, sb, offs, fast_accum=True)
    mm = moe._ragged_mm("scaled_fp8", tokens, backward=backward)
    assert torch.equal(mm(a, b, sa, sb, offs, fast_accum=True), ref)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="SM90 required")
def test_sm90_w1_tile_promotion():
    # The small middle term survives cancellation only when tile sums are accumulated with enough precision.
    rows, k = 641, 2304
    x = torch.zeros(rows, k, device="cuda")
    x[:, 0], x[:, 128], x[:, 256] = 256, 1, -256
    w = torch.zeros(2, k, k, device="cuda")
    w[:, :, 0], w[:, :, 128], w[:, :, 256] = 256, 1 / 64, 256
    w[1, :, 128].neg_()
    offs = torch.tensor([64, rows], device="cuda", dtype=torch.int32)
    ref = torch.cat((x[:64] @ w[0].T, x[64:] @ w[1].T)).bfloat16()
    a, b = x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn).transpose(1, 2)
    sa, sb = torch.ones(rows, device="cuda"), torch.ones(2, k, device="cuda")
    for bm, group in ((64, 2), (128, 2), (128, 4)):
        out = grouped_fp8_mm(a, b, sa, sb, offs, fast_accum=False, block_m=bm, group_m=group)
        assert torch.equal(out, ref)


@triton.jit
def _schedule_kernel(offs, out, experts, COLS: tl.constexpr, BM: tl.constexpr, GROUP_M: tl.constexpr):
    ends, total = _tile_ends(offs, experts, 128, BM)
    tile = tl.program_id(0)
    if tile < total * COLS:
        expert, row, end, col = _grouped_tile(offs, ends, tile, BM, COLS, GROUP_M)
        tl.store(out + 4 * tile, expert)
        tl.store(out + 4 * tile + 1, row)
        tl.store(out + 4 * tile + 2, end)
        tl.store(out + 4 * tile + 3, col)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cols", [9, 18])
@pytest.mark.parametrize("bm,group_m", [(64, 2), (64, 4), (128, 2), (128, 4)])
def test_sm90_grouped_schedule(cols, bm, group_m):
    # Leading, interior and trailing empty experts, and every possible short final group.
    counts = [0, 32, 0, 0, 65, 128, 129, 256, 301, 4 * bm, 5 * bm + 1, 7 * bm, 9 * bm, 0]
    offs = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    expected = []
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        for base in range(start, end, bm * group_m):
            for col in range(cols):
                for row in range(base, min(base + bm * group_m, end), bm):
                    expected.append([expert, row, end, col])
        start = end
    out = torch.full((len(expected), 4), -1, device="cuda", dtype=torch.int32)
    _schedule_kernel[(len(expected),)](offs, out, len(counts), cols, bm, group_m)
    assert out.tolist() == expected


def _compile_persistent(bm, k, n, fast, *, group_m=1, w4=False, transpose=False, save=None, dtype="fp8e4nv",
                        bn=128, stages=3, scale_a_first=False):
    warps = 8 if bm == 128 or bn == 256 or save is not None else 4
    types = [f"tensordesc<{dtype}[{bm},128]>", "tensordesc<u8[128,64]>" if w4 else f"tensordesc<{dtype}[{bn},128]>",
             "*fp32", "*u8" if w4 else "*fp32", "*i32"]
    meta = {
        "E_PAD": 128, "K": k, "N": n, "BM": bm,
        "BN": bn, "BK": 128, "GROUP": 32 if w4 else 0, "FAST": fast,
    }
    if save is None:
        fn = _grouped_kernel
        types += ["*bf16", "i32"]
        meta.update(TRANSPOSE=transpose, GROUP_M=group_m, SCALE_A_FIRST=scale_a_first)
    else:
        fn = _grouped_glu_kernel
        types += ["*fp8e4nv", "*fp32", "*fp8e4nv" if save == "compact" else "*bf16", "*fp32", "*fp32", "i32"]
        types += ["fp32"] * 4
        meta.update(SAVE=save != "none", COMPACT=save == "compact", FLOOR=REFERENCE_AMAX_FLOOR, FMAX=E4M3_MAX)
    # Mirror the JIT's 16-byte alignment specialization for freshly allocated PyTorch buffers.
    attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(types) if ty.startswith("*")}
    src = ASTSource(fn, dict(zip(fn.arg_names[:len(types)], types, strict=True)), meta, attrs=attrs)
    return triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": warps, "num_stages": stages})


@pytest.mark.parametrize("bm,group_m,k,n,fast,bn,scale_a_first", [
    (64, 2, 2304, 2304, False, 128, False), (64, 2, 1152, 2048, True, 256, False),
    (64, 2, 2048, 2304, True, 256, True), (128, 2, 2304, 2304, True, 256, False),
    (128, 4, 1152, 2304, True, 256, False), (128, 4, 2304, 2048, True, 256, True),
    (128, 4, 2304, 1152, False, 128, False), (128, 4, 2304, 1152, True, 128, False),
])
def test_sm90_grouped_pipeline(monkeypatch, bm, group_m, k, n, fast, bn, scale_a_first, tmp_path):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    a = torch.empty(17, k, dtype=torch.float8_e4m3fn)
    b = torch.empty(2, n, k, dtype=a.dtype).transpose(1, 2)
    with patch.object(torch.cuda, "get_device_properties") as props, patch.object(_grouped_kernel, "run") as run:
        props.return_value.multi_processor_count = 132
        grouped_fp8_mm(a, b, torch.ones(17), torch.ones(2, n), torch.tensor([1, 17], dtype=torch.int32),
                       fast_accum=fast, block_m=bm, group_m=group_m, scale_a_first=scale_a_first)
        args, opts = run.call_args
    dual = bn == 128 and (bm == 64 or fast)
    stages = 3 if dual and bm == 128 else 4
    assert opts["grid"] == (264 if dual else 132,)
    assert args[0].block_shape == [bm, 128] and args[1].block_shape == [bn, 128]
    assert (opts["BN"], opts["SCALE_A_FIRST"], opts["num_stages"]) == (bn, scale_a_first, stages)
    assert opts["num_warps"] == (4 if bm == 64 and bn == 128 else 8)
    compiled = _compile_persistent(bm, k, n, fast, group_m=group_m, bn=bn, stages=stages, scale_a_first=scale_a_first)
    assert compiled.metadata.shared + 1024 <= (114 if dual else 228) * 1024
    assert "L2::evict_first" in compiled.asm["ptx"]
    cubin = tmp_path / "pipeline.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    sass = subprocess.check_output([triton.knobs.nvidia.cuobjdump.path, "-sass", "-res-usage", cubin], text=True)
    assert "STACK:0 " in sass and "LOCAL:0 " in sass and "LDL." not in sass and "STL." not in sass
    assert int(sass.split("REG:", 1)[1].split()[0]) <= (128 if dual and bm == 128 else 235)
    assert "UTMALDG" in sass and "STG.E.EF.128" in sass
    assert f"QGMMA.64x{bn if bm == 128 else 128}x32.F32.E4M3.E4M3" in sass
    assert ("FADD" in sass) is not fast


@pytest.mark.parametrize("w4, transpose, fast, save", [
    (False, True, False, None), (False, True, True, None), (True, True, True, None), (True, False, False, None),
    (False, False, True, "compact"), (False, False, False, "bf16"), (False, False, True, "none"),
])
def test_sm90_persistent_cubin(w4, transpose, fast, save, tmp_path):
    bm = 128 if transpose and not w4 else 64
    compiled = _compile_persistent(bm, 2304, 1152 if transpose and fast else 2304, fast,
                                   w4=w4, transpose=transpose, save=save)
    ptx = compiled.asm["ptx"]
    assert compiled.asm["cubin"] and compiled.metadata.shared <= 227 * 1024
    assert "cp.async.bulk.tensor" in ptx and "wgmma.mma_async" in ptx and "e4m3.e4m3" in ptx
    cubin = tmp_path / "grouped.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    usage = subprocess.check_output([triton.knobs.nvidia.cuobjdump.path, "-res-usage", cubin], text=True)
    assert "STACK:0 " in usage and "LOCAL:0 " in usage, usage


@pytest.mark.parametrize("bm,group_m", [(64, 2), (64, 4), (128, 2), (128, 4)])
@pytest.mark.parametrize("k,n", [(2304, 2304), (1152, 2304), (2304, 1152)])
@pytest.mark.parametrize("fast", [False, True])
def test_sm90_grouped_cubin(bm, group_m, k, n, fast, tmp_path):
    """FP8 has QGMMA K32, not BF16 HGMMA K16. Both projections and both W2 directions must pipeline."""
    compiled = _compile_persistent(bm, k, n, fast, group_m=group_m)
    assert compiled.metadata.shared <= 227 * 1024
    assert "cp.async.bulk.tensor" in compiled.asm["ptx"] and "wgmma.mma_async" in compiled.asm["ptx"]
    cubin = tmp_path / "grouped.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    sass = subprocess.check_output([triton.knobs.nvidia.cuobjdump.path, "-sass", "-res-usage", cubin], text=True)
    assert "STACK:0 " in sass and "LOCAL:0 " in sass and "UTMALDG" in sass
    assert "LDL." not in sass and "STL." not in sass
    assert 0 < sass.count("WARPGROUP.DEPBAR") < sass.count("QGMMA.64x128x32.F32.E4M3.E4M3")
    assert ("FADD" in sass) is not fast
    if bm == 128 and fast:
        # Two eight-warp CTAs share 64K registers and 228 KiB of SM90 shared memory.
        assert int(sass.split("REG:", 1)[1].split()[0]) <= 128
        assert compiled.metadata.shared + 1024 <= 114 * 1024


@pytest.mark.parametrize("bm,group_m", [(64, 2), (64, 4), (128, 2), (128, 4)])
def test_sm90_grouped_bf16_control_cubin(bm, group_m):
    """Check the HGMMA lowering of the same schedule with BF16 descriptors as a control."""
    compiled = _compile_persistent(bm, 2304, 2304, True, group_m=group_m, dtype="bf16")
    sass = compiled.asm["sass"]
    assert "UTMALDG" in sass and "LDL." not in sass and "STL." not in sass
    assert 0 < sass.count("WARPGROUP.DEPBAR") < sass.count("HGMMA.64x128x16")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mxfp4_bank_restore_and_graph():
    torch.manual_seed(17)
    weight = torch.randn(5, 1152, 128, device="cuda", dtype=torch.bfloat16)
    weight[0].zero_()
    data, sf = pack_mxfp4_bank(weight)
    assert data.shape == (5, 128, 576) and sf.shape == (5, 128 * 36 + 1)
    assert data.dtype == sf.dtype == torch.uint8
    actual = restore_mxfp4_bank(data, sf, weight.dtype)
    levels = weight.new_tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    code = torch.stack([data & 15, data >> 4], dim=-1).flatten(-2)
    scale = torch.exp2(sf[:, 1:].float().view(5, 128, 36) - 127)
    ref = levels[(code & 7).long()] * torch.where(code < 8, 1, -1) * scale.repeat_interleave(32, dim=-1)
    assert torch.equal(actual, ref.transpose(1, 2))
    assert (actual.float() - weight.float()).norm() < 0.2 * weight.float().norm()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = restore_mxfp4_bank(data, sf, weight.dtype)
    graph.replay()
    assert torch.equal(actual, replay)
    with pytest.raises(ValueError, match="frozen"):
        pack_mxfp4_bank(weight.requires_grad_())
    weight = weight.detach()
    weight[2, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        pack_mxfp4_bank(weight)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
