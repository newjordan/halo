#!/usr/bin/env python
"""Unit tests for the Blackwell SM100 frozen-expert MoE engine (``halo/kernels/sm100_frozen_moe.py``):
mode parsing, scatter-slot inversion & coalesced top-k reduction parity, zero-sync GPU PSUM layout & fused
GLU/unpermute/gather-FP8 cast parity on CUDA, fallback guards, and offline SM100 Triton CUBIN compilation."""

from __future__ import annotations

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels.fused_glu import GluCombine
from halo.kernels.lowp.deepgemm_cast_triton import GRADIENT_AMAX_FLOOR, REFERENCE_AMAX_FLOOR, TILE, cast_rows_to_fp8
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm90_grouped_fp8_gemm import (
    _grouped_glu_kernel,
    _grouped_kernel,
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


@pytest.mark.parametrize("w4, transpose, fast, save", [
    (False, False, True, None), (False, True, False, None), (True, True, True, None), (True, False, False, None),
    (False, False, True, "compact"), (False, False, False, "bf16"), (False, False, True, "none"),
])
def test_sm90_persistent_cubin(w4, transpose, fast, save):
    """Require actual Hopper TMA loads and FP8 warp-group MMA instructions, not just a successful lowering."""
    types = ["tensordesc<fp8e4nv[64,128]>", "tensordesc<u8[128,64]>" if w4 else "tensordesc<fp8e4nv[128,128]>",
             "*fp32", "*u8" if w4 else "*fp32", "*i32"]
    meta = dict(E_PAD=128, K=2304, N=2304, BM=64, BN=128, BK=128, GROUP=32 if w4 else 0, FAST=fast)
    if save is None:
        fn = _grouped_kernel
        types += ["*bf16", "i32"]
        meta.update(TRANSPOSE=transpose)
    else:
        fn = _grouped_glu_kernel
        types += ["*fp8e4nv", "*fp32", "*fp8e4nv" if save == "compact" else "*bf16", "*fp32", "*fp32", "i32"]
        types += ["fp32"] * 4
        meta.update(SAVE=save != "none", COMPACT=save == "compact", FLOOR=REFERENCE_AMAX_FLOOR, FMAX=E4M3_MAX)
    src = ASTSource(fn, dict(zip(fn.arg_names[:len(types)], types, strict=True)), meta)
    compiled = triton_compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=4, num_stages=3))
    ptx = compiled.asm["ptx"]
    assert compiled.asm["cubin"] and compiled.metadata.shared <= 227 * 1024
    assert "cp.async.bulk.tensor" in ptx and "wgmma.mma_async" in ptx and "e4m3.e4m3" in ptx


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
