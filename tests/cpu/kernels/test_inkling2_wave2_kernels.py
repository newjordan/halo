"""Unit, parity, and offline SM100 cubin tests for Wave 2 Inkling-2-Mini kernels."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels.block_residual import (
    _block_residual_bwd_prep_kernel,
    _block_residual_bwd_prep_q1_kernel,
    _block_residual_fwd_kernel,
    _block_residual_fwd_q1_kernel,
    fused_block_attention_residual,
)
from halo.kernels.inkling2_elementwise import (
    _rms_norm_cast_bwd_dx_kernel,
    _rms_norm_cast_fwd_kernel,
    fused_mixed_add,
    fused_rms_norm_cast,
    supports_fused_rms_norm_cast,
)
from halo.kernels.inkling2_router import (
    _fused_router_bwd_dx_kernel,
    _fused_router_fwd_kernel,
    fused_inkling2_topk_router,
    supports_fused_inkling2_router,
)
from halo.kernels.message_gate import (
    _blend_rms_cast_backward,
    _blend_rms_cast_forward,
    fused_rank64_message_gate_rms_norm_cast,
)
from halo.kernels.static_conv import (
    _static_conv_bwd_dx_kernel,
    _static_conv_fwd_kernel,
    fused_static_short_conv,
)


def test_rms_norm_cast_cpu_fallback_parity():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, dtype=torch.bfloat16)
    y = fused_rms_norm_cast(x, w, 1e-6, torch.bfloat16)
    ref = F.rms_norm(x.float(), (64,), w.float(), 1e-6).to(torch.bfloat16)
    assert torch.equal(y, ref)
    assert not supports_fused_rms_norm_cast(x, w, torch.bfloat16)


def test_router_guard_rejects_cpu_and_trainable_weight():
    flat = torch.randn(8, 64, dtype=torch.bfloat16)
    w = torch.randn(16, 64, dtype=torch.float32)
    b = torch.zeros(16, dtype=torch.float32)
    assert not supports_fused_inkling2_router(flat, w, b, top_k=4, n_group=1, norm_topk_prob=True)
    assert not supports_fused_inkling2_router(flat, w, b, top_k=4, n_group=2, norm_topk_prob=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rms_norm_cast_cuda_fwd_bwd_parity():
    torch.manual_seed(7)
    x = torch.randn(2, 16, 2304, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w = (1.0 + 0.1 * torch.randn(2304, device="cuda", dtype=torch.bfloat16)).detach()
    dy = torch.randn(2, 16, 2304, device="cuda", dtype=torch.bfloat16)

    y = fused_rms_norm_cast(x, w, 1e-6, torch.bfloat16)
    with torch.no_grad():
        y_nograd = fused_rms_norm_cast(x, w, 1e-6, torch.bfloat16)
    assert torch.equal(y_nograd, y)
    y.backward(dy)
    y_ref = F.rms_norm(x_ref.float(), (2304,), w.float(), 1e-6).to(torch.bfloat16)
    y_ref.backward(dy)

    assert y.dtype == torch.bfloat16
    assert (y.float() - y_ref.float()).abs().max().item() <= 2e-2
    assert (x.grad - x_ref.grad).abs().max().item() <= 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_message_gate_rms_norm_cast_cuda_fwd_bwd_parity_noncontiguous():
    torch.manual_seed(11)
    width = 256
    h = torch.randn(2, 8, width, device="cuda", dtype=torch.float32, requires_grad=True)
    msgs = torch.randn(2, 8, 4, width, device="cuda", dtype=torch.float32, requires_grad=True)
    h_ref = h.detach().clone().requires_grad_(True)
    msgs_ref = msgs.detach().clone().requires_grad_(True)

    down_w = torch.randn(64, 2 * width, device="cuda", dtype=torch.bfloat16) * 0.05
    down_b = torch.randn(64, device="cuda", dtype=torch.bfloat16) * 0.05
    fg_w = torch.randn(width, 64, device="cuda", dtype=torch.bfloat16) * 0.05
    fg_b = torch.randn(width, device="cuda", dtype=torch.bfloat16) * 0.05
    mg_w = torch.randn(width, 64, device="cuda", dtype=torch.bfloat16) * 0.05
    mg_b = torch.randn(width, device="cuda", dtype=torch.bfloat16) * 0.05
    norm_w = (1.0 + 0.1 * torch.randn(width, device="cuda", dtype=torch.bfloat16)).detach()
    dy = torch.randn(2, 8, width, device="cuda", dtype=torch.bfloat16)

    # Non-contiguous slice from unbind(-2), matching Inkling-2-Mini looped decoder layers.
    m = msgs.unbind(-2)[1]
    y = fused_rank64_message_gate_rms_norm_cast(
        h, m, 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, norm_w, 1e-6, torch.bfloat16
    )
    with torch.no_grad():
        y_nograd = fused_rank64_message_gate_rms_norm_cast(
            h, m, 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, norm_w, 1e-6, torch.bfloat16
        )
    assert torch.equal(y_nograd, y)
    y.backward(dy)

    m_ref = msgs_ref.unbind(-2)[1]
    nh = F.rms_norm(h_ref.float(), (width,), None, 1e-6)
    nm = F.rms_norm(m_ref.float(), (width,), None, 1e-6)
    gi = torch.cat([nh, nm], dim=-1).to(torch.bfloat16)
    gh = F.linear(gi, down_w, down_b)
    fg = F.linear(gh, fg_w, fg_b).float()
    mg = F.linear(gh, mg_w, mg_b).float()
    z_ref = (1.0 - fg.tanh()) * h_ref.float() + mg.tanh() * m_ref.float()
    y_ref = F.rms_norm(z_ref, (width,), norm_w.float(), 1e-6).to(torch.bfloat16)
    y_ref.backward(dy)

    assert y.dtype == torch.bfloat16
    assert (y.float() - y_ref.float()).abs().max().item() <= 3.5e-2
    assert (y.float() - y_ref.float()).abs().mean().item() <= 2e-3
    # Single packed ``dfg_dmg @ [fg_w; mg_w]`` GEMM accumulates both gates in fp32 before one bf16 round (avoiding
    # two separate bf16 rounds in the unpacked reference), so max diff is bounded by ~1 bf16 ULP with tiny rel L2.
    assert (h.grad - h_ref.grad).abs().max().item() <= 1.5e-2
    assert (h.grad - h_ref.grad).norm().item() / h_ref.grad.norm().item() <= 3e-3
    assert (msgs.grad[:, :, 1, :] - msgs_ref.grad[:, :, 1, :]).abs().max().item() <= 1.5e-2
    assert (msgs.grad[:, :, 1, :] - msgs_ref.grad[:, :, 1, :]).norm().item() / msgs_ref.grad[
        :, :, 1, :
    ].norm().item() <= 4e-3

    # Verify packed [fg_w; mg_w] weight cache invalidates cleanly when weights mutate in-place.
    with torch.no_grad():
        fg_w.add_(0.25)
        y_mut = fused_rank64_message_gate_rms_norm_cast(
            h.detach(), m.detach(), 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, norm_w, 1e-6, torch.bfloat16
        )
    assert not torch.equal(y_mut, y_nograd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_router_cuda_fwd_bwd_parity():
    torch.manual_seed(19)
    n_rows, hidden, num_experts, top_k = 128, 256, 64, 8
    x = torch.randn(n_rows, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    # Inkling-2-Mini LoRA runs with bf16 router weights (7-bit mantissa -> exact inside tf32 10-bit Tensor Core dot).
    w = (torch.randn(num_experts, hidden, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    b = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.05
    dw = torch.randn(n_rows, top_k, device="cuda", dtype=torch.float32)

    idx_f, wt_f = fused_inkling2_topk_router(x, w, b, top_k=top_k, route_scale=8.0)
    with torch.no_grad():
        idx_ng, wt_ng = fused_inkling2_topk_router(x, w, b, top_k=top_k, route_scale=8.0)
    assert torch.equal(idx_ng, idx_f) and torch.equal(wt_ng, wt_f)
    wt_f.backward(dw)

    logits = F.linear(x_ref.float(), w.float())
    scores = logits.sigmoid()
    idx_e = torch.topk(scores + b, top_k, dim=-1, sorted=True).indices
    wt_e = scores.gather(1, idx_e)
    wt_e = wt_e / (wt_e.sum(dim=-1, keepdim=True) + 1e-20) * 8.0
    assert torch.equal(idx_f, idx_e), f"top-k index mismatch rate={(idx_f != idx_e).float().mean().item()}"
    wt_e.backward(dw)

    assert (wt_f - wt_e).abs().max().item() <= 1e-5
    assert (x.grad.float() - x_ref.grad.float()).abs().max().item() <= 1e-2
    # FP32 router weights stay on the IEEE FP32 path so fp32_router=True retains full 23-bit logit precision.
    assert not supports_fused_inkling2_router(x, w.float(), b, top_k=top_k, n_group=1, norm_topk_prob=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("res_dtype", "out_dtype"),
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
    ids=["post_attn_to_fp32", "post_mlp_to_bf16"],
)
def test_static_conv_fused_add_residual_cuda_fwd_bwd_parity(res_dtype, out_dtype):
    torch.manual_seed(31)
    x = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 16, 256, device="cuda", dtype=res_dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    res_ref = res.detach().clone().requires_grad_(True)
    w = torch.randn(256, 1, 4, device="cuda", dtype=torch.bfloat16) * 0.2
    dy = torch.randn(2, 16, 256, device="cuda", dtype=out_dtype)
    scale = 1.0 / math.sqrt(5.0)

    y = fused_static_short_conv(x, w, None, output_scale=scale, output_dtype=out_dtype, add_residual=res)
    with torch.no_grad():
        y_ng = fused_static_short_conv(x, w, None, output_scale=scale, output_dtype=out_dtype, add_residual=res)
    assert torch.equal(y_ng, y)
    y.backward(dy)

    c_ref = fused_static_short_conv(x_ref, w, None, output_scale=scale, output_dtype=torch.bfloat16)
    y_ref = fused_mixed_add(res_ref, c_ref, out_dtype)
    y_ref.backward(dy)

    assert y.dtype == out_dtype
    assert torch.equal(y, y_ref)
    assert torch.equal(res.grad, res_ref.grad)
    assert (x.grad.float() - x_ref.grad.float()).abs().max().item() <= 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("num_queries", "n_blocks"), [(1, 0), (1, 1), (1, 4), (3, 0), (4, 0), (4, 4)])
def test_block_residual_cuda_deterministic_no_raw_race(num_queries, n_blocks):
    """Regression test: register-only softmax/prep eliminates inter-warp global RAW races on Q=1 and M=0..4."""
    gen = torch.Generator(device="cuda").manual_seed(400 + num_queries * 13 + n_blocks)
    tokens, hidden = 128, 2304
    b = torch.randn(tokens, n_blocks, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    p = torch.randn(tokens, hidden, device="cuda", dtype=torch.float32, generator=gen)
    q = torch.randn(num_queries, hidden, device="cuda", dtype=torch.float32, generator=gen)
    g = torch.randn(tokens, num_queries, hidden, device="cuda", dtype=torch.float32, generator=gen)

    with torch.no_grad():
        y_ng = fused_block_attention_residual(b, p, q, 1e-6)
    y_first = fused_block_attention_residual(b, p, q, 1e-6)
    assert torch.equal(y_ng, y_first)
    for _ in range(4):
        assert torch.equal(y_first, fused_block_attention_residual(b, p, q, 1e-6))

    ref_b = b.clone().requires_grad_(True)
    ref_p = p.clone().requires_grad_(True)
    stacked = torch.cat([ref_b, ref_p.unsqueeze(-2)], dim=-2).float()
    normed = F.rms_norm(stacked, (hidden,), None, 1e-6)
    weights = (normed @ q.float().T * (hidden**-0.5)).softmax(dim=-2)
    ref_y = weights.transpose(-1, -2) @ normed
    (ref_y * g).sum().backward()

    kb = b.clone().requires_grad_(True)
    kp = p.clone().requires_grad_(True)
    ky = fused_block_attention_residual(kb, kp, q, 1e-6)
    (ky * g).sum().backward()
    assert (ky - ref_y).abs().max().item() <= 2e-5
    assert (kp.grad - ref_p.grad).abs().max().item() <= 2e-4
    if n_blocks > 0:
        assert (kb.grad.float() - ref_b.grad.float()).abs().max().item() <= 3e-2


def test_wave2_triton_kernels_compile_for_sm100():
    """Verify every Wave 2 Triton kernel compiles offline to a real Blackwell SM100 cubin."""
    target = GPUTarget("cuda", 100, 32)
    sources = [
        ASTSource(
            fn=_rms_norm_cast_fwd_kernel,
            signature={
                "x_ptr": "*fp32",
                "w_ptr": "*bf16",
                "y_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "n_rows": "i32",
                "eps": "fp32",
            },
            constexprs={"H": 2304, "BLOCK_H": 4096, "SAVE_RSTD": True},
        ),
        ASTSource(
            fn=_rms_norm_cast_bwd_dx_kernel,
            signature={
                "x_ptr": "*fp32",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dy_ptr": "*bf16",
                "dx_ptr": "*fp32",
                "n_rows": "i32",
            },
            constexprs={"H": 2304, "BLOCK_H": 4096},
        ),
        ASTSource(
            fn=_blend_rms_cast_forward,
            signature={
                "hidden_ptr": "*fp32",
                "message_ptr": "*fp32",
                "fg_mg_ptr": "*bf16",
                "norm_w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "hidden_stride": "i32",
                "message_stride": "i32",
                "width": "i32",
                "norm_eps": "fp32",
            },
            constexprs={"BLOCK": 4096, "SAVE_RSTD": True},
        ),
        ASTSource(
            fn=_blend_rms_cast_backward,
            signature={
                "hidden_ptr": "*fp32",
                "message_ptr": "*fp32",
                "fg_mg_ptr": "*bf16",
                "norm_w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "grad_ptr": "*bf16",
                "dh_ptr": "*fp32",
                "dm_ptr": "*fp32",
                "dfg_dmg_ptr": "*bf16",
                "hidden_stride": "i32",
                "message_stride": "i32",
                "width": "i32",
            },
            constexprs={"BLOCK": 4096},
        ),
        ASTSource(
            fn=_fused_router_fwd_kernel,
            signature={
                "x_ptr": "*bf16",
                "w_ptr": "*bf16",
                "bias_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "indices_ptr": "*i64",
                "sel_scores_ptr": "*fp32",
                "n_rows": "i32",
                "route_scale": "fp32",
            },
            constexprs={"H": 2304, "E": 128, "TOP_K": 8, "BLOCK_M": 32, "BLOCK_K": 32},
        ),
        ASTSource(
            fn=_fused_router_bwd_dx_kernel,
            signature={
                "dw_ptr": "*fp32",
                "sel_scores_ptr": "*fp32",
                "indices_ptr": "*i64",
                "w_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "n_rows": "i32",
                "route_scale": "fp32",
            },
            constexprs={"H": 2304, "TOP_K": 8, "BLOCK_H": 1024},
        ),
        ASTSource(
            fn=_static_conv_fwd_kernel,
            signature={
                "x_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "restarts_ptr": "*u8",
                "mask_ptr": "*u8",
                "add_residual_ptr": "*bf16",
                "out_ptr": "*fp32",
                "batch_size": "i32",
                "seq_len": "i32",
                "hidden": "i32",
                "restart_stride_b": "i32",
                "output_scale": "fp32",
            },
            constexprs={
                "KERNEL_SIZE": 4,
                "HAS_BIAS": False,
                "HAS_RESTARTS": True,
                "HAS_MASK": False,
                "HAS_ADD_RESIDUAL": True,
                "BLOCK_S": 32,
                "BLOCK_C": 128,
            },
        ),
        ASTSource(
            fn=_static_conv_bwd_dx_kernel,
            signature={
                "grad_out_ptr": "*fp32",
                "weight_ptr": "*bf16",
                "restarts_ptr": "*u8",
                "mask_ptr": "*u8",
                "dx_ptr": "*bf16",
                "d_add_residual_ptr": "*bf16",
                "batch_size": "i32",
                "seq_len": "i32",
                "hidden": "i32",
                "restart_stride_b": "i32",
                "output_scale": "fp32",
            },
            constexprs={
                "KERNEL_SIZE": 4,
                "HAS_RESTARTS": True,
                "HAS_MASK": False,
                "WRITE_D_ADD_RESIDUAL": True,
                "BLOCK_S": 32,
                "BLOCK_C": 128,
            },
        ),
        ASTSource(
            fn=_block_residual_fwd_q1_kernel,
            signature={
                "block_states_ptr": "*bf16",
                "partial_ptr": "*fp32",
                "queries_ptr": "*fp32",
                "out_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "inv_rms_ptr": "*fp32",
                "n_tokens": "i32",
                "n_blocks": "i32",
                "hidden": "i32",
                "block_row_stride": "i32",
                "block_stride": "i32",
                "eps": "fp32",
                "scale": "fp32",
            },
            constexprs={"M_PAD": 16, "BLOCK_H": 1024},
        ),
        ASTSource(
            fn=_block_residual_fwd_kernel,
            signature={
                "block_states_ptr": "*bf16",
                "partial_ptr": "*fp32",
                "queries_ptr": "*fp32",
                "out_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "inv_rms_ptr": "*fp32",
                "n_tokens": "i32",
                "n_blocks": "i32",
                "hidden": "i32",
                "num_queries": "i32",
                "block_row_stride": "i32",
                "block_stride": "i32",
                "eps": "fp32",
                "scale": "fp32",
            },
            constexprs={"Q_PAD": 4, "M_PAD": 16, "BLOCK_H": 256},
        ),
        ASTSource(
            fn=_block_residual_bwd_prep_q1_kernel,
            signature={
                "grad_out_ptr": "*fp32",
                "block_states_ptr": "*bf16",
                "partial_ptr": "*fp32",
                "queries_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "inv_rms_ptr": "*fp32",
                "u_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "n_tokens": "i32",
                "n_blocks": "i32",
                "hidden": "i32",
                "block_row_stride": "i32",
                "block_stride": "i32",
                "scale": "fp32",
            },
            constexprs={"M_PAD": 16, "BLOCK_H": 1024},
        ),
        ASTSource(
            fn=_block_residual_bwd_prep_kernel,
            signature={
                "grad_out_ptr": "*fp32",
                "block_states_ptr": "*bf16",
                "partial_ptr": "*fp32",
                "queries_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "inv_rms_ptr": "*fp32",
                "u_ptr": "*fp32",
                "alpha_ptr": "*fp32",
                "n_tokens": "i32",
                "n_blocks": "i32",
                "hidden": "i32",
                "num_queries": "i32",
                "block_row_stride": "i32",
                "block_stride": "i32",
                "scale": "fp32",
            },
            constexprs={"Q_PAD": 4, "M_PAD": 16, "BLOCK_H": 256},
        ),
    ]
    for src in sources:
        compiled = triton_compile(src, target=target)
        assert compiled.asm.get("cubin")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
