#!/usr/bin/env python
"""Unit tests for Pillar 1 (64-aligned masked softcap FLCE) and Pillar 3 (coalesced SM100 Triton rel-bias FA fwd):
CUDA numerical parity (fwd + bwd) and offline SM100 CUBIN compilation."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels.softcap_flce import (
    _BLOCK_V,
    _masked_softcap_ce_inplace_kernel,
    aligned_vocab_size,
    supports_align64_softcap_flce,
)
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.attention.inkling2_fa4_sm100 import (
    _inkling2_rel_fa_fwd_kernel,
    _rel_fa_bwd_dkdv_kernel,
    _rel_fa_bwd_dkdv_per_qhead_kernel,
    _rel_fa_bwd_dq_dpb_kernel,
    _rel_fa_bwd_replay_kernel,
    triton_rel_fa_fwd,
)
from halo.models.head_transform import HeadTransform


def test_aligned_vocab_size():
    assert aligned_vocab_size(200058, 201024) == 200064
    assert aligned_vocab_size(200058, 200058) == 200064  # split-tail path (exact Inkling-2-Mini lm_head!)
    assert aligned_vocab_size(200064, 201024) is None
    assert aligned_vocab_size(200058, 200000) is None
    assert aligned_vocab_size(30, 30) is None
    assert aligned_vocab_size(0, 201024) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("softcap", [30.0, 0.05, None])
@pytest.mark.parametrize("req_w", [False, True])
@pytest.mark.parametrize("full_vocab", [4224, 4090])
def test_align64_softcap_flce_cuda_parity(softcap, req_w, full_vocab):
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    n_rows, hidden, valid_vocab = 259, 128, 4090
    h = torch.randn((n_rows, hidden), device=device, dtype=torch.bfloat16, requires_grad=True)
    head = nn.Linear(hidden, full_vocab, bias=False, device=device, dtype=torch.bfloat16)
    head.weight.requires_grad_(req_w)
    targets = torch.randint(0, valid_vocab, (n_rows,), device=device)
    targets[:13] = -100
    transform = HeadTransform(softcap=softcap, vocab_size=valid_vocab)
    assert supports_align64_softcap_flce(h, head.weight, head.bias, transform.vocab_size)

    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = head.weight.detach().clone().requires_grad_(req_w)
    logits = F.linear(h_ref, w_ref[:valid_vocab]).float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss_ref = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
    pred_ref = torch.where(targets == -100, -1, logits.argmax(dim=-1))
    (loss_ref / 246.0).backward()

    loss_o, pred_o = fused_head_ce_sum(head, transform, h, targets, return_predicted_tokens=True)
    (loss_o / 246.0).backward()

    assert (loss_o - loss_ref).abs().item() / max(loss_ref.abs().item(), 1e-6) < 1e-4
    assert torch.equal(pred_o, pred_ref)
    assert (h.grad.float() - h_ref.grad.float()).norm() / h_ref.grad.float().norm().clamp(min=1e-6) < 5e-3
    if req_w:
        if full_vocab > valid_vocab:
            assert head.weight.grad[valid_vocab:].abs().max().item() == 0.0
        assert (head.weight.grad[:valid_vocab].float() - w_ref.grad[:valid_vocab].float()).norm() / w_ref.grad[
            :valid_vocab
        ].float().norm().clamp(min=1e-6) < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_align64_softcap_flce_mixed_fp32_hidden_autocast_parity():
    """Verify mixed fp32 hidden (e.g. final RMSNorm under AMP) + bf16 lm_head activates and matches reference."""
    device = torch.device("cuda:0")
    torch.manual_seed(9)
    n_rows, hidden, valid_vocab, full_vocab = 131, 128, 4090, 4224
    h = torch.randn((n_rows, hidden), device=device, dtype=torch.float32, requires_grad=True)
    head = nn.Linear(hidden, full_vocab, bias=False, device=device, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    targets = torch.randint(0, valid_vocab, (n_rows,), device=device)
    transform = HeadTransform(softcap=30.0, vocab_size=valid_vocab)
    assert supports_align64_softcap_flce(h, head.weight, head.bias, transform.vocab_size)

    h_ref = h.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = F.linear(h_ref.bfloat16(), head.weight[:valid_vocab]).float()
        logits = 30.0 * torch.tanh(logits / 30.0)
        loss_ref = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
    (loss_ref / n_rows).backward()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_o, _ = fused_head_ce_sum(head, transform, h, targets, return_predicted_tokens=False)
    (loss_o / n_rows).backward()

    assert h.grad.dtype == torch.float32
    assert (loss_o - loss_ref).abs().item() / max(loss_ref.abs().item(), 1e-6) < 1e-4
    assert (h.grad - h_ref.grad).norm() / h_ref.grad.norm().clamp(min=1e-6) < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("window", [256, None])
def test_triton_rel_fa_fwd_cuda_parity(window):
    device = torch.device("cuda:0")
    torch.manual_seed(5)
    b, s, h, h_kv, d, d_rel, extent = 1, 320, 6, 2, 128, 16, 256
    q = torch.randn((b, s, h, d), device=device, dtype=torch.bfloat16)
    k = torch.randn((b, s, h_kv, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, s, h_kv, d), device=device, dtype=torch.bfloat16)
    rel = torch.randn((b, h, s, d_rel), device=device, dtype=torch.bfloat16)
    proj = torch.randn((d_rel, extent), device=device, dtype=torch.bfloat16) * 0.1
    scale = d**-0.5

    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).repeat_interleave(h // h_kv, dim=1).float()
    vf = v.transpose(1, 2).repeat_interleave(h // h_kv, dim=1).float()
    scores = (qf @ kf.transpose(-2, -1)) * scale
    pb = (rel @ proj).float()
    pos = torch.arange(s, device=device)
    dist = pos[:, None] - pos[None, :]
    valid_b = (dist >= 0) & (dist < extent)
    bias_dense = torch.where(
        valid_b[None, None], pb.gather(-1, dist.clamp(0, extent - 1)[None, None].expand(b, h, s, s)), 0.0
    )
    scores = scores + bias_dense
    mask = (dist >= 0) & (dist < window) if window is not None else (dist >= 0)
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    lse_ref = torch.logsumexp(scores, dim=-1)
    out_ref = (torch.softmax(scores, dim=-1) @ vf).transpose(1, 2).to(q.dtype)

    pb_rev = (rel @ proj.flip(-1).contiguous()).contiguous()
    wl = None if window is None else window - 1
    out_t, lse_t = triton_rel_fa_fwd(q, k, v, pb_rev, scale, wl)
    assert (out_t.float() - out_ref.float()).abs().max().item() < 2e-2
    assert (lse_t - lse_ref).abs().max().item() < 1e-3


def test_pillar1_and_pillar3_triton_kernels_compile_for_sm100():
    target = GPUTarget("cuda", 100, 32)
    ce_src = ASTSource(
        fn=_masked_softcap_ce_inplace_kernel,
        signature={
            "logits_ptr": "*bf16",
            "targets_ptr": "*i64",
            "loss_ptr": "*fp32",
            "pred_ptr": "*i64",
            "stride_row": "i32",
            "n_rows": "i32",
            "valid_vocab": "i32",
            "pad_vocab": "i32",
            "ignore_index": "i32",
            "softcap": "fp32",
            "inv_softcap": "fp32",
        },
        constexprs={"HAS_SOFTCAP": True, "WRITE_GRAD": True, "RETURN_PRED": False, "BLOCK_V": _BLOCK_V},
    )
    assert triton_compile(ce_src, target=target, options={"num_warps": 8}).asm.get("cubin")

    fa_sig = {
        "Q_ptr": "*bf16",
        "K_ptr": "*bf16",
        "V_ptr": "*bf16",
        "PB_rev_ptr": "*bf16",
        "Sinks_ptr": "*bf16",
        "Out_ptr": "*bf16",
        "Lse_ptr": "*fp32",
        "stride_qb": "i32",
        "stride_qs": "i32",
        "stride_qh": "i32",
        "stride_kb": "i32",
        "stride_ks": "i32",
        "stride_kh": "i32",
        "stride_vb": "i32",
        "stride_vs": "i32",
        "stride_vh": "i32",
        "stride_pbb": "i32",
        "stride_pbh": "i32",
        "stride_pbq": "i32",
        "stride_sb": "i32",
        "stride_sh": "i32",
        "stride_sl": "i32",
        "stride_ob": "i32",
        "stride_os": "i32",
        "stride_oh": "i32",
        "stride_lb": "i32",
        "stride_lh": "i32",
        "seq_len": "i32",
        "sm_scale": "fp32",
    }
    for window in (1024, 0):
        src = ASTSource(
            fn=_inkling2_rel_fa_fwd_kernel,
            signature=fa_sig,
            constexprs={
                "GQA_GROUP": 3,
                "WINDOW": window,
                "EXTENT": 1024,
                "HEAD_DIM": 128,
                "BLOCK_M": 128,
                "BLOCK_N": 128,
                "ALIGNED_BAND": False,
                "HAS_SINK": False,
                "Proj_ptr": None,
            },
        )
        compiled = triton_compile(src, target=target, options={"num_warps": 8, "num_stages": 2})
        assert compiled.asm.get("cubin")
        assert compiled.metadata.shared <= 232448


def _build_sm90(kernel, stages, warps=4, **constants):
    """Compile actual SM90 tiles even when pytest runs on a machine without Hopper."""
    constants.update(HEAD_DIM=128, WINDOW=constants.get("EXTENT", 1024))
    if "P_WIDTH" in kernel.arg_names and "P_WIDTH" not in constants:
        constants["P_WIDTH"] = 0 if constants.get("P_ptr", "set") is None else constants["WINDOW"]
    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            continue
        if name.startswith("stride_") or name == "seq_len":
            signature[name] = "i32"
        elif name == "sm_scale":
            signature[name] = "fp32"
        elif name in ("Lse_ptr", "Delta_ptr", "Delta", "P_ptr"):
            signature[name] = "*fp32"
        else:
            signature[name] = "*bf16"
    attrs = {(kernel.arg_names.index(k),): [["tt.divisibility", 16]] for k in signature if k != "sm_scale"}
    src = ASTSource(fn=kernel, signature=signature, constexprs=constants, attrs=attrs)
    compiled = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": warps, "num_stages": stages})
    assert compiled.asm["cubin"]
    assert compiled.metadata.shared <= 232448
    return compiled


def test_relative_band_specializations_compile_for_hopper():
    for size, warps in [(64, 4), (64, 8), (32, 4)]:
        _build_sm90(_inkling2_rel_fa_fwd_kernel, 2, warps=warps, GQA_GROUP=3, EXTENT=1024, ALIGNED_BAND=True,
                    BLOCK_M=size, BLOCK_N=size, HAS_SINK=True)
    for compact in (False, True):
        _build_sm90(_rel_fa_bwd_dq_dpb_kernel, 3, GQA_GROUP=3, EXTENT=1024, ALIGNED_BAND=True,
                    BLOCK_M=32 if compact else 64, BLOCK_N=32, NEED_DPB=True, Factor_proj_ptr=None,
                    **({} if compact else {"Proj_ptr": None}))
        for wm, wn, warps, stages in [(32, 64, 4, 3), (64, 64, 4, 3), (64, 64, 8, 3)]:
            _build_sm90(_rel_fa_bwd_replay_kernel, stages, warps=warps, GQA_GROUP=3, KV_GROUP=3,
                        BLOCK_M=wm, BLOCK_N=wn, **({"DS": None} if compact else {}))


@pytest.mark.parametrize("size,warps", [(32, 4), (64, 8)])
def test_sm90_factorized_backward_cubin(size, warps):
    tile = {"BLOCK_M": size, "BLOCK_N": 32, "EXTENT": 4096, "GQA_GROUP": 3, "warps": warps}
    _build_sm90(_inkling2_rel_fa_fwd_kernel, 2, **tile, ALIGNED_BAND=True, HAS_SINK=True)
    _build_sm90(_rel_fa_bwd_dq_dpb_kernel, 2, **tile, ALIGNED_BAND=True, NEED_DPB=True)
    _build_sm90(_rel_fa_bwd_dq_dpb_kernel, 2, **tile, ALIGNED_BAND=True, NEED_DPB=True, Out_ptr=None, P_ptr=None)
    _build_sm90(_rel_fa_bwd_dkdv_kernel, 2, **tile, ALIGNED_BAND=True)
    _build_sm90(_rel_fa_bwd_dkdv_per_qhead_kernel, 2, **tile)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
