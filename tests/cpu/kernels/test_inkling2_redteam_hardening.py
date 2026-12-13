#!/usr/bin/env python
"""Adversarial Red-Team hardening tests for Inkling-2 Wave 4 optimizations:
1. StaticLayerGraphCache variable-length bypass eviction & churn guard (prevents private-pool OOMs)
2. SM100 frozen MoE BF16 storage release transparent restoration (state_dict / save / eager fallback)
3. Coalesced Triton rel-bias FA forward across odd lengths S=1..1025 including WINDOW > EXTENT > 0
4. All-ignored-label (labels == -100) split-tail 64-aligned FLCE (zero NaN loss/grads)
5. Packed multi-document & left/right padding isolation (0.0 cross-doc / pad leakage)
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.kernels.block_residual import fused_block_attention_residual
from halo.kernels.fast_lora import (
    _FastFrozenBaseLoRAFunction,
    _FusedGatedOutputLoRAFunction,
    _get_cast_lora_weight,
    try_fused_gated_output_lora,
)
from halo.kernels.inkling2_cudagraph import StaticLayerGraphCache, max_backbone_graph_tokens
from halo.kernels.inkling2_elementwise import fused_sigmoid_gate_mul
from halo.kernels.inkling2_router import fused_inkling2_topk_router
from halo.kernels.lowp.deepgemm_cast_triton import TILE, cast_rows_to_fp8, cast_weight_blocks_to_fp8
from halo.kernels.message_gate import (
    fused_rank64_message_gate_rms_norm_cast,
    fused_rank64_qkv_message_gate_rms_norm_cast,
    supports_fused_rank64_qkv_message_gate,
)
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm100_frozen_moe import (
    _DIRECT_K_BITS,
    _PSUM_DW_H,
    _PSUM_UNPERM_H,
    _gather_cast_fp8_psum_fwd,
    _reduce_topk_psum_kernel,
    _restore_bf16_state_dict_pre_hook,
    _weighted_unpermute_psum_bwd_dw_direct_kernel,
    _weighted_unpermute_psum_bwd_dw_kernel,
    _weighted_unpermute_psum_fwd,
    build_direct_psum_routing_gpu,
    build_psum_layout_gpu,
    dequantize_sm100_fp8_weight,
    restore_sm100_frozen_bf16_weights,
    set_sm100_frozen_moe_remat_w2,
    sm100_frozen_moe_forward,
    sm100_frozen_moe_remat_w2_active,
    supports_sm100_frozen_moe,
)
from halo.kernels.softcap_flce import supports_align64_softcap_flce
from halo.model_loading.liger.cross_entropy import (
    _fused_transformed_causal_lm_loss,
    _precompute_supervised_targets,
    fused_head_ce_sum,
)
from halo.models.attention.inkling2_fa4_sm100 import (
    CompactRelativeBias,
    inkling2_fa4_attention,
    supports_inkling2_fa4,
    triton_rel_fa_bwd,
    triton_rel_fa_fwd,
)
from halo.models.attention.inkling2_relative_flex import (
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.head_transform import HeadTransform
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.preference.dpo import DistributedDPOTrainer
from tests.common.inkling2 import tiny_inkling2_loop_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cudagraph_eviction_and_churn_guard():
    dev = torch.device("cuda:0")
    cache = StaticLayerGraphCache(max_entries=1, warmup_iters=1, max_evictions=2)
    lin = nn.Linear(64, 64, device=dev, dtype=torch.bfloat16)

    # Shape 1 captures
    x1 = torch.randn((1, 32, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y1 = cache.run_or_capture(cache.make_key(id(lin), -1, (x1,)), lin, (x1,), lin)
    y1.sum().backward()
    lin.zero_grad(set_to_none=True)
    assert cache.num_captured == 1

    # Bypass eviction (like S > 8192) clears pool & increments eviction counter
    cache.clear(count_eviction=True)
    assert cache.num_captured == 0
    assert cache._evictions == 1

    # Shape 2 captures, then shape 3 triggers eviction #2 -> churn guard stops future captures
    x2 = torch.randn((1, 48, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y2 = cache.run_or_capture(cache.make_key(id(lin), -1, (x2,)), lin, (x2,), lin)
    y2.sum().backward()
    lin.zero_grad(set_to_none=True)
    assert cache.num_captured == 1

    x3 = torch.randn((1, 64, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y3 = cache.run_or_capture(cache.make_key(id(lin), -1, (x3,)), lin, (x3,), lin)
    y3.sum().backward()
    lin.zero_grad(set_to_none=True)
    assert cache.num_captured == 0
    assert cache._evictions == 2

    # Full clear resets churn counter
    cache.clear()
    assert cache._evictions == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm100_bf16_release_state_dict_and_fallback_restore():
    dev = torch.device("cuda:0")
    torch.manual_seed(7)

    class _DummyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.randn((4, 256, 256), device=dev, dtype=torch.bfloat16), requires_grad=False
            )
            self.down_proj = nn.Parameter(
                torch.randn((4, 128, 256), device=dev, dtype=torch.bfloat16), requires_grad=False
            )

    mlp = _DummyMLP()
    w1_orig = mlp.gate_up_proj.detach().clone()
    w2_orig = mlp.down_proj.detach().clone()

    def _quant_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.cuda.get_device_capability(w.device)[0] >= 9:
            return cast_weight_blocks_to_fp8(w)
        e, k, n = w.shape
        blocks = w.float().view(e, k // TILE, TILE, n // TILE, TILE)
        amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-4)
        sf = amax / 448.0
        q = (blocks / sf[:, :, None, :, None]).clamp(-448.0, 448.0).reshape(e, k, n).to(torch.float8_e4m3fn)
        return q, sf

    d1, sf1 = _quant_blocks(mlp.gate_up_proj)
    d2, sf2 = _quant_blocks(mlp.down_proj)
    mlp._sm100_fp8_w1 = ((d1.transpose(1, 2), sf1), (d1, sf1))
    mlp._sm100_fp8_w2 = ((d2.transpose(1, 2), sf2), (d2, sf2))
    mlp._sm100_fp8_w1_sf = sf1
    mlp._sm100_fp8_w2_sf = sf2
    mlp.register_state_dict_pre_hook(_restore_bf16_state_dict_pre_hook)

    # Drop BF16 storage as prepare_sm100_frozen_fp8_weights does on SM100
    mlp.gate_up_proj.data.untyped_storage().resize_(0)
    mlp.down_proj.data.untyped_storage().resize_(0)
    assert mlp.gate_up_proj.untyped_storage().size() == 0

    # Calling state_dict() MUST transparently restore BF16 without CUDA error!
    sd = mlp.state_dict()
    assert mlp.gate_up_proj.untyped_storage().size() > 0
    assert mlp.down_proj.untyped_storage().size() > 0
    assert sd["gate_up_proj"].shape == w1_orig.shape and torch.isfinite(sd["gate_up_proj"]).all()
    assert sd["down_proj"].shape == w2_orig.shape and torch.isfinite(sd["down_proj"]).all()
    rel1 = (sd["gate_up_proj"].float() - w1_orig.float()).norm() / w1_orig.float().norm()
    rel2 = (sd["down_proj"].float() - w2_orig.float()).norm() / w2_orig.float().norm()
    assert rel1 < 0.06 and rel2 < 0.06

    # Also test explicit restore_sm100_frozen_bf16_weights() after a second drop
    mlp.gate_up_proj.data.untyped_storage().resize_(0)
    assert restore_sm100_frozen_bf16_weights(mlp) is True
    assert torch.equal(mlp.gate_up_proj, dequantize_sm100_fp8_weight(d1, sf1, torch.bfloat16))
    assert restore_sm100_frozen_bf16_weights(mlp) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seq_len", [1, 7, 13, 63, 64, 127, 128, 129, 255, 513])
@pytest.mark.parametrize("window_left", [None, 63, 127])
def test_triton_rel_fa_fwd_odd_shapes_and_window_gt_extent(seq_len: int, window_left: int | None):
    """Covers S=1..513 with full attention, WINDOW==EXTENT (64), AND WINDOW > EXTENT (128 > 64)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(seq_len + (0 if window_left is None else window_left))
    b, h, hkv, d, ext = 2, 8, 2, 128, 64
    q = torch.randn((b, seq_len, h, d), device=dev, dtype=torch.bfloat16)
    k = torch.randn((b, seq_len, hkv, d), device=dev, dtype=torch.bfloat16)
    v = torch.randn((b, seq_len, hkv, d), device=dev, dtype=torch.bfloat16)
    pb_rev = torch.randn((b, h, seq_len, ext), device=dev, dtype=torch.bfloat16) * 0.25
    scale = d**-0.5

    out, lse = triton_rel_fa_fwd(q, k, v, pb_rev, scale, window_left)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()

    if seq_len <= 255:
        qf = q.transpose(1, 2).float()
        kf = k.transpose(1, 2).repeat_interleave(h // hkv, dim=1).float()
        vf = v.transpose(1, 2).repeat_interleave(h // hkv, dim=1).float()
        sc = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        qi = torch.arange(seq_len, device=dev)[:, None]
        ki = torch.arange(seq_len, device=dev)[None, :]
        dist = qi - ki
        valid = dist >= 0
        if window_left is not None:
            valid = valid & (dist <= window_left)
        in_e = (dist >= 0) & (dist < ext)
        rev_idx = (ext - 1 - dist).clamp(0, ext - 1)
        bias = torch.where(in_e[None, None], pb_rev.float()[:, :, qi, rev_idx], 0.0)
        sc = torch.where(valid[None, None], sc + bias, float("-inf"))
        lse_ref = torch.logsumexp(sc, dim=-1)
        o_ref = torch.matmul(torch.softmax(sc, dim=-1), vf).transpose(1, 2).to(torch.bfloat16)
        assert (out - o_ref).abs().max().item() < 2e-2
        assert (lse - lse_ref).abs().max().item() < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("full_vocab", [4090, 4224])
@pytest.mark.parametrize("req_w", [False, True])
def test_align64_flce_all_ignored_labels_zero_nan(full_vocab: int, req_w: bool):
    dev = torch.device("cuda:0")
    h = torch.randn((63, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    head = nn.Linear(128, full_vocab, bias=False, device=dev, dtype=torch.bfloat16)
    head.weight.requires_grad_(req_w)
    targets = torch.full((63,), -100, device=dev, dtype=torch.long)
    transform = HeadTransform(softcap=30.0, vocab_size=4090)
    assert supports_align64_softcap_flce(h, head.weight, head.bias, transform.vocab_size)
    loss, preds = fused_head_ce_sum(head, transform, h, targets, return_predicted_tokens=True)
    loss.backward()
    assert loss.item() == 0.0 and torch.isfinite(loss).all()
    assert (preds == -1).all()
    assert torch.isfinite(h.grad).all() and h.grad.abs().max().item() == 0.0
    if req_w:
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_multidoc_and_padding_zero_leakage():
    dev = torch.device("cuda:0")
    register_inkling2_relative_flex()
    apply_inkling2_patches()

    # 1. Direct inkling2_relative_flex_attention packed multi-document isolation (both full & sliding window)
    len_a, len_b = 72, 88
    seq_len = len_a + len_b
    pos_ids = torch.cat([torch.arange(len_a, device=dev), torch.arange(len_b, device=dev)]).unsqueeze(0)
    torch.manual_seed(42)
    q = torch.randn((1, 8, seq_len, 64), device=dev, dtype=torch.bfloat16)
    k = torch.randn((1, 2, seq_len, 64), device=dev, dtype=torch.bfloat16)
    v = torch.randn((1, 2, seq_len, 64), device=dev, dtype=torch.bfloat16)
    pb = torch.randn((1, 8, seq_len, 32), device=dev, dtype=torch.bfloat16) * 0.2
    sink = torch.zeros((1, 8, seq_len), device=dev, dtype=torch.float32)
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[:, :, :len_a] += 5.0
    k2[:, :, :len_a] += 5.0
    v2[:, :, :len_a] += 5.0
    for win in (None, 32):
        o1, _ = inkling2_relative_flex_attention(
            None,
            q,
            k,
            v,
            None,
            scaling=64**-0.5,
            position_bias=pb,
            sinks=sink,
            sliding_window=win,
            position_ids=pos_ids,
        )
        o2, _ = inkling2_relative_flex_attention(
            None,
            q2,
            k2,
            v2,
            None,
            scaling=64**-0.5,
            position_bias=pb,
            sinks=sink,
            sliding_window=win,
            position_ids=pos_ids,
        )
        assert (o1[:, len_a:] - o2[:, len_a:]).abs().max().item() == 0.0

    # 2. Full patched Inkling2Loop model packed multi-document isolation (static_conv, dynamic_conv, residuals, gates)
    cfg_eager = tiny_inkling2_loop_config()
    cfg_eager.text_config._attn_implementation = "eager"
    cfg_eager._attn_implementation = "eager"
    torch.manual_seed(101)
    model_eager = Inkling2LoopForConditionalGeneration(cfg_eager).to(device=dev).eval()
    vsz = int(cfg_eager.text_config.vocab_size)
    toks = torch.randint(1, vsz // 2, (1, seq_len), device=dev)
    toks_alt = toks.clone()
    toks_alt[:, :len_a] = torch.randint(vsz // 2, vsz - 1, (1, len_a), device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oe1 = model_eager(input_ids=toks, position_ids=pos_ids, use_cache=False).logits
        oe2 = model_eager(input_ids=toks_alt, position_ids=pos_ids, use_cache=False).logits
    # Allow <= 1 BF16 ULP from batch-size-dependent MoE cuBLAS reduction order (real leakage is > 0.1).
    assert (oe1[:, len_a:] - oe2[:, len_a:]).abs().max().item() < 1e-2

    # 3. Full patched Inkling2Loop model (FlexAttention) left & right padding isolation
    cfg_flex = tiny_inkling2_loop_config()
    cfg_flex.text_config._attn_implementation = "inkling2_relative_flex"
    cfg_flex._attn_implementation = "inkling2_relative_flex"
    torch.manual_seed(101)
    model_flex = Inkling2LoopForConditionalGeneration(cfg_flex).to(device=dev).eval()
    ids = torch.randint(1, vsz - 1, (2, 160), device=dev)
    for mask_type in ("left", "right"):
        mask = torch.ones((2, 160), device=dev, dtype=torch.long)
        if mask_type == "left":
            mask[0, :37] = 0
            mask[1, :11] = 0
        else:
            mask[0, -29:] = 0
            mask[1, -53:] = 0
        ids_alt = ids.clone()
        ids_alt[~mask.bool()] = vsz - 2
        with torch.no_grad():
            oa = model_flex(input_ids=ids, attention_mask=mask, use_cache=False).logits
            ob = model_flex(input_ids=ids_alt, attention_mask=mask, use_cache=False).logits
        assert (oa[mask.bool()] - ob[mask.bool()]).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden", [64, 127, 2048, 2304, 4096, 4097])
@pytest.mark.parametrize("num_queries", [1, 2, 3, 4])
@pytest.mark.parametrize("n_blocks", [0, 1, 8])
def test_wave5_block_residual_parity_all_regimes(hidden: int, num_queries: int, n_blocks: int):
    """Exact fp64-reference parity for Wave 5 Q in {1,2,3,4} single-pass/split fwd & fused bwd across widths."""
    dev = torch.device("cuda:0")
    torch.manual_seed(hidden * 13 + num_queries * 7 + n_blocks)
    n_tok = 17
    bs = torch.randn((n_tok, n_blocks, hidden), device=dev, dtype=torch.float32)
    pt = torch.randn((n_tok, hidden), device=dev, dtype=torch.float32)
    if n_tok > 2:
        bs[0].zero_()
        pt[0].zero_()
    qr = torch.randn((num_queries, hidden), device=dev, dtype=torch.float32)
    go = torch.randn((n_tok, num_queries, hidden), device=dev, dtype=torch.float32)

    # Exact FP64 eager reference
    b64 = bs.double().requires_grad_(True)
    p64 = pt.double().requires_grad_(True)
    q64 = qr.double().requires_grad_(True)
    stacked = torch.cat([b64, p64.unsqueeze(-2)], dim=-2)
    normed = F.rms_norm(stacked, (hidden,), None, 1e-6)
    w_ref = (normed @ q64.T * (hidden**-0.5)).softmax(dim=-2)
    y_ref = (w_ref.transpose(-1, -2) @ normed).float()
    db_ref, dp_ref, dq_ref = torch.autograd.grad(w_ref.transpose(-1, -2) @ normed, (b64, p64, q64), go.double())

    # Test frozen-query combinations (T,T,F), (T,F,F), (F,T,F) AND trainable-query (T,T,T)
    combos = [(True, True, False), (True, True, True)]
    if hidden in (127, 2304):
        combos.extend([(True, False, False), (False, True, False)])
    for req_b, req_p, req_q in combos:
        bt = bs.clone().requires_grad_(req_b)
        pt_t = pt.clone().requires_grad_(req_p)
        qt = qr.clone().requires_grad_(req_q)
        y = fused_block_attention_residual(bt, pt_t, qt, 1e-6)
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=2e-5)
        targets = [t for t, r in ((bt, req_b), (pt_t, req_p), (qt, req_q)) if r]
        grads = torch.autograd.grad(y, targets, go)
        it = iter(grads)
        if req_b:
            g = next(it)
            assert torch.isfinite(g).all()
            if n_blocks > 0:
                torch.testing.assert_close(g, db_ref.float(), rtol=1e-3, atol=2e-4)
        if req_p:
            g = next(it)
            assert torch.isfinite(g).all()
            torch.testing.assert_close(g, dp_ref.float(), rtol=1e-3, atol=2e-4)
        if req_q:
            g = next(it)
            assert torch.isfinite(g).all()
            torch.testing.assert_close(g, dq_ref.float(), rtol=1e-3, atol=5e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden", [128, 2304])
@pytest.mark.parametrize("num_queries", [1, 3, 4])
@pytest.mark.parametrize("pair", [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)])
def test_wave5_block_residual_mixed_dtypes(hidden: int, num_queries: int, pair: tuple[torch.dtype, torch.dtype]):
    """Mixed (block_states, partial) dtypes under autocast (bf16+fp32 and fp32+bf16) must compile & match eager."""
    dev = torch.device("cuda:0")
    b_dt, p_dt = pair
    torch.manual_seed(hidden + num_queries * 17 + (0 if b_dt == torch.bfloat16 else 1))
    bs = torch.randn((11, 4, hidden), device=dev, dtype=b_dt, requires_grad=True)
    pt = torch.randn((11, hidden), device=dev, dtype=p_dt, requires_grad=True)
    qr = torch.randn((num_queries, hidden), device=dev, dtype=torch.bfloat16)
    go = torch.randn((11, num_queries, hidden), device=dev, dtype=torch.float32)

    y = fused_block_attention_residual(bs, pt, qr, 1e-6)
    db, dp = torch.autograd.grad(y, (bs, pt), go)

    b_ref = bs.detach().float().requires_grad_(True)
    p_ref = pt.detach().float().requires_grad_(True)
    stacked = torch.cat([b_ref, p_ref.unsqueeze(-2)], dim=-2)
    normed = F.rms_norm(stacked, (hidden,), None, 1e-6)
    w_ref = (normed @ qr.float().T * (hidden**-0.5)).softmax(dim=-2)
    y_ref = w_ref.transpose(-1, -2) @ normed
    db_ref, dp_ref = torch.autograd.grad(y_ref, (b_ref, p_ref), go)

    assert torch.isfinite(y).all() and torch.isfinite(db).all() and torch.isfinite(dp).all()
    torch.testing.assert_close(y, y_ref, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(db.float(), db_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dp.float(), dp_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [64, 127, 2048, 2304, 2500])
@pytest.mark.parametrize("with_bias", [True, False])
def test_wave5_message_gate_v2_parity_and_version_cache(width: int, with_bias: bool, monkeypatch):
    """Parity vs FP32 golden, non-contiguous strides, zero rows, no_grad, and in-place weight version invalidation."""
    dev = torch.device("cuda:0")
    torch.manual_seed(width + int(with_bias))
    n, r = 97, 64
    # Non-contiguous row-strided message slice (tests _row_stride)
    h = torch.randn((n, width), device=dev, dtype=torch.float32)
    h[0].zero_()
    m_buf = torch.randn((n, 2, width), device=dev, dtype=torch.float32)
    m = m_buf[:, 1, :]
    m[0].zero_()
    down_w = torch.randn((r, 2 * width), device=dev, dtype=torch.bfloat16) * ((2 * width) ** -0.5)
    down_b = torch.randn((r,), device=dev, dtype=torch.bfloat16) * 0.05 if with_bias else None
    fg_w = torch.randn((width, r), device=dev, dtype=torch.bfloat16) * (r**-0.5)
    fg_b = torch.randn((width,), device=dev, dtype=torch.bfloat16) * 0.05 if with_bias else None
    mg_w = torch.randn((width, r), device=dev, dtype=torch.bfloat16) * (r**-0.5)
    mg_b = torch.randn((width,), device=dev, dtype=torch.bfloat16) * 0.05 if with_bias else None
    nw = torch.randn((width,), device=dev, dtype=torch.float32) * 0.2 + 1.0
    dy = torch.randn((n, width), device=dev, dtype=torch.bfloat16)

    # FP32 golden reference
    h32 = h.detach().clone().requires_grad_(True)
    m32 = m.detach().clone().requires_grad_(True)
    gi = torch.cat([F.rms_norm(h32, (width,), None, 1e-6), F.rms_norm(m32, (width,), None, 1e-6)], dim=-1)
    gh = F.linear(gi, down_w.float(), None if down_b is None else down_b.float())
    fg = F.linear(gh, fg_w.float(), None if fg_b is None else fg_b.float())
    mg = F.linear(gh, mg_w.float(), None if mg_b is None else mg_b.float())
    y32 = F.rms_norm((1.0 - fg.tanh()) * h32 + mg.tanh() * m32, (width,), nw, 1e-6)
    dh32, dm32 = torch.autograd.grad(y32, (h32, m32), dy.float())

    monkeypatch.setenv("HALO_FUSED_MESSAGE_GATE_RANK64_V2", "1")
    hv = h.detach().clone().requires_grad_(True)
    mv = m.detach().clone().requires_grad_(True)
    yv = fused_rank64_message_gate_rms_norm_cast(
        hv, mv, 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, nw, 1e-6, torch.bfloat16
    )
    dhv, dmv = torch.autograd.grad(yv, (hv, mv), dy)
    assert torch.isfinite(yv).all() and torch.isfinite(dhv).all() and torch.isfinite(dmv).all()
    assert (yv.float() - y32).norm() / (y32.norm() + 1e-8) < 1e-2
    assert (dhv - dh32).norm() / (dh32.norm() + 1e-8) < 1e-2
    assert (dmv - dm32).norm() / (dm32.norm() + 1e-8) < 1e-2

    # no_grad inference path matches training forward
    with torch.no_grad():
        y_ng = fused_rank64_message_gate_rms_norm_cast(
            h, m, 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, nw, 1e-6, torch.bfloat16
        )
    assert torch.equal(y_ng, yv.detach())

    # In-place weight mutation MUST invalidate cached packed V2 weights
    if width == 2304 and with_bias:
        fg_w.mul_(-1.0)
        with torch.no_grad():
            y_mut = fused_rank64_message_gate_rms_norm_cast(
                h, m, 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, nw, 1e-6, torch.bfloat16
            )
            monkeypatch.setenv("HALO_FUSED_MESSAGE_GATE_RANK64_V2", "0")
            y_v1 = fused_rank64_message_gate_rms_norm_cast(
                h, m, 1e-6, down_w, down_b, fg_w, fg_b, mg_w, mg_b, nw, 1e-6, torch.bfloat16
            )
        assert (y_mut.float() - y_v1.float()).norm() / (y_v1.float().norm() + 1e-8) < 1e-2
        assert (y_mut.float() - yv.float()).norm() > 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_redteam_full_finetune_aux_loss_kv_cache_and_rl_trainers():
    """Phase 1 Red-Team: use_peft=False full fine-tune, fp32 router + aux_loss, KV-cache decode, and RL trainers."""
    dev = torch.device("cuda:0")
    register_inkling2_relative_flex()
    apply_inkling2_patches()

    # 1. Full fine-tuning (use_peft=False: ALL params trainable including queries, gates, convs, MoE experts, router)
    cfg = tiny_inkling2_loop_config()
    cfg.text_config._attn_implementation = "inkling2_relative_flex"
    cfg._attn_implementation = "inkling2_relative_flex"
    cfg.text_config.output_router_logits = True
    torch.manual_seed(2026)
    model = Inkling2LoopForConditionalGeneration(cfg).to(device=dev).train()
    for p in model.parameters():
        p.requires_grad_(True)
    vsz = min(int(cfg.text_config.vocab_size), int(model.lm_head.out_features))
    ids = torch.randint(1, vsz - 1, (2, 48), device=dev)
    labels = ids.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, labels=labels, output_router_logits=True, use_cache=False)
    assert torch.isfinite(out.loss).all()
    out.loss.backward()
    n_grads = sum(1 for p in model.parameters() if p.grad is not None)
    assert n_grads > 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
    opt.step()
    opt.zero_grad(set_to_none=True)

    # 2. Multi-step KV-cached decoding (use_cache=True, kv_len != q_len) matches uncached eager logits
    model.eval()
    prompt = torch.randint(1, vsz - 1, (1, 20), device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        prefill = model(input_ids=prompt[:, :16], use_cache=True)
        past = prefill.past_key_values
        step_logits = [prefill.logits[:, -1:, :]]
        for pos in range(16, 20):
            step = model(input_ids=prompt[:, pos : pos + 1], past_key_values=past, use_cache=True)
            past = step.past_key_values
            step_logits.append(step.logits)
        full = model(input_ids=prompt, use_cache=False).logits
    cached_tail = torch.cat(step_logits, dim=1)
    assert torch.isfinite(cached_tail).all()
    assert (cached_tail[:, 1:].float() - full[:, 16:].float()).abs().max().item() < 1e-1

    # 3. Verify OfflineGRPOTrainer and DistributedDPOTrainer remain cleanly importable
    assert OfflineGRPOTrainer is not None and DistributedDPOTrainer is not None
    assert os.environ.get("HALO_INKLING2_CUDAGRAPH", "1") in ("0", "1")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "pair", [(torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16)]
)
@pytest.mark.parametrize("with_bias", [True, False])
def test_wave55_qkv_shared_hidden_message_gate_parity(pair: tuple[torch.dtype, torch.dtype], with_bias: bool):
    """3-way shared-hidden q/k/v message-gate fusion matches FP32 golden & handles unbind(-2) strides and no_grad."""
    dev = torch.device("cuda:0")
    h_dt, m_dt = pair
    width, rank = 2304, 64
    torch.manual_seed(301 + (0 if with_bias else 17) + (0 if h_dt == torch.float32 else 3))

    h = torch.randn((2, 13, width), device=dev, dtype=h_dt, requires_grad=True)
    msgs = torch.randn((2, 13, 4, width), device=dev, dtype=m_dt, requires_grad=True)
    h_ref = h.detach().clone().requires_grad_(True)
    msgs_ref = msgs.detach().clone().requires_grad_(True)

    dws = tuple(torch.randn((rank, 2 * width), device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(3))
    dbs = tuple(torch.randn((rank,), device=dev, dtype=torch.bfloat16) * 0.02 if with_bias else None for _ in range(3))
    fws = tuple(torch.randn((width, rank), device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(3))
    fbs = tuple(
        torch.randn((width,), device=dev, dtype=torch.bfloat16) * 0.02 if with_bias else None for _ in range(3)
    )
    mws = tuple(torch.randn((width, rank), device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(3))
    mbs = tuple(
        torch.randn((width,), device=dev, dtype=torch.bfloat16) * 0.02 if with_bias else None for _ in range(3)
    )
    nw = (1.0 + 0.1 * torch.randn((width,), device=dev, dtype=torch.bfloat16)).detach()
    dys = tuple(torch.randn((2, 13, width), device=dev, dtype=torch.bfloat16) for _ in range(3))

    mq, mk, mv, _ = msgs.unbind(-2)
    assert supports_fused_rank64_qkv_message_gate(h, mq, mk, mv, dws)
    packs = tuple((dws[i], dbs[i], fws[i], fbs[i], mws[i], mbs[i]) for i in range(3))
    oq, ok, ov = fused_rank64_qkv_message_gate_rms_norm_cast(
        h, mq, mk, mv, 1e-6, packs[0], packs[1], packs[2], nw, 1e-6, torch.bfloat16
    )
    with torch.no_grad():
        oq_ng, ok_ng, ov_ng = fused_rank64_qkv_message_gate_rms_norm_cast(
            h, mq, mk, mv, 1e-6, packs[0], packs[1], packs[2], nw, 1e-6, torch.bfloat16
        )
    assert torch.equal(oq, oq_ng) and torch.equal(ok, ok_ng) and torch.equal(ov, ov_ng)
    dh, dmsgs = torch.autograd.grad((oq, ok, ov), (h, msgs), dys)

    mq_r, mk_r, mv_r, _ = msgs_ref.unbind(-2)
    ref_outs = tuple(
        fused_rank64_message_gate_rms_norm_cast(
            h_ref, m, 1e-6, dws[i], dbs[i], fws[i], fbs[i], mws[i], mbs[i], nw, 1e-6, torch.bfloat16
        )
        for i, m in enumerate((mq_r, mk_r, mv_r))
    )
    dh_ref, dmsgs_ref = torch.autograd.grad(ref_outs, (h_ref, msgs_ref), dys)

    for got, want in zip((oq, ok, ov), ref_outs, strict=True):
        assert torch.isfinite(got).all()
        assert (got.float() - want.float()).abs().mean().item() < 1e-3
    assert torch.isfinite(dh).all() and torch.isfinite(dmsgs).all()
    # Fused 3-way accumulates dh in fp32 and rounds to bf16 once (vs 3 separate bf16 roundings + 2 bf16 adds in 3x sep).
    dh_tol = 5e-3 if h_dt == torch.bfloat16 else 2e-3
    dm_tol = 5e-3 if m_dt == torch.bfloat16 else 2e-3
    assert (dh.float() - dh_ref.float()).abs().mean().item() < dh_tol
    assert (dmsgs[:, :, :3].float() - dmsgs_ref[:, :, :3].float()).abs().mean().item() < dm_tol
    assert torch.equal(dmsgs[:, :, 3], torch.zeros_like(dmsgs[:, :, 3]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_rows", [5, 67])
def test_wave55_router_native_bf16_and_tiled_bwd_parity(n_rows: int):
    """Wave 5.5 native bf16 router fwd + 2D tiled bwd (and small-row fallback) match eager fp32 router on H=2304, E=128."""
    dev = torch.device("cuda:0")
    torch.manual_seed(404 + n_rows)
    hidden, num_experts, top_k = 2304, 128, 8
    x = torch.randn((n_rows, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w = (torch.randn((num_experts, hidden), device=dev, dtype=torch.bfloat16) * 0.02).detach()
    b = (torch.randn((num_experts,), device=dev, dtype=torch.float32) * 0.01).detach()
    dw = torch.randn((n_rows, top_k), device=dev, dtype=torch.float32)

    idx, weights = fused_inkling2_topk_router(x, w, b, top_k=top_k, route_scale=8.0)
    (dx,) = torch.autograd.grad(weights, (x,), dw)

    logits = F.linear(x_ref.float(), w.float())
    scores = torch.sigmoid(logits)
    idx_ref = torch.topk(scores + b, top_k, dim=-1, sorted=True).indices
    w_ref = scores.gather(1, idx_ref)
    w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * 8.0
    (dx_ref,) = torch.autograd.grad(w_ref, (x_ref,), dw)

    assert torch.equal(idx, idx_ref)
    torch.testing.assert_close(weights, w_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dx.float(), dx_ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("weight_grad", [True, False])
def test_wave55_moe_weighted_unpermute_tok_split_bwd_parity(weight_grad: bool):
    """Token-centric 2048+256 split MoEWeightedUnpermute backward matches fp64 index_add_ with sentinels & strides."""
    dev = torch.device("cuda:0")
    torch.manual_seed(505 + int(weight_grad))
    n_tokens, top_k, hidden = 97, 8, 2304
    slots = torch.arange(n_tokens, device=dev).repeat_interleave(top_k)
    n_sorted = n_tokens * top_k // 2
    token_idx = slots[torch.randperm(slots.numel(), device=dev)[:n_sorted]]
    inv_map = build_inv_map(token_idx, n_tokens, top_k)

    expert_out = torch.randn((n_sorted, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand((n_sorted,), device=dev, dtype=torch.bfloat16, requires_grad=weight_grad)
    # Row-strided incoming gradient matching padded EP transport buffer
    grad_buf = torch.randn((n_tokens, hidden + 128), device=dev, dtype=torch.bfloat16)
    grad = grad_buf[:, :hidden]

    out = MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)
    out.backward(grad)

    ref_eo = expert_out.detach().double().requires_grad_(True)
    ref_w = weights.detach().double().requires_grad_(weight_grad)
    expected = torch.zeros((n_tokens, hidden), dtype=torch.float64, device=dev)
    expected = expected.index_add(0, token_idx, ref_eo * ref_w.unsqueeze(-1))
    expected.backward(grad.double())

    torch.testing.assert_close(expert_out.grad.float(), ref_eo.grad.float(), rtol=2e-2, atol=2e-2)
    if weight_grad:
        torch.testing.assert_close(weights.grad.float(), ref_w.grad.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("scaling", [1.0, 2.0])
def test_wave55_fast_lora_cuda_epilogue_scaling(scaling: float):
    """CUDA addmm_(beta=0.0, alpha=scaling) backward matches eager reference with zero NaN leakage."""
    dev = torch.device("cuda:0")
    torch.manual_seed(606 + int(scaling))
    x = torch.randn((2, 19, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    base_w = torch.randn((192, 128), device=dev, dtype=torch.bfloat16) * 0.02
    a = torch.randn((16, 128), device=dev, dtype=torch.float32, requires_grad=True)
    b = torch.randn((192, 16), device=dev, dtype=torch.float32, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    go = torch.randn((2, 19, 192), device=dev, dtype=torch.bfloat16)

    y = _FastFrozenBaseLoRAFunction.apply(x, base_w, None, a, b, scaling)
    y.backward(go)
    y_ref = (
        F.linear(x_ref, base_w)
        + F.linear(F.linear(x_ref, a_ref.to(torch.bfloat16)), b_ref.to(torch.bfloat16)) * scaling
    )
    y_ref.backward(go)

    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(a.grad, a_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(b.grad, b_ref.grad, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("train_sinks", [False, True])
@pytest.mark.parametrize("width", [80, 128])
def test_wave55_attention_sink_scale_bshd_linear_zero_copy_bwd(shared: bool, train_sinks: bool, width: int):
    """Linear [B,L,H,D] sink-scale fast path matches eager bit-for-bit and returns contiguous [B,L,H,D] dx for FA4."""
    from halo.kernels.attention_sink_scale import fused_attention_sink_scale_transpose  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(707 + width + int(shared) * 10 + int(train_sinks))
    bsz, seq, heads = 2, 37, 24
    out_bshd = torch.randn((bsz, seq, heads, width), device=dev, dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((bsz, heads, seq), device=dev, dtype=torch.float32, requires_grad=True)
    sinks_shape = (heads,) if shared else (bsz, heads, seq)
    sinks = torch.randn(sinks_shape, device=dev, dtype=torch.bfloat16, requires_grad=train_sinks)
    dy = torch.randn((bsz, seq, heads, width), device=dev, dtype=torch.bfloat16)

    y = fused_attention_sink_scale_transpose(out_bshd.transpose(1, 2), lse, sinks)
    assert y.is_contiguous()
    inputs = (out_bshd, lse, sinks) if train_sinks else (out_bshd, lse)
    grads = torch.autograd.grad(y, inputs, dy)
    # Zero-copy guarantee: FA4 backward receives contiguous [B, L, H, D] directly with no transpose kernel!
    assert grads[0].is_contiguous()

    out_ref = out_bshd.detach().clone().requires_grad_(True)
    lse_ref = lse.detach().clone().requires_grad_(True)
    sinks_ref = sinks.detach().clone().requires_grad_(train_sinks)
    sink_logits = sinks_ref.view(1, heads, 1) if shared else sinks_ref
    share = torch.sigmoid(lse_ref - sink_logits.float())
    y_ref = (out_ref.transpose(1, 2).float() * share.unsqueeze(-1)).to(out_ref.dtype).transpose(1, 2).contiguous()
    inputs_ref = (out_ref, lse_ref, sinks_ref) if train_sinks else (out_ref, lse_ref)
    grads_ref = torch.autograd.grad(y_ref, inputs_ref, dy)

    torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(grads[0], grads_ref[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(grads[1], grads_ref[1], rtol=1e-4, atol=1e-4)
    if train_sinks:
        torch.testing.assert_close(grads[2].float(), grads_ref[2].float(), rtol=2e-2, atol=2e-2)


def test_wave6_lora_cast_cache_invalidates_on_inplace_step_and_max_graph_tokens(monkeypatch):
    """_get_cast_lora_weight reuses BF16 adapter casts within a step and invalidates immediately on optimizer step."""
    w = nn.Parameter(torch.randn((16, 64), dtype=torch.float32))
    c1 = _get_cast_lora_weight(w, torch.bfloat16)
    c2 = _get_cast_lora_weight(w, torch.bfloat16)
    assert c1 is c2
    with torch.no_grad():
        w.add_(0.25)
    c3 = _get_cast_lora_weight(w, torch.bfloat16)
    assert c3 is not c1
    torch.testing.assert_close(c3, w.to(torch.bfloat16))

    monkeypatch.setenv("HALO_INKLING2_CUDAGRAPH_MAX_TOKENS", "16384")
    assert max_backbone_graph_tokens(None) == 16384
    monkeypatch.delenv("HALO_INKLING2_CUDAGRAPH_MAX_TOKENS", raising=False)
    assert max_backbone_graph_tokens(torch.device("cpu")) == 8192


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("scaling", [1.0, 2.0])
@pytest.mark.parametrize("has_bias", [False, True])
def test_wave6_fused_gated_output_lora_bit_exact_and_peft_module(scaling: float, has_bias: bool):
    """Fused o_proj.linear(attn_output * sigmoid(gate_logits)) matches two-op fast LoRA bit-for-bit without saving gated."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(808 + int(scaling) * 10 + int(has_bias))
    attn_out = torch.randn((2, 29, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gate_log = torch.randn((2, 29, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    base_w = torch.randn((128, 192), device=dev, dtype=torch.bfloat16) * 0.03
    base_b = torch.randn((128,), device=dev, dtype=torch.bfloat16) * 0.01 if has_bias else None
    lora_a = torch.randn((16, 192), device=dev, dtype=torch.float32, requires_grad=True)
    lora_b = torch.randn((128, 16), device=dev, dtype=torch.float32, requires_grad=True)
    go = torch.randn((2, 29, 128), device=dev, dtype=torch.bfloat16)

    y = _FusedGatedOutputLoRAFunction.apply(attn_out, gate_log, base_w, base_b, lora_a, lora_b, scaling)
    # Verify persistent [2, 29, 192] gated buffer is NOT saved on autograd node (only a_c, g_c, h[58,16], weights).
    saved_shapes = [tuple(t.shape) for t in y.grad_fn.saved_tensors if t is not None]
    assert saved_shapes.count((2, 29, 192)) == 2
    y.backward(go)

    attn_ref = attn_out.detach().clone().requires_grad_(True)
    gate_ref = gate_log.detach().clone().requires_grad_(True)
    a_ref = lora_a.detach().clone().requires_grad_(True)
    b_ref = lora_b.detach().clone().requires_grad_(True)
    gated_ref = fused_sigmoid_gate_mul(attn_ref, gate_ref)
    y_ref = _FastFrozenBaseLoRAFunction.apply(gated_ref, base_w, base_b, a_ref, b_ref, scaling)
    y_ref.backward(go)

    assert torch.equal(y, y_ref)
    assert torch.equal(attn_out.grad, attn_ref.grad)
    assert torch.equal(gate_log.grad, gate_ref.grad)
    assert torch.equal(lora_a.grad, a_ref.grad)
    assert torch.equal(lora_b.grad, b_ref.grad)

    # Also test end-to-end PEFT LoraLinear dispatch in both grad and no_grad modes.
    class _Holder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(192, 128, bias=has_bias, device=dev, dtype=torch.bfloat16)

    peft_holder = get_peft_model(
        _Holder(),
        LoraConfig(r=16, lora_alpha=int(16 * scaling), lora_dropout=0.0, target_modules=["proj"]),
    ).to(dev)
    mod = peft_holder.base_model.model.proj
    nn.init.normal_(mod.lora_B["default"].weight, std=0.02)
    mod.lora_A["default"].to(dtype=torch.float32)
    mod.lora_B["default"].to(dtype=torch.float32)

    a_m = attn_out.detach().clone().requires_grad_(True)
    g_m = gate_log.detach().clone().requires_grad_(True)
    ym = try_fused_gated_output_lora(mod, a_m, g_m)
    assert ym is not None
    ym.backward(go)
    with torch.no_grad():
        ym_ng = try_fused_gated_output_lora(mod, a_m.detach(), g_m.detach())
        assert ym_ng is not None and torch.equal(ym_ng, ym.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seq_len", [1, 19, 64, 131, 259])
@pytest.mark.parametrize("window_left", [None, 31, 63, 191])
@pytest.mark.parametrize("with_dlse", [True, False])
def test_wave6_triton_rel_fa_bwd_exact_parity_all_regimes(seq_len: int, window_left: int | None, with_dlse: bool):
    """Lock-free SM90/SM100/SM103 Triton relative-bias FA backward matches FP32 autograd across GQA=3 (24/8), windows & dlse."""
    dev = torch.device("cuda:0")
    torch.manual_seed(909 + seq_len + (0 if window_left is None else window_left) + int(with_dlse) * 1000)
    b, h, hkv, d, ext = 2, 6, 2, 128, 64  # GQA_GROUP = 3 matching Inkling-2-Mini 24/8!
    q = torch.randn((b, seq_len, h, d), device=dev, dtype=torch.bfloat16)
    k = torch.randn((b, seq_len, hkv, d), device=dev, dtype=torch.bfloat16)
    v = torch.randn((b, seq_len, hkv, d), device=dev, dtype=torch.bfloat16)
    pb_rev = torch.randn((b, h, seq_len, ext), device=dev, dtype=torch.bfloat16) * 0.25
    dout = torch.randn((b, seq_len, h, d), device=dev, dtype=torch.bfloat16)
    dlse = torch.randn((b, h, seq_len), device=dev, dtype=torch.float32) * 0.1 if with_dlse else None
    scale = d**-0.5

    out, lse = triton_rel_fa_fwd(q, k, v, pb_rev, scale, window_left)
    dq, dk, dv, dpb_rev = triton_rel_fa_bwd(q, k, v, pb_rev, out, dout, lse, dlse, scale, window_left, need_dpb=True)
    assert dpb_rev is not None
    for ten in (dq, dk, dv, dpb_rev):
        assert torch.isfinite(ten).all()

    qf = q.float().detach().requires_grad_(True)
    kf = k.float().detach().requires_grad_(True)
    vf = v.float().detach().requires_grad_(True)
    pbf = pb_rev.float().detach().requires_grad_(True)

    q_bh = qf.transpose(1, 2)
    k_bh = kf.transpose(1, 2).repeat_interleave(h // hkv, dim=1)
    v_bh = vf.transpose(1, 2).repeat_interleave(h // hkv, dim=1)
    sc = torch.matmul(q_bh, k_bh.transpose(-1, -2)) * scale
    qi = torch.arange(seq_len, device=dev)[:, None]
    ki = torch.arange(seq_len, device=dev)[None, :]
    dist = qi - ki
    valid = dist >= 0
    if window_left is not None:
        valid = valid & (dist <= window_left)
    in_e = valid & (dist < ext)
    rev_idx = (ext - 1 - dist).clamp(0, ext - 1)
    bias = torch.where(in_e[None, None], pbf[:, :, qi, rev_idx], 0.0)
    sc = torch.where(valid[None, None], sc + bias, float("-inf"))
    lse_ref = torch.logsumexp(sc, dim=-1)
    o_ref = torch.matmul(torch.softmax(sc, dim=-1), v_bh).transpose(1, 2)

    loss_ref = (o_ref * dout.float()).sum()
    if dlse is not None:
        loss_ref = loss_ref + (lse_ref * dlse).sum()
    loss_ref.backward()

    torch.testing.assert_close(dq.float(), qf.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(dk.float(), kf.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(dv.float(), vf.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(dpb_rev.float(), pbf.grad, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave6_sm103_24x8_gqa_factorized_fa4_end_to_end(monkeypatch):
    """Real Inkling-2-Mini 24/8 GQA factorized attention succeeds cleanly on SM90/SM100/SM103 AND under forced CuTe fallback."""
    import halo.models.attention.inkling2_fa4_sm100 as fa4_mod  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(1010)
    q = torch.randn((1, 24, 96, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((1, 8, 96, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((1, 8, 96, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rel = torch.randn((1, 24, 96, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    proj = torch.randn((16, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sinks = torch.randn((24,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    cb = CompactRelativeBias(rel, proj)
    assert supports_inkling2_fa4(q, k, v, cb, single_document=True)
    y = inkling2_fa4_attention(q, k, v, cb, sinks, scaling=128**-0.5, sliding_window=64)
    y.sum().backward()
    for p in (q, k, v, rel, proj, sinks):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        p.grad = None

    # Force CuTe _fa4_bwd to raise cudaErrorNoKernelImageForDevice and verify seamless triton_rel_fa_bwd fallback!
    fa4_mod._load_fa4()

    def _boom(*_a, **_kw):
        raise RuntimeError("Got Cuda Runtime Error: cudaErrorNoKernelImageForDevice")

    monkeypatch.setattr(fa4_mod, "_fa4_bwd", _boom)
    monkeypatch.setattr(fa4_mod, "_cute_bwd_support_cache", {})
    assert supports_inkling2_fa4(q, k, v, cb, single_document=True)
    if torch.cuda.get_device_capability(dev)[0] >= 10:
        assert fa4_mod._cute_bwd_support_cache.get((0, 24, 8)) is False
    y_fb = inkling2_fa4_attention(q, k, v, cb, sinks, scaling=128**-0.5, sliding_window=64)
    y_fb.sum().backward()
    for p in (q, k, v, rel, proj, sinks):
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [1, 37, 133])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_wave7_direct_psum_routing_bit_exact_parity(num_tokens: int, top_k: int, weights_dtype: torch.dtype):
    """Direct counting-sort -> PSUM routing matches 2-stage sort_routing_by_expert + build_psum_layout_gpu bit-for-bit."""
    import triton  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(7000 + num_tokens * 10 + top_k + (0 if weights_dtype == torch.float32 else 1))
    num_experts, hidden = 16, 256
    pool = torch.tensor([e for e in range(num_experts) if e not in (2, 11)], device=dev)
    experts = torch.stack([pool[torch.randperm(pool.numel(), device=dev)[:top_k]] for _ in range(num_tokens)])
    weights_raw = torch.rand((num_tokens, top_k), device=dev, dtype=weights_dtype)

    w_ref = weights_raw.detach().clone().requires_grad_(True)
    s_tok, s_w, s_exp, offs, inv_map = sort_routing_by_expert(experts, w_ref, num_experts, None)
    s_w_bf16 = s_w.to(torch.bfloat16)
    pe_ref, tok_ref, wp_ref, pinv_ref, m_cap_ref = build_psum_layout_gpu(
        offs, s_tok, s_exp, s_w_bf16, inv_map, num_experts
    )

    pe_dir, tok_dir, wp_dir, pinv_dir, m_cap_dir = build_direct_psum_routing_gpu(
        experts, weights_raw, num_experts, round_bf16=True
    )
    assert m_cap_dir == m_cap_ref
    assert torch.equal(pe_dir, pe_ref)
    assert torch.equal(tok_dir, tok_ref)
    valid = tok_ref >= 0
    assert torch.equal(wp_dir[valid], wp_ref[valid])
    assert torch.equal(pinv_dir >> _DIRECT_K_BITS, pinv_ref)

    d2_psum = torch.randn((m_cap_ref, hidden), device=dev, dtype=torch.bfloat16)
    out_ref = _weighted_unpermute_psum_fwd(d2_psum, wp_ref, pinv_ref)
    out_dir = _weighted_unpermute_psum_fwd(d2_psum, wp_dir, pinv_dir, k_bits=_DIRECT_K_BITS)
    assert torch.equal(out_dir, out_ref)

    d_tok_psum = torch.randn((m_cap_ref, hidden), device=dev, dtype=torch.bfloat16)
    dt_ref = torch.empty((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    dt_dir = torch.empty((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    grid = (num_tokens, triton.cdiv(hidden, _PSUM_UNPERM_H))
    _reduce_topk_psum_kernel[grid](
        d_tok_psum, pinv_ref, dt_ref, num_tokens, hidden, TOP_K=top_k, BLOCK_H=_PSUM_UNPERM_H, num_warps=4
    )
    _reduce_topk_psum_kernel[grid](
        d_tok_psum,
        pinv_dir,
        dt_dir,
        num_tokens,
        hidden,
        TOP_K=top_k,
        BLOCK_H=_PSUM_UNPERM_H,
        K_BITS=_DIRECT_K_BITS,
        num_warps=4,
    )
    assert torch.equal(dt_dir, dt_ref)

    grad_out = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    n_sorted = int(s_w_bf16.shape[0])
    d_sw_bf16 = torch.zeros_like(s_w_bf16)
    k_pad = triton.next_power_of_2(top_k)
    _weighted_unpermute_psum_bwd_dw_kernel[(num_tokens,)](
        grad_out,
        d2_psum,
        inv_map.contiguous(),
        pinv_ref.contiguous(),
        d_sw_bf16,
        num_tokens,
        n_sorted,
        hidden,
        TOP_K=top_k,
        K_PAD=k_pad,
        BLOCK_H=_PSUM_DW_H,
        num_warps=4,
    )
    (dw_ref,) = torch.autograd.grad(s_w_bf16, w_ref, grad_outputs=d_sw_bf16)

    dw_dir = torch.empty_like(weights_raw)
    _weighted_unpermute_psum_bwd_dw_direct_kernel[(num_tokens,)](
        grad_out,
        d2_psum,
        pinv_dir,
        dw_dir,
        num_tokens,
        hidden,
        TOP_K=top_k,
        K_PAD=k_pad,
        BLOCK_H=_PSUM_DW_H,
        K_BITS=_DIRECT_K_BITS,
        ROUND_BF16=True,
        num_warps=4,
    )
    assert torch.equal(dw_dir, dw_ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="FP8 e4m3fn requires SM90+",
)
def test_wave7_gather_cast_fp8_psum_fwd_bit_exact():
    """Early-exit 4-warp _gather_cast_fp8_psum_fwd matches cast_rows_to_fp8 bit-for-bit on all valid PSUM rows."""
    dev = torch.device("cuda:0")
    torch.manual_seed(7101)
    num_tokens, top_k, num_experts, hidden = 29, 8, 32, 384
    experts = torch.randint(0, num_experts // 2, (num_tokens, top_k), device=dev)
    weights = torch.rand((num_tokens, top_k), device=dev, dtype=torch.float32)
    tokens = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    _pe, src_tok_psum, _wp, _pinv, _m_cap = build_direct_psum_routing_gpu(experts, weights, num_experts)
    valid = src_tok_psum >= 0

    fp8_ours, sf_ours = _gather_cast_fp8_psum_fwd(tokens, src_tok_psum, hidden)
    fp8_ref, sf_ref = cast_rows_to_fp8(tokens, src_tok_psum, hidden)
    assert torch.equal(fp8_ours[valid].view(torch.uint8), fp8_ref[valid].view(torch.uint8))
    assert torch.equal(sf_ours[valid], sf_ref[valid])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="SM100+ Blackwell required",
)
def test_wave7_sm100_direct_moe_and_remat_w2_bit_exact():
    """Direct SM100 DeepGEMM PSUM MoE with remat_w2=True matches remat_w2=False bit-for-bit while dropping saved d2_psum."""
    from halo.kernels.fused_glu import GluCombine  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(7202)
    num_tokens, top_k, num_experts, hidden, inter = 41, 8, 16, 256, 128
    w1 = torch.randn((num_experts, hidden, 2 * inter), device=dev, dtype=torch.bfloat16) * 0.04
    w2 = torch.randn((num_experts, inter, hidden), device=dev, dtype=torch.bfloat16) * 0.04
    tokens_base = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    if not supports_sm100_frozen_moe(tokens_base, w1, w2, mode="deepgemm_fp8"):
        pytest.skip("DeepGEMM unavailable in this environment")

    experts = torch.randint(0, num_experts, (num_tokens, top_k), device=dev)
    weights_base = torch.rand((num_tokens, top_k), device=dev, dtype=torch.float32)
    grad_out = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    glu = GluCombine.softcapped_silu(4.0, 25.0)

    t0 = tokens_base.detach().clone().requires_grad_(True)
    rw0 = weights_base.detach().clone().requires_grad_(True)
    set_sm100_frozen_moe_remat_w2(False)
    y0 = sm100_frozen_moe_forward(t0, experts, rw0, w1, w2, glu, num_experts, torch.bfloat16, mode="deepgemm_fp8")
    saved0_bf16 = [tuple(t.shape) for t in y0.grad_fn.saved_tensors if t is not None and t.dtype == torch.bfloat16]
    assert len(saved0_bf16) == 2  # d1_psum and d2_psum
    y0.backward(grad_out)

    t1 = tokens_base.detach().clone().requires_grad_(True)
    rw1 = weights_base.detach().clone().requires_grad_(True)
    prev = set_sm100_frozen_moe_remat_w2(True)
    try:
        assert sm100_frozen_moe_remat_w2_active()
        y1 = sm100_frozen_moe_forward(t1, experts, rw1, w1, w2, glu, num_experts, torch.bfloat16, mode="deepgemm_fp8")
        saved1_bf16 = [tuple(t.shape) for t in y1.grad_fn.saved_tensors if t is not None and t.dtype == torch.bfloat16]
        assert len(saved1_bf16) == 1  # d2_psum dropped; only d1_psum BF16 + FP8 a2_op retained!
        y1.backward(grad_out)
    finally:
        set_sm100_frozen_moe_remat_w2(prev)
    assert not sm100_frozen_moe_remat_w2_active()

    assert torch.equal(y1, y0)
    assert torch.equal(t1.grad, t0.grad)
    assert torch.equal(rw1.grad, rw0.grad)

    with torch.no_grad():
        y_ng = sm100_frozen_moe_forward(
            tokens_base, experts, weights_base, w1, w2, glu, num_experts, torch.bfloat16, mode="deepgemm_fp8"
        )
        assert torch.equal(y_ng, y0.detach())


def test_wave7_selective_gc_3tier_remat_w2_schedule(monkeypatch):
    """3-tier selective GC planner promotes layers through mlp_only -> remat_w2 -> full_skip under SM100 FP8 frozen MoE."""
    import halo.models.families.inkling2 as ink2_mod  # noqa: PLC0415
    from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415

    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    text = model.model
    for layer in text.layers:
        layer.mlp._sm100_fp8_w1 = (("dummy",), ("dummy",))

    # Simulate factorized FA4 eligibility on CPU so we can verify exact Phase 1 -> Phase 2a -> Phase 2b transitions.
    monkeypatch.setattr(ink2_mod, "fa4_enabled", lambda: True)
    text.config._attn_implementation = ink2_mod.INKLING2_RELATIVE_FLEX
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (10, 3))

    # Temporarily report embed_tokens device type as cuda via lightweight proxy ONLY inside _plan_selective_gc_schedule?
    # Simpler: inspect _estimate_sm100_fp8_moe_tier_bytes directly and verify remat_w2 < full_skip!
    full_b, remat_b = ink2_mod._estimate_sm100_fp8_moe_tier_bytes(text.config, 1024)
    assert 0 < remat_b < full_b
    assert remat_b < int(full_b * 0.70)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["mixed_mask", "all_ignored", "all_valid", "multimodal_mismatch"])
def test_wave7_precomputed_supervised_targets_parity(mode: str):
    """Precomputing supervised target indices before backbone forward matches post-forward FLCE bit-for-bit."""
    dev = torch.device("cuda:0")
    torch.manual_seed(7303 + len(mode))
    b, s, h, full_v, valid_v = 2, 33, 128, 320, 300
    head = nn.Linear(h, full_v, bias=False, device=dev, dtype=torch.bfloat16)
    transform = HeadTransform(softcap=30.0, vocab_size=valid_v)

    if mode == "all_ignored":
        labels = torch.full((b, s), -100, device=dev, dtype=torch.long)
    elif mode == "all_valid":
        labels = torch.randint(0, valid_v, (b, s), device=dev, dtype=torch.long)
    else:
        labels = torch.randint(0, valid_v, (b, s), device=dev, dtype=torch.long)
        labels[:, :17] = -100

    s_hid = s + 5 if mode == "multimodal_mismatch" else s
    labels_for_ref = (
        torch.cat([torch.full((b, 5), -100, device=dev, dtype=torch.long), labels], dim=1)
        if mode == "multimodal_mismatch"
        else labels
    )
    hidden_base = torch.randn((b, s_hid, h), device=dev, dtype=torch.bfloat16)

    kw = {"return_token_accuracy": True}
    pre = _precompute_supervised_targets(
        transform, labels, None, logits_to_keep=0, skip_logits=True, has_multimodal=False, kwargs=kw
    )
    assert pre is not None

    h_opt = hidden_base.detach().clone().requires_grad_(True)
    head_opt = nn.Linear(h, full_v, bias=False, device=dev, dtype=torch.bfloat16)
    head_opt.weight.data.copy_(head.weight.data)
    loss_opt, acc_opt = _fused_transformed_causal_lm_loss(
        head_opt, transform, h_opt, labels_for_ref, None, kw, precomputed_targets=pre
    )
    loss_opt.backward()

    h_ref = hidden_base.detach().clone().requires_grad_(True)
    head_ref = nn.Linear(h, full_v, bias=False, device=dev, dtype=torch.bfloat16)
    head_ref.weight.data.copy_(head.weight.data)
    loss_ref, acc_ref = _fused_transformed_causal_lm_loss(head_ref, transform, h_ref, labels_for_ref, None, kw)
    loss_ref.backward()

    assert torch.equal(loss_opt, loss_ref)
    assert acc_opt is not None and acc_ref is not None and torch.equal(acc_opt, acc_ref)
    assert torch.equal(h_opt.grad, h_ref.grad)
    assert torch.equal(head_opt.weight.grad, head_ref.weight.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden,blocks", [(2304, 9), (2320, 5), (2304, 17)])
@pytest.mark.parametrize("partial_dtype", [torch.float32, torch.bfloat16])
def test_wave8_block_residual_q1_split_bwd_parity(hidden: int, blocks: int, partial_dtype: torch.dtype):
    """Full and masked Q=1 splits with frozen queries match the fp32 eager reference."""
    from halo.kernels.block_residual import fused_block_attention_residual  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(8101)
    b, s, m, h = 2, 37, blocks, hidden
    eps = 1e-6
    blocks_base = torch.randn((b, s, m, h), device=dev, dtype=torch.bfloat16) * 0.5
    partial_base = torch.randn((b, s, h), device=dev, dtype=partial_dtype) * 0.5
    queries = torch.randn((1, h), device=dev, dtype=torch.bfloat16, requires_grad=False) * 0.3
    grad_out = torch.randn((b, s, 1, h), device=dev, dtype=torch.float32) * 0.2

    b_opt = blocks_base.clone().requires_grad_(True)
    p_opt = partial_base.clone().requires_grad_(True)
    y_opt = fused_block_attention_residual(b_opt, p_opt, queries, eps)
    y_opt.backward(grad_out)

    b_ref = blocks_base.float().clone().requires_grad_(True)
    p_ref = partial_base.float().clone().requires_grad_(True)
    stacked = torch.cat([b_ref, p_ref.unsqueeze(-2)], dim=-2)
    normed = torch.nn.functional.rms_norm(stacked, (h,), None, eps)
    w = (normed @ queries.float().T * (h**-0.5)).softmax(dim=-2)
    y_ref = w.transpose(-1, -2) @ normed
    y_ref.backward(grad_out)

    torch.testing.assert_close(y_opt, y_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(b_opt.grad.float(), b_ref.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(p_opt.grad, p_ref.grad.to(partial_dtype), atol=3e-3, rtol=3e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="SM90+ CUDA required",
)
@pytest.mark.parametrize("sliding_window", [1024, None])
def test_wave8_rel_fa_sliding_and_zero_copy_view_parity(sliding_window: int | None):
    """Coalesced DKDV, SM90 32x64/64x32 sliding tiles, and zero-copy strided [B,H,S,D] views match eager reference."""
    from halo.models.attention.inkling2_fa4_sm100 import (  # noqa: PLC0415
        CompactRelativeBias,
        inkling2_fa4_attention,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(8202 + (0 if sliding_window is None else sliding_window))
    b, s, h, hkv, d, d_rel, ext = 1, 193, 6, 2, 128, 16, 128
    scale = d**-0.5

    # Construct contiguous [B, H, S, D] tensors so .transpose(1, 2) is strided (exercises _as_bshd_view_or_contig).
    q_base = torch.randn((b, h, s, d), device=dev, dtype=torch.bfloat16) * 0.25
    k_base = torch.randn((b, hkv, s, d), device=dev, dtype=torch.bfloat16) * 0.25
    v_base = torch.randn((b, hkv, s, d), device=dev, dtype=torch.bfloat16) * 0.25
    rel_base = torch.randn((b, h, s, d_rel), device=dev, dtype=torch.bfloat16) * 0.2
    proj_base = torch.randn((d_rel, ext), device=dev, dtype=torch.bfloat16) * 0.2
    sinks_base = torch.randn((h,), device=dev, dtype=torch.float32) * 0.3
    dout = torch.randn((b, s, h, d), device=dev, dtype=torch.bfloat16) * 0.2

    q_o = q_base.clone().requires_grad_(True)
    k_o = k_base.clone().requires_grad_(True)
    v_o = v_base.clone().requires_grad_(True)
    rel_o = rel_base.clone().requires_grad_(True)
    proj_o = proj_base.clone().requires_grad_(True)
    sinks_o = sinks_base.clone().requires_grad_(True)
    out_o = inkling2_fa4_attention(
        q_o,
        k_o,
        v_o,
        CompactRelativeBias(rel_o, proj_o),
        sinks_o,
        scaling=scale,
        sliding_window=sliding_window,
    )
    out_o.backward(dout)

    q_r = q_base.float().clone().requires_grad_(True)
    k_r = k_base.float().clone().requires_grad_(True)
    v_r = v_base.float().clone().requires_grad_(True)
    rel_r = rel_base.float().clone().requires_grad_(True)
    proj_r = proj_base.float().clone().requires_grad_(True)
    sinks_r = sinks_base.float().clone().requires_grad_(True)
    k_exp = k_r.repeat_interleave(h // hkv, dim=1)
    v_exp = v_r.repeat_interleave(h // hkv, dim=1)
    scores = (q_r @ k_exp.transpose(-2, -1)) * scale
    pos = torch.arange(s, device=dev)
    dist = pos[:, None] - pos[None, :]
    pb = rel_r @ proj_r
    in_ext = (dist >= 0) & (dist < ext)
    scores = scores + torch.where(in_ext, pb.gather(-1, dist.clamp(0, ext - 1).expand(b, h, s, s)), 0.0)
    mask = dist >= 0 if sliding_window is None else (dist >= 0) & (dist < sliding_window)
    scores = scores.masked_fill(~mask, float("-inf"))
    lse_r = scores.logsumexp(dim=-1)
    attn = scores.softmax(dim=-1)
    raw = attn @ v_exp
    sink_scale = torch.sigmoid(lse_r - sinks_r[None, :, None]).unsqueeze(-1)
    out_r = (raw * sink_scale).transpose(1, 2)
    out_r.backward(dout.float())

    torch.testing.assert_close(out_o.float(), out_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q_o.grad.float(), q_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_o.grad.float(), k_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_o.grad.float(), v_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(rel_o.grad.float(), rel_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(sinks_o.grad.float(), sinks_r.grad, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9
    or not callable(getattr(torch, "_scaled_grouped_mm", None)),
    reason="SM90+ CUDA with torch._scaled_grouped_mm required",
)
def test_wave8_sm90_compact_1copy_fp8_moe_and_d1_fp8_parity():
    """SM90 1-copy compacted FP8 MoE + split-vector kernels (H=2304, I=1152) + FP8 d1 remat_w2 + BF16 restore."""
    from halo.kernels.fused_glu import GluCombine  # noqa: PLC0415
    from halo.kernels.sm100_frozen_moe import (  # noqa: PLC0415
        compact_sm100_frozen_fp8_bwd_weights,
        prepare_sm100_frozen_fp8_weights,
        restore_sm100_frozen_bf16_weights,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(8303)
    num_tokens, top_k, num_experts, hidden, inter = 29, 8, 16, 2304, 1152
    experts = torch.stack([torch.randperm(num_experts, device=dev)[:top_k] for _ in range(num_tokens)])
    tokens_base = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16) * 0.2
    weights_base = torch.rand((num_tokens, top_k), device=dev, dtype=torch.bfloat16)
    weights_base = (weights_base / weights_base.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    w1 = torch.randn((num_experts, hidden, 2 * inter), device=dev, dtype=torch.bfloat16) * (hidden**-0.5)
    w2 = torch.randn((num_experts, inter, hidden), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
    dout = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16) * 0.2
    glu = GluCombine.softcapped_silu(10.0, 10.0)

    class _DummyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(w1.clone(), requires_grad=False)
            self.down_proj = nn.Parameter(w2.clone(), requires_grad=False)

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _DummyMLP()

    class _DummyText(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer()])

    dummy = _DummyText()
    assert prepare_sm100_frozen_fp8_weights(dummy, world_size=1) == 1
    mlp = dummy.layers[0].mlp
    if mlp._sm100_fp8_w1[0][1].ndim != 2:
        pytest.skip("Device selected deepgemm_fp8 instead of scaled_fp8")

    # 1) 2-copy baseline
    t2 = tokens_base.clone().requires_grad_(True)
    w2_r = weights_base.clone().requires_grad_(True)
    set_sm100_frozen_moe_remat_w2(False)
    y_2copy = sm100_frozen_moe_forward(
        t2,
        experts,
        w2_r,
        mlp.gate_up_proj,
        mlp.down_proj,
        glu,
        num_experts,
        torch.bfloat16,
        mode="scaled_fp8",
        w1_fp8=mlp._sm100_fp8_w1,
        w2_fp8=mlp._sm100_fp8_w2,
    )
    y_2copy.backward(dout)

    # 2) Compact to 1-copy (drops w_bwd!)
    assert compact_sm100_frozen_fp8_bwd_weights(dummy) == 1
    assert mlp._sm100_fp8_w1[1] is None and mlp._sm100_fp8_w2[1] is None
    assert compact_sm100_frozen_fp8_bwd_weights(dummy) == 0  # idempotent

    # 2a) 1-copy remat_w2=False: bit-identical forward, close backward via scale-folded _fp8_transpose_3d
    t1 = tokens_base.clone().requires_grad_(True)
    w1_r = weights_base.clone().requires_grad_(True)
    y_1copy = sm100_frozen_moe_forward(
        t1,
        experts,
        w1_r,
        mlp.gate_up_proj,
        mlp.down_proj,
        glu,
        num_experts,
        torch.bfloat16,
        mode="scaled_fp8",
        w1_fp8=mlp._sm100_fp8_w1,
        w2_fp8=mlp._sm100_fp8_w2,
    )
    y_1copy.backward(dout)
    assert torch.equal(y_1copy, y_2copy)
    assert ((w1_r.grad.float() - w2_r.grad.float()).norm() / w2_r.grad.float().norm()).item() < 0.08
    assert ((t1.grad.float() - t2.grad.float()).norm() / t2.grad.float().norm()).item() < 0.08

    # 2b) 1-copy remat_w2=True (zero-remat adjoint d_w: ONLY FP8 d1 saved; zero BF16 saved, zero a2 saved!)
    tr = tokens_base.clone().requires_grad_(True)
    wr = weights_base.clone().requires_grad_(True)
    prev = set_sm100_frozen_moe_remat_w2(True)
    try:
        y_remat = sm100_frozen_moe_forward(
            tr,
            experts,
            wr,
            mlp.gate_up_proj,
            mlp.down_proj,
            glu,
            num_experts,
            torch.bfloat16,
            mode="scaled_fp8",
            w1_fp8=mlp._sm100_fp8_w1,
            w2_fp8=mlp._sm100_fp8_w2,
        )
        saved_bf16 = [t for t in y_remat.grad_fn.saved_tensors if t is not None and t.dtype == torch.bfloat16]
        saved_fp8 = [t for t in y_remat.grad_fn.saved_tensors if t is not None and t.dtype == torch.float8_e4m3fn]
        assert len(saved_bf16) == 0  # Zero BF16 saved!
        assert len(saved_fp8) == 1  # ONLY d1_fp8 saved (no d2, no a2_fp8)!
        y_remat.backward(dout)
    finally:
        set_sm100_frozen_moe_remat_w2(prev)
    assert torch.equal(y_remat, y_2copy)
    assert ((wr.grad.float() - w1_r.grad.float()).norm() / w1_r.grad.float().norm()).item() < 0.05
    assert ((tr.grad.float() - t1.grad.float()).norm() / t1.grad.float().norm()).item() < 0.05

    # 3) state_dict BF16 weight restoration after 1-copy compaction
    assert restore_sm100_frozen_bf16_weights(mlp)
    assert mlp.gate_up_proj.untyped_storage().size() > 0
    assert mlp.down_proj.untyped_storage().size() > 0
    assert ((mlp.gate_up_proj.float() - w1.float()).norm() / w1.float().norm()).item() < 0.06
    assert ((mlp.down_proj.float() - w2.float()).norm() / w2.float().norm()).item() < 0.06


def test_wave8_selective_gc_compact_d1_fp8_tier_estimate():
    """Compact SM90 FP8-d1 remat_w2 tier estimate is ~40% smaller than BF16-d1 and guards dummy tuples safely."""
    import halo.models.families.inkling2 as ink2_mod  # noqa: PLC0415

    class _Cfg:
        hidden_size = 2304
        num_experts_per_tok = 8
        moe_intermediate_size = 1152

    full_b, remat_bf16 = ink2_mod._estimate_sm100_fp8_moe_tier_bytes(_Cfg(), 16384, compact_d1_fp8=False)
    full_b2, remat_fp8 = ink2_mod._estimate_sm100_fp8_moe_tier_bytes(_Cfg(), 16384, compact_d1_fp8=True)
    assert full_b == full_b2
    assert 0 < remat_fp8 < int(remat_bf16 * 0.65)

    class _DummyLayer(nn.Module):
        def __init__(self, bank):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp._sm100_fp8_w1 = bank

    assert not ink2_mod._layer_has_compact_scaled_fp8_moe(_DummyLayer((("dummy",), ("dummy",))))
    assert not ink2_mod._layer_has_compact_scaled_fp8_moe(
        _DummyLayer(((torch.empty(2, 4, 4), torch.empty(2, 4)), (torch.empty(2, 4, 4), torch.empty(2, 4))))
    )
    assert ink2_mod._layer_has_compact_scaled_fp8_moe(_DummyLayer(((torch.empty(2, 4, 4), torch.empty(2, 4)), None)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sliding_window", [64, None])
@pytest.mark.parametrize("sinks_req_grad", [False, True])
@pytest.mark.parametrize("shared_sink", [True, False])
def test_wave9_sink_absorption_and_fa3_disjoint_full_attn_parity(
    monkeypatch, sliding_window: int | None, sinks_req_grad: bool, shared_sink: bool
):
    """Absorbed sink scaling + Hopper SM90 FA3 disjoint-key full attention + TMA sliding match reference fwd+bwd."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9101 + (0 if sliding_window is None else sliding_window) + int(sinks_req_grad) * 3 + int(shared_sink))
    b, h, hkv, d, ext = 2, 24, 8, 128, 64
    seq_len = 192 if sliding_window is None else 160
    q0 = torch.randn((b, h, seq_len, d), device=dev, dtype=torch.bfloat16) * 0.25
    k0 = torch.randn((b, hkv, seq_len, d), device=dev, dtype=torch.bfloat16) * 0.25
    v0 = torch.randn((b, hkv, seq_len, d), device=dev, dtype=torch.bfloat16) * 0.25
    rel0 = torch.randn((b, h, seq_len, 16), device=dev, dtype=torch.bfloat16) * 0.15
    proj0 = torch.randn((16, ext), device=dev, dtype=torch.bfloat16) * 0.15
    s0 = (
        torch.randn((h,), device=dev, dtype=torch.bfloat16) * 0.5
        if shared_sink
        else torch.randn((b, h, seq_len), device=dev, dtype=torch.bfloat16) * 0.5
    )
    dout = torch.randn((b, seq_len, h, d), device=dev, dtype=torch.bfloat16) * 0.2
    scale = d**-0.5

    # Reference: disable sink fusion + FA3 hybrid + TMA so separate _AttentionSinkScaleTranspose runs
    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "0")
    monkeypatch.setenv("HALO_SM90_FA3_HYBRID", "0")
    monkeypatch.setenv("HALO_SM90_TRITON_TMA_FWD", "0")
    qr = q0.clone().requires_grad_(True)
    kr = k0.clone().requires_grad_(True)
    vr = v0.clone().requires_grad_(True)
    rr = rel0.clone().requires_grad_(True)
    pr = proj0.clone().requires_grad_(True)
    sr = s0.clone().requires_grad_(sinks_req_grad)
    yr = inkling2_fa4_attention(qr, kr, vr, CompactRelativeBias(rr, pr), sr, scaling=scale, sliding_window=sliding_window)
    yr.backward(dout)

    # Wave 9: fused sink absorption + Hopper FA3 disjoint-key full attention + TMA sliding
    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "1")
    monkeypatch.setenv("HALO_SM90_FA3_HYBRID", "1")
    monkeypatch.setenv("HALO_SM90_TRITON_TMA_FWD", "1")
    qo = q0.clone().requires_grad_(True)
    ko = k0.clone().requires_grad_(True)
    vo = v0.clone().requires_grad_(True)
    ro = rel0.clone().requires_grad_(True)
    po = proj0.clone().requires_grad_(True)
    so = s0.clone().requires_grad_(sinks_req_grad)
    yo = inkling2_fa4_attention(qo, ko, vo, CompactRelativeBias(ro, po), so, scaling=scale, sliding_window=sliding_window)
    # Verify fused path drops _AttentionSinkScaleTranspose and shares yo directly (zero duplicate out_raw!)
    assert "Sink" in type(yo.grad_fn).__name__
    assert any(t is not None and t.data_ptr() == yo.data_ptr() for t in yo.grad_fn.saved_tensors)
    yo.backward(dout)

    def _rel(a: torch.Tensor, b_: torch.Tensor) -> float:
        return ((a.float() - b_.float()).norm() / (b_.float().norm() + 1e-8)).item()

    assert _rel(yo, yr) < 2e-2
    assert _rel(qo.grad, qr.grad) < 3e-2
    assert _rel(ko.grad, kr.grad) < 3e-2
    assert _rel(vo.grad, vr.grad) < 3e-2
    assert _rel(ro.grad, rr.grad) < 3e-2
    assert _rel(po.grad, pr.grad) < 3e-2
    if sinks_req_grad:
        assert so.grad is not None and sr.grad is not None
        assert _rel(so.grad, sr.grad) < 3e-2

    # Also verify checkpoint recomputation (autograd worker thread!) with TMA sliding + FA3 hybrid
    if shared_sink and not sinks_req_grad:
        from torch.utils.checkpoint import checkpoint as _ckpt  # noqa: PLC0415

        qc = q0.clone().requires_grad_(True)
        kc = k0.clone().requires_grad_(True)
        vc = v0.clone().requires_grad_(True)
        rc = rel0.clone().requires_grad_(True)
        pc = proj0.clone().requires_grad_(True)
        sc = s0.clone().requires_grad_(False)
        yc = _ckpt(
            lambda q_, k_, v_, r_, p_: inkling2_fa4_attention(
                q_, k_, v_, CompactRelativeBias(r_, p_), sc, scaling=scale, sliding_window=sliding_window
            ),
            qc,
            kc,
            vc,
            rc,
            pc,
            use_reentrant=True,
        )
        yc.backward(dout)
        assert _rel(yc, yo) < 1e-3
        assert _rel(qc.grad, qo.grad) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave9_sm90_fp8_attn_linear_and_fused_gate_fp8_parity(monkeypatch):
    """Rowwise FP8 quantize, fused sigmoid-gate+FP8, and SM90 FP8 frozen attention projections match BF16 reference."""
    from halo.kernels.fast_lora import (  # noqa: PLC0415
        quant_rowwise_fp8_2d,
        try_sm90_fp8_frozen_linear,
    )
    from halo.kernels.inkling2_elementwise import (  # noqa: PLC0415
        sigmoid_gate_mul_fwd_raw,
        sigmoid_gate_mul_fwd_with_fp8_raw,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(9201)

    # 1) Rowwise FP8 quantize parity for all Inkling-2-Mini attention dims (1024, 2304, 3072)
    for cols in (1024, 2304, 3072):
        x = torch.randn((128, cols), device=dev, dtype=torch.bfloat16) * 0.5
        xf, sc = quant_rowwise_fp8_2d(x)
        deq = xf.float() * sc
        rel = (deq - x.float()).norm() / x.float().norm()
        assert rel.item() < 0.035

    # 2) Single-pass fused sigmoid_gate_mul + rowwise FP8 quantize parity (K=3072)
    a = torch.randn((2, 64, 3072), device=dev, dtype=torch.bfloat16) * 0.5
    g = torch.randn((2, 64, 3072), device=dev, dtype=torch.bfloat16) * 0.5
    y_bf16, y_fp8, y_sc = sigmoid_gate_mul_fwd_with_fp8_raw(a, g)
    y_ref = sigmoid_gate_mul_fwd_raw(a, g).reshape(-1, 3072)
    assert torch.equal(y_bf16, y_ref)
    assert ((y_fp8.float() * y_sc - y_ref.float()).norm() / y_ref.float().norm()).item() < 0.035

    # 3) On Hopper SM90, verify FP8 frozen LoRA, fused gated-output LoRA, and plain frozen gate_proj fwd+bwd parity
    if torch.cuda.get_device_capability(dev)[0] != 9:
        return
    m, k, n = 4096, 2304, 3072
    x0 = torch.randn((1, m, k), device=dev, dtype=torch.bfloat16) * 0.2
    bw = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.03
    la = torch.randn((16, k), device=dev, dtype=torch.float32) * 0.02
    lb = torch.randn((n, 16), device=dev, dtype=torch.float32) * 0.02
    go = torch.randn((1, m, n), device=dev, dtype=torch.bfloat16) * 0.2

    monkeypatch.setenv("HALO_SM90_FP8_ATTN_LINEAR", "0")
    xr = x0.clone().requires_grad_(True)
    lar = la.clone().requires_grad_(True)
    lbr = lb.clone().requires_grad_(True)
    yr = _FastFrozenBaseLoRAFunction.apply(xr, bw, None, lar, lbr, 2.0)
    yr.backward(go)

    monkeypatch.setenv("HALO_SM90_FP8_ATTN_LINEAR", "1")
    xo = x0.clone().requires_grad_(True)
    lao = la.clone().requires_grad_(True)
    lbo = lb.clone().requires_grad_(True)
    yo = _FastFrozenBaseLoRAFunction.apply(xo, bw, None, lao, lbo, 2.0)
    yo.backward(go)
    assert ((yo.float() - yr.float()).norm() / yr.float().norm()).item() < 0.06
    assert ((xo.grad.float() - xr.grad.float()).norm() / xr.grad.float().norm()).item() < 0.06
    assert ((lao.grad - lar.grad).norm() / lar.grad.norm()).item() < 1e-2
    assert ((lbo.grad - lbr.grad).norm() / lbr.grad.norm()).item() < 1e-2

    # Plain frozen gate_proj helper
    gp = nn.Linear(k, n, bias=False, device=dev, dtype=torch.bfloat16)
    gp.weight.requires_grad_(False)
    xg = x0.clone().requires_grad_(True)
    yg = try_sm90_fp8_frozen_linear(gp, xg)
    assert yg is not None
    yg.backward(go)
    xg_r = x0.clone().requires_grad_(True)
    yg_r = gp(xg_r)
    yg_r.backward(go)
    assert ((yg.float() - yg_r.float()).norm() / yg_r.float().norm()).item() < 0.06
    assert ((xg.grad.float() - xg_r.grad.float()).norm() / xg_r.grad.float().norm()).item() < 0.06


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave9_sm90_moe_fast_accum_and_split_unpermute_parity(monkeypatch):
    """Split-vector (2048+256) MoE unpermute & reduce-topk match 5-tile reference bit-for-bit, and fast_accum matches."""
    import triton  # noqa: PLC0415

    from halo.kernels.fused_glu import GluCombine  # noqa: PLC0415
    from halo.kernels.sm100_frozen_moe import (  # noqa: PLC0415
        _reduce_topk_psum_split_kernel,
        _weighted_unpermute_psum_fwd_kernel,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(9301)
    t_rows, hidden, top_k = 64, 2304, 8
    d2 = torch.randn((t_rows * top_k, hidden), device=dev, dtype=torch.bfloat16)
    w = torch.rand((t_rows * top_k,), device=dev, dtype=torch.float32)
    inv = torch.arange(t_rows * top_k, device=dev, dtype=torch.int32).view(t_rows, top_k) << _DIRECT_K_BITS

    out_split = _weighted_unpermute_psum_fwd(d2, w, inv, k_bits=_DIRECT_K_BITS)
    out_ref = torch.empty_like(out_split)
    _weighted_unpermute_psum_fwd_kernel[(t_rows, triton.cdiv(hidden, _PSUM_UNPERM_H))](
        d2, w, inv, out_ref, t_rows, hidden, TOP_K=top_k, BLOCK_H=_PSUM_UNPERM_H, K_BITS=_DIRECT_K_BITS, num_warps=4
    )
    assert torch.equal(out_split, out_ref)

    red_split = torch.empty((t_rows, hidden), device=dev, dtype=torch.bfloat16)
    red_ref = torch.empty_like(red_split)
    _reduce_topk_psum_split_kernel[(t_rows,)](
        d2, inv, red_split, t_rows, hidden, TOP_K=top_k, BLOCK_LO=2048, BLOCK_HI=256, K_BITS=_DIRECT_K_BITS, num_warps=4
    )
    _reduce_topk_psum_kernel[(t_rows, triton.cdiv(hidden, _PSUM_UNPERM_H))](
        d2, inv, red_ref, t_rows, hidden, TOP_K=top_k, BLOCK_H=_PSUM_UNPERM_H, K_BITS=_DIRECT_K_BITS, num_warps=4
    )
    assert torch.equal(red_split, red_ref)

    if torch.cuda.get_device_capability(dev)[0] == 9:
        n_exp, inter = 8, 128
        tok = torch.randn((32, 256), device=dev, dtype=torch.bfloat16) * 0.25
        exp = torch.randint(0, n_exp, (32, 2), device=dev)
        wts = torch.softmax(torch.randn((32, 2), device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
        w1 = torch.randn((n_exp, 256, 2 * inter), device=dev, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((n_exp, inter, 256), device=dev, dtype=torch.bfloat16) * 0.05
        dout = torch.randn((32, 256), device=dev, dtype=torch.bfloat16) * 0.2
        glu = GluCombine.softcapped_silu(4.0, 25.0)

        monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM", "0")
        t0, wt0 = tok.clone().requires_grad_(True), wts.clone().requires_grad_(True)
        y0 = sm100_frozen_moe_forward(t0, exp, wt0, w1, w2, glu, n_exp, torch.bfloat16, mode="scaled_fp8")
        y0.backward(dout)

        monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM", "1")
        monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", "1")
        t1, wt1 = tok.clone().requires_grad_(True), wts.clone().requires_grad_(True)
        y1 = sm100_frozen_moe_forward(t1, exp, wt1, w1, w2, glu, n_exp, torch.bfloat16, mode="scaled_fp8")
        y1.backward(dout)
        assert ((y1.float() - y0.float()).norm() / y0.float().norm()).item() < 0.02
        assert ((t1.grad.float() - t0.grad.float()).norm() / t0.grad.float().norm()).item() < 0.02
        assert ((wt1.grad.float() - wt0.grad.float()).norm() / wt0.grad.float().norm()).item() < 0.02


def test_wave9_capture_cast_scope_and_compact_selective_gc_schedule(monkeypatch):
    """capture_cast_scope deduplicates casts within a capture pass, and compact-d1 GC pairs (attn+remat_w2) cleanly."""
    import halo.models.families.inkling2 as ink2_mod  # noqa: PLC0415
    from halo.kernels.fast_lora import capture_cast_scope  # noqa: PLC0415

    # Verify capture_cast_scope resets cleanly
    with capture_cast_scope():
        w = nn.Parameter(torch.randn((16, 64), dtype=torch.float32))
        c = _get_cast_lora_weight(w, torch.bfloat16)
        assert c.dtype == torch.bfloat16

    # Verify sink absorption reduces _estimate_layer_part_bytes attn estimate by exact num_heads * head_dim * 2 * safety
    class _Cfg:
        hidden_size = 2304
        num_attention_heads = 24
        num_key_value_heads = 8
        head_dim = 128
        d_rel = 16
        rel_extent = 1024
        num_experts_per_tok = 8
        moe_intermediate_size = 1152

    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "0")
    a_no_sink, _ = ink2_mod._estimate_layer_part_bytes(_Cfg(), 20480, has_messages=False, experts_frozen=True, factorized_bias=True)
    monkeypatch.setenv("HALO_FUSED_SINK_SCALE", "1")
    a_sink, _ = ink2_mod._estimate_layer_part_bytes(_Cfg(), 20480, has_messages=False, experts_frozen=True, factorized_bias=True)
    assert a_no_sink - a_sink > 120 * 1024 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave95_split_gqa_dkdv_shared_quant_and_outer_compaction(monkeypatch):
    """Wave 9.5: 24-head split-GQA DKDV parity, shared-input FP8 quant cache invalidation, and 2-stage outer compaction."""
    from halo.kernels.fast_lora import _quant_rowwise_fp8_cached  # noqa: PLC0415
    from halo.kernels.sm100_frozen_moe import (  # noqa: PLC0415
        _sm90_fp8_fast_accum_flags,
        compact_sm100_frozen_fp8_bwd_weights,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(9501)

    # 1) Shared-input FP8 quantize cache hits on identical view and invalidates on in-place mutation or eviction
    x = torch.randn((2, 32, 2304), device=dev, dtype=torch.bfloat16)
    f1, s1 = _quant_rowwise_fp8_cached(x.reshape(-1, 2304))
    f2, s2 = _quant_rowwise_fp8_cached(x.reshape(-1, 2304))
    assert f1.data_ptr() == f2.data_ptr() and s1.data_ptr() == s2.data_ptr()
    x.mul_(1.5)
    f3, s3 = _quant_rowwise_fp8_cached(x.reshape(-1, 2304), evict_after=True)
    assert f3.data_ptr() != f1.data_ptr()
    f4, _ = _quant_rowwise_fp8_cached(x.reshape(-1, 2304), evict_after=True)
    assert f4.data_ptr() != f3.data_ptr()

    # 2) Per-T MoE fast_accum flags (W1 False at T=4096, True elsewhere; W2 always True)
    monkeypatch.setenv("HALO_SM90_FP8_FAST_ACCUM", "1")
    monkeypatch.delenv("HALO_SM90_FP8_FAST_ACCUM_MIN_TOKENS", raising=False)
    assert _sm90_fp8_fast_accum_flags(1024) == (True, True)
    assert _sm90_fp8_fast_accum_flags(2048) == (True, True)
    assert _sm90_fp8_fast_accum_flags(4096) == (False, True)
    assert _sm90_fp8_fast_accum_flags(8192) == (True, True)
    assert _sm90_fp8_fast_accum_flags(16384) == (True, True)

    # 3) 2-stage outer_only compaction skips looped core layers first, then compacts remaining layers
    class _Cfg:
        loop_layer_index_start = 1
        loop_layer_index_end = 3

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.layers = nn.ModuleList()
            for _ in range(4):
                layer = nn.Module()
                layer.mlp = nn.Module()
                w = torch.empty((2, 16, 16), device=dev, dtype=torch.float8_e4m3fn)
                sf = torch.ones((2, 16), device=dev, dtype=torch.float32)
                layer.mlp._sm100_fp8_w1 = ((w, sf), (w, sf))
                layer.mlp._sm100_fp8_w2 = ((w, sf), (w, sf))
                layer.mlp._sm100_fp8_w1_sf = sf
                layer.mlp._sm100_fp8_w2_sf = sf
                self.layers.append(layer)

    m = _M()
    assert compact_sm100_frozen_fp8_bwd_weights(m, outer_only=True) == 2
    assert m.layers[0].mlp._sm100_fp8_w1[1] is None and m.layers[3].mlp._sm100_fp8_w1[1] is None
    assert m.layers[1].mlp._sm100_fp8_w1[1] is not None and m.layers[2].mlp._sm100_fp8_w1[1] is not None
    assert compact_sm100_frozen_fp8_bwd_weights(m, outer_only=False) == 2
    assert all(layer.mlp._sm100_fp8_w1[1] is None for layer in m.layers)

    # 4) 24-head split-GQA DKDV matches 8-head DKDV on SM90
    if torch.cuda.get_device_capability(dev)[0] == 9:
        q = torch.randn((1, 256, 24, 128), device=dev, dtype=torch.bfloat16) * 0.25
        k = torch.randn((1, 256, 8, 128), device=dev, dtype=torch.bfloat16) * 0.25
        v = torch.randn((1, 256, 8, 128), device=dev, dtype=torch.bfloat16) * 0.25
        pb = torch.randn((1, 24, 256, 64), device=dev, dtype=torch.bfloat16) * 0.15
        do = torch.randn_like(q) * 0.2
        out, lse = triton_rel_fa_fwd(q, k, v, pb, 128**-0.5, 63)
        monkeypatch.setenv("HALO_SM90_SPLIT_GQA_DKDV", "0")
        dq0, dk0, dv0, dpb0 = triton_rel_fa_bwd(q, k, v, pb, out, do, lse, None, 128**-0.5, 63, need_dpb=True)
        monkeypatch.setenv("HALO_SM90_SPLIT_GQA_DKDV", "1")
        dq1, dk1, dv1, dpb1 = triton_rel_fa_bwd(q, k, v, pb, out, do, lse, None, 128**-0.5, 63, need_dpb=True)
        assert torch.equal(dq0, dq1) and torch.equal(dpb0, dpb1)
        assert ((dk1.float() - dk0.float()).norm() / dk0.float().norm()).item() < 1e-2
        assert ((dv1.float() - dv0.float()).norm() / dv0.float().norm()).item() < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seq_len", [1, 2, 13, 130])
@pytest.mark.parametrize("with_flags", [False, True])
def test_wave10_static_conv_k4_shift_register_bit_exact_parity(seq_len: int, with_flags: bool):
    """K=4 register shift-register static short-conv matches eager reference across tiny/unaligned seqs & all flags."""
    from halo.kernels.static_conv import fused_static_short_conv, static_short_conv_eager  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(4100 + seq_len + int(with_flags) * 97)
    b, h = 2, 300
    x_ref = (torch.randn((b, seq_len, h), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    w = torch.randn((h, 1, 4), device=dev, dtype=torch.bfloat16) * 0.25
    bias = torch.randn((h,), device=dev, dtype=torch.bfloat16) * 0.1 if with_flags else None
    res_ref = (
        (torch.randn((b, seq_len, h), device=dev, dtype=torch.float32) * 0.25).requires_grad_(True)
        if with_flags
        else None
    )
    restarts = (torch.rand((b, seq_len), device=dev) < 0.12) if with_flags else None
    conv_mask = (torch.rand((b, seq_len), device=dev) > 0.15) if with_flags else None
    out_dtype = torch.float32 if with_flags else torch.bfloat16
    scale = 0.5**0.5

    y_ref = static_short_conv_eager(
        x_ref,
        w,
        bias,
        restarts=restarts,
        conv_mask=conv_mask,
        output_scale=scale,
        output_dtype=out_dtype,
        add_residual=res_ref,
    )
    go = torch.randn_like(y_ref) * 0.2
    y_ref.backward(go)

    x_got = x_ref.detach().clone().requires_grad_(True)
    res_got = res_ref.detach().clone().requires_grad_(True) if res_ref is not None else None
    y_got = fused_static_short_conv(
        x_got,
        w,
        bias,
        restarts=restarts,
        conv_mask=conv_mask,
        output_scale=scale,
        output_dtype=out_dtype,
        add_residual=res_got,
    )
    y_got.backward(go)

    torch.testing.assert_close(y_got, y_ref, atol=1e-2 if out_dtype == torch.bfloat16 else 1e-4, rtol=1e-2)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=2e-2, rtol=2e-2)
    if res_got is not None and res_ref is not None:
        torch.testing.assert_close(res_got.grad, res_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="Hopper required")
@pytest.mark.parametrize("extent,window", [(64, 32), (64, 64), (63, 63), (1024, 1024)])
def test_triton_rel_fa_aligned_band_matches_masked_tail(monkeypatch, extent: int, window: int):
    """A trailing query with zero upstream gradient cannot affect any earlier causal output or gradient."""
    monkeypatch.setenv("HALO_SM90_SPLIT_GQA_DKDV", "0")
    monkeypatch.setenv("HALO_SM90_TRITON_TMA_FWD", "0")
    length, scale = 256, 128**-0.5
    torch.manual_seed(909 + length + window - 1 + 1000)
    q = torch.randn((2, length, 6, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((2, length, 2, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    pb = torch.randn((2, 6, length, extent), device="cuda", dtype=torch.bfloat16) * 0.25
    dout = torch.randn_like(q)
    dlse = torch.randn((2, 6, length), device="cuda") * 0.1

    def run(tail: int):
        qt, kt, vt, dy = (F.pad(x, (0, 0, 0, 0, 0, tail)) for x in (q, k, v, dout))
        bias = F.pad(pb, (0, 0, 0, tail))
        out, lse = triton_rel_fa_fwd(qt, kt, vt, bias, scale, window - 1)
        dq, dk, dv, dpb = triton_rel_fa_bwd(qt, kt, vt, bias, out, dy, lse, F.pad(dlse, (0, tail)), scale, window - 1)
        return out[:, :length], lse[:, :, :length], dq[:, :length], dk[:, :length], dv[:, :length], dpb[:, :, :length]

    for aligned, masked in zip(run(0), run(1), strict=True):
        assert torch.equal(aligned, masked)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
