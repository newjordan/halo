"""CPU parity and offline SM100 Triton compilation tests for ``halo.kernels.inkling2_elementwise``."""

from __future__ import annotations

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopScaledL2Clip,
    Inkling2LoopUnweightedRMSNorm,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels.inkling2_elementwise import (
    _scaled_l2_clip_bwd_kernel,
    _scaled_l2_clip_fwd_kernel,
    _sigmoid_gate_mul_bwd_kernel,
    _sigmoid_gate_mul_fwd_kernel,
    scaled_l2_clip_eager,
    sigmoid_gate_mul_eager,
)


def test_sigmoid_gate_mul_matches_upstream_formula():
    torch.manual_seed(3)
    a_ref = torch.randn(2, 9, 32, requires_grad=True)
    g_ref = torch.randn(2, 9, 32, requires_grad=True)
    y_ref = (a_ref.float() * torch.sigmoid(g_ref.float())).to(a_ref.dtype)
    grad = torch.randn_like(y_ref)
    y_ref.backward(grad)

    a_got = a_ref.detach().clone().requires_grad_(True)
    g_got = g_ref.detach().clone().requires_grad_(True)
    y_got = sigmoid_gate_mul_eager(a_got, g_got)
    y_got.backward(grad)

    torch.testing.assert_close(y_got, y_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(a_got.grad, a_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_got.grad, g_ref.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("scale_mag", [0.1, 10.0])
def test_scaled_and_log_scaled_l2_clip_match_upstream(scale_mag):
    torch.manual_seed(17)
    cfg = Inkling2LoopTextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=4,
    )
    pos = torch.tensor([[0, 2, 5, 11, 20, 40], [0, 1, 3, 7, 15, 31]], dtype=torch.long)
    x_base = torch.randn(2, 6, 4, 16) * scale_mag

    # LogScaledL2Clip
    mod = Inkling2LoopLogScaledL2Clip(cfg, num_heads=4, head_dim=16, threshold=4.0)
    mod.scale.data.uniform_(0.5, 1.5)
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = mod(x_ref, pos)
    grad = torch.randn_like(y_ref)
    y_ref.backward(grad)

    x_got = x_base.clone().requires_grad_(True)
    s_got = mod.scale.detach().clone().requires_grad_(True)
    y_got = scaled_l2_clip_eager(
        x_got,
        s_got,
        mod.l2_clip.threshold,
        position_ids=pos,
        log_scaling_alpha=cfg.log_scaling_alpha,
        log_scaling_n_floor=cfg.log_scaling_n_floor,
    )
    y_got.backward(grad)
    torch.testing.assert_close(y_got, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_got.grad, mod.scale.grad, atol=1e-5, rtol=1e-5)

    # ScaledL2Clip
    smod = Inkling2LoopScaledL2Clip(num_heads=4, head_dim=16, threshold=4.0)
    smod.scale.data.copy_(mod.scale.data)
    x_sref = x_base.clone().requires_grad_(True)
    ys_ref = smod(x_sref)
    ys_ref.backward(grad)
    x_sgot = x_base.clone().requires_grad_(True)
    ss_got = smod.scale.detach().clone().requires_grad_(True)
    ys_got = scaled_l2_clip_eager(x_sgot, ss_got, smod.threshold)
    ys_got.backward(grad)
    torch.testing.assert_close(ys_got, ys_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_sgot.grad, x_sref.grad, atol=1e-5, rtol=1e-5)

    # L2Clip
    lmod = Inkling2LoopL2Clip(threshold=4.0)
    x_lref = x_base.clone().requires_grad_(True)
    yl_ref = lmod(x_lref)
    yl_ref.backward(grad)
    x_lgot = x_base.clone().requires_grad_(True)
    yl_got = scaled_l2_clip_eager(x_lgot, None, lmod.threshold)
    yl_got.backward(grad)
    torch.testing.assert_close(yl_got, yl_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_lgot.grad, x_lref.grad, atol=1e-5, rtol=1e-5)


def test_unweighted_rms_norm_matches_f_rms_norm():
    torch.manual_seed(23)
    mod = Inkling2LoopUnweightedRMSNorm(eps=1e-6)
    x = torch.randn(2, 7, 8, 16)
    out_ref = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    out_got = mod(x)
    torch.testing.assert_close(out_got, out_ref, atol=1e-6, rtol=1e-6)


def test_inkling2_elementwise_triton_kernels_compile_for_sm100():
    target = GPUTarget("cuda", 100, 32)
    specs = [
        ASTSource(
            fn=_sigmoid_gate_mul_fwd_kernel,
            signature={"a_ptr": "*bf16", "g_ptr": "*bf16", "out_ptr": "*bf16", "n": "i32"},
            constexprs={"BLOCK": 1024},
        ),
        ASTSource(
            fn=_sigmoid_gate_mul_bwd_kernel,
            signature={
                "a_ptr": "*bf16",
                "g_ptr": "*bf16",
                "dout_ptr": "*bf16",
                "da_ptr": "*bf16",
                "dg_ptr": "*bf16",
                "n": "i32",
            },
            constexprs={"NEED_DA": True, "NEED_DG": True, "BLOCK": 1024},
        ),
        ASTSource(
            fn=_scaled_l2_clip_fwd_kernel,
            signature={
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*i64",
                "out_ptr": "*bf16",
                "norm_ptr": "*fp32",
                "n_rows": "i32",
                "seq_len": "i32",
                "pos_stride_b": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
            },
            constexprs={
                "H": 24,
                "D": 128,
                "BLOCK_R": 16,
                "BLOCK_D": 128,
                "HAS_SCALE": True,
                "HAS_LOG_SCALE": True,
                "SAVE_NORM": True,
            },
        ),
        ASTSource(
            fn=_scaled_l2_clip_bwd_kernel,
            signature={
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*i64",
                "norm_ptr": "*fp32",
                "dout_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "dscale_partial_ptr": "*fp32",
                "n_rows": "i32",
                "seq_len": "i32",
                "pos_stride_b": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
            },
            constexprs={
                "H": 24,
                "D": 128,
                "BLOCK_R": 16,
                "BLOCK_D": 128,
                "HAS_SCALE": True,
                "HAS_LOG_SCALE": True,
                "NEED_DX": True,
                "NEED_DSCALE": False,
            },
        ),
    ]
    for src in specs:
        compiled = triton_compile(src, target=target)
        assert compiled.asm.get("cubin")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
