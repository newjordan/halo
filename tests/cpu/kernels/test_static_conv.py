"""CPU parity and offline SM100 Triton compilation tests for ``halo.kernels.static_conv``."""

from __future__ import annotations

import math

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels.static_conv import (
    _static_conv_bwd_dw_partial_kernel,
    _static_conv_bwd_dx_kernel,
    _static_conv_fwd_kernel,
    _static_conv_k4_shift_bwd_dx_kernel,
    _static_conv_k4_shift_fwd_kernel,
    static_short_conv_eager,
)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_mask", [False, True])
def test_static_short_conv_matches_upstream_forward_and_backward(with_bias, with_mask):
    torch.manual_seed(7)
    batch_size, seq_len, hidden, ksize = 2, 13, 16, 4
    conv = Inkling2LoopShortConvolution(hidden, ksize, layer_idx=0, conv_idx=0)
    if with_bias:
        conv.conv1d.bias = torch.nn.Parameter(torch.randn(hidden))
    conv.conv1d.weight.data.normal_(0.0, 0.25)

    x_ref = torch.randn(batch_size, seq_len, hidden, requires_grad=True)
    w_ref = conv.conv1d.weight.detach().clone().requires_grad_(True)
    b_ref = conv.conv1d.bias.detach().clone().requires_grad_(True) if with_bias else None
    conv.conv1d.weight = torch.nn.Parameter(w_ref)
    if with_bias:
        conv.conv1d.bias = torch.nn.Parameter(b_ref)

    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    if with_mask:
        mask[0, :3] = False
        mask[1, -2:] = False
    conv_mask = mask if with_mask else None

    out_ref = conv(x_ref, conv_mask=conv_mask)
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)

    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)
    b_got = b_ref.detach().clone().requires_grad_(True) if with_bias else None
    out_got = static_short_conv_eager(
        x_got,
        w_got,
        b_got,
        conv_mask=conv_mask,
        output_scale=1.0 / math.sqrt(ksize + 1),
    )
    out_got.backward(grad_out)

    torch.testing.assert_close(out_got, out_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_got.grad, conv.conv1d.weight.grad, atol=1e-5, rtol=1e-5)
    if with_bias:
        torch.testing.assert_close(b_got.grad, conv.conv1d.bias.grad, atol=1e-5, rtol=1e-5)


def test_static_short_conv_isolates_packed_documents():
    torch.manual_seed(11)
    hidden, ksize = 8, 4
    w = torch.randn(hidden, 1, ksize)
    x_a = torch.randn(1, 5, hidden)
    x_b = torch.randn(1, 7, hidden)
    x_packed = torch.cat([x_a, x_b], dim=1)
    restarts = torch.zeros(12, dtype=torch.bool)
    restarts[0] = True
    restarts[5] = True

    scale = 1.0 / math.sqrt(ksize + 1)
    out_packed = static_short_conv_eager(x_packed, w, restarts=restarts, output_scale=scale)
    out_a = static_short_conv_eager(x_a, w, output_scale=scale)
    out_b = static_short_conv_eager(x_b, w, output_scale=scale)
    torch.testing.assert_close(out_packed, torch.cat([out_a, out_b], dim=1), atol=1e-6, rtol=1e-6)


def test_static_short_conv_triton_kernels_compile_for_sm100():
    target = GPUTarget("cuda", 100, 32)
    fwd_sig = {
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
    }
    fwd_plain = ASTSource(
        fn=_static_conv_fwd_kernel,
        signature={**fwd_sig, "out_ptr": "*bf16"},
        constexprs={
            "KERNEL_SIZE": 4,
            "HAS_BIAS": False,
            "HAS_RESTARTS": True,
            "HAS_MASK": False,
            "HAS_ADD_RESIDUAL": False,
            "BLOCK_S": 32,
            "BLOCK_C": 128,
        },
    )
    fwd_res = ASTSource(
        fn=_static_conv_fwd_kernel,
        signature=fwd_sig,
        constexprs={
            "KERNEL_SIZE": 4,
            "HAS_BIAS": False,
            "HAS_RESTARTS": False,
            "HAS_MASK": False,
            "HAS_ADD_RESIDUAL": True,
            "BLOCK_S": 32,
            "BLOCK_C": 128,
        },
    )
    bwd_dx = ASTSource(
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
    )
    bwd_dw = ASTSource(
        fn=_static_conv_bwd_dw_partial_kernel,
        signature={
            "x_ptr": "*bf16",
            "grad_out_ptr": "*bf16",
            "restarts_ptr": "*u8",
            "mask_ptr": "*u8",
            "dw_partial_ptr": "*fp32",
            "db_partial_ptr": "*fp32",
            "batch_size": "i32",
            "seq_len": "i32",
            "hidden": "i32",
            "kernel_size": "i32",
            "restart_stride_b": "i32",
            "output_scale": "fp32",
        },
        constexprs={"COMPUTE_BIAS": False, "HAS_RESTARTS": True, "HAS_MASK": False, "BLOCK_S": 64, "BLOCK_C": 64},
    )
    fwd_k4_shift = ASTSource(
        fn=_static_conv_k4_shift_fwd_kernel,
        signature={**fwd_sig, "out_ptr": "*bf16"},
        constexprs={
            "HAS_BIAS": False,
            "HAS_RESTARTS": True,
            "HAS_MASK": False,
            "HAS_ADD_RESIDUAL": False,
            "BLOCK_S": 32,
            "BLOCK_C": 256,
        },
    )
    bwd_k4_shift = ASTSource(
        fn=_static_conv_k4_shift_bwd_dx_kernel,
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
            "HAS_RESTARTS": True,
            "HAS_MASK": False,
            "WRITE_D_ADD_RESIDUAL": True,
            "BLOCK_S": 32,
            "BLOCK_C": 256,
        },
    )
    for src in (fwd_plain, fwd_res, bwd_dx, bwd_dw, fwd_k4_shift, bwd_k4_shift):
        compiled = triton_compile(src, target=target)
        assert compiled.asm.get("cubin")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
