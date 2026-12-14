"""CPU parity and offline SM100 Triton compilation tests for ``halo.kernels.static_conv``."""

from __future__ import annotations

import math
from unittest import mock

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels import sm90_res_mg_cuda
from halo.kernels.static_conv import (
    _static_conv_bwd_dw_partial_kernel,
    _static_conv_bwd_dx_kernel,
    _static_conv_fwd_kernel,
    _static_conv_k4_shift_bwd_dx_kernel,
    _static_conv_k4_shift_fwd_kernel,
    fused_static_short_conv,
    fused_static_short_conv_k4_head_norm,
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", [None, "l2_clip", "rms_norm"])
def test_sm90_k4_strided_projection_and_gradient_across_restarts(mode, monkeypatch):
    if sm90_res_mg_cuda.load_kernels(torch.device("cuda")) is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(431)
    width, length = 1024, 35
    x, grad = torch.randn(2, length, 8192, device="cuda", dtype=torch.bfloat16)[:, :, 2048 : 2048 + width]
    x = x.detach().requires_grad_()
    weight = torch.randn(width, 1, 4, device="cuda", dtype=x.dtype)
    bias = torch.randn(width, device="cuda", dtype=x.dtype)
    residual = torch.randn(x.shape, device="cuda", requires_grad=True)
    restarts = torch.zeros(length, device="cuda", dtype=torch.bool)
    restarts[[0, 14, 16, 18, 32]] = True

    def evaluate():
        kwargs = {"restarts": restarts, "output_scale": 5**-0.5}
        if mode is None:
            out = fused_static_short_conv(x, weight, bias, add_residual=residual, **kwargs)
            return out, *torch.autograd.grad(out, (x, residual), grad)
        out = fused_static_short_conv_k4_head_norm(
            x, weight, bias, head_dim=128, norm_mode=mode,
            threshold_or_eps=12.0 if mode == "l2_clip" else 1e-6, **kwargs,
        )
        return out, *torch.autograd.grad(out, x, grad.view_as(out))

    with mock.patch.object(sm90_res_mg_cuda, "try_conv4", wraps=sm90_res_mg_cuda.try_conv4) as launch:
        actual = evaluate()
    assert [call.args[0].stride(1) for call in launch.call_args_list] == [8192, 8192]
    monkeypatch.setattr(sm90_res_mg_cuda, "load_kernels", lambda device: None)
    for got, ref in zip(actual, evaluate(), strict=True):
        # The half-warp reduction rounds head scales in a different order from Triton.
        torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", [None, "l2_clip", "rms_norm"])
def test_k4_triton_uses_batch_and_sequence_strides_without_copy(mode, monkeypatch):
    monkeypatch.setattr(sm90_res_mg_cuda, "load_kernels", lambda device: None)
    torch.manual_seed(639)
    length, width = 65, 1024
    x, grad = torch.randn(2, 2, length + 1, 8192, device="cuda", dtype=torch.bfloat16)[:, :, :length, 256 : 256 + width]
    w = torch.randn(width, 1, 4, device="cuda", dtype=x.dtype, requires_grad=mode is None)
    flags = torch.rand(2, length, device="cuda") < 0.1

    def evaluate(src, dy):
        src.requires_grad_()
        kwargs = {"restarts": flags, "output_scale": 5**-0.5}
        if mode is None:
            out = fused_static_short_conv(src, w, **kwargs)
            return out, *torch.autograd.grad(out, (src, w), dy)
        out = fused_static_short_conv_k4_head_norm(
            src, w, head_dim=128, norm_mode=mode, threshold_or_eps=12.0 if mode == "l2_clip" else 1e-6, **kwargs,
        )
        return out, *torch.autograd.grad(out, src, dy.view_as(out))

    ref = evaluate(x.contiguous(), grad.contiguous())
    contiguous = torch.Tensor.contiguous

    def check_dense(tensor, *args, **kwargs):
        assert tensor.data_ptr() not in (x.data_ptr(), grad.data_ptr())
        return contiguous(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", check_dense)
    torch.testing.assert_close(evaluate(x, grad), ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("back", [False, True])
def test_sm90_k4_small_tile_and_large_triton_dispatch(back, monkeypatch):
    if sm90_res_mg_cuda.load_kernels(torch.device("cuda")) is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(589)
    width = 1024
    src = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)[None, :, :width]
    w = torch.randn(width, 1, 4, device="cuda", dtype=src.dtype)
    flags = (torch.rand(1024, device="cuda") < 0.15).to(torch.uint8)
    assert not sm90_res_mg_cuda.try_conv4(src, w, None, 0, torch.empty_like(src), 1.0, back=back)
    src = src[:, :1024]
    out = torch.empty_like(src)
    assert sm90_res_mg_cuda.try_conv4(src, w, flags, 0, out, 1.0, back=back)
    monkeypatch.setattr(sm90_res_mg_cuda, "load_kernels", lambda device: None)
    x = src.detach().requires_grad_(True)
    ref = fused_static_short_conv(x, w, restarts=flags.view(torch.bool), output_scale=1.0)
    if back:
        ref = torch.autograd.grad(ref, x, src)[0]
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("width", "stride"), [(2304, 8192), (3072, 3072)])
def test_k4_warp_tile_cuts_history_on_both_sides_of_a_restart(width, stride, monkeypatch):
    if sm90_res_mg_cuda.load_kernels(torch.device("cuda")) is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(593)
    x, dy = torch.randn(2, 1, 1024, stride, device="cuda", dtype=torch.bfloat16)[..., :width]
    w = torch.randn(width, 1, 4, device="cuda", dtype=x.dtype)
    flags = torch.zeros(1024, device="cuda", dtype=torch.uint8)
    flags[[0, 1, 3, 4, 5, 31, 32, 511, 1022, 1023]] = 1
    scale = 5**-0.5
    y, dx = torch.empty(2, *x.shape, device=x.device, dtype=x.dtype)
    assert sm90_res_mg_cuda.try_conv4(x, w, flags, 0, y, scale)
    assert sm90_res_mg_cuda.try_conv4(dy, w, flags, 0, dx, scale, back=True)
    assert not sm90_res_mg_cuda.try_conv4(x, w, flags, 0, y, scale, bias=w[:, 0, 0].contiguous())
    monkeypatch.setattr(sm90_res_mg_cuda, "load_kernels", lambda device: None)
    ref = fused_static_short_conv(x.requires_grad_(), w, restarts=flags.view(torch.bool), output_scale=scale)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(dx, torch.autograd.grad(ref, x, dy)[0], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("mode", "batch", "length", "width", "stride"), [
    (None, 1, 2048, 1024, 1024), (None, 1, 8192, 1024, 8192),
    ("l2_clip", 2, 8192, 1024, 1024), ("rms_norm", 1, 4096, 1024, 8192),
    ("l2_clip", 1, 2048, 2304, 8192), ("rms_norm", 1, 4096, 2304, 2304),
])
def test_streaming_conv4_replay_matches_triton_bitwise(mode, batch, length, width, stride, monkeypatch):
    if sm90_res_mg_cuda.load_kernels(torch.device("cuda")) is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(863)
    x, dy = torch.randn(2, batch, length, stride, device="cuda", dtype=torch.bfloat16)[..., :width]
    w = torch.randn(width, 1, 4, device="cuda", dtype=x.dtype)
    flags = torch.zeros((batch, length), device="cuda", dtype=torch.uint8)
    flags[:, [0, 7, 8, 9, 30, 31, 32, 33, 63, 65, length - 1]] = 1
    flags[-1, 97::97] = 1
    gain = 5**-0.5
    param = 12.0 if mode == "l2_clip" else 1e-6
    scale = torch.empty(batch, length, width // 128, device="cuda") if mode else None
    y, dx = torch.empty(2, *x.shape, device="cuda", dtype=x.dtype)
    kwargs = {"norm_mode": mode, "param": param, "scale": scale}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert sm90_res_mg_cuda.try_conv4(x, w, flags, length, y, gain, **kwargs)
        assert sm90_res_mg_cuda.try_conv4(dy, w, flags, length, dx, gain, back=True, y=y if mode else None, **kwargs)
    flags[:, 127] = 1
    graph.replay()

    monkeypatch.setattr(sm90_res_mg_cuda, "load_kernels", lambda device: None)
    x.requires_grad_()
    if mode:
        ref = fused_static_short_conv_k4_head_norm(
            x, w, head_dim=128, norm_mode=mode, threshold_or_eps=param, restarts=flags.bool(), output_scale=gain,
        )
    else:
        ref = fused_static_short_conv(x, w, restarts=flags.bool(), output_scale=gain)
    ref_dx = torch.autograd.grad(ref, x, dy.view_as(ref))[0]
    assert torch.equal(y.view_as(ref).view(torch.int16), ref.view(torch.int16))
    assert torch.equal(dx.view(torch.int16), ref_dx.view(torch.int16))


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
