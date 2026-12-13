"""Inkling-2-Mini frozen sliding K/V convolution and head normalization."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels import static_conv
from halo.kernels.inkling2_elementwise import fused_scaled_l2_clip
from halo.models.families import inkling2
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_MODES = (("l2_clip", 6.0), ("rms_norm", 1e-6))
_SCALE = 1 / math.sqrt(5)


def _reference(x, w, bias, mode, param, **kwargs):
    y = static_conv.fused_static_short_conv(x, w, bias, **kwargs).unflatten(-1, (-1, 128))
    if mode == "l2_clip":
        return fused_scaled_l2_clip(y, None, param)
    return F.rms_norm(y, (128,), None, param)


def _fused(x, w, bias, mode, param, **kwargs):
    return static_conv.fused_static_short_conv_k4_head_norm(
        x, w, bias, head_dim=128, norm_mode=mode, threshold_or_eps=param, **kwargs
    )


def _assert_grad_close(got, ref):
    # Backward projects onto the rounded output instead of the unrounded normalized vector.
    assert got.shape == ref.shape and got.dtype == ref.dtype
    err = got.float() - ref.float()
    eps = torch.finfo(ref.dtype).eps
    assert err.norm() <= (eps / 4) * ref.float().norm()
    assert err.abs().amax() <= 2 * eps * ref.float().abs().amax()


@pytest.mark.parametrize(("mode", "param"), _MODES)
def test_masked_trainable_fallback(mode, param):
    torch.manual_seed(7)
    x = torch.randn(1, 9, 128, requires_grad=True)
    w = torch.randn(128, 1, 4, requires_grad=True)
    bias = torch.randn(128, requires_grad=True)
    kwargs = {"conv_mask": torch.arange(9)[None] > 1, "output_scale": _SCALE}
    ref = _reference(x, w, bias, mode, param, **kwargs)
    got = _fused(x, w, bias, mode, param, **kwargs)
    grad = torch.randn_like(ref)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    params = (x, w, bias)
    torch.testing.assert_close(torch.autograd.grad(got, params, grad), torch.autograd.grad(ref, params, grad))


@pytest.mark.parametrize("mode", ["l2_clip", "rms_norm"])
def test_k4_head_norm_compiles_for_sm90(mode):
    common = {
        "weight_ptr": "*fp32",
        "restarts_ptr": "*u8",
        "out_ptr": "*bf16",
        "scale_ptr": "*fp32",
        "seq_len": "i32",
        "hidden": "i32",
        "restart_stride_b": "i32",
        "output_scale": "fp32",
        "threshold_or_eps": "fp32",
    }
    constants = {"HAS_RESTARTS": True, "NORM_MODE": mode, "BLOCK_S": 32, "BLOCK_C": 128}
    for fn, ptrs, flags in (
        (static_conv._k4_head_norm_fwd_kernel, {"x_ptr": "*bf16", "bias_ptr": "*fp32"}, {"HAS_BIAS": True}),
        (static_conv._k4_head_norm_bwd_kernel, {"grad_out_ptr": "*bf16", "dx_ptr": "*bf16"}, {}),
    ):
        src = ASTSource(fn=fn, signature=common | ptrs, constexprs=constants | flags)
        kernel = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
        assert kernel.asm["cubin"]


@_CUDA
@pytest.mark.parametrize(("mode", "param"), _MODES)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_head_norm_forward_dx_and_saved_storage(mode, param, bias, packed, dtype):
    torch.manual_seed(13)
    x = torch.randn(2, 65, 1024, device="cuda", dtype=dtype)
    x[:, 1::2] *= 2
    x.requires_grad_()
    w = torch.randn(1024, 1, 4, device="cuda") * 0.2
    b = torch.randn(1024, device="cuda") * 0.1 if bias else None
    restarts = None
    if packed:
        restarts = torch.zeros(2, 65, device="cuda", dtype=torch.bool)
        restarts[0, [0, 1, 31, 32, 34, 64]] = True
        restarts[1, [0, 3, 30, 33, 63]] = True
    kwargs = {"restarts": restarts, "output_scale": _SCALE}
    ref = _reference(x, w, b, mode, param, **kwargs)
    got = _fused(x, w, b, mode, param, **kwargs)
    assert got.shape == (2, 65, 8, 128) and got.is_contiguous()
    saved = [t for t in got.grad_fn.saved_tensors if t is not None]
    assert [t.data_ptr() for t in saved if t.numel() == x.numel()] == [got.data_ptr()]
    scale = next(t for t in saved if t.shape == got.shape[:-1])
    assert scale.dtype == torch.float32
    if mode == "l2_clip":
        assert (scale == 1).any() and (scale < 1).any()
    torch.testing.assert_close(got, ref, rtol=torch.finfo(dtype).eps, atol=0)
    grad = torch.randn(2, 8, 65, 128, device="cuda", dtype=dtype).transpose(1, 2)
    _assert_grad_close(torch.autograd.grad(got, x, grad)[0], torch.autograd.grad(ref, x, grad)[0])


@_CUDA
@pytest.mark.parametrize("radius", [1.0, 2**-20])
def test_l2_clip_exact_boundary_and_zero(radius):
    x = torch.zeros(1, 4, 128, device="cuda", dtype=torch.bfloat16)
    x[0, :, 0] = torch.tensor([0, 0.5, 1, 2], device="cuda") * radius
    x.requires_grad_()
    w = torch.zeros(128, 1, 4, device="cuda")
    threshold = radius + 1e-6
    ref = _reference(x, w, None, "l2_clip", threshold)
    got = _fused(x, w, None, "l2_clip", threshold)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    dx = torch.autograd.grad(got.sum(), x)[0]
    assert torch.equal(dx[:, :3], torch.ones_like(dx[:, :3]))
    assert dx[0, 3, 0] < 1
    torch.testing.assert_close(dx, torch.autograd.grad(ref.sum(), x)[0], atol=2e-6, rtol=0.008)


def _config():
    return loop.Inkling2LoopTextConfig(
        **(TINY_INKLING2_LOOP_TEXT | {"swa_head_dim": 128}), qk_l2_clip_threshold=4.0, attn_implementation="eager"
    )


@_CUDA
def test_model_warmup_and_graph_replay():
    torch.manual_seed(27)
    inkling2.apply_inkling2_patches()
    model = loop.Inkling2LoopTextModel(_config()).to("cuda", torch.bfloat16).requires_grad_(False)
    attn = model.layers[0].self_attn
    w = attn.k_proj.sconv.conv1d.weight
    x = torch.randn(1, 35, w.shape[0], device="cuda", dtype=w.dtype, requires_grad=True)
    restarts = torch.zeros(35, dtype=torch.bool, device="cuda")
    grad = torch.randn_like(x).unflatten(-1, (-1, 128))

    def run():
        outputs = tuple(_fused(x, w, None, m, p, restarts=restarts, output_scale=_SCALE) for m, p in _MODES)
        (dx,) = torch.autograd.grad(outputs, x, (grad, grad))
        return outputs[0].detach(), outputs[1].detach(), dx

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        patch.object(
            static_conv, "fused_static_short_conv_k4_head_norm", wraps=static_conv.fused_static_short_conv_k4_head_norm
        ) as warm,
    ):
        inkling2._warm_static_short_convs(model)
        assert {(c.kwargs["norm_mode"], c.kwargs["restarts"] is None) for c in warm.call_args_list} == {
            (m, flag) for m, _ in _MODES for flag in (True, False)
        }
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    for start in (31, 33):
        with torch.no_grad():
            x.normal_()
            grad.normal_()
            restarts.zero_()[start] = True
        expected = run()
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@_CUDA
@pytest.mark.parametrize("projection", ["qkv", "q", "plain"])
def test_sliding_attention_matches_separate_conv_and_norm(projection):
    torch.manual_seed(17)
    inkling2.apply_inkling2_patches()
    attn = loop.Inkling2LoopSlidingAttention(_config(), 0).to("cuda", torch.bfloat16).requires_grad_(False)
    attn.relative_position_bias.proj.normal_(std=0.05)
    if projection != "plain":
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
            proj.linear = LoraLinear(proj.linear, "default", LoraConfig(lora_dropout=0.0), r=16, lora_alpha=32)
            with torch.no_grad():
                proj.linear.lora_B["default"].weight.normal_(std=0.04)
    inputs = [
        torch.randn(1, 35, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3 if projection == "q" else 1)
    ]
    params = [*inputs, *(p for p in attn.parameters() if p.requires_grad)]
    pos = torch.arange(35, device="cuda")[None]
    distance = pos.t() - pos
    positions = pos % 19
    mask = torch.zeros_like(distance, dtype=torch.bfloat16).masked_fill_(
        (distance < 0) | (distance > positions.t()), -torch.inf
    )
    for proj in (attn.k_proj, attn.v_proj):
        proj.sconv.document_positions = positions
    kwargs = {"position_ids": positions}
    if projection == "q":
        kwargs.update(key_hidden_states=inputs[1], value_hidden_states=inputs[2])
    with (
        attn.k_proj.sconv.register_forward_hook(lambda *_: None),
        attn.v_proj.norm.register_forward_pre_hook(lambda *_: None),
        patch.object(inkling2, "fused_static_short_conv_k4_head_norm", side_effect=AssertionError("hook bypassed")),
    ):
        ref, probs = attn(inputs[0], mask, distance, **kwargs)
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, params, grad)
    with (
        patch.object(inkling2, "_FUSED_SCONV_NORM_MIN_TOKENS", 0),
        patch.object(
            inkling2, "fused_static_short_conv_k4_head_norm", wraps=static_conv.fused_static_short_conv_k4_head_norm
        ) as fuse,
        patch.object(attn.k_proj.linear, "forward", wraps=attn.k_proj.linear.forward) as k_linear,
        patch.object(attn.q_proj.linear, "forward", wraps=attn.q_proj.linear.forward) as q_linear,
    ):
        got, weights = attn(inputs[0], mask, distance, **kwargs)
    assert k_linear.call_count == int(projection != "qkv") and q_linear.call_count == int(projection == "plain")
    assert [c.kwargs["norm_mode"] for c in fuse.call_args_list] == ["l2_clip", "rms_norm"]
    assert all(torch.equal(c.kwargs["restarts"], positions[0] == 0) for c in fuse.call_args_list)
    torch.testing.assert_close(weights, probs, rtol=0.008, atol=0.001)
    torch.testing.assert_close(got, ref, rtol=0.008, atol=0.001)
    for actual, want in zip(torch.autograd.grad(got, params, grad), expected, strict=True):
        assert (actual.float() - want.float()).norm() <= 0.01 * want.float().norm()
