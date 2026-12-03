"""Compare checkpoint pass one and replay to the grad-enabled Inkling kernel on identical inputs."""

import os
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
import torch
import triton.language as tl
from torch.autograd import forward_ad
from torch.utils.checkpoint import checkpoint
from triton.runtime.interpreter import TensorHandle

from halo.kernels import attention_sink_scale, block_residual, dynamic_conv, message_gate
from tests.common.fake_cuda import CudaLike
from tests.common.repo import REPO_ROOT

_CASES = (
    (
        block_residual._BlockAttentionResidual,
        block_residual.fused_block_attention_residual,
        ((3, 2, 16), (3, 16), (2, 16)),
    ),
    (dynamic_conv._DynamicShortConv, dynamic_conv.fused_dynamic_short_conv, ((1, 5, 16), (1, 5, 16, 3))),
    (
        dynamic_conv._DecomposedDynamicShortConv,
        dynamic_conv.fused_decomposed_dynamic_short_conv,
        ((1, 5, 16), (3, 16), (1, 5, 2, 3)),
    ),
    (
        message_gate._DualRmsNormCat,
        partial(message_gate.fused_dual_rms_norm_cat, eps=1e-6, out_dtype=torch.bfloat16),
        ((3, 2304),) * 2,
    ),
    (message_gate._TanhMessageBlend, message_gate.fused_tanh_message_blend, ((3, 16),) * 4),
    (
        attention_sink_scale._AttentionSinkScaleTranspose,
        attention_sink_scale.fused_attention_sink_scale_transpose,
        ((1, 2, 3, 8), (1, 2, 3), (2,)),
    ),
)


def _cpu_tanh(x):
    # The interpreter cannot call libdevice. Both sides use the same fp32 tanh.
    return tl.tensor(TensorHandle(np.tanh(x.handle.data), tl.float32), x.type)


def _check_replay(function, op, shapes, device):
    gen = torch.Generator(device=device).manual_seed(31)
    inputs = [torch.randn(shape, generator=gen, device=device) for shape in shapes]
    if device == "cpu":
        inputs = [x.as_subclass(CudaLike) for x in inputs]
    for x in inputs:
        x.requires_grad_()
    expected = op(*inputs)
    dy = torch.randn(expected.shape, generator=gen, dtype=expected.dtype, device=device)
    expected_grads = torch.autograd.grad(expected, inputs, dy)

    with patch.object(function, "apply", wraps=function.apply) as apply:
        actual = checkpoint(op, *inputs, use_reentrant=True)
        apply.assert_not_called()
        # Enter backward outside the CPU subclass's torch-function dispatch guard.
        actual.as_subclass(torch.Tensor).backward(dy)
        assert apply.call_count == 1, function.__name__

    for got, ref in zip([actual, *(x.grad for x in inputs)], [expected, *expected_grads], strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape
        assert torch.equal(got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))


def check_checkpoint_replay(device):
    kernel = message_gate._dual_rms_forward
    with ExitStack() as stack:
        if device == "cpu":
            stack.enter_context(patch.object(message_gate.libdevice, "tanh", _cpu_tanh))
        launch = stack.enter_context(patch.object(kernel, "run", wraps=kernel.run))
        for function, op, shapes in _CASES:
            _check_replay(function, op, shapes, device)
    inverse_buffers = [tuple(t is not None for t in call.args[3:5]) for call in launch.call_args_list]
    assert inverse_buffers == [(True, True), (False, False), (True, True)]


def test_checkpoint_skips_only_the_first_apply():
    # Triton selects the interpreter when it decorates its own language functions at import.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.cpu.kernels.test_inkling2_checkpoint import check_checkpoint_replay; check_checkpoint_replay('cpu')",
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        cwd=REPO_ROOT,
        check=True,
    )


def test_no_grad_preserves_forward_ad_dispatch():
    blocks, partial, queries = torch.empty(0, 2, 16), torch.empty(0, 16), torch.ones(2, 16)
    with torch.no_grad(), forward_ad.dual_level(), pytest.raises(NotImplementedError, match="jvp"):
        dual = forward_ad.make_dual(queries, torch.ones_like(queries))
        block_residual.fused_block_attention_residual(blocks, partial, dual)
    with torch.no_grad(), pytest.raises(RuntimeError, match="setup_context"):
        torch.vmap(lambda q: block_residual.fused_block_attention_residual(blocks, partial, q))(queries.unsqueeze(0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
