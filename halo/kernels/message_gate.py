"""Fuse the unweighted RMSNorm pair and fp32 blend around Inkling's message gate linears."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from halo.env import env_flag
from halo.kernels.gradient_mode import run_kernel_function

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLEND_BLOCK = 1024


def _row_stride(tensor: torch.Tensor) -> int:
    return tensor.stride(-2) if tensor.ndim > 1 else tensor.shape[-1]


def _is_row_strided(tensor: torch.Tensor) -> bool:
    if tensor.stride(-1) != 1:
        return False
    stride = _row_stride(tensor)
    for size, actual_stride in zip(reversed(tensor.shape[:-1]), reversed(tensor.stride()[:-1]), strict=True):
        if size != 1 and actual_stride != stride:
            return False
        stride *= size
    return True


def supports_fused_message_gate(hidden: torch.Tensor, message: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Return whether the inputs admit the fused unweighted gate path."""
    return (
        env_flag("HALO_FUSED_MESSAGE_GATE", True)
        and not torch.compiler.is_compiling()
        and hidden.is_cuda
        and hidden.device == message.device
        and hidden.shape == message.shape
        and hidden.numel() > 0
        and hidden.ndim > 0
        and all(t.dtype in _FLOAT_DTYPES and _is_row_strided(t) for t in (hidden, message))
        and out_dtype in _FLOAT_DTYPES
    )


@triton.jit
def _rms_forward(src, dst, inv_ptr, row, cols, stride, D: tl.constexpr, EPS: tl.constexpr):
    x = tl.load(src + row * stride + cols, cols < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    if inv_ptr is not None:
        tl.store(inv_ptr + row, inv)
    tl.store(dst + row * (2 * D) + cols, x * inv, cols < D)


@triton.jit(do_not_specialize=["hs", "ms"], do_not_specialize_on_alignment=["h", "m"])
def _dual_rms_forward(h, m, y, inv_h, inv_m, hs, ms, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    _rms_forward(h, y, inv_h, row, cols, hs, D, EPS)
    _rms_forward(m, y + D, inv_m, row, cols, ms, D, EPS)


@triton.jit
def _rms_backward(src, dy, dx, inv_ptr, row, cols, stride, D: tl.constexpr):
    x = tl.load(src + row * stride + cols, cols < D, 0).to(tl.float32)
    grad = tl.load(dy + row * (2 * D) + cols, cols < D, 0).to(tl.float32)
    inv = tl.load(inv_ptr + row)
    norm = x * inv
    correction = tl.sum(grad * norm, 0) / D
    tl.store(dx + row * D + cols, inv * (grad - norm * correction), cols < D)


@triton.jit(do_not_specialize=["hs", "ms"], do_not_specialize_on_alignment=["h", "m", "dy"])
def _dual_rms_backward(h, m, dy, dh, dm, inv_h, inv_m, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    _rms_backward(h, dy, dh, inv_h, row, cols, hs, D)
    _rms_backward(m, dy + D, dm, inv_m, row, cols, ms, D)


@triton.jit(do_not_specialize=["n", "hs", "ms"], do_not_specialize_on_alignment=["h", "m", "fg", "mg"])
def _blend_forward(h, m, fg, mg, y, n, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // D, i % D
    x = tl.load(h + row * hs + col, i < n, 0).to(tl.float32)
    msg = tl.load(m + row * ms + col, i < n, 0).to(tl.float32)
    f = libdevice.tanh(tl.load(fg + i, i < n, 0).to(tl.float32))
    g = libdevice.tanh(tl.load(mg + i, i < n, 0).to(tl.float32))
    tl.store(y + i, (1.0 - f) * x + g * msg, i < n)


@triton.jit(do_not_specialize=["n", "hs", "ms"], do_not_specialize_on_alignment=["h", "m", "fg", "mg", "dy"])
def _blend_backward(h, m, fg, mg, dy, dh, dm, dfg, dmg, n, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // D, i % D
    x = tl.load(h + row * hs + col, i < n, 0).to(tl.float32)
    msg = tl.load(m + row * ms + col, i < n, 0).to(tl.float32)
    f = libdevice.tanh(tl.load(fg + i, i < n, 0).to(tl.float32))
    g = libdevice.tanh(tl.load(mg + i, i < n, 0).to(tl.float32))
    grad = tl.load(dy + i, i < n, 0).to(tl.float32)
    tl.store(dh + i, grad * (1.0 - f), i < n)
    tl.store(dm + i, grad * g, i < n)
    tl.store(dfg + i, (-grad * x) * (1.0 - f * f), i < n)
    tl.store(dmg + i, (grad * msg) * (1.0 - g * g), i < n)


class _DualRmsNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, out_dtype):
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        out = torch.empty((*hidden.shape[:-1], 2 * width), device=hidden.device, dtype=out_dtype)
        inv_h = inv_m = None
        if ctx is not None:
            inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty_like(inv_h)
        _dual_rms_forward[(rows,)](
            hidden,
            message,
            out,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            eps,
            triton.next_power_of_2(width),
        )
        if ctx is not None:
            ctx.save_for_backward(hidden, message, inv_h, inv_m)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden, message, inv_h, inv_m = ctx.saved_tensors
        width = hidden.shape[-1]
        dh, dm = (torch.empty_like(t, memory_format=torch.contiguous_format) for t in (hidden, message))
        _dual_rms_backward[(inv_h.numel(),)](
            hidden,
            message,
            grad.contiguous(),
            dh,
            dm,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
        return dh, dm, None, None


class _TanhMessageBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget_logits, message_logits):
        out = torch.empty_like(hidden, dtype=torch.float32, memory_format=torch.contiguous_format)
        n = out.numel()
        _blend_forward[(triton.cdiv(n, _BLEND_BLOCK),)](
            hidden,
            message,
            forget_logits,
            message_logits,
            out,
            n,
            _row_stride(hidden),
            _row_stride(message),
            hidden.shape[-1],
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        if ctx is not None:
            ctx.save_for_backward(hidden, message, forget_logits, message_logits)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inputs = ctx.saved_tensors
        grads = tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in inputs)
        n = grad.numel()
        _blend_backward[(triton.cdiv(n, _BLEND_BLOCK),)](
            *inputs,
            grad.contiguous(),
            *grads,
            n,
            _row_stride(inputs[0]),
            _row_stride(inputs[1]),
            inputs[0].shape[-1],
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        return grads


def fused_dual_rms_norm_cat(
    hidden: torch.Tensor, message: torch.Tensor, eps: float | None, out_dtype: torch.dtype
) -> torch.Tensor:
    """Concatenate two unweighted fp32 RMSNorms, casting the result to ``out_dtype``."""
    if supports_fused_message_gate(hidden, message, out_dtype):
        resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
        return run_kernel_function(_DualRmsNormCat, hidden, message, resolved_eps, out_dtype)
    norm_h = F.rms_norm(hidden.float(), (hidden.shape[-1],), None, eps)
    norm_m = F.rms_norm(message.float(), (message.shape[-1],), None, eps)
    return torch.cat((norm_h, norm_m), dim=-1).to(out_dtype)


def fused_tanh_message_blend(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    """Blend the two inputs in fp32 with the tanh-activated logits."""
    if supports_fused_message_gate(hidden, message, torch.float32) and all(
        t.shape == hidden.shape and t.device == hidden.device and t.dtype in _FLOAT_DTYPES and t.is_contiguous()
        for t in (forget_logits, message_logits)
    ):
        return run_kernel_function(_TanhMessageBlend, hidden, message, forget_logits, message_logits)
    return (1 - forget_logits.float().tanh()) * hidden.float() + message_logits.float().tanh() * message.float()


def warm_message_gate_kernels(
    device: torch.device, width: int, eps: float | None, dtype: torch.dtype, weight_dtype: torch.dtype
) -> None:
    """Warm the gate around the run-dtype and fp32 residuals and projection logits. Rank-local."""
    if dtype not in _FLOAT_DTYPES or weight_dtype not in _FLOAT_DTYPES:
        return
    with torch.enable_grad():
        for hidden_dtype in dict.fromkeys((dtype, torch.float32)):
            for message_dtype in dict.fromkeys((torch.float32, dtype)):
                hidden = torch.zeros(2, width, device=device, dtype=hidden_dtype, requires_grad=True)
                message = torch.zeros(2, width, device=device, dtype=message_dtype, requires_grad=True)
                if not supports_fused_message_gate(hidden, message, weight_dtype):
                    return
                fused_dual_rms_norm_cat(hidden, message, eps, weight_dtype).sum().backward()
                with torch.no_grad():
                    fused_dual_rms_norm_cat(hidden, message, eps, weight_dtype)
                for logits_dtype in dict.fromkeys((dtype, torch.float32)):
                    fg, mg = (
                        torch.zeros(2, width, device=device, dtype=logits_dtype, requires_grad=True) for _ in range(2)
                    )
                    fused_tanh_message_blend(hidden, message, fg, mg).sum().backward()
