"""Low-precision-compute LoRA linear fast path keeping fp32 adapter masters intact.

PEFT casts the full ``[B, S, H]`` input to fp32 whenever ``lora_A``/``lora_B`` are fp32, forcing slow FP32 SIMT SGEMMs
and doubling saved activation memory. Casting only the tiny ``[r, H]`` adapter weights to ``x.dtype`` uses Tensor Cores
and ``addmm_`` epilogue fusion with zero fp32 activation copies."""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_FAST_DTYPES = (torch.bfloat16, torch.float16)
_peft_patched = False


def fast_lora_enabled() -> bool:
    """Whether BF16/FP16-compute frozen-base LoRA linear fusion is enabled (default on)."""
    return env_flag("HALO_FAST_LORA", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


class _FastFrozenBaseLoRAFunction(torch.autograd.Function):
    """``F.linear(x, base_w, base_b) + scaling * F.linear(F.linear(x, A), B)`` in ``x.dtype`` with fp32 A/B masters."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        a_t = lora_a_w if lora_a_w.dtype == dtype else lora_a_w.to(dtype)
        b_t = lora_b_w if lora_b_w.dtype == dtype else lora_b_w.to(dtype)

        out = F.linear(x_2d, base_w, base_b)
        h = F.linear(x_2d, a_t)
        if scaling != 0.0:
            out.addmm_(h, b_t.t(), beta=1.0, alpha=scaling)
        if ctx is not None:
            ctx.save_for_backward(x_2d, h, base_w, a_t, b_t)
            ctx.orig_shape = orig_shape
            ctx.scaling = scaling
            ctx.lora_a_dtype = lora_a_w.dtype
            ctx.lora_b_dtype = lora_b_w.dtype
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_w, a_t, b_t = ctx.saved_tensors
        dout_2d = grad_out.reshape(-1, grad_out.shape[-1])
        scaling = ctx.scaling

        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]

        use_epilogue_scale = scaling != 1.0 and dout_2d.is_cuda

        d_lora_b = None
        if need_db:
            if use_epilogue_scale:
                db = torch.empty((dout_2d.shape[1], h.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                db.addmm_(dout_2d.t(), h, beta=0.0, alpha=scaling)
            else:
                db = torch.mm(dout_2d.t(), h)
                if scaling != 1.0:
                    db.mul_(scaling)
            d_lora_b = db if db.dtype == ctx.lora_b_dtype else db.to(ctx.lora_b_dtype)

        d_h = None
        if need_dx or need_da:
            if use_epilogue_scale:
                d_h = torch.empty((dout_2d.shape[0], b_t.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                d_h.addmm_(dout_2d, b_t, beta=0.0, alpha=scaling)
            else:
                d_h = torch.mm(dout_2d, b_t)
                if scaling != 1.0:
                    d_h.mul_(scaling)

        d_lora_a = None
        if need_da:
            assert d_h is not None
            da = torch.mm(d_h.t(), x_2d)
            d_lora_a = da if da.dtype == ctx.lora_a_dtype else da.to(ctx.lora_a_dtype)

        dx = None
        if need_dx:
            assert d_h is not None
            dx_2d = torch.mm(dout_2d, base_w)
            dx_2d.addmm_(d_h, a_t, beta=1.0, alpha=1.0)
            dx = dx_2d.view(ctx.orig_shape)

        return dx, None, None, d_lora_a, d_lora_b, None


def _can_use_fast_lora(module, x: torch.Tensor, adapter_names: Any, variant_kwargs: dict) -> tuple[bool, str | None]:
    if (
        not fast_lora_enabled()
        or not x.is_cuda
        or x.dtype not in _FAST_DTYPES
        or torch.compiler.is_compiling()
        or module.disable_adapters
        or module.merged
        or adapter_names is not None
        or variant_kwargs
        or len(module.active_adapters) != 1
    ):
        return False, None
    active = module.active_adapters[0]
    if active not in module.lora_A or active in module.lora_variant:
        return False, None
    if getattr(module, "use_dora", {}).get(active, False):
        return False, None
    base = module.base_layer
    lora_a = module.lora_A[active]
    lora_b = module.lora_B[active]
    dropout = module.lora_dropout[active]
    if not (isinstance(dropout, nn.Identity) or getattr(dropout, "p", 1.0) == 0.0):
        return False, None
    if (
        type(base) is not nn.Linear
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or base.weight.requires_grad
        or (base.bias is not None and base.bias.requires_grad)
        or base.weight.dtype != x.dtype
        or lora_a.bias is not None
        or lora_b.bias is not None
        or _has_hooks(base)
        or _has_hooks(lora_a)
        or _has_hooks(lora_b)
    ):
        return False, None
    return True, active


def apply_fast_lora_patch(patch_fn: Any = None) -> None:
    """Patch PEFT ``lora.Linear.forward`` once so frozen-base bf16/fp16 LoRA runs Tensor Core GEMMs without fp32
    input casts."""
    global _peft_patched
    if _peft_patched:
        return
    try:
        from peft.tuners.lora.layer import VARIANT_KWARG_KEYS  # noqa: PLC0415
        from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415
    except Exception:
        return
    if getattr(LoraLinear.forward, "_halo_fast_lora", False):
        _peft_patched = True
        return
    orig_forward = LoraLinear.forward

    @functools.wraps(orig_forward)
    def fast_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not args:
            adapter_names = kwargs.get("adapter_names")
            variant_kwargs = {k: kwargs[k] for k in VARIANT_KWARG_KEYS if k in kwargs and kwargs[k] is not None}
            ok, active = _can_use_fast_lora(self, x, adapter_names, variant_kwargs)
            if ok and active is not None and len(kwargs) == (1 if "adapter_names" in kwargs else 0):
                base = self.base_layer
                lora_a = self.lora_A[active]
                lora_b = self.lora_B[active]
                scaling = float(self.scaling[active])
                if not torch.is_grad_enabled():
                    x_2d = x.reshape(-1, x.shape[-1])
                    a_t = lora_a.weight if lora_a.weight.dtype == x.dtype else lora_a.weight.to(x.dtype)
                    b_t = lora_b.weight if lora_b.weight.dtype == x.dtype else lora_b.weight.to(x.dtype)
                    out = F.linear(x_2d, base.weight, base.bias)
                    if scaling != 0.0:
                        out.addmm_(F.linear(x_2d, a_t), b_t.t(), beta=1.0, alpha=scaling)
                    return out.view(*x.shape[:-1], base.weight.shape[0])
                return _FastFrozenBaseLoRAFunction.apply(
                    x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling
                )
        return orig_forward(self, x, *args, **kwargs)

    fast_forward._halo_fast_lora = True
    if patch_fn is None:
        return
    patch_fn(LoraLinear, fast_forward)
    _peft_patched = True
