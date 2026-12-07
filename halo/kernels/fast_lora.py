"""Low-precision-compute LoRA linear fast path keeping fp32 adapter masters intact.

PEFT casts the full ``[B, S, H]`` input to fp32 whenever ``lora_A``/``lora_B`` are fp32, forcing slow FP32 SIMT SGEMMs
and doubling saved activation memory. Casting only the tiny ``[r, H]`` adapter weights to ``x.dtype`` uses Tensor Cores
and ``addmm_`` epilogue fusion with zero fp32 activation copies."""

from __future__ import annotations

import functools
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.gradient_mode import run_kernel_function
from halo.kernels.inkling2_elementwise import (
    sigmoid_gate_mul_bwd_with_recompute_raw,
    sigmoid_gate_mul_fwd_raw,
    supports_fused_sigmoid_gate_mul,
)

_FAST_DTYPES = (torch.bfloat16, torch.float16)
_peft_patched = False

# Per-step parameter-version-checked cast cache: avoids 480+ redundant fp32->bf16 adapter casts across 3x loop passes
# and selective-GC recomputations while bypassing cross-step caching during CUDA Graph stream capture so live parameter
# updates from AdamW are always recorded into captured graphs.
_lora_cast_cache: dict[tuple[int, torch.dtype], tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}


def _get_cast_lora_weight(w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if w.dtype == dtype:
        return w
    if w.is_cuda and torch.cuda.is_current_stream_capturing():
        return w.to(dtype)
    key = (id(w), dtype)
    ver = w._version
    hit = _lora_cast_cache.get(key)
    if hit is not None:
        ref, cached_ver, cached_w = hit
        if ref() is w and cached_ver == ver and cached_w.device == w.device:
            return cached_w
    cast_w = w.to(dtype)
    if len(_lora_cast_cache) >= 1024:
        _lora_cast_cache.clear()
    _lora_cast_cache[key] = (weakref.ref(w), ver, cast_w)
    return cast_w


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
        a_t = _get_cast_lora_weight(lora_a_w, dtype)
        b_t = _get_cast_lora_weight(lora_b_w, dtype)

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
        dout_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dout_2d = dout_c.view(-1, dout_c.shape[-1])
        scaling = ctx.scaling

        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]

        use_epilogue_scale = scaling != 1.0 and dout_2d.is_cuda

        d_lora_b = None
        if need_db:
            if dout_2d.shape[0] <= 2048 and ctx.lora_b_dtype == torch.float32:
                d_lora_b = torch.mm(dout_2d.float().t(), h.float())
                if scaling != 1.0:
                    d_lora_b.mul_(scaling)
            elif use_epilogue_scale:
                db = torch.empty((dout_2d.shape[1], h.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                db.addmm_(dout_2d.t(), h, beta=0.0, alpha=scaling)
                d_lora_b = db if db.dtype == ctx.lora_b_dtype else db.to(ctx.lora_b_dtype)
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
            if dout_2d.shape[0] <= 2048 and ctx.lora_a_dtype == torch.float32:
                d_lora_a = torch.mm(d_h.float().t(), x_2d.float())
            else:
                da = torch.mm(d_h.t(), x_2d)
                d_lora_a = da if da.dtype == ctx.lora_a_dtype else da.to(ctx.lora_a_dtype)

        dx = None
        if need_dx:
            assert d_h is not None
            dx_2d = torch.mm(dout_2d, base_w)
            dx_2d.addmm_(d_h, a_t, beta=1.0, alpha=1.0)
            dx = dx_2d.view(ctx.orig_shape)

        return dx, None, None, d_lora_a, d_lora_b, None


class _FusedGatedOutputLoRAFunction(torch.autograd.Function):
    """Fused ``o_proj.linear(attn_output * sigmoid(gate_logits))`` dropping the persistent ``[B, S, 3072]`` ``gated``
    saved-activation buffer (-13.5 GiB across 48 calls at 49k tokens) with bit-exact single-pass backward rematerialization."""

    @staticmethod
    def forward(
        ctx,
        attn_output: torch.Tensor,
        gate_logits: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = attn_output.shape
        a_c = attn_output.contiguous()
        g_c = gate_logits.contiguous()
        gated_2d = sigmoid_gate_mul_fwd_raw(a_c, g_c).reshape(-1, orig_shape[-1])
        dtype = gated_2d.dtype
        a_t = _get_cast_lora_weight(lora_a_w, dtype)
        b_t = _get_cast_lora_weight(lora_b_w, dtype)

        out = F.linear(gated_2d, base_w, base_b)
        h = F.linear(gated_2d, a_t)
        if scaling != 0.0:
            out.addmm_(h, b_t.t(), beta=1.0, alpha=scaling)
        del gated_2d
        if ctx is not None:
            ctx.save_for_backward(a_c, g_c, h, base_w, a_t, b_t)
            ctx.orig_shape = orig_shape
            ctx.scaling = scaling
            ctx.lora_a_dtype = lora_a_w.dtype
            ctx.lora_b_dtype = lora_b_w.dtype
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_c, g_c, h, base_w, a_t, b_t = ctx.saved_tensors
        dout_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dout_2d = dout_c.view(-1, dout_c.shape[-1])
        scaling = ctx.scaling

        need_d_attn = ctx.needs_input_grad[0]
        need_d_gate = ctx.needs_input_grad[1]
        need_dgated = need_d_attn or need_d_gate
        need_da = ctx.needs_input_grad[4]
        need_db = ctx.needs_input_grad[5]

        use_epilogue_scale = scaling != 1.0 and dout_2d.is_cuda

        d_lora_b = None
        if need_db:
            if dout_2d.shape[0] <= 2048 and ctx.lora_b_dtype == torch.float32:
                d_lora_b = torch.mm(dout_2d.float().t(), h.float())
                if scaling != 1.0:
                    d_lora_b.mul_(scaling)
            elif use_epilogue_scale:
                db = torch.empty((dout_2d.shape[1], h.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                db.addmm_(dout_2d.t(), h, beta=0.0, alpha=scaling)
                d_lora_b = db if db.dtype == ctx.lora_b_dtype else db.to(ctx.lora_b_dtype)
            else:
                db = torch.mm(dout_2d.t(), h)
                if scaling != 1.0:
                    db.mul_(scaling)
                d_lora_b = db if db.dtype == ctx.lora_b_dtype else db.to(ctx.lora_b_dtype)

        d_h = None
        if need_dgated or need_da:
            if use_epilogue_scale:
                d_h = torch.empty((dout_2d.shape[0], b_t.shape[1]), device=dout_2d.device, dtype=dout_2d.dtype)
                d_h.addmm_(dout_2d, b_t, beta=0.0, alpha=scaling)
            else:
                d_h = torch.mm(dout_2d, b_t)
                if scaling != 1.0:
                    d_h.mul_(scaling)

        d_gated_view = None
        if need_dgated:
            assert d_h is not None
            d_gated_2d = torch.mm(dout_2d, base_w)
            d_gated_2d.addmm_(d_h, a_t, beta=1.0, alpha=1.0)
            d_gated_view = d_gated_2d.view(ctx.orig_shape)

        d_attn, d_gate, gated_re = sigmoid_gate_mul_bwd_with_recompute_raw(
            a_c,
            g_c,
            d_gated_view,
            need_da=need_d_attn,
            need_dg=need_d_gate,
            need_gated=need_da,
        )
        del d_gated_view

        d_lora_a = None
        if need_da:
            assert d_h is not None and gated_re is not None
            if dout_2d.shape[0] <= 2048 and ctx.lora_a_dtype == torch.float32:
                d_lora_a = torch.mm(d_h.float().t(), gated_re.reshape(-1, ctx.orig_shape[-1]).float())
            else:
                da = torch.mm(d_h.t(), gated_re.reshape(-1, ctx.orig_shape[-1]))
                d_lora_a = da if da.dtype == ctx.lora_a_dtype else da.to(ctx.lora_a_dtype)
        del gated_re

        return d_attn, d_gate, None, None, d_lora_a, d_lora_b, None


def try_fused_gated_output_lora(
    module: nn.Module, attn_output: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor | None:
    """Execute ``module(attn_output * sigmoid(gate_logits))`` without saving ``gated`` when ``module`` is an eligible
    frozen-base PEFT ``lora.Linear``; return ``None`` otherwise so caller falls back seamlessly."""
    if _has_hooks(module) or not supports_fused_sigmoid_gate_mul(attn_output, gate_logits):
        return None
    if attn_output.dtype != gate_logits.dtype or attn_output.dtype not in _FAST_DTYPES:
        return None
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415
    except Exception:
        return None
    if not isinstance(module, LoraLinear):
        return None
    ok, active = _can_use_fast_lora(module, attn_output, None, {})
    if not ok or active is None:
        return None
    base = module.base_layer
    lora_a = module.lora_A[active]
    lora_b = module.lora_B[active]
    scaling = float(module.scaling[active])
    return run_kernel_function(
        _FusedGatedOutputLoRAFunction,
        attn_output,
        gate_logits,
        base.weight,
        base.bias,
        lora_a.weight,
        lora_b.weight,
        scaling,
    )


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
                return run_kernel_function(
                    _FastFrozenBaseLoRAFunction,
                    x,
                    base.weight,
                    base.bias,
                    lora_a.weight,
                    lora_b.weight,
                    scaling,
                )
        return orig_forward(self, x, *args, **kwargs)

    fast_forward._halo_fast_lora = True
    if patch_fn is None:
        return
    patch_fn(LoraLinear, fast_forward)
    _peft_patched = True
