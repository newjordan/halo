"""Fuse the unweighted RMSNorm pair and fp32 blend around Inkling's message gate linears."""

from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from halo.env import env_flag
from halo.kernels import sm90_res_mg_cuda
from halo.kernels.gradient_mode import run_kernel_function

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GRAD_TILE = 256
_BLEND_BLOCK = 1024
_MAX_PACKED_UP_CACHE = 256
_RANK64_V2_RANK = 64
_SPLIT_LO_WIDTH = 2048
_SPLIT_MAX_WIDTH = 4096
# Cache of packed [fg_w; mg_w] and [fg_b; mg_b] in up_dtype keyed by (id(fg_w), id(mg_w), up_dtype, device).
# Eliminates 768 redundant fp32->bf16 weight/bias casts + 288 GEMM launches + 96 add kernels per Inkling-2-Mini step.
_packed_up_cache: dict[
    tuple[int, int, torch.dtype, torch.device],
    tuple[
        weakref.ref[torch.Tensor],
        weakref.ref[torch.Tensor],
        weakref.ref[torch.Tensor] | None,
        weakref.ref[torch.Tensor] | None,
        tuple[int, int, int, int],
        torch.Tensor,
        torch.Tensor | None,
    ],
] = {}
# Cache of contiguous transposed down-projection halves for the rank-64 fused V2 forward path.
_packed_mg_v2_cache: dict[
    tuple[int, torch.dtype, torch.device],
    tuple[weakref.ref[torch.Tensor], int, tuple[torch.Tensor, torch.Tensor]],
] = {}
# Cache of stacked 3-way (q/k/v) message-gate weights for sliding and full loop layers.
_packed_qkv_mg_cache: dict[
    tuple[int, int, int, int, int, int, int, int, int, torch.device],
    tuple[
        tuple[weakref.ref[torch.Tensor], ...],
        tuple[int, ...],
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
        ],
    ],
] = {}


def _get_packed_up_proj(
    fg_weight: torch.Tensor,
    fg_bias: torch.Tensor | None,
    mg_weight: torch.Tensor,
    mg_bias: torch.Tensor | None,
    up_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return version-checked packed ``[2*H, r]`` weight and optional ``[2*H]`` bias in ``up_dtype``."""
    key = (id(fg_weight), id(mg_weight), up_dtype, fg_weight.device)
    versions = (
        fg_weight._version,
        mg_weight._version,
        fg_bias._version if fg_bias is not None else -1,
        mg_bias._version if mg_bias is not None else -1,
    )
    entry = _packed_up_cache.get(key)
    if entry is not None:
        r_fw, r_mw, r_fb, r_mb, cached_ver, packed_w, packed_b = entry
        if (
            r_fw() is fg_weight
            and r_mw() is mg_weight
            and (r_fb is None if fg_bias is None else (r_fb is not None and r_fb() is fg_bias))
            and (r_mb is None if mg_bias is None else (r_mb is not None and r_mb() is mg_bias))
            and cached_ver == versions
        ):
            return packed_w, packed_b

    fg_w_u = fg_weight if fg_weight.dtype == up_dtype else fg_weight.to(up_dtype)
    mg_w_u = mg_weight if mg_weight.dtype == up_dtype else mg_weight.to(up_dtype)
    packed_w = torch.cat((fg_w_u, mg_w_u), dim=0).contiguous()
    if fg_bias is None and mg_bias is None:
        packed_b = None
    else:
        width = fg_weight.shape[0]
        fg_b_u = (
            torch.zeros(width, device=fg_weight.device, dtype=up_dtype)
            if fg_bias is None
            else (fg_bias if fg_bias.dtype == up_dtype else fg_bias.to(up_dtype))
        )
        mg_b_u = (
            torch.zeros(width, device=mg_weight.device, dtype=up_dtype)
            if mg_bias is None
            else (mg_bias if mg_bias.dtype == up_dtype else mg_bias.to(up_dtype))
        )
        packed_b = torch.cat((fg_b_u, mg_b_u), dim=0).contiguous()

    if not (fg_weight.is_cuda and torch.cuda.is_current_stream_capturing()):
        if len(_packed_up_cache) >= _MAX_PACKED_UP_CACHE:
            _packed_up_cache.clear()
        _packed_up_cache[key] = (
            weakref.ref(fg_weight),
            weakref.ref(mg_weight),
            weakref.ref(fg_bias) if fg_bias is not None else None,
            weakref.ref(mg_bias) if mg_bias is not None else None,
            versions,
            packed_w,
            packed_b,
        )
    return packed_w, packed_b


def _get_packed_mg_v2_down_weights(
    down_weight: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return version-checked contiguous ``([H, R], [H, R])`` transposed down-projection halves in ``dtype``."""
    key = (id(down_weight), dtype, down_weight.device)
    ver = down_weight._version
    entry = _packed_mg_v2_cache.get(key)
    if entry is not None:
        r_dw, cached_ver, tensors = entry
        if r_dw() is down_weight and cached_ver == ver:
            return tensors

    width = down_weight.shape[1] // 2
    dw_c = down_weight if down_weight.dtype == dtype else down_weight.to(dtype)
    down_wh_t = dw_c[:, :width].T.contiguous()
    down_wm_t = dw_c[:, width:].T.contiguous()
    tensors = (down_wh_t, down_wm_t)

    if not (down_weight.is_cuda and torch.cuda.is_current_stream_capturing()):
        if len(_packed_mg_v2_cache) >= _MAX_PACKED_UP_CACHE:
            _packed_mg_v2_cache.clear()
        _packed_mg_v2_cache[key] = (weakref.ref(down_weight), ver, tensors)
    return tensors


def _get_packed_qkv_mg_weights(
    down_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    down_biases: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    fg_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    fg_biases: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    mg_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mg_biases: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
):
    """Return version-checked stacked bf16 weights/biases for the 3-way q/k/v message gate."""
    device = down_weights[0].device
    key = (
        id(down_weights[0]),
        id(down_weights[1]),
        id(down_weights[2]),
        id(fg_weights[0]),
        id(fg_weights[1]),
        id(fg_weights[2]),
        id(mg_weights[0]),
        id(mg_weights[1]),
        id(mg_weights[2]),
        device,
    )
    all_opt = (*down_weights, *fg_weights, *mg_weights, *down_biases, *fg_biases, *mg_biases)
    versions = tuple(-1 if t is None else t._version for t in all_opt)
    entry = _packed_qkv_mg_cache.get(key)
    if entry is not None:
        refs, cached_ver, packed = entry
        if cached_ver == versions and all(
            (r is None if t is None else (r is not None and r() is t)) for r, t in zip(refs, all_opt, strict=True)
        ):
            return packed

    width = down_weights[0].shape[1] // 2
    rank = down_weights[0].shape[0]
    dw_bf = tuple(w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16) for w in down_weights)
    wh_stack = torch.stack([w[:, :width].T for w in dw_bf])
    wm_t_stack = torch.stack([w[:, width:].T for w in dw_bf])
    dw_stack = torch.stack(dw_bf)

    if all(b is None for b in down_biases):
        db_stack = None
    else:
        db_stack = torch.stack(
            [
                torch.zeros(rank, device=device, dtype=torch.bfloat16)
                if b is None
                else (b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)).contiguous()
                for b in down_biases
            ],
            dim=0,
        ).contiguous()

    up_w_list = []
    up_b_list = []
    has_up_b = any(b is not None for b in (*fg_biases, *mg_biases))
    for fw, fb, mw, mb in zip(fg_weights, fg_biases, mg_weights, mg_biases, strict=True):
        pw, pb = _get_packed_up_proj(fw, fb, mw, mb, torch.bfloat16)
        up_w_list.append(pw)
        if has_up_b:
            up_b_list.append(torch.zeros(2 * width, device=device, dtype=torch.bfloat16) if pb is None else pb)
    up_w_stack = torch.stack(up_w_list, dim=0).contiguous()  # [3, 2*H, R]
    up_w_t_stack = up_w_stack.transpose(1, 2).contiguous()  # [3, R, 2*H]
    up_b_stack = torch.stack(up_b_list, dim=0).contiguous() if has_up_b else None

    packed = (wh_stack, wm_t_stack, dw_stack, db_stack, up_w_stack, up_w_t_stack, up_b_stack)
    if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        if len(_packed_qkv_mg_cache) >= _MAX_PACKED_UP_CACHE:
            _packed_qkv_mg_cache.clear()
        refs = tuple(None if t is None else weakref.ref(t) for t in all_opt)
        _packed_qkv_mg_cache[key] = (refs, versions, packed)
    return packed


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
def _fast_tanh(x):
    """Single-instruction hardware MUFU.TANH approximation (<1e-6 fp32 max error, ~1.9x faster on SM100)."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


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
def _rms_backward(src, dy, dx, inv_ptr, row, cols, stride, D: tl.constexpr, ACCUMULATE: tl.constexpr):
    x = tl.load(src + row * stride + cols, cols < D, 0).to(tl.float32)
    grad = tl.load(dy + row * (2 * D) + cols, cols < D, 0).to(tl.float32)
    inv = tl.load(inv_ptr + row)
    norm = x * inv
    correction = tl.sum(grad * norm, 0) / D
    val = inv * (grad - norm * correction)
    if ACCUMULATE:
        val = val + tl.load(dx + row * D + cols, cols < D, 0).to(tl.float32)
    tl.store(dx + row * D + cols, val, cols < D)


@triton.jit(do_not_specialize=["hs", "ms"], do_not_specialize_on_alignment=["h", "m", "dy"])
def _dual_rms_backward(
    h, m, dy, dh, dm, inv_h, inv_m, hs, ms, D: tl.constexpr, BLOCK: tl.constexpr, ACCUMULATE: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    _rms_backward(h, dy, dh, inv_h, row, cols, hs, D, ACCUMULATE)
    _rms_backward(m, dy + D, dm, inv_m, row, cols, ms, D, ACCUMULATE)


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
            False,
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


class _FusedRank64MessageGate(torch.autograd.Function):
    """Fused frozen-weight Inkling-2-Mini message gate saving only rank-``r`` ``gate_hidden`` instead of full-width
    ``gate_input``, ``forget_logits`` and ``message_logits`` (144x smaller saved gate activations), and fusing the
    two rank-64 up-projections into one Tensor Core GEMM in ``down_weight.dtype``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
        fg_weight: torch.Tensor,
        fg_bias: torch.Tensor | None,
        mg_weight: torch.Tensor,
        mg_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        down_dtype = down_weight.dtype
        gate_input = torch.empty((*hidden.shape[:-1], 2 * width), device=hidden.device, dtype=down_dtype)
        inv_h = inv_m = None
        if ctx is not None:
            inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty_like(inv_h)
        _dual_rms_forward[(rows,)](
            hidden,
            message,
            gate_input,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            eps,
            triton.next_power_of_2(width),
        )
        gate_hidden = F.linear(gate_input, down_weight, down_bias)
        del gate_input
        # Run tiny rank-64 up-projections in down_dtype (Tensor Cores) directly to contiguous buffers (no cat/copy).
        up_dtype = down_dtype if down_dtype in (torch.bfloat16, torch.float16) else fg_weight.dtype
        gh_up = gate_hidden if gate_hidden.dtype == up_dtype else gate_hidden.to(up_dtype)
        fg_w_u = fg_weight if fg_weight.dtype == up_dtype else fg_weight.to(up_dtype)
        mg_w_u = mg_weight if mg_weight.dtype == up_dtype else mg_weight.to(up_dtype)
        fg_b_u = None if fg_bias is None else (fg_bias if fg_bias.dtype == up_dtype else fg_bias.to(up_dtype))
        mg_b_u = None if mg_bias is None else (mg_bias if mg_bias.dtype == up_dtype else mg_bias.to(up_dtype))
        fg_logits = F.linear(gh_up, fg_w_u, fg_b_u)
        mg_logits = F.linear(gh_up, mg_w_u, mg_b_u)

        out = torch.empty_like(hidden, dtype=torch.float32, memory_format=torch.contiguous_format)
        n = out.numel()
        _blend_forward[(triton.cdiv(n, _BLEND_BLOCK),)](
            hidden,
            message,
            fg_logits,
            mg_logits,
            out,
            n,
            _row_stride(hidden),
            _row_stride(message),
            width,
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        del fg_logits, mg_logits
        if ctx is not None:
            ctx.save_for_backward(
                hidden,
                message,
                inv_h,
                inv_m,
                gh_up,
                down_weight,
                fg_weight,
                fg_bias,
                mg_weight,
                mg_bias,
            )
            ctx.down_dtype = down_dtype
            ctx.up_dtype = up_dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        (
            hidden,
            message,
            inv_h,
            inv_m,
            gh_up,
            down_weight,
            fg_weight,
            fg_bias,
            mg_weight,
            mg_bias,
        ) = ctx.saved_tensors
        width = hidden.shape[-1]
        up_dtype = ctx.up_dtype
        fg_w_u = fg_weight if fg_weight.dtype == up_dtype else fg_weight.to(up_dtype)
        mg_w_u = mg_weight if mg_weight.dtype == up_dtype else mg_weight.to(up_dtype)
        fg_b_u = None if fg_bias is None else (fg_bias if fg_bias.dtype == up_dtype else fg_bias.to(up_dtype))
        mg_b_u = None if mg_bias is None else (mg_bias if mg_bias.dtype == up_dtype else mg_bias.to(up_dtype))
        fg_logits = F.linear(gh_up, fg_w_u, fg_b_u)
        mg_logits = F.linear(gh_up, mg_w_u, mg_b_u)

        dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
        dm = torch.empty_like(message, memory_format=torch.contiguous_format)
        dfg = torch.empty_like(fg_logits, memory_format=torch.contiguous_format)
        dmg = torch.empty_like(mg_logits, memory_format=torch.contiguous_format)
        n = grad.numel()
        _blend_backward[(triton.cdiv(n, _BLEND_BLOCK),)](
            hidden,
            message,
            fg_logits,
            mg_logits,
            grad.contiguous(),
            dh,
            dm,
            dfg,
            dmg,
            n,
            _row_stride(hidden),
            _row_stride(message),
            width,
            _BLEND_BLOCK,
            enable_fp_fusion=False,
        )
        del fg_logits, mg_logits

        d_gate_hidden = (dfg @ fg_w_u) + (dmg @ mg_w_u)
        del dfg, dmg, fg_w_u, mg_w_u
        d_gate_input = d_gate_hidden.to(ctx.down_dtype) @ down_weight
        del d_gate_hidden

        _dual_rms_backward[(inv_h.numel(),)](
            hidden,
            message,
            d_gate_input.contiguous(),
            dh,
            dm,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            triton.next_power_of_2(width),
            True,
            enable_fp_fusion=False,
        )
        del d_gate_input
        return dh, dm, None, None, None, None, None, None, None


def fused_rank64_message_gate(
    hidden: torch.Tensor,
    message: torch.Tensor,
    eps: float | None,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None,
    fg_weight: torch.Tensor,
    fg_bias: torch.Tensor | None,
    mg_weight: torch.Tensor,
    mg_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Memory-frugal fused message gate for frozen plain-Linear projections (saves rank-``r`` hidden only)."""
    resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
    return run_kernel_function(
        _FusedRank64MessageGate,
        hidden,
        message,
        resolved_eps,
        down_weight,
        down_bias,
        fg_weight,
        fg_bias,
        mg_weight,
        mg_bias,
    )


@triton.jit
def _blend_rms_cast_forward(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    out_ptr,
    rstd_ptr,
    hidden_stride,
    message_stride,
    width,
    norm_eps,
    BLOCK: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    fg_mg_base = row * (2 * width)
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + row * message_stride + cols, mask=mask, other=0.0).to(tl.float32)
    fg = tl.load(fg_mg_ptr + fg_mg_base + cols, mask=mask, other=0.0).to(tl.float32)
    mg = tl.load(fg_mg_ptr + fg_mg_base + width + cols, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    ft = _fast_tanh(fg)
    mt = _fast_tanh(mg)
    z = (1.0 - ft) * h + mt * m
    rstd = tl.rsqrt(tl.sum(z * z, axis=0) / width + norm_eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * width + cols, (z * rstd * nw).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _blend_rms_cast_backward(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    rstd_ptr,
    grad_ptr,
    dh_ptr,
    dm_ptr,
    dfg_dmg_ptr,
    hidden_stride,
    message_stride,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    fg_mg_base = row * (2 * width)
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + row * message_stride + cols, mask=mask, other=0.0).to(tl.float32)
    fg = tl.load(fg_mg_ptr + fg_mg_base + cols, mask=mask, other=0.0).to(tl.float32)
    mg = tl.load(fg_mg_ptr + fg_mg_base + width + cols, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(grad_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    ft = _fast_tanh(fg)
    mt = _fast_tanh(mg)
    one_m_ft = 1.0 - ft
    z = one_m_ft * h + mt * m
    dyw = dy * nw
    c = tl.sum(dyw * z, axis=0) * (rstd * rstd / width)
    dz = (dyw - z * c) * rstd

    tl.store(dh_ptr + row * width + cols, dz * one_m_ft, mask=mask)
    tl.store(dm_ptr + row * width + cols, dz * mt, mask=mask)
    tl.store(dfg_dmg_ptr + fg_mg_base + cols, -dz * h * (1.0 - ft * ft), mask=mask)
    tl.store(dfg_dmg_ptr + fg_mg_base + width + cols, dz * m * (1.0 - mt * mt), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hs", "ms", "width"])
def _mg_dual_rms_down_kernel(
    inputs,
    messages,
    down_wh_t_ptr,
    down_wm_t_ptr,
    down_b_ptr,
    inv_h_ptr,
    inv_m_ptr,
    uh_ptr,
    um_ptr,
    gh_ptr,
    n_rows,
    hs,
    ms,
    width,
    eps,
    R: tl.constexpr,
    HAS_DOWN_B: tl.constexpr,
    SAVE_BWD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused unweighted Dual-RMSNorm + rank-64 down-projection using RMSNorm linearity (eliminates 264MB gate_input)."""
    pid_m = tl.program_id(0).to(tl.int64)
    if len(inputs) == 1:
        h_ptr = inputs[0]
        m_ptr = messages[0]
    else:
        gate = tl.program_id(1).to(tl.int64)
        h_ptr = inputs[0] if gate == 0 else (inputs[1] if gate == 1 else inputs[2])
        m_ptr = messages[0] if gate == 0 else (messages[1] if gate == 1 else messages[2])
        down_wh_t_ptr += gate * width * R
        down_wm_t_ptr += gate * width * R
        if HAS_DOWN_B:
            down_b_ptr += gate * R
        offset = gate * n_rows
        inv_h_ptr += offset
        inv_m_ptr += offset
        uh_ptr += offset * R
        um_ptr += offset * R
        gh_ptr += offset * R
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    r_idx = tl.arange(0, R)

    ss_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    ss_m = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_uh = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    acc_um = tl.zeros((BLOCK_M, R), dtype=tl.float32)

    for k_start in range(0, width, BLOCK_K):
        cols = k_start + tl.arange(0, BLOCK_K)
        c_mask = cols < width
        rc_mask = r_mask[:, None] & c_mask[None, :]
        h_tile = tl.load(h_ptr + rows[:, None] * hs + cols[None, :], mask=rc_mask, other=0.0).to(tl.float32)
        ss_h += tl.sum(h_tile * h_tile, axis=1)
        wh_tile = tl.load(down_wh_t_ptr + cols[:, None] * R + r_idx[None, :], mask=c_mask[:, None], other=0.0)
        acc_uh = tl.dot(h_tile.to(tl.bfloat16), wh_tile, acc_uh)

        m_tile = tl.load(m_ptr + rows[:, None] * ms + cols[None, :], mask=rc_mask, other=0.0).to(tl.float32)
        ss_m += tl.sum(m_tile * m_tile, axis=1)
        wm_tile = tl.load(down_wm_t_ptr + cols[:, None] * R + r_idx[None, :], mask=c_mask[:, None], other=0.0)
        acc_um = tl.dot(m_tile.to(tl.bfloat16), wm_tile, acc_um)

    inv_h = tl.rsqrt(ss_h / width + eps)
    inv_m = tl.rsqrt(ss_m / width + eps)
    u_h = acc_uh * inv_h[:, None]
    u_m = acc_um * inv_m[:, None]
    gh = u_h + u_m
    if HAS_DOWN_B:
        gh = gh + tl.load(down_b_ptr + r_idx).to(tl.float32)[None, :]

    if SAVE_BWD:
        tl.store(inv_h_ptr + rows, inv_h, mask=r_mask)
        tl.store(inv_m_ptr + rows, inv_m, mask=r_mask)
        tl.store(uh_ptr + rows[:, None] * R + r_idx[None, :], u_h, mask=r_mask[:, None])
        tl.store(um_ptr + rows[:, None] * R + r_idx[None, :], u_m, mask=r_mask[:, None])
    tl.store(gh_ptr + rows[:, None] * R + r_idx[None, :], gh.to(gh_ptr.dtype.element_ty), mask=r_mask[:, None])


@triton.jit(do_not_specialize=["hs", "ms", "width"])
def _blend_rms_cast_split_forward(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    out_ptr,
    rstd_ptr,
    hs,
    ms,
    width,
    norm_eps,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    """Zero-waste split-vector blend + RMSNorm + cast for 2048 < width <= 4096 (0% wasted lanes on H=2304)."""
    row = tl.program_id(0).to(tl.int64)
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < width
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < width
    fg_base = row * (2 * width)

    h_lo = tl.load(hidden_ptr + row * hs + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    m_lo_v = tl.load(message_ptr + row * ms + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    fg_lo = tl.load(fg_mg_ptr + fg_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    mg_lo = tl.load(fg_mg_ptr + fg_base + width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    z_lo = (1.0 - _fast_tanh(fg_lo)) * h_lo + _fast_tanh(mg_lo) * m_lo_v

    h_hi = tl.load(hidden_ptr + row * hs + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    m_hi_v = tl.load(message_ptr + row * ms + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    fg_hi = tl.load(fg_mg_ptr + fg_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    mg_hi = tl.load(fg_mg_ptr + fg_base + width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    z_hi = (1.0 - _fast_tanh(fg_hi)) * h_hi + _fast_tanh(mg_hi) * m_hi_v

    rstd = tl.rsqrt((tl.sum(z_lo * z_lo, axis=0) + tl.sum(z_hi * z_hi, axis=0)) / width + norm_eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)

    nw_lo = tl.load(norm_w_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    nw_hi = tl.load(norm_w_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * width + c_lo, (z_lo * rstd * nw_lo).to(out_ptr.dtype.element_ty), mask=m_lo)
    tl.store(out_ptr + row * width + c_hi, (z_hi * rstd * nw_hi).to(out_ptr.dtype.element_ty), mask=m_hi)


@triton.jit(do_not_specialize=["hs", "ms", "width"])
def _blend_rms_bwd_dfg_c_kernel(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    rstd_ptr,
    grad_ptr,
    dfg_dmg_ptr,
    c_out_ptr,
    hs,
    ms,
    width,
    BLOCK: tl.constexpr,
):
    """Blend + RMSNorm backward writing only ``dfg_dmg`` and scalar ``c`` (eliminates ``dh``/``dm`` double-touch)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    fg_base = row * (2 * width)
    rstd = tl.load(rstd_ptr + row)

    h = tl.load(hidden_ptr + row * hs + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + row * ms + cols, mask=mask, other=0.0).to(tl.float32)
    fg = tl.load(fg_mg_ptr + fg_base + cols, mask=mask, other=0.0).to(tl.float32)
    mg = tl.load(fg_mg_ptr + fg_base + width + cols, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(grad_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)

    ft = _fast_tanh(fg)
    mt = _fast_tanh(mg)
    z = (1.0 - ft) * h + mt * m
    dyw = dy * nw
    c = tl.sum(dyw * z, axis=0) * (rstd * rstd / width)
    tl.store(c_out_ptr + row, c)
    dz = (dyw - z * c) * rstd
    tl.store(dfg_dmg_ptr + fg_base + cols, -dz * h * (1.0 - ft * ft), mask=mask)
    tl.store(dfg_dmg_ptr + fg_base + width + cols, dz * m * (1.0 - mt * mt), mask=mask)


@triton.jit(do_not_specialize=["hs", "ms", "width"])
def _blend_rms_split_bwd_dfg_c_kernel(
    hidden_ptr,
    message_ptr,
    fg_mg_ptr,
    norm_w_ptr,
    rstd_ptr,
    grad_ptr,
    dfg_dmg_ptr,
    c_out_ptr,
    hs,
    ms,
    width,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Zero-waste split-vector blend + RMSNorm bwd writing only ``dfg_dmg`` and ``c`` (0% wasted lanes on H=2304)."""
    row = tl.program_id(0).to(tl.int64)
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < width
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < width
    fg_base = row * (2 * width)
    rstd = tl.load(rstd_ptr + row)

    h_lo = tl.load(hidden_ptr + row * hs + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    m_lo_v = tl.load(message_ptr + row * ms + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    fg_lo = tl.load(fg_mg_ptr + fg_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    mg_lo = tl.load(fg_mg_ptr + fg_base + width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    nw_lo = tl.load(norm_w_ptr + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    dy_lo = tl.load(grad_ptr + row * width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    ft_lo = _fast_tanh(fg_lo)
    mt_lo = _fast_tanh(mg_lo)
    z_lo = (1.0 - ft_lo) * h_lo + mt_lo * m_lo_v
    dyw_lo = dy_lo * nw_lo

    h_hi = tl.load(hidden_ptr + row * hs + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    m_hi_v = tl.load(message_ptr + row * ms + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    fg_hi = tl.load(fg_mg_ptr + fg_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    mg_hi = tl.load(fg_mg_ptr + fg_base + width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    nw_hi = tl.load(norm_w_ptr + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    dy_hi = tl.load(grad_ptr + row * width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    ft_hi = _fast_tanh(fg_hi)
    mt_hi = _fast_tanh(mg_hi)
    z_hi = (1.0 - ft_hi) * h_hi + mt_hi * m_hi_v
    dyw_hi = dy_hi * nw_hi

    c = (tl.sum(dyw_lo * z_lo, axis=0) + tl.sum(dyw_hi * z_hi, axis=0)) * (rstd * rstd / width)
    tl.store(c_out_ptr + row, c)
    dz_lo = (dyw_lo - z_lo * c) * rstd
    dz_hi = (dyw_hi - z_hi * c) * rstd
    tl.store(dfg_dmg_ptr + fg_base + c_lo, -dz_lo * h_lo * (1.0 - ft_lo * ft_lo), mask=m_lo)
    tl.store(dfg_dmg_ptr + fg_base + width + c_lo, dz_lo * m_lo_v * (1.0 - mt_lo * mt_lo), mask=m_lo)
    tl.store(dfg_dmg_ptr + fg_base + c_hi, -dz_hi * h_hi * (1.0 - ft_hi * ft_hi), mask=m_hi)
    tl.store(dfg_dmg_ptr + fg_base + width + c_hi, dz_hi * m_hi_v * (1.0 - mt_hi * mt_hi), mask=m_hi)


@triton.jit(do_not_specialize=["n_rows", "width"])
def _mg_bwd_corr_kernel(
    dgh_ptr,
    uh_ptr,
    um_ptr,
    corr_h_ptr,
    corr_m_ptr,
    n_rows,
    width,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Algebraic-identity RMSNorm correction scalars ``dot(d_gate_hidden, u_h) / H`` and ``dot(d_gate_hidden, u_m) / H``."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    r_idx = tl.arange(0, R)
    dgh = tl.load(dgh_ptr + rows[:, None] * R + r_idx[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    uh = tl.load(uh_ptr + rows[:, None] * R + r_idx[None, :], mask=r_mask[:, None], other=0.0)
    um = tl.load(um_ptr + rows[:, None] * R + r_idx[None, :], mask=r_mask[:, None], other=0.0)
    tl.store(corr_h_ptr + rows, tl.sum(dgh * uh, axis=1) / width, mask=r_mask)
    tl.store(corr_m_ptr + rows, tl.sum(dgh * um, axis=1) / width, mask=r_mask)


def _gate_corrections(dgh, uh, um, width):
    """Reduce each rank-64 row before expanding its gradient through the down weight."""
    corr_h = uh.new_empty(uh.shape[:-1])
    corr_m = torch.empty_like(corr_h)
    rows = corr_h.numel()
    # Eight rows per warp expose 128 independent tiles even for a single 1k gate.
    tile, warps = (8, 1) if width == 2304 else (64, 4)
    _mg_bwd_corr_kernel[(triton.cdiv(rows, tile),)](
        dgh, uh, um, corr_h, corr_m, rows, width, R=_RANK64_V2_RANK, BLOCK_M=tile, num_warps=warps,
    )
    return corr_h, corr_m


@triton.jit
def _gate_grad_tile(width: tl.constexpr, BLOCK: tl.constexpr):
    # Keep each program inside one row: broadcast its RMS statistics and vectorize the strided loads.
    pid = tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(width, BLOCK)
    row = (pid // tiles).to(tl.int64)
    col = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    mask = tl.full((BLOCK,), True, tl.int1) if width % BLOCK == 0 else col < width
    return row, col, row * width + col, mask


@triton.jit
def _mg_bwd_final_1d_kernel(
    h_ptr,
    m_ptr,
    fg_mg_ptr,
    dy_ptr,
    nw_ptr,
    dgi_ptr,
    inv_h_ptr,
    inv_m_ptr,
    rstd_ptr,
    c_ptr,
    corr_h_ptr,
    corr_m_ptr,
    dh_ptr,
    dm_ptr,
    hs,
    ms,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-write 1D zero-spill final ``dh``/``dm`` kernel (no reductions, no ``dh``/``dm`` double-touch)."""
    row, col, i, mask = _gate_grad_tile(width, BLOCK)
    pair_base = row * (2 * width)

    h = tl.load(h_ptr + row * hs + col, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * ms + col, mask=mask, other=0.0).to(tl.float32)
    fg = tl.load(fg_mg_ptr + pair_base + col, mask=mask, other=0.0).to(tl.float32)
    mg_v = tl.load(fg_mg_ptr + pair_base + width + col, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + i, mask=mask, other=0.0).to(tl.float32)
    nw = tl.load(nw_ptr + col, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    c = tl.load(c_ptr + row)

    ft = _fast_tanh(fg)
    mt = _fast_tanh(mg_v)
    omf = 1.0 - ft
    z = omf * h + mt * m
    dz = (dy * nw - z * c) * rstd

    inv_h = tl.load(inv_h_ptr + row)
    ch = tl.load(corr_h_ptr + row)
    dgi_h = tl.load(dgi_ptr + pair_base + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + i, (dz * omf + inv_h * (dgi_h - h * (inv_h * ch))).to(dh_ptr.dtype.element_ty), mask=mask)

    inv_m = tl.load(inv_m_ptr + row)
    cm = tl.load(corr_m_ptr + row)
    dgi_m = tl.load(dgi_ptr + pair_base + width + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(dm_ptr + i, (dz * mt + inv_m * (dgi_m - m * (inv_m * cm))).to(dm_ptr.dtype.element_ty), mask=mask)


class _FusedRank64MessageGateRmsNormCast(torch.autograd.Function):
    """Fused message gate + Gemma-mode RMSNorm + output cast (eliminates fp32 post-gate activation buffer)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
        fg_weight: torch.Tensor,
        fg_bias: torch.Tensor | None,
        mg_weight: torch.Tensor,
        mg_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        down_dtype = down_weight.dtype
        use_v2 = (
            env_flag("HALO_FUSED_MESSAGE_GATE_RANK64_V2", True)
            and down_weight.shape[0] == _RANK64_V2_RANK
            and down_dtype == torch.bfloat16
            and width >= _RANK64_V2_RANK
        )
        nw_c = norm_weight.contiguous()
        out = torch.empty(hidden.shape, device=hidden.device, dtype=out_dtype, memory_format=torch.contiguous_format)
        save_bwd = ctx is not None
        rstd = torch.empty(rows, device=hidden.device, dtype=torch.float32) if save_bwd else out
        hs = _row_stride(hidden)
        ms = _row_stride(message)

        if use_v2:
            down_wh_t, down_wm_t = _get_packed_mg_v2_down_weights(down_weight, torch.bfloat16)
            gh_up = torch.empty((*hidden.shape[:-1], _RANK64_V2_RANK), device=hidden.device, dtype=torch.bfloat16)
            if save_bwd:
                inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
                inv_m = torch.empty_like(inv_h)
                uh = torch.empty((rows, _RANK64_V2_RANK), device=hidden.device, dtype=torch.float32)
                um = torch.empty_like(uh)
            else:
                inv_h = inv_m = uh = um = gh_up
            down_b_c = None if down_bias is None else down_bias.to(torch.bfloat16).contiguous()
            if rows <= 2048:
                fwd_bm, fwd_nw = 16, 2
            else:
                fwd_bm = 32 if (hidden.dtype == torch.bfloat16 and message.dtype == torch.bfloat16) else 64
                fwd_nw = 8
            if not sm90_res_mg_cuda.try_down(
                (hidden,), down_wh_t, eps, inv_h if save_bwd else None, uh if save_bwd else None,
                messages=(message,), wm=down_wm_t, bias=down_b_c, im=inv_m if save_bwd else None,
                um=um if save_bwd else None, gh=gh_up,
            ):
                _mg_dual_rms_down_kernel[(triton.cdiv(rows, fwd_bm),)](
                    (hidden,),
                    (message,),
                    down_wh_t,
                    down_wm_t,
                    down_b_c if down_b_c is not None else down_wh_t,
                    inv_h,
                    inv_m,
                    uh,
                    um,
                    gh_up,
                    rows,
                    hs,
                    ms,
                    width,
                    eps,
                    R=_RANK64_V2_RANK,
                    HAS_DOWN_B=down_b_c is not None,
                    SAVE_BWD=save_bwd,
                    BLOCK_M=fwd_bm,
                    BLOCK_K=64,
                    num_warps=fwd_nw,
                    num_stages=2,
                )
            packed_w, packed_b = _get_packed_up_proj(fg_weight, fg_bias, mg_weight, mg_bias, torch.bfloat16)
            fg_mg_logits = F.linear(gh_up, packed_w, packed_b)
            if sm90_res_mg_cuda.try_gate(
                (hidden,), (message,), (nw_c,), fg_mg_logits, None, rstd if save_bwd else None,
                eps=norm_eps, out=(out,),
            ):
                pass
            elif _SPLIT_LO_WIDTH < width <= _SPLIT_MAX_WIDTH:
                _blend_rms_cast_split_forward[(rows,)](
                    hidden,
                    message,
                    fg_mg_logits,
                    nw_c,
                    out,
                    rstd,
                    hs,
                    ms,
                    width,
                    norm_eps,
                    BLOCK_LO=_SPLIT_LO_WIDTH,
                    BLOCK_HI=max(64, triton.next_power_of_2(width - _SPLIT_LO_WIDTH)),
                    SAVE_RSTD=save_bwd,
                    enable_fp_fusion=False,
                    num_warps=4,
                )
            else:
                block = triton.next_power_of_2(width)
                _blend_rms_cast_forward[(rows,)](
                    hidden,
                    message,
                    fg_mg_logits,
                    nw_c,
                    out,
                    rstd,
                    hs,
                    ms,
                    width,
                    norm_eps,
                    block,
                    SAVE_RSTD=save_bwd,
                    enable_fp_fusion=False,
                    num_warps=8 if block >= 2048 else 4,
                )
            del fg_mg_logits
            if ctx is not None:
                ctx.save_for_backward(
                    hidden,
                    message,
                    inv_h,
                    inv_m,
                    rstd,
                    gh_up,
                    down_weight,
                    fg_weight,
                    fg_bias,
                    mg_weight,
                    mg_bias,
                    nw_c,
                    uh,
                    um,
                )
                ctx.down_dtype = down_dtype
                ctx.up_dtype = torch.bfloat16
                ctx.use_v2 = True
            return out

        gate_input = torch.empty((*hidden.shape[:-1], 2 * width), device=hidden.device, dtype=down_dtype)
        inv_h = inv_m = None
        if ctx is not None:
            inv_h = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty_like(inv_h)
        block = triton.next_power_of_2(width)
        _dual_rms_forward[(rows,)](
            hidden,
            message,
            gate_input,
            inv_h,
            inv_m,
            hs,
            ms,
            width,
            eps,
            block,
            num_warps=8 if block >= 2048 else 4,
        )
        gate_hidden = F.linear(gate_input, down_weight, down_bias)
        del gate_input
        up_dtype = down_dtype if down_dtype in (torch.bfloat16, torch.float16) else fg_weight.dtype
        gh_up = gate_hidden if gate_hidden.dtype == up_dtype else gate_hidden.to(up_dtype)
        packed_w, packed_b = _get_packed_up_proj(fg_weight, fg_bias, mg_weight, mg_bias, up_dtype)
        fg_mg_logits = F.linear(gh_up, packed_w, packed_b)

        _blend_rms_cast_forward[(rows,)](
            hidden,
            message,
            fg_mg_logits,
            nw_c,
            out,
            rstd,
            hs,
            ms,
            width,
            norm_eps,
            block,
            SAVE_RSTD=save_bwd,
            enable_fp_fusion=False,
            num_warps=8 if block >= 2048 else 4,
        )
        del fg_mg_logits
        if ctx is not None:
            ctx.save_for_backward(
                hidden,
                message,
                inv_h,
                inv_m,
                rstd,
                gh_up,
                down_weight,
                fg_weight,
                fg_bias,
                mg_weight,
                mg_bias,
                nw_c,
            )
            ctx.down_dtype = down_dtype
            ctx.up_dtype = up_dtype
            ctx.use_v2 = False
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        if getattr(ctx, "use_v2", False):
            (
                hidden,
                message,
                inv_h,
                inv_m,
                rstd,
                gh_up,
                down_weight,
                fg_weight,
                fg_bias,
                mg_weight,
                mg_bias,
                nw_c,
                uh,
                um,
            ) = ctx.saved_tensors
            width = hidden.shape[-1]
            rows = inv_h.numel()
            hs = _row_stride(hidden)
            ms = _row_stride(message)
            grad_c = grad.reshape(rows, width)
            packed_w, packed_b = _get_packed_up_proj(fg_weight, fg_bias, mg_weight, mg_bias, torch.bfloat16)
            fg_mg_logits = F.linear(gh_up, packed_w, packed_b)
            dfg_dmg = torch.empty_like(fg_mg_logits, memory_format=torch.contiguous_format)
            c_buf = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            native = sm90_res_mg_cuda.try_gate(
                (hidden,), (message,), (nw_c,), fg_mg_logits, None, rstd, dy=(grad_c,), dfg=dfg_dmg, c=c_buf,
            )
            if not native:
                grad_c = grad_c.contiguous()
            if not native and _SPLIT_LO_WIDTH < width <= _SPLIT_MAX_WIDTH:
                _blend_rms_split_bwd_dfg_c_kernel[(rows,)](
                    hidden,
                    message,
                    fg_mg_logits,
                    nw_c,
                    rstd,
                    grad_c,
                    dfg_dmg,
                    c_buf,
                    hs,
                    ms,
                    width,
                    BLOCK_LO=_SPLIT_LO_WIDTH,
                    BLOCK_HI=max(64, triton.next_power_of_2(width - _SPLIT_LO_WIDTH)),
                    enable_fp_fusion=False,
                    num_warps=4,
                )
            elif not native:
                block = triton.next_power_of_2(width)
                _blend_rms_bwd_dfg_c_kernel[(rows,)](
                    hidden,
                    message,
                    fg_mg_logits,
                    nw_c,
                    rstd,
                    grad_c,
                    dfg_dmg,
                    c_buf,
                    hs,
                    ms,
                    width,
                    BLOCK=block,
                    enable_fp_fusion=False,
                    num_warps=8 if block >= 2048 else 4,
                )
            d_gate_hidden = dfg_dmg @ packed_w
            del dfg_dmg
            corr_h, corr_m = _gate_corrections(d_gate_hidden, uh, um, width)
            d_gate_input = d_gate_hidden @ down_weight
            del d_gate_hidden
            dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
            dm = torch.empty_like(message, memory_format=torch.contiguous_format)
            if not native or not sm90_res_mg_cuda.try_gate(
                (hidden,), (message,), (nw_c,), fg_mg_logits, None, rstd, dy=(grad_c,), c=c_buf,
                dgi=d_gate_input, ih=inv_h, im=inv_m, ch=corr_h, cm=corr_m, dh=(dh,), dm=(dm,),
            ):
                _mg_bwd_final_1d_kernel[(rows * triton.cdiv(width, _GRAD_TILE),)](
                    hidden, message, fg_mg_logits, grad_c.contiguous(), nw_c, d_gate_input,
                    inv_h, inv_m, rstd, c_buf, corr_h, corr_m, dh, dm, hs, ms, width,
                    BLOCK=_GRAD_TILE, enable_fp_fusion=False, num_warps=1,
                )
            del fg_mg_logits, d_gate_input
            return dh, dm, None, None, None, None, None, None, None, None, None, None

        (
            hidden,
            message,
            inv_h,
            inv_m,
            rstd,
            gh_up,
            down_weight,
            fg_weight,
            fg_bias,
            mg_weight,
            mg_bias,
            nw_c,
        ) = ctx.saved_tensors
        width = hidden.shape[-1]
        rows = inv_h.numel()
        block = triton.next_power_of_2(width)
        up_dtype = ctx.up_dtype
        packed_w, packed_b = _get_packed_up_proj(fg_weight, fg_bias, mg_weight, mg_bias, up_dtype)
        fg_mg_logits = F.linear(gh_up, packed_w, packed_b)

        dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
        dm = torch.empty_like(message, memory_format=torch.contiguous_format)
        dfg_dmg = torch.empty_like(fg_mg_logits, memory_format=torch.contiguous_format)
        _blend_rms_cast_backward[(rows,)](
            hidden,
            message,
            fg_mg_logits,
            nw_c,
            rstd,
            grad.contiguous(),
            dh,
            dm,
            dfg_dmg,
            _row_stride(hidden),
            _row_stride(message),
            width,
            block,
            enable_fp_fusion=False,
            num_warps=8 if block >= 2048 else 4,
        )
        del fg_mg_logits

        d_gate_hidden = dfg_dmg @ packed_w
        del dfg_dmg
        d_gate_input = d_gate_hidden.to(ctx.down_dtype) @ down_weight
        del d_gate_hidden

        _dual_rms_backward[(rows,)](
            hidden,
            message,
            d_gate_input.contiguous(),
            dh,
            dm,
            inv_h,
            inv_m,
            _row_stride(hidden),
            _row_stride(message),
            width,
            block,
            True,
            enable_fp_fusion=False,
            num_warps=8 if block >= 2048 else 4,
        )
        del d_gate_input
        return dh, dm, None, None, None, None, None, None, None, None, None, None


@triton.jit(do_not_specialize=["n_rows", "hs", "width"])
def _mg_shared_h_rms_down_kernel(
    h_ptr,
    wh0_ptr,
    wh1_ptr,
    wh2_ptr,
    inv_h_ptr,
    uh_ptr,
    n_rows,
    hs,
    width,
    eps,
    R: tl.constexpr,
    SAVE_INV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-read RMSNorm + 3-branch (q/k/v) rank-64 down-projection on shared ``hidden_states`` (STACK:0)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    r_idx = tl.arange(0, R)

    ss_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, R), dtype=tl.float32)

    for k0 in range(0, width, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        c_mask = cols < width
        rc_mask = r_mask[:, None] & c_mask[None, :]
        h_tile = tl.load(h_ptr + rows[:, None] * hs + cols[None, :], mask=rc_mask, other=0.0).to(tl.float32)
        ss_h += tl.sum(h_tile * h_tile, axis=1)
        h_bf = h_tile.to(tl.bfloat16)
        w0 = tl.load(wh0_ptr + cols[:, None] * R + r_idx[None, :], mask=c_mask[:, None], other=0.0)
        acc0 = tl.dot(h_bf, w0, acc0)
        w1 = tl.load(wh1_ptr + cols[:, None] * R + r_idx[None, :], mask=c_mask[:, None], other=0.0)
        acc1 = tl.dot(h_bf, w1, acc1)
        w2 = tl.load(wh2_ptr + cols[:, None] * R + r_idx[None, :], mask=c_mask[:, None], other=0.0)
        acc2 = tl.dot(h_bf, w2, acc2)

    inv_h = tl.rsqrt(ss_h / width + eps)
    if SAVE_INV:
        tl.store(inv_h_ptr + rows, inv_h, mask=r_mask)
    off = rows[:, None] * R + r_idx[None, :]
    stride_g = n_rows.to(tl.int64) * R
    tl.store(uh_ptr + 0 * stride_g + off, acc0 * inv_h[:, None], mask=r_mask[:, None])
    tl.store(uh_ptr + 1 * stride_g + off, acc1 * inv_h[:, None], mask=r_mask[:, None])
    tl.store(uh_ptr + 2 * stride_g + off, acc2 * inv_h[:, None], mask=r_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "ms0", "ms1", "ms2", "width"])
def _mg_3m_rms_down_kernel(
    m0_ptr,
    m1_ptr,
    m2_ptr,
    wm_ptr,
    db_ptr,
    uh_ptr,
    inv_m_ptr,
    um_ptr,
    gh_ptr,
    n_rows,
    ms0,
    ms1,
    ms2,
    width,
    eps,
    R: tl.constexpr,
    HAS_DB: tl.constexpr,
    SAVE_BWD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Parallel 3-branch message RMSNorm + rank-64 down-projection adding precomputed ``u_h`` (STACK:0)."""
    pid_m = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    r_idx = tl.arange(0, R)

    m_ptr = m0_ptr if g == 0 else (m1_ptr if g == 1 else m2_ptr)
    ms = ms0 if g == 0 else (ms1 if g == 1 else ms2)
    wm_g = wm_ptr + g * width * R

    ss_m = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, R), dtype=tl.float32)
    for k0 in range(0, width, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        c_mask = cols < width
        rc_mask = r_mask[:, None] & c_mask[None, :]
        m_tile = tl.load(m_ptr + rows[:, None] * ms + cols[None, :], mask=rc_mask, other=0.0).to(tl.float32)
        ss_m += tl.sum(m_tile * m_tile, axis=1)
        wm_tile = tl.load(wm_g + cols[:, None] * R + r_idx[None, :], mask=c_mask[:, None], other=0.0)
        acc = tl.dot(m_tile.to(tl.bfloat16), wm_tile, acc)

    inv_m = tl.rsqrt(ss_m / width + eps)
    um = acc * inv_m[:, None]
    off_g = g * n_rows.to(tl.int64) * R + rows[:, None] * R + r_idx[None, :]
    uh = tl.load(uh_ptr + off_g, mask=r_mask[:, None], other=0.0)
    gh = uh + um
    if HAS_DB:
        gh = gh + tl.load(db_ptr + g * R + r_idx).to(tl.float32)[None, :]
    if SAVE_BWD:
        tl.store(inv_m_ptr + g * n_rows.to(tl.int64) + rows, inv_m, mask=r_mask)
        tl.store(um_ptr + off_g, um, mask=r_mask[:, None])
    tl.store(gh_ptr + off_g, gh.to(gh_ptr.dtype.element_ty), mask=r_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "hs", "ms0", "ms1", "ms2", "width"])
def _blend_rms_cast_qkv_split_fwd_kernel(
    h_ptrs,
    m0_ptr,
    m1_ptr,
    m2_ptr,
    fg_mg_ptr,
    up_b_ptr,
    nw_ptrs,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    rstd_ptr,
    n_rows,
    hs,
    ms0,
    ms1,
    ms2,
    width,
    norm_eps,
    HAS_UP_B: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Three-way (q/k/v) blend + RMSNorm + cast with zero-waste split vector (STACK:0)."""
    row = tl.program_id(0).to(tl.int64)
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < width
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < width

    fg_stride_g = n_rows.to(tl.int64) * (2 * width)
    for g in tl.static_range(3):
        h_lo = tl.load(h_ptrs[g % len(h_ptrs)] + row * hs + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        h_hi = tl.load(h_ptrs[g % len(h_ptrs)] + row * hs + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        nw_lo = tl.load(nw_ptrs[g % len(nw_ptrs)] + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        nw_hi = tl.load(nw_ptrs[g % len(nw_ptrs)] + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        mp = m0_ptr if g == 0 else (m1_ptr if g == 1 else m2_ptr)
        ms = ms0 if g == 0 else (ms1 if g == 1 else ms2)
        op = out0_ptr if g == 0 else (out1_ptr if g == 1 else out2_ptr)
        fg_base = g * fg_stride_g + row * (2 * width)

        mlo = tl.load(mp + row * ms + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        f_lo = tl.load(fg_mg_ptr + fg_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        g_lo = tl.load(fg_mg_ptr + fg_base + width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        if HAS_UP_B:
            b_base = g * (2 * width)
            f_lo += tl.load(up_b_ptr + b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            g_lo += tl.load(up_b_ptr + b_base + width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        z_lo = (1.0 - _fast_tanh(f_lo)) * h_lo + _fast_tanh(g_lo) * mlo

        mhi = tl.load(mp + row * ms + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        f_hi = tl.load(fg_mg_ptr + fg_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        g_hi = tl.load(fg_mg_ptr + fg_base + width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        if HAS_UP_B:
            b_base = g * (2 * width)
            f_hi += tl.load(up_b_ptr + b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
            g_hi += tl.load(up_b_ptr + b_base + width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        z_hi = (1.0 - _fast_tanh(f_hi)) * h_hi + _fast_tanh(g_hi) * mhi

        rstd = tl.rsqrt((tl.sum(z_lo * z_lo, axis=0) + tl.sum(z_hi * z_hi, axis=0)) / width + norm_eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + g * n_rows.to(tl.int64) + row, rstd)
        tl.store(op + row * width + c_lo, (z_lo * rstd * nw_lo).to(op.dtype.element_ty), mask=m_lo)
        tl.store(op + row * width + c_hi, (z_hi * rstd * nw_hi).to(op.dtype.element_ty), mask=m_hi)


@triton.jit(do_not_specialize=["n_rows", "hs", "ms0", "ms1", "ms2", "width"])
def _blend_rms_qkv_split_bwd_dfg_c_kernel(
    h_ptrs,
    m0_ptr,
    m1_ptr,
    m2_ptr,
    fg_mg_ptr,
    up_b_ptr,
    nw_ptrs,
    rstd_ptr,
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    dfg_dmg_ptr,
    c_out_ptr,
    n_rows,
    hs,
    ms0,
    ms1,
    ms2,
    width,
    HAS_UP_B: tl.constexpr,
    BLOCK_LO: tl.constexpr,
    BLOCK_HI: tl.constexpr,
):
    """Three-way (q/k/v) blend + RMSNorm bwd writing ``dfg_dmg`` and scalar ``c`` (STACK:0)."""
    row = tl.program_id(0).to(tl.int64)
    c_lo = tl.arange(0, BLOCK_LO)
    m_lo = c_lo < width
    c_hi = BLOCK_LO + tl.arange(0, BLOCK_HI)
    m_hi = c_hi < width

    fg_stride_g = n_rows.to(tl.int64) * (2 * width)
    for g in tl.static_range(3):
        h_lo = tl.load(h_ptrs[g % len(h_ptrs)] + row * hs + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        h_hi = tl.load(h_ptrs[g % len(h_ptrs)] + row * hs + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        nw_lo = tl.load(nw_ptrs[g % len(nw_ptrs)] + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        nw_hi = tl.load(nw_ptrs[g % len(nw_ptrs)] + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        mp = m0_ptr if g == 0 else (m1_ptr if g == 1 else m2_ptr)
        ms = ms0 if g == 0 else (ms1 if g == 1 else ms2)
        dyp = dy0_ptr if g == 0 else (dy1_ptr if g == 1 else dy2_ptr)
        fg_base = g * fg_stride_g + row * (2 * width)
        rstd = tl.load(rstd_ptr + g * n_rows.to(tl.int64) + row)

        mlo = tl.load(mp + row * ms + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        f_lo = tl.load(fg_mg_ptr + fg_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        g_lo = tl.load(fg_mg_ptr + fg_base + width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        if HAS_UP_B:
            b_base = g * (2 * width)
            f_lo += tl.load(up_b_ptr + b_base + c_lo, mask=m_lo, other=0.0).to(tl.float32)
            g_lo += tl.load(up_b_ptr + b_base + width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        dylo = tl.load(dyp + row * width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
        ft_lo = _fast_tanh(f_lo)
        mt_lo = _fast_tanh(g_lo)
        z_lo = (1.0 - ft_lo) * h_lo + mt_lo * mlo
        dyw_lo = dylo * nw_lo

        mhi = tl.load(mp + row * ms + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        f_hi = tl.load(fg_mg_ptr + fg_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        g_hi = tl.load(fg_mg_ptr + fg_base + width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        if HAS_UP_B:
            b_base = g * (2 * width)
            f_hi += tl.load(up_b_ptr + b_base + c_hi, mask=m_hi, other=0.0).to(tl.float32)
            g_hi += tl.load(up_b_ptr + b_base + width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        dyhi = tl.load(dyp + row * width + c_hi, mask=m_hi, other=0.0).to(tl.float32)
        ft_hi = _fast_tanh(f_hi)
        mt_hi = _fast_tanh(g_hi)
        z_hi = (1.0 - ft_hi) * h_hi + mt_hi * mhi
        dyw_hi = dyhi * nw_hi

        c = (tl.sum(dyw_lo * z_lo, axis=0) + tl.sum(dyw_hi * z_hi, axis=0)) * (rstd * rstd / width)
        tl.store(c_out_ptr + g * n_rows.to(tl.int64) + row, c)
        dz_lo = (dyw_lo - z_lo * c) * rstd
        dz_hi = (dyw_hi - z_hi * c) * rstd
        tl.store(dfg_dmg_ptr + fg_base + c_lo, -dz_lo * h_lo * (1.0 - ft_lo * ft_lo), mask=m_lo)
        tl.store(dfg_dmg_ptr + fg_base + width + c_lo, dz_lo * mlo * (1.0 - mt_lo * mt_lo), mask=m_lo)
        tl.store(dfg_dmg_ptr + fg_base + c_hi, -dz_hi * h_hi * (1.0 - ft_hi * ft_hi), mask=m_hi)
        tl.store(dfg_dmg_ptr + fg_base + width + c_hi, dz_hi * mhi * (1.0 - mt_hi * mt_hi), mask=m_hi)


@triton.jit(do_not_specialize=["n_rows"])
def _mg_qkv_bwd_final_1d_kernel(
    h_ptrs,
    m0_ptr,
    m1_ptr,
    m2_ptr,
    fg_mg_ptr,
    up_b_ptr,
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    nw_ptrs,
    dgi_ptr,
    inv_h_ptr,
    inv_m_ptr,
    rstd_ptr,
    c_ptr,
    corr_h_ptr,
    corr_m_ptr,
    dh_ptrs,
    dm0_ptr,
    dm1_ptr,
    dm2_ptr,
    n_rows,
    hs,
    ms0,
    ms1,
    ms2,
    width: tl.constexpr,
    HAS_UP_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum shared-hidden gradients in registers or store three independent gradients."""
    row, col, i, mask = _gate_grad_tile(width, BLOCK)
    dh_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    n_rows_64 = n_rows.to(tl.int64)
    pair_stride_g = n_rows_64 * (2 * width)

    for g in tl.static_range(3):
        h = tl.load(h_ptrs[g % len(h_ptrs)] + row * hs + col, mask=mask, other=0.0).to(tl.float32)
        nw = tl.load(nw_ptrs[g % len(nw_ptrs)] + col, mask=mask, other=0.0).to(tl.float32)
        inv_h = tl.load(inv_h_ptr + (g % len(h_ptrs)) * n_rows_64 + row)
        mp = m0_ptr if g == 0 else (m1_ptr if g == 1 else m2_ptr)
        ms = ms0 if g == 0 else (ms1 if g == 1 else ms2)
        dyp = dy0_ptr if g == 0 else (dy1_ptr if g == 1 else dy2_ptr)
        dmp = dm0_ptr if g == 0 else (dm1_ptr if g == 1 else dm2_ptr)
        p_base = g * pair_stride_g + row * (2 * width)

        m = tl.load(mp + row * ms + col, mask=mask, other=0.0).to(tl.float32)
        fg = tl.load(fg_mg_ptr + p_base + col, mask=mask, other=0.0).to(tl.float32)
        mg_v = tl.load(fg_mg_ptr + p_base + width + col, mask=mask, other=0.0).to(tl.float32)
        if HAS_UP_B:
            b_base = g * (2 * width)
            fg += tl.load(up_b_ptr + b_base + col, mask=mask, other=0.0).to(tl.float32)
            mg_v += tl.load(up_b_ptr + b_base + width + col, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dyp + i, mask=mask, other=0.0).to(tl.float32)
        g_row = g * n_rows_64 + row
        rstd = tl.load(rstd_ptr + g_row)
        c = tl.load(c_ptr + g_row)
        ft = _fast_tanh(fg)
        mt = _fast_tanh(mg_v)
        omf = 1.0 - ft
        z = omf * h + mt * m
        dz = (dy * nw - z * c) * rstd

        ch = tl.load(corr_h_ptr + g_row)
        dgi_h = tl.load(dgi_ptr + p_base + col, mask=mask, other=0.0).to(tl.float32)
        dh = dz * omf + inv_h * (dgi_h - h * (inv_h * ch))
        if len(dh_ptrs) == 1:
            dh_acc += dh
        else:
            tl.store(dh_ptrs[g] + i, dh, mask=mask)

        inv_m = tl.load(inv_m_ptr + g_row)
        cm = tl.load(corr_m_ptr + g_row)
        dgi_m = tl.load(dgi_ptr + p_base + width + col, mask=mask, other=0.0).to(tl.float32)
        tl.store(dmp + i, (dz * mt + inv_m * (dgi_m - m * (inv_m * cm))).to(dmp.dtype.element_ty), mask=mask)

    if len(dh_ptrs) == 1:
        tl.store(dh_ptrs[0] + i, dh_acc, mask=mask)


class _FusedRank64QkvMessageGateRmsNormCast(torch.autograd.Function):
    """Batched QKV message gates with either one shared input and norm or three independent pairs."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        q_msg: torch.Tensor,
        k_msg: torch.Tensor,
        v_msg: torch.Tensor,
        eps: float,
        q_down_w: torch.Tensor,
        q_down_b: torch.Tensor | None,
        q_fg_w: torch.Tensor,
        q_fg_b: torch.Tensor | None,
        q_mg_w: torch.Tensor,
        q_mg_b: torch.Tensor | None,
        k_down_w: torch.Tensor,
        k_down_b: torch.Tensor | None,
        k_fg_w: torch.Tensor,
        k_fg_b: torch.Tensor | None,
        k_mg_w: torch.Tensor,
        k_mg_b: torch.Tensor | None,
        v_down_w: torch.Tensor,
        v_down_b: torch.Tensor | None,
        v_fg_w: torch.Tensor,
        v_fg_b: torch.Tensor | None,
        v_mg_w: torch.Tensor,
        v_mg_b: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        out_dtype: torch.dtype,
        k_hidden: torch.Tensor | None,
        v_hidden: torch.Tensor | None,
        k_norm: torch.Tensor | None,
        v_norm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        hs = _row_stride(hidden)
        ms0, ms1, ms2 = _row_stride(q_msg), _row_stride(k_msg), _row_stride(v_msg)
        states = (hidden,) if k_hidden is None else (hidden, k_hidden, v_hidden)
        norms = (norm_weight,) if k_norm is None else (norm_weight, k_norm, v_norm)
        norms = tuple(w.contiguous() for w in norms)
        save_bwd = ctx is not None

        wh_stack, wm_t_stack, dw_stack, db_stack, up_w_stack, up_w_t_stack, up_b_stack = (
            _get_packed_qkv_mg_weights(
                (q_down_w, k_down_w, v_down_w),
                (q_down_b, k_down_b, v_down_b),
                (q_fg_w, k_fg_w, v_fg_w),
                (q_fg_b, k_fg_b, v_fg_b),
                (q_mg_w, k_mg_w, v_mg_w),
                (q_mg_b, k_mg_b, v_mg_b),
            )
        )

        uh = torch.empty((3, rows, _RANK64_V2_RANK), device=hidden.device, dtype=torch.float32)
        gh = torch.empty((3, rows, _RANK64_V2_RANK), device=hidden.device, dtype=torch.bfloat16)
        if save_bwd:
            inv_h = torch.empty((len(states), rows), device=hidden.device, dtype=torch.float32)
            inv_m = torch.empty((3, rows), device=hidden.device, dtype=torch.float32)
            um = torch.empty((3, rows, _RANK64_V2_RANK), device=hidden.device, dtype=torch.float32)
            rstd = torch.empty((3, rows), device=hidden.device, dtype=torch.float32)
        else:
            inv_h = inv_m = um = rstd = uh

        if rows <= 2048:
            fwd_bm_h, fwd_nw_h = 16, 4
        else:
            fwd_bm_h = 32 if hidden.dtype == torch.bfloat16 else 64
            fwd_nw_h = 8
        if not sm90_res_mg_cuda.try_down(
            states, wh_stack, eps, inv_h if save_bwd else None, uh if save_bwd or k_hidden is None else None,
            messages=(q_msg, k_msg, v_msg), wm=wm_t_stack, bias=db_stack, im=inv_m if save_bwd else None,
            um=um if save_bwd else None, gh=gh,
        ):
            if k_hidden is None:
                if not sm90_res_mg_cuda.try_down(states, wh_stack, eps, inv_h if save_bwd else None, uh):
                    _mg_shared_h_rms_down_kernel[(triton.cdiv(rows, fwd_bm_h),)](
                        hidden,
                        *wh_stack.unbind(0),
                        inv_h,
                        uh,
                        rows,
                        hs,
                        width,
                        eps,
                        R=_RANK64_V2_RANK,
                        SAVE_INV=save_bwd,
                        BLOCK_M=fwd_bm_h,
                        BLOCK_K=64,
                        num_warps=fwd_nw_h,
                        num_stages=2,
                    )
                if rows <= 2048:
                    fwd_bm_m, fwd_nw_m = 16, 2
                else:
                    fwd_bm_m = 32 if q_msg.dtype == torch.bfloat16 else 64
                    fwd_nw_m = 8
                _mg_3m_rms_down_kernel[(triton.cdiv(rows, fwd_bm_m), 3)](
                    q_msg,
                    k_msg,
                    v_msg,
                    wm_t_stack,
                    db_stack if db_stack is not None else wm_t_stack,
                    uh,
                    inv_m,
                    um,
                    gh,
                    rows,
                    ms0,
                    ms1,
                    ms2,
                    width,
                    eps,
                    R=_RANK64_V2_RANK,
                    HAS_DB=db_stack is not None,
                    SAVE_BWD=save_bwd,
                    BLOCK_M=fwd_bm_m,
                    BLOCK_K=64,
                    num_warps=fwd_nw_m,
                    num_stages=2,
                )
            else:
                _mg_dual_rms_down_kernel[(triton.cdiv(rows, fwd_bm_h), 3)](
                    states, (q_msg, k_msg, v_msg), wh_stack, wm_t_stack, db_stack, inv_h, inv_m, uh, um,
                    gh, rows, hs, ms0, width, eps, R=_RANK64_V2_RANK, HAS_DOWN_B=db_stack is not None,
                    SAVE_BWD=save_bwd, BLOCK_M=fwd_bm_h, BLOCK_K=64, num_warps=2 if rows <= 2048 else 8, num_stages=2,
                )
        if k_hidden is not None:
            up_w_t_stack = up_w_stack.transpose(1, 2)
        fg_mg = torch.bmm(gh, up_w_t_stack)
        out0 = torch.empty(hidden.shape, device=hidden.device, dtype=out_dtype, memory_format=torch.contiguous_format)
        out1 = torch.empty(hidden.shape, device=hidden.device, dtype=out_dtype, memory_format=torch.contiguous_format)
        out2 = torch.empty(hidden.shape, device=hidden.device, dtype=out_dtype, memory_format=torch.contiguous_format)
        if not sm90_res_mg_cuda.try_gate(
            states, (q_msg, k_msg, v_msg), norms, fg_mg, up_b_stack, rstd if save_bwd else None,
            eps=norm_eps, out=(out0, out1, out2),
        ):
            _blend_rms_cast_qkv_split_fwd_kernel[(rows,)](
                states,
                q_msg,
                k_msg,
                v_msg,
                fg_mg,
                up_b_stack if up_b_stack is not None else fg_mg,
                norms,
                out0,
                out1,
                out2,
                rstd,
                rows,
                hs,
                ms0,
                ms1,
                ms2,
                width,
                norm_eps,
                HAS_UP_B=up_b_stack is not None,
                SAVE_RSTD=save_bwd,
                BLOCK_LO=_SPLIT_LO_WIDTH,
                BLOCK_HI=max(64, triton.next_power_of_2(width - _SPLIT_LO_WIDTH)),
                enable_fp_fusion=False,
                num_warps=4,
            )
        del fg_mg
        if save_bwd:
            ctx.save_for_backward(
                *states,
                q_msg,
                k_msg,
                v_msg,
                inv_h,
                inv_m,
                rstd,
                gh,
                uh,
                um,
                *norms,
                dw_stack,
                up_w_stack,
                up_w_t_stack,
                up_b_stack,
            )
            ctx.out_dtype = out_dtype
            ctx.shared = k_hidden is None
        return out0, out1, out2

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        if grad_q is None and grad_k is None and grad_v is None:
            return (None,) * len(ctx.needs_input_grad)
        count = 1 if ctx.shared else 3
        saved = ctx.saved_tensors
        states = saved[:count]
        hidden = states[0]
        q_msg, k_msg, v_msg, inv_h, inv_m, rstd, gh, uh, um = saved[count : count + 9]
        norms = saved[count + 9 : -4]
        dw_stack, up_w_stack, up_w_t_stack, up_b_stack = saved[-4:]
        width = hidden.shape[-1]
        rows = inv_h.shape[-1]
        hs = _row_stride(hidden)
        ms0, ms1, ms2 = _row_stride(q_msg), _row_stride(k_msg), _row_stride(v_msg)
        out_dtype = ctx.out_dtype

        def _norm_grad(g: torch.Tensor | None) -> torch.Tensor:
            if g is None:
                return torch.zeros((rows, width), device=hidden.device, dtype=out_dtype)
            # CUDA can read aligned projection slices directly in both backward passes.
            return g.to(out_dtype).reshape(rows, width)

        dy0, dy1, dy2 = _norm_grad(grad_q), _norm_grad(grad_k), _norm_grad(grad_v)
        fg_mg = torch.bmm(gh, up_w_t_stack)
        dfg_dmg = torch.empty_like(fg_mg)
        c_buf = torch.empty((3, rows), device=hidden.device, dtype=torch.float32)
        if not sm90_res_mg_cuda.try_gate(
            states, (q_msg, k_msg, v_msg), norms, fg_mg, up_b_stack, rstd,
            dy=(dy0, dy1, dy2), dfg=dfg_dmg, c=c_buf,
        ):
            dy0, dy1, dy2 = dy0.contiguous(), dy1.contiguous(), dy2.contiguous()
            _blend_rms_qkv_split_bwd_dfg_c_kernel[(rows,)](
                states,
                q_msg,
                k_msg,
                v_msg,
                fg_mg,
                up_b_stack if up_b_stack is not None else fg_mg,
                norms,
                rstd,
                dy0,
                dy1,
                dy2,
                dfg_dmg,
                c_buf,
                rows,
                hs,
                ms0,
                ms1,
                ms2,
                width,
                HAS_UP_B=up_b_stack is not None,
                BLOCK_LO=_SPLIT_LO_WIDTH,
                BLOCK_HI=max(64, triton.next_power_of_2(width - _SPLIT_LO_WIDTH)),
                enable_fp_fusion=False,
                num_warps=4,
            )
        if ctx.shared:
            dgh = torch.bmm(dfg_dmg, up_w_stack)
        else:
            dgh = torch.empty_like(gh)
            for i in range(3):
                torch.mm(dfg_dmg[i], up_w_stack[i], out=dgh[i])
        del dfg_dmg
        corr_h, corr_m = _gate_corrections(dgh, uh, um, width)
        dgi = torch.bmm(dgh, dw_stack)
        del dgh
        dh = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in states)
        dm0 = torch.empty_like(q_msg, memory_format=torch.contiguous_format)
        dm1 = torch.empty_like(k_msg, memory_format=torch.contiguous_format)
        dm2 = torch.empty_like(v_msg, memory_format=torch.contiguous_format)
        if not sm90_res_mg_cuda.try_gate(
            states, (q_msg, k_msg, v_msg), norms, fg_mg, up_b_stack, rstd,
            dy=(dy0, dy1, dy2), c=c_buf, dgi=dgi, ih=inv_h, im=inv_m, ch=corr_h, cm=corr_m,
            dh=dh, dm=(dm0, dm1, dm2),
        ):
            dy0, dy1, dy2 = dy0.contiguous(), dy1.contiguous(), dy2.contiguous()
            _mg_qkv_bwd_final_1d_kernel[(rows * triton.cdiv(width, _GRAD_TILE),)](
                states,
                q_msg,
                k_msg,
                v_msg,
                fg_mg,
                up_b_stack if up_b_stack is not None else fg_mg,
                dy0,
                dy1,
                dy2,
                norms,
                dgi,
                inv_h,
                inv_m,
                rstd,
                c_buf,
                corr_h,
                corr_m,
                dh,
                dm0,
                dm1,
                dm2,
                rows,
                hs,
                ms0,
                ms1,
                ms2,
                width,
                HAS_UP_B=up_b_stack is not None,
                BLOCK=_GRAD_TILE,
                enable_fp_fusion=False,
                num_warps=1,
            )
        del fg_mg, dgi
        return (
            dh[0] if ctx.needs_input_grad[0] else None,
            dm0 if ctx.needs_input_grad[1] else None,
            dm1 if ctx.needs_input_grad[2] else None,
            dm2 if ctx.needs_input_grad[3] else None,
            *((None,) * 22),
            dh[1] if ctx.needs_input_grad[26] else None,
            dh[2] if ctx.needs_input_grad[27] else None,
            None,
            None,
        )


def supports_fused_rank64_qkv_message_gate(
    hidden: torch.Tensor,
    q_msg: torch.Tensor,
    k_msg: torch.Tensor,
    v_msg: torch.Tensor,
    down_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> bool:
    """Whether the 3-way shared-``hidden`` rank-64 q/k/v message-gate V2 fusion applies."""
    width = hidden.shape[-1] if hidden.ndim > 0 else 0
    return (
        env_flag("HALO_FUSED_MESSAGE_GATE_RANK64_V2", True)
        and _SPLIT_LO_WIDTH < width <= _SPLIT_MAX_WIDTH
        and q_msg.dtype == k_msg.dtype == v_msg.dtype
        and all(
            supports_fused_message_gate(hidden, m, torch.bfloat16)
            and dw.dtype == torch.bfloat16
            and dw.shape[0] == _RANK64_V2_RANK
            for m, dw in zip((q_msg, k_msg, v_msg), down_weights, strict=True)
        )
    )


def fused_rank64_qkv_message_gate_rms_norm_cast(
    hidden: torch.Tensor,
    q_msg: torch.Tensor,
    k_msg: torch.Tensor,
    v_msg: torch.Tensor,
    eps: float | None,
    q_weights: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None],
    k_weights: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None],
    v_weights: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None],
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_dtype: torch.dtype,
    *,
    kv_states: tuple[torch.Tensor, torch.Tensor] | None = None,
    kv_norms: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV gates; full layers supply independent K/V states and norm weights."""
    if (kv_states is None) != (kv_norms is None):
        raise ValueError("Independent QKV gates require both kv_states and kv_norms")
    resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
    return run_kernel_function(
        _FusedRank64QkvMessageGateRmsNormCast,
        hidden,
        q_msg,
        k_msg,
        v_msg,
        resolved_eps,
        *q_weights,
        *k_weights,
        *v_weights,
        norm_weight,
        float(norm_eps),
        out_dtype,
        *(kv_states or (None, None)),
        *(kv_norms or (None, None)),
    )


def fused_rank64_message_gate_rms_norm_cast(
    hidden: torch.Tensor,
    message: torch.Tensor,
    eps: float | None,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None,
    fg_weight: torch.Tensor,
    fg_bias: torch.Tensor | None,
    mg_weight: torch.Tensor,
    mg_bias: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Memory-frugal fused message gate + RMSNorm + cast for frozen gate/norm weights."""
    resolved_eps = torch.finfo(torch.float32).eps if eps is None else eps
    return run_kernel_function(
        _FusedRank64MessageGateRmsNormCast,
        hidden,
        message,
        resolved_eps,
        down_weight,
        down_bias,
        fg_weight,
        fg_bias,
        mg_weight,
        mg_bias,
        norm_weight,
        float(norm_eps),
        out_dtype,
    )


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
    if width == 2304:
        sm90_res_mg_cuda.warm_kernels(device)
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
                down_w = torch.zeros(64, 2 * width, device=device, dtype=weight_dtype)
                fg_w = torch.zeros(width, 64, device=device, dtype=weight_dtype)
                mg_w = torch.zeros(width, 64, device=device, dtype=weight_dtype)
                for norm_dtype in dict.fromkeys((dtype, torch.float32)):
                    norm_w = torch.ones(width, device=device, dtype=norm_dtype)
                    out_n = fused_rank64_message_gate_rms_norm_cast(
                        hidden, message, eps, down_w, None, fg_w, None, mg_w, None, norm_w, 1e-6, dtype
                    )
                    torch.autograd.grad(out_n.sum(), (hidden, message))
                    if supports_fused_rank64_qkv_message_gate(
                        hidden, message, message, message, (down_w, down_w, down_w)
                    ):
                        w_pack = (down_w, None, fg_w, None, mg_w, None)
                        q_o, k_o, v_o = fused_rank64_qkv_message_gate_rms_norm_cast(
                            hidden, message, message, message, eps, w_pack, w_pack, w_pack, norm_w, 1e-6, dtype
                        )
                        torch.autograd.grad((q_o + k_o + v_o).sum(), (hidden, message))
                        full = fused_rank64_qkv_message_gate_rms_norm_cast(
                            hidden, message, message, message, eps, w_pack, w_pack, w_pack, norm_w, 1e-6, dtype,
                            kv_states=(hidden, hidden), kv_norms=(norm_w, norm_w),
                        )
                        torch.autograd.grad(sum(full).sum(), (hidden, message))
                        down_b = torch.zeros(64, device=device, dtype=weight_dtype)
                        fg_b = torch.zeros(width, device=device, dtype=weight_dtype)
                        mg_b = torch.zeros(width, device=device, dtype=weight_dtype)
                        wb_pack = (down_w, down_b, fg_w, fg_b, mg_w, mg_b)
                        q_ob, k_ob, v_ob = fused_rank64_qkv_message_gate_rms_norm_cast(
                            hidden, message, message, message, eps, wb_pack, wb_pack, wb_pack, norm_w, 1e-6, dtype
                        )
                        torch.autograd.grad((q_ob + k_ob + v_ob).sum(), (hidden, message))
