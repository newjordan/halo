"""64-aligned masked softcap fused linear cross-entropy.

Align the vocabulary for tensor-core GEMMs without including padding in the loss or gradients.
On SM90 a frozen head can use rowwise FP8 for both GEMMs and quantize d_logits during cross-entropy."""

from __future__ import annotations

import math
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.cuda import get_device_capability

from halo.env import env_flag, env_int
from halo.kernels.fast_lora import quant_rowwise_fp8_2d
from halo.kernels.fused_glu import fast_tanh

_ALIGN_VOCAB = 64
_FP8_DTYPE = torch.float8_e4m3fn
_TARGET_CHUNK_BYTES = 1024 * 1024 * 1024
_FP8_LOGITS_BYTES = 800 * 1024 * 1024  # Plus half as much again for the separate E4M3 gradient.
_INV_LN2 = tl.constexpr(1.4426950408889634)
# Below 1 the FP32 spacing is eps / 2. Round to 1 within half that distance.
_TANH_SATURATION = tl.constexpr(math.atanh(1.0 - torch.finfo(torch.float32).eps / 4))
_BLOCK_V = 4096

_FP8Pair = tuple[torch.Tensor, torch.Tensor]
_fp8_lm_head_cache: dict[tuple[int, int, int, int], tuple[weakref.ref[torch.Tensor], _FP8Pair, _FP8Pair]] = {}


def align64_softcap_flce_enabled() -> bool:
    """Whether the 64-aligned masked softcap fused linear cross-entropy path is enabled (default on)."""
    return env_flag("HALO_ALIGN64_SOFTCAP_FLCE", True)


def aligned_vocab_size(valid_vocab: int, full_vocab: int) -> int | None:
    """Return a 64-aligned padded vocab ``> valid_vocab`` when ``full_vocab >= valid_vocab`` needs alignment."""
    if valid_vocab <= 0 or valid_vocab > full_vocab or valid_vocab % _ALIGN_VOCAB == 0:
        return None
    pad_vocab = ((valid_vocab + _ALIGN_VOCAB - 1) // _ALIGN_VOCAB) * _ALIGN_VOCAB
    if pad_vocab <= full_vocab:
        return pad_vocab
    # Split-tail path: zero-copy 64-aligned main slice [0, floor_64) + tiny padded tail [floor_64, valid_vocab).
    return pad_vocab if valid_vocab > _ALIGN_VOCAB else None


def supports_align64_softcap_flce(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    head_bias: torch.Tensor | None,
    valid_vocab: int | None,
) -> bool:
    """True when ``head_weight`` can be sliced to a 64-aligned padded vocab covering ``valid_vocab`` on CUDA."""
    if not align64_softcap_flce_enabled() or torch.compiler.is_compiling():
        return False
    if valid_vocab is None or head_bias is not None:
        return False
    if not (hidden.is_cuda and head_weight.is_cuda):
        return False
    if hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if head_weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return aligned_vocab_size(valid_vocab, head_weight.shape[0]) is not None


@triton.jit(do_not_specialize=["n_rows", "valid_vocab", "pad_vocab"])
def _masked_softcap_ce_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    pred_ptr,
    stride_row,
    n_rows,
    valid_vocab,
    pad_vocab,
    ignore_index,
    softcap,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    RETURN_PRED: tl.constexpr,
    BLOCK_V: tl.constexpr,
    WRITE_FP8_GRAD: tl.constexpr = False,
    grad_fp8_ptr=None,
    grad_scale_ptr=None,
):
    row = tl.program_id(0)
    # Load through the aligned physical row for vector transactions. Only valid logits enter either reduction.
    pad_vocab = tl.multiple_of(pad_vocab, 64)
    if row >= n_rows:
        # Tensor-core padding participates in d_hidden's GEMM, not in the loss or prediction tensors.
        if WRITE_FP8_GRAD:
            tl.store(grad_scale_ptr + row, 1.0)
            for v0 in range(0, pad_vocab, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                tl.store(grad_fp8_ptr + row.to(tl.int64) * pad_vocab + offs, 0.0, mask=offs < pad_vocab)
        return

    row_ptr = logits_ptr + row.to(tl.int64) * stride_row
    grad_ptr = grad_fp8_ptr + row.to(tl.int64) * pad_vocab if WRITE_FP8_GRAD else row_ptr
    tgt = tl.load(targets_ptr + row).to(tl.int64)
    offs_base = tl.arange(0, BLOCK_V)

    if tgt == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if RETURN_PRED:
            tl.store(pred_ptr + row, -1)
        if WRITE_GRAD:
            if WRITE_FP8_GRAD:
                tl.store(grad_scale_ptr + row, 1.0)
            zeros = tl.zeros([BLOCK_V], dtype=grad_ptr.dtype.element_ty)
            for v0 in range(0, pad_vocab, BLOCK_V):
                offs = v0 + offs_base
                tl.store(grad_ptr + offs, zeros, mask=offs < pad_vocab)
        return

    # Pass 1: streaming max, sum(exp), and optional argmax over [0, valid_vocab).
    m_i = -float("inf")
    d_i = 0.0
    best_val = -float("inf")
    best_idx = tl.zeros([], dtype=tl.int32)

    for v0 in range(0, valid_vocab, BLOCK_V):
        offs = v0 + offs_base
        in_valid = offs < valid_vocab
        raw = tl.load(row_ptr + offs, mask=offs < pad_vocab, other=0.0).to(tl.float32)
        logit = softcap * fast_tanh(raw * inv_softcap) if HAS_SOFTCAP else raw
        logit_masked = tl.where(in_valid, logit, -float("inf"))
        tile_max = tl.max(logit_masked, axis=0)
        if RETURN_PRED:
            # tanh.approx saturates early. Rank by the monotone input, tying only at FP32 saturation.
            if HAS_SOFTCAP:
                limit = softcap * _TANH_SATURATION
                scores = tl.where(in_valid, tl.clamp(raw, -limit, limit), -float("inf"))
            else:
                scores = logit_masked
            tile_best, tile_arg = tl.max(scores, axis=0, return_indices=True)
            is_better = tile_best > best_val
            best_idx = tl.where(is_better, v0 + tile_arg, best_idx)
            best_val = tl.where(is_better, tile_best, best_val)
        new_m = tl.maximum(m_i, tile_max)
        d_i = d_i * tl.exp2((m_i - new_m) * _INV_LN2) + tl.sum(tl.exp2((logit_masked - new_m) * _INV_LN2), axis=0)
        m_i = new_m

    lse = m_i + tl.log(d_i)
    raw_t = tl.load(row_ptr + tgt).to(tl.float32)
    tgt_logit = softcap * fast_tanh(raw_t * inv_softcap) if HAS_SOFTCAP else raw_t
    tl.store(loss_ptr + row, lse - tgt_logit)
    if RETURN_PRED:
        tl.store(pred_ptr + row, best_idx.to(tl.int64))

    if not WRITE_GRAD:
        return

    if WRITE_FP8_GRAD:
        # Each non-target probability is at most their sum, 1 - p_tgt. Softcapping only shrinks |grad|.
        p_tgt = tl.exp2((tgt_logit - lse) * _INV_LN2)
        bound = tl.maximum(1.0 - p_tgt, 1e-6)
        tl.store(grad_scale_ptr + row, bound / 448.0)
        inv_scale = 448.0 / bound

    # Revisit the last tiles first while their logits are still hot. The gradient has no inter-tile reduction.
    tiles = tl.cdiv(pad_vocab, BLOCK_V)
    for tile in range(tiles):
        offs = (tiles - 1 - tile) * BLOCK_V + offs_base
        in_pad = offs < pad_vocab
        in_valid = offs < valid_vocab
        raw = tl.load(row_ptr + offs, mask=in_pad, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = fast_tanh(raw * inv_softcap)
            logit = softcap * t
        else:
            logit = raw
        p = tl.exp2((logit - lse) * _INV_LN2)
        grad = p - tl.where(offs.to(tl.int64) == tgt, 1.0, 0.0)
        if HAS_SOFTCAP:
            grad *= 1.0 - t * t
        grad = tl.where(in_valid, grad, 0.0)
        if WRITE_FP8_GRAD:
            grad = tl.clamp(grad * inv_scale, -448.0, 448.0)
        tl.store(grad_ptr + offs, grad.to(grad_ptr.dtype.element_ty), mask=in_pad)


@triton.jit(do_not_specialize=["n_rows", "valid_vocab", "pad_vocab"])
def _masked_softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    pred_ptr,
    stride_row,
    n_rows,
    valid_vocab,
    pad_vocab,
    ignore_index,
    softcap,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    RETURN_PRED: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Keep the in-place launch signature for offline compilation, which doesn't bind default arguments.
    _masked_softcap_ce_kernel(
        logits_ptr, targets_ptr, loss_ptr, pred_ptr, stride_row, n_rows, valid_vocab, pad_vocab,
        ignore_index, softcap, inv_softcap, HAS_SOFTCAP, WRITE_GRAD, RETURN_PRED, BLOCK_V,
    )


def _chunk_rows(n_rows: int, pad_vocab: int, elem_bytes: int, *, fp8: bool = False) -> int:
    budget = _FP8_LOGITS_BYTES if fp8 else _TARGET_CHUNK_BYTES
    raw = budget // (pad_vocab * elem_bytes)
    # Keep full chunks on 64-row tiles and reserve room for the last FP8 GEMM's M padding.
    aligned = max(64, raw // 64 * 64)
    return min(triton.cdiv(n_rows, 16) * 16 if fp8 else n_rows, aligned)


def _quantize_lm_head_weight(weight: torch.Tensor, *, pad_rows: int = 0, pad_cols: int = 0) -> _FP8Pair:
    """Return a column-major FP8 right operand and FP32 column scales without a full FP32 copy."""
    lo, hi = torch.aminmax(weight, dim=1, keepdim=True)
    amax = torch.maximum(-lo, hi).float().clamp_min_(1e-12)
    rows, cols = weight.shape
    quantized = torch.empty((rows + pad_rows, cols + pad_cols), device=weight.device, dtype=_FP8_DTYPE)
    torch.mul(weight, 448.0 / amax, out=quantized[:rows, :cols])
    scale = amax / 448.0
    # The physical head can end at valid_vocab. Pad the cached operands, not a full BF16 copy.
    if pad_rows:
        quantized[rows:].zero_()
        scale = F.pad(scale, (0, 0, 0, pad_rows), value=1.0)
    if pad_cols:
        quantized[:, cols:].zero_()
    return quantized.t(), scale.t()


def _fp8_lm_head_weights(
    head_weight: torch.Tensor, pad_vocab: int, valid_vocab: int | None = None
) -> tuple[_FP8Pair, _FP8Pair]:
    """Cache both GEMM layouts on the frozen parameter, not its short-lived padded slice."""
    rows = min(pad_vocab, head_weight.shape[0]) if valid_vocab is None else valid_vocab
    key = (id(head_weight), head_weight._version, pad_vocab, rows)
    hit = _fp8_lm_head_cache.get(key)
    if hit is not None and hit[0]() is head_weight and hit[1][0].device == head_weight.device:
        return hit[1], hit[2]
    if head_weight.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm the frozen FP8 lm_head with a forward pass before CUDA graph capture")
    for stale in tuple(_fp8_lm_head_cache):
        if stale[0] == key[0] and stale[1] != key[1]:
            del _fp8_lm_head_cache[stale]
    # Masked logits have zero gradient, but a padded weight outlier would still set the transposed FP8 scale.
    weight = head_weight[:rows].to(torch.bfloat16)
    tail = pad_vocab - weight.shape[0]
    fwd = _quantize_lm_head_weight(weight, pad_rows=tail)
    bwd = _quantize_lm_head_weight(weight.t(), pad_cols=tail)
    ref = weakref.ref(head_weight, lambda _: _fp8_lm_head_cache.pop(key, None))
    _fp8_lm_head_cache[key] = (ref, fwd, bwd)
    return fwd, bwd


class _Align64SoftcapFLCE(Function):
    """Chunked 64-aligned vocab GEMM + in-place masked softcap cross-entropy returning ``(loss_sum, predicted)``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        head_weight: torch.Tensor,
        targets: torch.Tensor,
        valid_vocab: int,
        pad_vocab: int,
        softcap: float | None,
        ignore_index: int,
        return_predicted_tokens: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, hidden_dim = hidden.shape
        if n_rows == 0:
            zero = hidden.new_zeros((), dtype=torch.float32)
            pred = targets.new_empty((0,))
            ctx.hidden_dtype = hidden.dtype
            ctx.weight_dtype = head_weight.dtype
            ctx.save_for_backward(
                hidden.new_empty((0, hidden_dim)) if ctx.needs_input_grad[0] else None,
                head_weight.new_zeros(head_weight.shape) if ctx.needs_input_grad[1] else None,
            )
            return zero, pred

        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else head_weight.dtype
        hidden_c = hidden.to(compute_dtype).contiguous()
        targets_c = targets.contiguous()
        need_dh, need_dw = ctx.needs_input_grad[:2]
        split_tail = head_weight.shape[0] < pad_vocab
        # A shifted 1k sequence has 1023 targets but runs a 1024-row FP8 GEMM. Use its actual M
        # for the split-tail crossover; loss and d_hidden still cover only the unpadded rows.
        gemm_rows = triton.cdiv(n_rows, 16) * 16 if split_tail else n_rows
        use_fp8 = (
            need_dh
            and not need_dw
            and compute_dtype == torch.bfloat16
            and hidden_dim % 16 == 0
            and pad_vocab % 16 == 0
            and env_flag("HALO_SM90_FP8_LM_HEAD", True)
            and gemm_rows >= env_int("HALO_SM90_FP8_LM_HEAD_MIN_ROWS", 1024)
            and hidden.is_cuda
            and get_device_capability(hidden.device)[0] == 9
        )
        c_rows = _chunk_rows(n_rows, pad_vocab, hidden_c.element_size(), fp8=use_fp8)
        if use_fp8:
            (wf_t, sf_t), (wb_t, sb_t) = _fp8_lm_head_weights(head_weight, pad_vocab, valid_vocab)
            fast_accum = env_flag("HALO_SM90_FP8_LM_HEAD_FAST_ACCUM", True)
            grad_fp8 = torch.empty((c_rows, pad_vocab), device=hidden.device, dtype=_FP8_DTYPE)
            grad_scale = torch.empty((c_rows, 1), device=hidden.device, dtype=torch.float32)
            ce_kernel = _masked_softcap_ce_kernel
            ce_args = {"WRITE_FP8_GRAD": True, "grad_fp8_ptr": grad_fp8, "grad_scale_ptr": grad_scale}
        else:
            ce_kernel = _masked_softcap_ce_inplace_kernel
            ce_args = {}
            main_vocab = valid_vocab // _ALIGN_VOCAB * _ALIGN_VOCAB if split_tail else pad_vocab
            w_main = head_weight[:main_vocab].to(compute_dtype).contiguous()
            w_main_t = w_main.t()
            if split_tail:
                w_tail_pad = w_main.new_zeros((_ALIGN_VOCAB, hidden_dim))
                w_tail_pad[: valid_vocab - main_vocab].copy_(head_weight[main_vocab:valid_vocab])
                w_tail_pad_t = w_tail_pad.t()

        logits_buf = torch.empty((c_rows, pad_vocab), device=hidden_c.device, dtype=hidden_c.dtype)
        loss_rows = torch.empty((n_rows,), device=hidden_c.device, dtype=torch.float32)
        pred_rows = (
            torch.empty((n_rows,), device=hidden_c.device, dtype=torch.long)
            if return_predicted_tokens
            else torch.empty((1,), device=hidden_c.device, dtype=torch.long)
        )
        dh_rows = triton.cdiv(n_rows, 16) * 16 if use_fp8 else n_rows
        d_hidden = hidden_c.new_empty((dh_rows, hidden_dim)) if need_dh else None
        d_weight = torch.zeros(head_weight.shape, device=hidden.device, dtype=compute_dtype) if need_dw else None

        has_softcap = softcap is not None
        sc_val = float(softcap) if has_softcap else 1.0
        inv_sc = (1.0 / sc_val) if has_softcap else 1.0

        for start in range(0, n_rows, c_rows):
            end = min(start + c_rows, n_rows)
            cur = end - start
            cur_pad = triton.cdiv(cur, 16) * 16 if use_fp8 else cur
            buf = logits_buf[:cur_pad]
            h_chunk = hidden_c[start:end]
            if use_fp8:
                if cur_pad != cur:
                    h_chunk = F.pad(h_chunk, (0, 0, 0, cur_pad - cur))
                h_fp8, h_scale = quant_rowwise_fp8_2d(h_chunk)
                torch._scaled_mm(
                    h_fp8, wf_t, scale_a=h_scale, scale_b=sf_t, out_dtype=compute_dtype,
                    use_fast_accum=fast_accum, out=buf,
                )
            elif split_tail:
                torch.mm(h_chunk, w_main_t, out=buf[:, :main_vocab])
                torch.mm(h_chunk, w_tail_pad_t, out=buf[:, main_vocab:])
            else:
                torch.mm(h_chunk, w_main_t, out=buf)
            ce_kernel[(cur_pad,)](
                buf,
                targets_c[start:end],
                loss_rows[start:end],
                pred_rows[start:end] if return_predicted_tokens else pred_rows,
                buf.stride(0),
                cur,
                valid_vocab,
                pad_vocab,
                ignore_index,
                sc_val,
                inv_sc,
                HAS_SOFTCAP=has_softcap,
                WRITE_GRAD=need_dh or need_dw,
                RETURN_PRED=return_predicted_tokens,
                BLOCK_V=_BLOCK_V,
                num_warps=8,
                **ce_args,
            )
            if use_fp8:
                torch._scaled_mm(
                    grad_fp8[:cur_pad], wb_t, scale_a=grad_scale[:cur_pad], scale_b=sb_t, out_dtype=compute_dtype,
                    use_fast_accum=fast_accum, out=d_hidden[start : start + cur_pad],
                )
            elif need_dh:
                if split_tail:
                    dh_chunk = d_hidden[start:end]
                    torch.mm(buf[:, :main_vocab], w_main, out=dh_chunk)
                    dh_chunk.addmm_(buf[:, main_vocab:], w_tail_pad)
                else:
                    torch.mm(buf, w_main, out=d_hidden[start:end])
            if need_dw:
                if split_tail:
                    d_weight[:main_vocab].addmm_(buf[:, :main_vocab].t(), h_chunk)
                    d_weight[main_vocab:valid_vocab].addmm_(buf[:, main_vocab:valid_vocab].t(), h_chunk)
                else:
                    d_weight[:pad_vocab].addmm_(buf.t(), h_chunk)

        loss_sum = loss_rows.sum(dtype=torch.float32)
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = head_weight.dtype
        ctx.save_for_backward(d_hidden[:n_rows] if need_dh else None, d_weight)
        ctx.mark_non_differentiable(pred_rows)
        return loss_sum, pred_rows if return_predicted_tokens else targets.new_empty((0,))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_pred: torch.Tensor):
        d_hidden, d_weight = ctx.saved_tensors
        # A rank-one FP32 operand promotes the multiply, unlike a wrapped scalar. TensorIterator
        # converts directly into the requested dtype without materializing two FP32 gradient planes.
        scale = grad_loss.float().view(1)
        gh = (
            torch.mul(d_hidden, scale, out=torch.empty_like(d_hidden, dtype=ctx.hidden_dtype))
            if d_hidden is not None
            else None
        )
        gw = (
            torch.mul(d_weight, scale, out=torch.empty_like(d_weight, dtype=ctx.weight_dtype))
            if d_weight is not None
            else None
        )
        return gh, gw, None, None, None, None, None, None


def align64_softcap_flce_sum(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_vocab: int,
    softcap: float | None = None,
    ignore_index: int = -100,
    return_predicted_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute summed fp32 cross-entropy and optional predicted tokens using 64-aligned GEMMs over ``head_weight``."""
    pad_vocab = aligned_vocab_size(valid_vocab, head_weight.shape[0])
    if pad_vocab is None:
        raise ValueError(f"Cannot align valid_vocab={valid_vocab} inside head_weight rows={head_weight.shape[0]}")
    return _Align64SoftcapFLCE.apply(
        hidden, head_weight, targets, valid_vocab, pad_vocab, softcap, ignore_index, return_predicted_tokens
    )
