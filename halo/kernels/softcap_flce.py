"""64-aligned masked softcap fused linear cross-entropy for Blackwell SM100.

Slices padded embedding tables to ``align_up(valid_vocab, 64)`` so cuBLAS stays on SM100 Tensor Cores (~3.3x faster
on B200) while masking columns ``[valid_vocab, pad_vocab)`` to ``-inf`` in forward and ``0`` in backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_ALIGN_VOCAB = 64
_TARGET_CHUNK_BYTES = 1600 * 1024 * 1024
_BLOCK_V = 4096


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
    row = tl.program_id(0)
    if row >= n_rows:
        return

    row_ptr = logits_ptr + row.to(tl.int64) * stride_row
    tgt = tl.load(targets_ptr + row).to(tl.int64)
    offs_base = tl.arange(0, BLOCK_V)

    if tgt == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if RETURN_PRED:
            tl.store(pred_ptr + row, -1)
        if WRITE_GRAD:
            zeros = tl.zeros([BLOCK_V], dtype=logits_ptr.dtype.element_ty)
            for v0 in range(0, pad_vocab, BLOCK_V):
                offs = v0 + offs_base
                tl.store(row_ptr + offs, zeros, mask=offs < pad_vocab)
        return

    # Pass 1: streaming max, sum(exp), and optional argmax over [0, valid_vocab).
    m_i = -float("inf")
    d_i = 0.0
    best_val = -float("inf")
    best_idx = tl.zeros([], dtype=tl.int32)

    for v0 in range(0, valid_vocab, BLOCK_V):
        offs = v0 + offs_base
        in_valid = offs < valid_vocab
        raw = tl.load(row_ptr + offs, mask=in_valid, other=0.0).to(tl.float32)
        logit = softcap * tl.extra.cuda.libdevice.tanh(raw * inv_softcap) if HAS_SOFTCAP else raw
        logit_masked = tl.where(in_valid, logit, -float("inf"))
        tile_max = tl.max(logit_masked, axis=0)
        if RETURN_PRED:
            is_better = tile_max > best_val
            tile_arg = v0 + tl.argmax(logit_masked, axis=0).to(tl.int32)
            best_idx = tl.where(is_better, tile_arg, best_idx)
            best_val = tl.where(is_better, tile_max, best_val)
        new_m = tl.maximum(m_i, tile_max)
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.exp(logit_masked - new_m), axis=0)
        m_i = new_m

    lse = m_i + tl.log(d_i)
    raw_t = tl.load(row_ptr + tgt).to(tl.float32)
    tgt_logit = softcap * tl.extra.cuda.libdevice.tanh(raw_t * inv_softcap) if HAS_SOFTCAP else raw_t
    tl.store(loss_ptr + row, lse - tgt_logit)
    if RETURN_PRED:
        tl.store(pred_ptr + row, best_idx.to(tl.int64))

    if not WRITE_GRAD:
        return

    # Pass 2: write exact d_logits in-place over [0, valid_vocab) and exact 0 over [valid_vocab, pad_vocab).
    for v0 in range(0, pad_vocab, BLOCK_V):
        offs = v0 + offs_base
        in_pad = offs < pad_vocab
        in_valid = offs < valid_vocab
        raw = tl.load(row_ptr + offs, mask=in_valid, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = tl.extra.cuda.libdevice.tanh(raw * inv_softcap)
            logit = softcap * t
            p = tl.where(in_valid, tl.exp(logit - lse), 0.0)
            g = p - tl.where(offs.to(tl.int64) == tgt, 1.0, 0.0)
            grad = tl.where(in_valid, g * (1.0 - t * t), 0.0)
        else:
            p = tl.where(in_valid, tl.exp(raw - lse), 0.0)
            g = p - tl.where(offs.to(tl.int64) == tgt, 1.0, 0.0)
            grad = tl.where(in_valid, g, 0.0)
        tl.store(row_ptr + offs, grad.to(logits_ptr.dtype.element_ty), mask=in_pad)


def _chunk_rows(n_rows: int, pad_vocab: int, elem_bytes: int) -> int:
    raw = max(256, _TARGET_CHUNK_BYTES // max(1, pad_vocab * max(1, elem_bytes)))
    # Align chunk rows down to multiple of 64 for optimal SM100 GEMM tiling.
    aligned = max(64, (raw // 64) * 64)
    return min(n_rows, aligned)


class _Align64SoftcapFLCE(Function):
    """Chunked 64-aligned vocab GEMM + in-place masked softcap cross-entropy returning ``(loss_sum, predicted)``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight_in: torch.Tensor,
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
            ctx.weight_dtype = weight_in.dtype
            ctx.save_for_backward(
                hidden.new_empty((0, hidden_dim)) if ctx.needs_input_grad[0] else None,
                weight_in.new_zeros(weight_in.shape) if ctx.needs_input_grad[1] else None,
            )
            return zero, pred

        if torch.is_autocast_enabled("cuda"):
            compute_dtype = torch.get_autocast_dtype("cuda")
        elif hidden.dtype == weight_in.dtype:
            compute_dtype = hidden.dtype
        else:
            compute_dtype = weight_in.dtype
        hidden_c = hidden.to(compute_dtype).contiguous()
        weight_c = weight_in.to(compute_dtype).contiguous()
        targets_c = targets.contiguous()

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        write_grad = need_dh or need_dw

        # Direct padded slice when weight_in already holds pad_vocab rows; otherwise split into zero-copy
        # 64-aligned main [0, main_vocab) + tiny 64-row zero-padded tail [main_vocab, valid_vocab).
        split_tail = weight_c.shape[0] < pad_vocab
        main_vocab = (valid_vocab // _ALIGN_VOCAB) * _ALIGN_VOCAB
        if split_tail:
            w_main = weight_c[:main_vocab]
            w_main_t = w_main.t()
            tail_rows = valid_vocab - main_vocab
            w_tail_pad = torch.zeros((_ALIGN_VOCAB, hidden_dim), device=weight_c.device, dtype=weight_c.dtype)
            w_tail_pad[:tail_rows].copy_(weight_c[main_vocab:valid_vocab])
            w_tail_pad_t = w_tail_pad.t()
        else:
            w_main = weight_c
            w_main_t = weight_c.t()
            w_tail_pad = None
            w_tail_pad_t = None

        c_rows = _chunk_rows(n_rows, pad_vocab, hidden_c.element_size())
        logits_buf = torch.empty((c_rows, pad_vocab), device=hidden_c.device, dtype=hidden_c.dtype)
        loss_rows = torch.empty((n_rows,), device=hidden_c.device, dtype=torch.float32)
        pred_rows = (
            torch.empty((n_rows,), device=hidden_c.device, dtype=torch.long)
            if return_predicted_tokens
            else torch.empty((1,), device=hidden_c.device, dtype=torch.long)
        )
        d_hidden = torch.empty_like(hidden_c) if need_dh else None
        d_weight = torch.zeros_like(weight_c) if need_dw else None

        has_softcap = softcap is not None
        sc_val = float(softcap) if has_softcap else 1.0
        inv_sc = (1.0 / sc_val) if has_softcap else 1.0

        for start in range(0, n_rows, c_rows):
            end = min(start + c_rows, n_rows)
            cur = end - start
            buf = logits_buf[:cur]
            h_chunk = hidden_c[start:end]
            if split_tail:
                torch.mm(h_chunk, w_main_t, out=buf[:, :main_vocab])
                torch.mm(h_chunk, w_tail_pad_t, out=buf[:, main_vocab:])
            else:
                torch.mm(h_chunk, w_main_t, out=buf)
            _masked_softcap_ce_inplace_kernel[(cur,)](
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
                WRITE_GRAD=write_grad,
                RETURN_PRED=return_predicted_tokens,
                BLOCK_V=_BLOCK_V,
                num_warps=8,
            )
            if need_dh:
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
                    d_weight.addmm_(buf.t(), h_chunk)

        loss_sum = loss_rows.sum(dtype=torch.float32)
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight_in.dtype
        ctx.save_for_backward(d_hidden, d_weight)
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
    weight_in = head_weight[:pad_vocab] if pad_vocab <= head_weight.shape[0] else head_weight[:valid_vocab]
    return _Align64SoftcapFLCE.apply(
        hidden, weight_in, targets, valid_vocab, pad_vocab, softcap, ignore_index, return_predicted_tokens
    )
