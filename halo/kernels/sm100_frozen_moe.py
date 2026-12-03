"""Blackwell SM100 frozen-expert MoE engine for Inkling 2 / Inkling-2-Mini.

Supports ``triton_bf16`` (bit-exact zero-gather TMA ``triton_kernels.matmul`` with fused pass-1 scatter) and
``deepgemm_fp8`` (isometric 128x128 FP8 frozen banks sharing one weight copy across forward and dgrad)."""

from __future__ import annotations

import weakref

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag, env_str
from halo.kernels.fused_glu import GluCombine
from halo.kernels.lowp.deepgemm import (
    _deep_gemm,
    _launch,
    _row_layout,
    deepgemm_available,
    ensure_contiguous_alignment,
)
from halo.kernels.lowp.deepgemm_cast_triton import GRADIENT_AMAX_FLOOR, cast_rows_to_fp8, cast_weight_blocks_to_fp8
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert

_BLOCK_H = 1024
_BLOCK_SCATTER = 1024

_triton_kernels_available: bool | None = None
_triton_matmul = None
_triton_precision_config = None
_triton_make_ragged = None

# Cache of 128x128 FP8 quantized frozen weights keyed by (param weakref, version), so frozen weights cast once.
_fp8_frozen_cache: dict[int, tuple[weakref.ref[torch.Tensor], int, tuple[torch.Tensor, torch.Tensor]]] = {}


def _load_triton_kernels():
    global _triton_kernels_available, _triton_matmul, _triton_precision_config, _triton_make_ragged
    if _triton_kernels_available is not None:
        return _triton_kernels_available
    try:
        from triton_kernels.matmul import PrecisionConfig, matmul  # noqa: PLC0415
        from triton_kernels.tensor_details.ragged_tensor import make_ragged_tensor_metadata  # noqa: PLC0415

        _triton_matmul = matmul
        _triton_precision_config = PrecisionConfig
        _triton_make_ragged = make_ragged_tensor_metadata
        _triton_kernels_available = True
    except Exception:
        _triton_kernels_available = False
    return _triton_kernels_available


def sm100_frozen_moe_mode() -> str:
    """Active frozen-expert SM100 backend: ``off`` | ``triton_bf16`` | ``deepgemm_fp8``."""
    if not env_flag("HALO_SM100_FROZEN_MOE", False):
        return "off"
    mode = (env_str("HALO_SM100_FROZEN_MOE_MODE") or "triton_bf16").strip().lower()
    if mode in ("0", "false", "off", "none"):
        return "off"
    if mode not in ("triton_bf16", "deepgemm_fp8"):
        raise ValueError(f"HALO_SM100_FROZEN_MOE_MODE must be 'off', 'triton_bf16', or 'deepgemm_fp8', got {mode!r}")
    return mode


def supports_sm100_frozen_moe(
    tokens: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    mode: str | None = None,
) -> bool:
    """Whether the frozen-expert SM100 MoE path can run these tensors."""
    active = sm100_frozen_moe_mode() if mode is None else mode
    if active == "off":
        return False
    if not (tokens.is_cuda and gate_up_proj.is_cuda and down_proj.is_cuda):
        return False
    if tokens.dtype != torch.bfloat16 or gate_up_proj.dtype != torch.bfloat16 or down_proj.dtype != torch.bfloat16:
        return False
    if gate_up_proj.requires_grad or down_proj.requires_grad:
        return False
    if torch.compiler.is_compiling():
        return False
    major, _ = torch.cuda.get_device_capability(tokens.device)
    if major < 10:
        return False
    if active == "triton_bf16":
        return _load_triton_kernels()
    if active == "deepgemm_fp8":
        return deepgemm_available() and gate_up_proj.shape[1] % 128 == 0 and down_proj.shape[1] % 128 == 0
    return False


@triton.jit(do_not_specialize=["n_slots"])
def _invert_inv_map_kernel(inv_map_ptr, scatter_slot_ptr, n_slots, BLOCK: tl.constexpr):
    """Build ``scatter_slot_idx[sorted_pos] = slot_idx`` from ``inv_map[slot_idx] = sorted_pos``."""
    slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = slot < n_slots
    sorted_pos = tl.load(inv_map_ptr + slot, mask=mask, other=-1).to(tl.int64)
    valid = mask & (sorted_pos >= 0)
    tl.store(scatter_slot_ptr + sorted_pos, slot.to(tl.int32), mask=valid)


@triton.jit(do_not_specialize=["num_tokens"])
def _reduce_topk_rows_kernel(
    src_ptr,
    out_ptr,
    num_tokens,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Coalesced fp32 sum across ``TOP_K`` contiguous slots per token: ``out[t, h] = sum_k src[t * TOP_K + k, h]``."""
    token = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    base = token * TOP_K * hidden + h_offs
    for k in tl.static_range(TOP_K):
        acc += tl.load(src_ptr + base + k * hidden, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + token * hidden + h_offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def build_scatter_slot_idx(inv_map: torch.Tensor, n_sorted: int) -> torch.Tensor:
    """``scatter_slot_idx[sorted_pos] = token_idx * top_k + k`` (int32), zero host sync."""
    flat_inv = inv_map.reshape(-1).contiguous()
    n_slots = flat_inv.numel()
    if n_sorted == 0:
        return torch.empty(0, dtype=torch.int32, device=inv_map.device)
    if not inv_map.is_cuda:
        out = torch.empty(n_sorted, dtype=torch.int32, device=inv_map.device)
        valid = flat_inv >= 0
        slots = torch.arange(n_slots, dtype=torch.int32, device=inv_map.device)[valid]
        out[flat_inv[valid].long()] = slots
        return out
    out = torch.empty(n_sorted, dtype=torch.int32, device=inv_map.device)
    grid = (triton.cdiv(n_slots, _BLOCK_SCATTER),)
    _invert_inv_map_kernel[grid](flat_inv, out, n_slots, BLOCK=_BLOCK_SCATTER)
    return out


def reduce_topk_rows(scattered: torch.Tensor, num_tokens: int, top_k: int) -> torch.Tensor:
    """Coalesced fp32 reduction of ``[num_tokens * top_k, hidden]`` -> ``[num_tokens, hidden]``."""
    hidden = scattered.shape[-1]
    if num_tokens == 0:
        return scattered.new_empty((0, hidden))
    if not scattered.is_cuda:
        return scattered.view(num_tokens, top_k, hidden).sum(dim=1, dtype=torch.float32).to(scattered.dtype)
    out = scattered.new_empty((num_tokens, hidden))
    grid = (num_tokens, triton.cdiv(hidden, _BLOCK_H))
    _reduce_topk_rows_kernel[grid](scattered, out, num_tokens, hidden, TOP_K=top_k, BLOCK_H=_BLOCK_H)
    return out


def _offs_to_slice_sizes(offs: torch.Tensor) -> torch.Tensor:
    offs_i32 = offs.to(torch.int32)
    return torch.diff(offs_i32, prepend=offs_i32.new_zeros(1))


class _TritonFrozenGatherGroupedMM(Function):
    """``out = tokens[gather_indx] @ W_e`` for frozen ``W`` via SM100 TMA ``triton_kernels.matmul``.

    Forward eliminates ``MoEGatherPermute`` and its sorted-input buffer; backward computes ``d_tokens`` directly via
    ``d_out @ W_e^T`` with hardware TMA ``scatter_indx`` + coalesced fp32 top-k reduction.
    """

    @staticmethod
    def forward(ctx, tokens, weight, ragged_meta, gather_indx, scatter_slot_idx, top_k: int):
        pc = _triton_precision_config()
        out = _triton_matmul(
            tokens.contiguous(),
            weight,
            None,
            a_ragged_metadata=ragged_meta,
            gather_indx=gather_indx,
            precision_config=pc,
        )
        ctx.ragged_meta = ragged_meta
        ctx.top_k = top_k
        ctx.num_tokens = tokens.shape[0]
        ctx.save_for_backward(weight, scatter_slot_idx)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        weight, scatter_slot_idx = ctx.saved_tensors
        pc = _triton_precision_config()
        d_scattered = _triton_matmul(
            grad_output.contiguous(),
            weight.transpose(-2, -1),
            None,
            a_ragged_metadata=ctx.ragged_meta,
            scatter_indx=scatter_slot_idx,
            precision_config=pc,
        )
        d_tokens = reduce_topk_rows(d_scattered, ctx.num_tokens, ctx.top_k)
        return d_tokens, None, None, None, None, None


class _TritonFrozenGroupedMM(Function):
    """``out = x @ W_e`` for frozen ``W`` via SM100 persistent TMA ``triton_kernels.matmul`` (no wgrad)."""

    @staticmethod
    def forward(ctx, x, weight, ragged_meta):
        pc = _triton_precision_config()
        out = _triton_matmul(x.contiguous(), weight, None, a_ragged_metadata=ragged_meta, precision_config=pc)
        ctx.ragged_meta = ragged_meta
        ctx.save_for_backward(weight)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (weight,) = ctx.saved_tensors
        pc = _triton_precision_config()
        grad_x = _triton_matmul(
            grad_output.contiguous(),
            weight.transpose(-2, -1),
            None,
            a_ragged_metadata=ctx.ragged_meta,
            precision_config=pc,
        )
        return grad_x, None, None


def _get_cached_fp8_frozen_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    key = id(w)
    ver = w._version
    hit = _fp8_frozen_cache.get(key)
    if hit is not None:
        ref, cached_ver, op = hit
        if ref() is w and cached_ver == ver:
            return op
    op = cast_weight_blocks_to_fp8(w)
    _fp8_frozen_cache[key] = (weakref.ref(w), ver, op)
    return op


class _DeepGEMMFrozenGroupedMM(Function):
    """Isometric 128x128 FP8 frozen-expert grouped GEMM (``NN`` forward, ``NT`` dgrad, zero wgrad/tile-cache)."""

    @staticmethod
    def forward(ctx, x, weight, offs, w_fp8):
        deep_gemm, _ = _deep_gemm()
        ensure_contiguous_alignment()
        layout = _row_layout(offs, x.shape[0], weight.shape[0])
        a_op = cast_rows_to_fp8(x, layout.src, weight.shape[1])
        d = x.new_empty(layout.rows, weight.shape[2], dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nn_contiguous,
            a_op,
            w_fp8,
            d,
            layout.m_indices,
            what=f"frozen fp8 fwd M={layout.rows} N={weight.shape[2]} K={weight.shape[1]}",
        )
        ctx.layout = layout
        ctx.w_fp8 = w_fp8
        ctx.k = weight.shape[1]
        return d.index_select(0, layout.dst)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        deep_gemm, _ = _deep_gemm()
        layout = ctx.layout
        d = grad_output.new_empty(layout.rows, ctx.k, dtype=torch.bfloat16)
        _launch(
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous,
            cast_rows_to_fp8(grad_output, layout.src, grad_output.shape[1], GRADIENT_AMAX_FLOOR),
            ctx.w_fp8,
            d,
            layout.m_indices,
            what=f"frozen fp8 dgrad M={layout.rows} N={ctx.k} K={grad_output.shape[1]}",
        )
        return d.index_select(0, layout.dst), None, None, None


def _run_glu_packed(gate_up: torch.Tensor, glu_combine: GluCombine) -> torch.Tensor:
    return glu_combine.packed(gate_up)


def sm100_frozen_moe_forward(
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    glu_combine: GluCombine,
    num_local_experts: int,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None = None,
    mode: str | None = None,
) -> torch.Tensor:
    """Execute frozen-expert Inkling 2 MoE on Blackwell SM100.

    Preserves exact routing semantics, fp32 softcapped SwiGLU, and router-weight gradients while avoiding sorted-token
    gather allocation and (in no-grad checkpoint pass 1) fusing router-weight multiply + TMA scatter into ``down_proj``.
    """
    active = sm100_frozen_moe_mode() if mode is None else mode
    num_tokens, top_k = experts.shape
    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_local_experts, recv_counts
    )
    n_sorted = int(sorted_token_idx.shape[0])
    if n_sorted == 0:
        return tokens.new_zeros((num_tokens, tokens.shape[-1]), dtype=output_dtype)

    tokens_bf16 = tokens.to(output_dtype)
    weights_bf16 = sorted_weights.to(output_dtype)

    if active == "triton_bf16":
        _load_triton_kernels()
        slice_sizes = _offs_to_slice_sizes(offs)
        ragged_meta = _triton_make_ragged(slice_sizes, n_sorted)
        gather_i32 = sorted_token_idx.to(torch.int32).contiguous()
        scatter_slot_idx = build_scatter_slot_idx(inv_map, n_sorted)

        if not torch.is_grad_enabled():
            pc = _triton_precision_config()
            gate_up = _triton_matmul(
                tokens_bf16.contiguous(),
                gate_up_proj,
                None,
                a_ragged_metadata=ragged_meta,
                gather_indx=gather_i32,
                precision_config=pc,
            )
            glu_out = _run_glu_packed(gate_up, glu_combine)
            del gate_up
            scattered = _triton_matmul(
                glu_out.contiguous(),
                down_proj,
                None,
                a_ragged_metadata=ragged_meta,
                gammas=weights_bf16.contiguous(),
                scatter_indx=scatter_slot_idx,
                precision_config=pc,
            )
            return reduce_topk_rows(scattered, num_tokens, top_k)

        gate_up = _TritonFrozenGatherGroupedMM.apply(
            tokens_bf16, gate_up_proj, ragged_meta, gather_i32, scatter_slot_idx, top_k
        )
        glu_out = _run_glu_packed(gate_up, glu_combine)
        expert_out = _TritonFrozenGroupedMM.apply(glu_out, down_proj, ragged_meta)
        return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights_bf16, sorted_token_idx, inv_map)

    if active == "deepgemm_fp8":
        w1_fp8 = _get_cached_fp8_frozen_weight(gate_up_proj)
        w2_fp8 = _get_cached_fp8_frozen_weight(down_proj)
        sorted_tokens = tokens_bf16.index_select(0, sorted_token_idx)
        offs_i32 = offs.to(torch.int32)
        if not torch.is_grad_enabled():
            deep_gemm, _ = _deep_gemm()
            ensure_contiguous_alignment()
            layout = _row_layout(offs_i32, n_sorted, gate_up_proj.shape[0])
            a1 = cast_rows_to_fp8(sorted_tokens, layout.src, gate_up_proj.shape[1])
            del sorted_tokens
            d1 = tokens_bf16.new_empty(layout.rows, gate_up_proj.shape[2], dtype=torch.bfloat16)
            _launch(
                deep_gemm.m_grouped_fp8_gemm_nn_contiguous,
                a1,
                w1_fp8,
                d1,
                layout.m_indices,
                what="frozen fp8 pass1 gate_up",
            )
            gate_up = d1.index_select(0, layout.dst)
            del d1
            glu_out = _run_glu_packed(gate_up, glu_combine)
            del gate_up
            a2 = cast_rows_to_fp8(glu_out, layout.src, down_proj.shape[1])
            del glu_out
            d2 = tokens_bf16.new_empty(layout.rows, down_proj.shape[2], dtype=torch.bfloat16)
            _launch(
                deep_gemm.m_grouped_fp8_gemm_nn_contiguous,
                a2,
                w2_fp8,
                d2,
                layout.m_indices,
                what="frozen fp8 pass1 down",
            )
            expert_out = d2.index_select(0, layout.dst)
            del d2
            return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights_bf16, sorted_token_idx, inv_map)

        sorted_tokens = MoEGatherPermute.apply(tokens_bf16, sorted_token_idx, inv_map)
        gate_up = _DeepGEMMFrozenGroupedMM.apply(sorted_tokens, gate_up_proj, offs_i32, w1_fp8)
        del sorted_tokens
        glu_out = _run_glu_packed(gate_up, glu_combine)
        expert_out = _DeepGEMMFrozenGroupedMM.apply(glu_out, down_proj, offs_i32, w2_fp8)
        return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights_bf16, sorted_token_idx, inv_map)

    raise ValueError(f"Unsupported SM100 frozen MoE mode: {active!r}")
