#!/usr/bin/env python
"""Fused block attention residual kernel contract: exact analytical forward and backward equations (including zero
finished blocks, multi-query and mixed dtypes), finite-difference gradcheck, input validation and CUDA/env dispatch."""

import ctypes
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopTextModel,
)

from halo.kernels import block_residual, sm90_res_mg_cuda
from halo.kernels.block_residual import _validate_inputs
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
)
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT


def _eager_reference(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2)
    normed = F.rms_norm(stacked, (stacked.shape[-1],), None, eps)
    weights = (normed @ queries.T * (stacked.shape[-1] ** -0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _kernel_fwd_bwd_math(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    grad_out: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact mirror of ``_block_residual_fwd_kernel``, ``_block_residual_bwd_prep_kernel`` and
    ``_block_residual_bwd_dx_dq_kernel`` in fp64."""
    lead = partial.shape[:-1]
    hidden = partial.shape[-1]
    n_blocks = block_states.shape[-2]
    num_queries = queries.shape[0]
    scale = hidden**-0.5

    x_partial = partial.double().reshape(-1, hidden)
    x_blocks = block_states.double().reshape(x_partial.shape[0], n_blocks, hidden)
    q = queries.double()
    g = grad_out.double().reshape(x_partial.shape[0], num_queries, hidden)

    # Forward pass 1: inv_rms and scores per block (without materializing normed states).
    x_all = torch.cat([x_blocks, x_partial.unsqueeze(1)], dim=1)  # [T, M, H]
    inv_rms = torch.rsqrt((x_all * x_all).mean(dim=-1) + eps)  # [T, M]
    scores = torch.einsum("tmh,qh->tmq", x_all, q) * (inv_rms.unsqueeze(-1) * scale)
    weights = torch.softmax(scores, dim=1)  # [T, M, Q]

    # Forward pass 2: weighted accumulation.
    coeff = weights * inv_rms.unsqueeze(-1)
    out = torch.einsum("tmq,tmh->tqh", coeff, x_all)

    # Backward prep: dw, softmax backward da, u = scale * r * da, RMSNorm scalar alpha.
    dw = inv_rms.unsqueeze(-1) * torch.einsum("tqh,tmh->tmq", g, x_all)
    a = (scale * inv_rms).unsqueeze(-1) * torch.einsum("qh,tmh->tmq", q, x_all)
    softmax_dot = (weights * dw).sum(dim=1, keepdim=True)
    da = weights * (dw - softmax_dot)
    u = scale * inv_rms.unsqueeze(-1) * da
    alpha = (inv_rms * inv_rms / hidden) * (weights * dw + da * a).sum(dim=-1)

    # Backward dx and dq.
    dx_all = (
        torch.einsum("tmq,tqh->tmh", inv_rms.unsqueeze(-1) * weights, g)
        + torch.einsum("tmq,qh->tmh", u, q)
        - alpha.unsqueeze(-1) * x_all
    )
    dq = torch.einsum("tmq,tmh->qh", u, x_all)
    return (
        out.view(*lead, num_queries, hidden),
        dx_all[:, :n_blocks, :].reshape(*lead, n_blocks, hidden),
        dx_all[:, n_blocks, :].reshape(*lead, hidden),
        dq,
    )


class _SimulatedFusedBlockResidual(torch.autograd.Function):
    """Runs the exact analytical kernel equations on ``CudaLike`` tensors to test dispatch and end-to-end autograd."""

    calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], float | None]] = []

    @staticmethod
    def forward(ctx, block_states, partial, queries, eps):
        _SimulatedFusedBlockResidual.calls.append(
            (tuple(block_states.shape), tuple(partial.shape), tuple(queries.shape), eps)
        )
        b_plain = block_states.as_subclass(torch.Tensor)
        p_plain = partial.as_subclass(torch.Tensor)
        q_plain = queries.as_subclass(torch.Tensor)
        eps_val = float(torch.finfo(torch.float32).eps) if eps is None else float(eps)
        out, _, _, _ = _kernel_fwd_bwd_math(
            b_plain,
            p_plain,
            q_plain,
            torch.zeros(*p_plain.shape[:-1], q_plain.shape[0], p_plain.shape[-1], dtype=torch.float64),
            eps_val,
        )
        ctx.save_for_backward(b_plain, p_plain, q_plain)
        ctx.eps = eps_val
        return out.float().as_subclass(CudaLike)

    @staticmethod
    def backward(ctx, grad_out):
        b_plain, p_plain, q_plain = ctx.saved_tensors
        g_plain = grad_out.as_subclass(torch.Tensor)
        _, db, dp, dq = _kernel_fwd_bwd_math(b_plain, p_plain, q_plain, g_plain, ctx.eps)
        return (
            db.to(b_plain.dtype).as_subclass(CudaLike),
            dp.to(p_plain.dtype).as_subclass(CudaLike),
            dq.to(q_plain.dtype).as_subclass(CudaLike),
            None,
        )


@pytest.mark.parametrize("n_blocks", [0, 1, 3, 8])
@pytest.mark.parametrize("num_queries", [1, 3, 4])
@pytest.mark.parametrize("hidden", [19, 64])
def test_analytical_forward_and_backward_match_eager_autograd(n_blocks, num_queries, hidden):
    """Analytical kernel forward and backward match fp64 autograd across zero/single/multi blocks and non-pow2 widths."""
    gen = torch.Generator().manual_seed(100 + n_blocks * 17 + num_queries * 5 + hidden)
    eps = 1e-6
    block_states = torch.randn(2, 5, n_blocks, hidden, generator=gen, dtype=torch.float64)
    partial = torch.randn(2, 5, hidden, generator=gen, dtype=torch.float64)
    queries = torch.randn(num_queries, hidden, generator=gen, dtype=torch.float64)
    grad_out = torch.randn(2, 5, num_queries, hidden, generator=gen, dtype=torch.float64)

    out, db, dp, dq = _kernel_fwd_bwd_math(block_states, partial, queries, grad_out, eps)

    ref_b = block_states.clone().requires_grad_(True)
    ref_p = partial.clone().requires_grad_(True)
    ref_q = queries.clone().requires_grad_(True)
    ref_out = _eager_reference(ref_b, ref_p, ref_q, eps)
    (ref_out * grad_out).sum().backward()

    torch.testing.assert_close(out, ref_out.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(db, ref_b.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(dp, ref_p.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(dq, ref_q.grad, rtol=1e-12, atol=1e-12)
    if n_blocks == 0:
        assert torch.all(dq == 0)


@pytest.mark.parametrize("n_blocks", [0, 2])
@pytest.mark.parametrize("num_queries", [1, 3])
def test_analytical_autograd_passes_finite_difference_gradcheck(n_blocks, num_queries):
    """Finite-difference verification of the exact analytical backward equations."""

    class _ExactOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx, b, p, q):
            out, _, _, _ = _kernel_fwd_bwd_math(
                b, p, q, torch.zeros(*p.shape[:-1], q.shape[0], p.shape[-1], dtype=torch.float64), 1e-5
            )
            ctx.save_for_backward(b, p, q)
            return out

        @staticmethod
        def backward(ctx, g):
            b, p, q = ctx.saved_tensors
            _, db, dp, dq = _kernel_fwd_bwd_math(b, p, q, g, 1e-5)
            return db, dp, dq

    gen = torch.Generator().manual_seed(7 + n_blocks + num_queries)
    b = torch.randn(1, 3, n_blocks, 7, generator=gen, dtype=torch.float64, requires_grad=True)
    p = torch.randn(1, 3, 7, generator=gen, dtype=torch.float64, requires_grad=True)
    q = torch.randn(num_queries, 7, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_ExactOp.apply, (b, p, q), eps=1e-6, atol=1e-7, rtol=1e-6)


def test_validate_inputs_rejects_mismatched_shapes():
    partial = torch.randn(2, 4, 16)
    queries = torch.randn(3, 16)
    with pytest.raises(ValueError, match="block_states must have shape"):
        _validate_inputs(torch.randn(2, 4, 16), partial, queries)
    with pytest.raises(ValueError, match="does not match partial_block_states"):
        _validate_inputs(torch.randn(2, 5, 2, 16), partial, queries)
    with pytest.raises(ValueError, match="queries must have shape"):
        _validate_inputs(torch.randn(2, 4, 2, 16), partial, torch.randn(3, 8))
    with pytest.raises(ValueError, match="must be positive"):
        _validate_inputs(torch.randn(2, 4, 2, 16), partial, torch.randn(0, 16))


def test_frozen_queries_dispatch_one_program_per_token_and_hidden_tile():
    tokens, hidden = 67, 259
    blocks = torch.zeros(tokens, 2, hidden, requires_grad=True)
    partial = torch.zeros(tokens, hidden, requires_grad=True)
    # General multi-query (Q=2) uses the unfused prep + tiled dx_only path.
    queries = torch.zeros(2, hidden)
    with mock.patch.multiple(
        block_residual,
        _block_residual_fwd_kernel=mock.DEFAULT,
        _block_residual_bwd_prep_kernel=mock.DEFAULT,
        _block_residual_bwd_dx_only_kernel=mock.DEFAULT,
        _block_residual_bwd_dx_dq_kernel=mock.DEFAULT,
    ) as kernels:
        out = block_residual.fused_block_attention_residual(blocks, partial, queries)
        torch.autograd.grad(out, (blocks, partial), torch.ones_like(out))
        expected_tiles = (hidden + block_residual._BWD_DX_BLOCK_H - 1) // block_residual._BWD_DX_BLOCK_H
        kernels["_block_residual_bwd_dx_only_kernel"].__getitem__.assert_called_once_with((tokens, expected_tiles))
        kernels["_block_residual_bwd_dx_dq_kernel"].__getitem__.assert_not_called()

    # Inkling-2 fast paths (Q in {1, 3, 4}, hidden <= 4096) use single-pass forward + single-kernel fused backward.
    for q_cnt, fwd_name, bwd_name in (
        (1, "_block_residual_fwd_q1_1pass_kernel", "_block_residual_bwd_fused_q1_reg_kernel"),
        (3, "_block_residual_fwd_q3_1pass_kernel", "_block_residual_bwd_fused_q3_1pass_kernel"),
        (4, "_block_residual_fwd_q4_1pass_kernel", "_block_residual_bwd_fused_q4_1pass_kernel"),
    ):
        q_fast = torch.zeros(q_cnt, hidden)
        with mock.patch.multiple(
            block_residual,
            **{
                fwd_name: mock.DEFAULT,
                bwd_name: mock.DEFAULT,
                "_block_residual_bwd_prep_kernel": mock.DEFAULT,
                "_block_residual_bwd_dx_dq_kernel": mock.DEFAULT,
            },
        ) as kernels:
            out = block_residual.fused_block_attention_residual(blocks, partial, q_fast)
            torch.autograd.grad(out, (blocks, partial), torch.ones_like(out))
            kernels[fwd_name].__getitem__.assert_called_once_with((tokens,))
            kernels[bwd_name].__getitem__.assert_called_once_with((tokens,))
            kernels["_block_residual_bwd_prep_kernel"].__getitem__.assert_not_called()
            kernels["_block_residual_bwd_dx_dq_kernel"].__getitem__.assert_not_called()


@pytest.mark.parametrize("embedding_dtype", [torch.bfloat16, torch.float32])
def test_frozen_query_warmup_covers_the_later_pass_and_mlp_dtypes(monkeypatch, embedding_dtype):
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    cfg._attn_implementation = "eager"
    model = Inkling2LoopTextModel(cfg).to(torch.bfloat16)
    model.embed_tokens.to(embedding_dtype)
    model.message_input.float()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with mock.patch.object(inkling2_family, "warm_block_residual_kernels") as warm:
        inkling2_family._warm_frozen_query_residuals(model)
    signatures = {call.args[1:6] for call in warm.call_args_list}
    for query_dtype in (torch.float32, torch.bfloat16):
        assert (torch.bfloat16, torch.bfloat16, query_dtype, cfg.hidden_size, 4) in signatures
    assert (torch.bfloat16, torch.float32, torch.bfloat16, cfg.hidden_size, 1) in signatures
    if embedding_dtype == torch.float32:
        assert (torch.float16, torch.float16, torch.float16, cfg.hidden_size, 4) in signatures
    assert all(call.kwargs == {"train_queries": False} for call in warm.call_args_list)


def test_block_and_message_residual_dispatch_on_cuda_and_respect_env_and_hooks(monkeypatch):
    """CUDA inputs route through ``fused_block_attention_residual``; ``HALO_FUSED_BLOCK_RESIDUAL=0``, norm hooks,
    fp64 inputs and mocked ``_norm_stacked_states`` fall back to the eager matmul path."""
    torch.manual_seed(3)
    hidden = 32
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    block_mod = Inkling2BlockAttentionResidual(config, num_queries=3)
    torch.nn.init.normal_(block_mod.query, std=0.5)

    base_b = torch.randn(1, 6, 3, hidden, dtype=torch.bfloat16)
    base_p = torch.randn(1, 6, hidden, dtype=torch.float32)
    probe = torch.randn(3, 1, 6, hidden)

    # Eager reference on CPU.
    ref_b = base_b.clone().requires_grad_(True)
    ref_p = base_p.clone().requires_grad_(True)
    block_mod.query.grad = None
    ref_out = torch.stack(_block_attention_residual_forward(block_mod, ref_b, ref_p))
    (ref_out * probe).sum().backward()
    ref_grads = (ref_b.grad.clone(), ref_p.grad.clone(), block_mod.query.grad.clone())

    # Simulated CUDA forward + backward through the patched kernel hook.
    _SimulatedFusedBlockResidual.calls.clear()
    cuda_b = base_b.clone().as_subclass(CudaLike).requires_grad_(True)
    cuda_p = base_p.clone().as_subclass(CudaLike).requires_grad_(True)
    orig_query = block_mod.query
    block_mod.query = torch.nn.Parameter(orig_query.detach().clone().as_subclass(CudaLike))
    with mock.patch.object(
        inkling2_family, "fused_block_attention_residual", side_effect=_SimulatedFusedBlockResidual.apply
    ):
        got_out = torch.stack(_block_attention_residual_forward(block_mod, cuda_b, cuda_p))
        (got_out * probe.as_subclass(CudaLike)).sum().backward()
    assert len(_SimulatedFusedBlockResidual.calls) == 1
    torch.testing.assert_close(got_out.as_subclass(torch.Tensor), ref_out.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(cuda_b.grad.as_subclass(torch.Tensor), ref_grads[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(cuda_p.grad.as_subclass(torch.Tensor), ref_grads[1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(block_mod.query.grad.as_subclass(torch.Tensor), ref_grads[2], rtol=1e-5, atol=1e-5)

    # Env toggle disables fused path.
    _SimulatedFusedBlockResidual.calls.clear()
    monkeypatch.setenv("HALO_FUSED_BLOCK_RESIDUAL", "0")
    with mock.patch.object(
        inkling2_family, "fused_block_attention_residual", side_effect=_SimulatedFusedBlockResidual.apply
    ):
        _block_attention_residual_forward(block_mod, cuda_b.detach(), cuda_p.detach())
    assert _SimulatedFusedBlockResidual.calls == []
    monkeypatch.delenv("HALO_FUSED_BLOCK_RESIDUAL")

    # Forward hook on norm disables fused path.
    handle = block_mod.norm.register_forward_hook(lambda _m, _i, o: o)
    try:
        with mock.patch.object(
            inkling2_family, "fused_block_attention_residual", side_effect=_SimulatedFusedBlockResidual.apply
        ):
            _block_attention_residual_forward(block_mod, cuda_b.detach(), cuda_p.detach())
        assert _SimulatedFusedBlockResidual.calls == []
    finally:
        handle.remove()

    # Message attention residual dispatches on CUDA too.
    loop_cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    loop_cfg._attn_implementation = "eager"
    msg_mod = Inkling2LoopMessageAttentionResidual(loop_cfg)
    msg_mod.query = torch.nn.Parameter(torch.randn_like(msg_mod.query).as_subclass(CudaLike))
    mb = torch.randn(1, 5, 2, loop_cfg.hidden_size).as_subclass(CudaLike)
    mp = torch.randn(1, 5, loop_cfg.hidden_size).as_subclass(CudaLike)
    with mock.patch.object(
        inkling2_family, "fused_block_attention_residual", side_effect=_SimulatedFusedBlockResidual.apply
    ):
        msg_out = _message_attention_residual_forward(msg_mod, mb, mp, 0)
    assert len(_SimulatedFusedBlockResidual.calls) == 1
    assert msg_out.shape == (1, 5, 4, loop_cfg.hidden_size)
    assert block_residual._q_pad(1) == block_residual._q_pad(3) == block_residual._q_pad(4) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_block_residual_skip_and_boundary_match_separate_add(append, dtype):
    torch.manual_seed(732)
    h = 2304
    x = torch.randn(2, 13, 3, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    blocks = x[:, :, 1:]
    partial = torch.randn(2, 13, h, device="cuda", dtype=dtype, requires_grad=True)
    q = torch.randn(1, h, device="cuda", dtype=torch.bfloat16)
    last = torch.randn_like(partial, dtype=blocks.dtype, requires_grad=True) if append else None
    sources = (blocks, partial, last) if append else (blocks, partial)
    rms = block_residual.BlockResidualRms()
    for step in range(3):
        if step == 2:
            with torch.no_grad():
                x.mul_(0.5)
        with torch.no_grad():
            partial.normal_()
        stack = torch.cat((blocks, last.unsqueeze(-2)), -2) if append else blocks
        y = block_residual.fused_block_attention_residual(stack, partial, q, 1e-6).squeeze(-2)
        dy = torch.randn_like(y)
        ds = torch.randn_like(partial)
        expected = torch.autograd.grad((y, partial), sources, (dy, ds))
        out, skip = block_residual.try_block_residual_with_skip(blocks, partial, q, 1e-6, last, rms)
        assert skip.data_ptr() == partial.data_ptr()
        grads = torch.autograd.grad((out, skip), sources, (dy, ds))
        for got, ref in zip((out, *grads), (y, *expected), strict=True):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("queries", [1, 3, 4])
def test_sm90_residual_all_dot_tiles_and_mixed_precision(queries):
    if sm90_res_mg_cuda.load_kernels(torch.device("cuda")) is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(981 + queries)
    rows, count, width = 17, 16, 2304
    blocks = torch.randn(rows, count, width, device="cuda", dtype=torch.bfloat16)[:, 1:]
    partial = torch.randn(rows, width, device="cuda")
    query = torch.randn(queries, width, device="cuda", dtype=torch.bfloat16)
    weights = torch.empty(rows, count, queries, device="cuda")
    inv = torch.empty(rows, count, device="cuda")
    out = torch.empty(rows, queries, width, device="cuda")
    grad = torch.randn_like(out)
    db, dp = torch.empty_like(blocks), torch.empty_like(partial)
    native = sm90_res_mg_cuda.try_residual(blocks, partial, query, None, out, weights, inv, 1e-6)
    assert native == (queries != 1)
    if not native:
        # The CUDA backward consumes the two-warp Triton forward's saved softmax and RMS.
        out = block_residual.fused_block_attention_residual(blocks, partial.requires_grad_(), query, 1e-6)
        weights, inv = out.grad_fn.saved_tensors[3:5]
    assert sm90_res_mg_cuda.try_residual(
        blocks, partial, query, None, None, weights, inv, 1e-6, grad=grad, db=db, dp=dp
    )
    b = blocks.float().requires_grad_()
    p = partial.requires_grad_()
    ref = _eager_reference(b, p, query.float(), 1e-6)
    db_ref, dp_ref = torch.autograd.grad(ref, (b, p), grad)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(db.float(), db_ref, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(dp, dp_ref, rtol=1e-3, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("queries", "count", "dtype"), [(3, 6, torch.float32), (4, 9, torch.bfloat16), (4, 10, torch.float32)])
def test_staged_residual_replay_matches_direct_reads(queries, count, dtype):
    device = torch.device("cuda")
    if sm90_res_mg_cuda.load_kernels(device) is None:
        pytest.skip("Native Inkling kernels unavailable")
    sm90_res_mg_cuda.warm_kernels(device)
    torch.manual_seed(984)
    rows, width = 17, 2304
    blocks = torch.randn(rows, count, width, device=device, dtype=torch.bfloat16)[:, 2:]
    last, partial, skip = torch.randn(3, rows, width, device=device, dtype=blocks.dtype)
    query = torch.randn(queries, width, device=device, dtype=dtype)
    grad = torch.randn(rows, queries, width, device=device)

    def run(history, tail):
        out = torch.empty_like(grad)
        weights = torch.empty(rows, count, queries, device=device)
        inv = torch.empty(rows, count, device=device)
        db, dp, dl = torch.empty_like(history), torch.empty_like(partial), torch.empty_like(tail)
        assert sm90_res_mg_cuda.try_residual(history, partial, query, tail, out, weights, inv, 1e-6)
        assert sm90_res_mg_cuda.try_residual(
            history, partial, query, tail, None, weights, inv, 0.0, grad=grad, db=db, dp=dp, dl=dl, skip=skip,
        )
        return out, weights, inv, db, dp, dl

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        staged = run(blocks, last)
    last.neg_()
    graph.replay()
    # Widening the same values bypasses the packed history without changing the reduction tree.
    direct = run(blocks.float(), last.float())
    for got, ref in zip(staged, direct, strict=True):
        assert torch.equal(got.view(torch.int16), ref.to(got.dtype).view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_q1_two_warp_saved_statistics_and_boundary_block():
    mod = sm90_res_mg_cuda.load_kernels(torch.device("cuda"))
    if mod is None:
        pytest.skip("Native Inkling kernels unavailable")
    torch.manual_seed(803)
    rows, count, width = 1024, 9, 2304
    blocks = torch.randn(rows, count, width, device="cuda", dtype=torch.bfloat16)[:, 2:]
    last = torch.randn(rows, width, device="cuda", dtype=blocks.dtype)
    partial = torch.randn(rows, width, device="cuda")
    query = torch.randn(1, width, device="cuda", dtype=blocks.dtype)
    out = torch.empty(rows, 1, width, device="cuda")
    inv = torch.empty(rows, count, device="cuda")
    weights = torch.empty(rows, count, 1, device="cuda")
    assert not sm90_res_mg_cuda.try_residual(blocks, partial, query, last, out, weights, inv, 1e-6)
    # Exercise the candidate through its ABI without enabling the training dispatch.
    args = sm90_res_mg_cuda._Residual(
        *(t.data_ptr() for t in (blocks, partial, query, last, out, weights, inv)),
        stride=blocks.stride(0), step=blocks.stride(1), blocks_n=count - 1, blocks_bf=1, eps=1e-6,
    )
    torch.cuda.check_error(mod.run_residual(ctypes.byref(args), rows, 1, 1, torch.cuda.current_stream().cuda_stream))
    states = torch.cat((blocks.float(), last[:, None].float(), partial[:, None]), dim=1)
    rms = torch.rsqrt(states.square().mean(-1) + 1e-6)
    normed = states * rms.unsqueeze(-1)
    prob = ((normed @ query.float().T) * width**-0.5).softmax(1)
    torch.testing.assert_close(inv, rms, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(weights, prob, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(out, prob.transpose(1, 2) @ normed, atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
