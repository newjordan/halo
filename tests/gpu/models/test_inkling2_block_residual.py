#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's matmul forward matches upstream's residual, which
transformers 5.24 runs as the eager attention, and peaks no higher in its forward and backward."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.block_residual import fused_block_attention_residual
from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def check_frozen_query_gradients() -> None:
    generator = torch.Generator(device=DEV).manual_seed(41)
    # Cross both a hidden tile and a token reduction group, with a tail on each axis.
    tokens = 67
    for hidden, n_blocks, num_queries, block_dtype, partial_query_dtype, grad_blocks, grad_partial in (
        (259, 0, 1, torch.bfloat16, torch.float32, True, True),
        (259, 3, 4, torch.float32, torch.float32, True, True),
        (259, 3, 3, torch.bfloat16, torch.float32, True, False),
        (259, 3, 1, torch.bfloat16, torch.float32, False, True),
        (2304, 1, 4, torch.bfloat16, torch.bfloat16, True, True),
    ):
        bank = torch.randn(tokens, 2 * n_blocks + 1, hidden, dtype=block_dtype, device=DEV, generator=generator)
        blocks = bank[:, 1::2].requires_grad_(grad_blocks)
        partial = torch.randn(tokens, hidden, dtype=partial_query_dtype, device=DEV, generator=generator)
        partial.requires_grad_(grad_partial)
        queries = torch.randn(num_queries, hidden, dtype=partial_query_dtype, device=DEV, generator=generator)
        probe = torch.randn(tokens, num_queries, hidden, device=DEV, generator=generator)
        targets = tuple(x for x in (blocks, partial) if x.requires_grad)
        frozen = fused_block_attention_residual(blocks, partial, queries)
        trainable_query = queries.detach().requires_grad_()
        trainable = fused_block_attention_residual(blocks, partial, trainable_query)
        frozen_grads = torch.autograd.grad(frozen, targets, probe)
        *trainable_grads, _ = torch.autograd.grad(trainable, (*targets, trainable_query), probe)
        for actual, expected in zip(frozen_grads, trainable_grads, strict=True):
            # Wave 5 fused frozen-query kernels tile hidden differently (single-pass / 2048+256 split) from the
            # 2-pass dq path, so fp32 reductions differ by at most 1-3 ULPs (2e-7 in fp32, 1 ULP in bf16).
            if actual.dtype == torch.float32:
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            else:
                torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-2, atol=2e-2)


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    record_check(checks, "frozen_query_gradients", check_frozen_query_gradients)
    return {"checks": checks}


if __name__ == "__main__":
    run()
