#!/usr/bin/env python
"""The single-rank trainer paths match stock AdamW, clipping and the metric ledger exactly."""

import copy
from collections import defaultdict
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from accelerate import Accelerator

from halo.models.attention.layout import AttentionLayout, LayerAttention
from halo.trainers.loop.step_guard import _can_flag_adamw
from halo.trainers.metrics import world_metrics
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.step_guard import guarded


def _fused_step(me, value):
    # CPU training keeps synchronous errors. Exercise the CUDA handoff with the same fused op on CPU.
    for p in me.model.parameters():
        p.grad = torch.full_like(p, value)
    norm = torch.nn.utils.clip_grad_norm_(me.model.parameters(), float("inf"))
    assert _can_flag_adamw(me.optimizer, norm)
    me._device_skip = (me.state.global_step + 1, me._copy_norm_to_host(norm))
    me.optimizer.step()
    me.state.global_step += 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_fused_adamw_skips_initial_and_initialized_state(bad):
    me = guarded(optimizer_cls=partial(torch.optim.AdamW, fused=True, amsgrad=True))
    reference = copy.deepcopy(me.model)
    stock = torch.optim.AdamW(reference.parameters(), lr=0.1, fused=True, amsgrad=True)
    for index in range(2):
        me._tr_loss_before_step.fill_(3)
        me._tr_loss.fill_(bad)
        with patch.object(torch.Tensor, "__float__", side_effect=AssertionError("early norm read")):
            _fused_step(me, bad)
        assert not hasattr(me.optimizer, "found_inf")
        assert me._nonfinite_steps_skipped == index
        assert me._tr_loss.item() == 3
        me._settle_device_verdict()
        assert me._nonfinite_steps_skipped == index + 1
        assert len(me.optimizer.state) == len(stock.state)
        for p, q in zip(me.model.parameters(), reference.parameters(), strict=True):
            assert torch.equal(p, q)
            if q in stock.state:
                for key, value in stock.state[q].items():
                    assert torch.equal(me.optimizer.state[p][key], value)
            q.grad = torch.full_like(q, 0.5)
        stock.step()
        _fused_step(me, 0.5)
        me._settle_device_verdict()
        assert all(torch.equal(p, q) for p, q in zip(me.model.parameters(), reference.parameters(), strict=True))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_local_clip_matches_torch_in_model_order(dtype):
    me = guarded(dtype=dtype)
    me.model = torch.nn.Sequential(*(torch.nn.Linear(5, 5, dtype=dtype) for _ in range(8)))
    me.model[1].requires_grad_(False)
    params = list(me.model.parameters())
    me.optimizer = torch.optim.AdamW(reversed(params))
    me.accelerator.num_processes = 1
    me.accelerator.clip_grad_norm_ = Accelerator.clip_grad_norm_.__get__(me.accelerator)
    me.args = SimpleNamespace(max_grad_norm=1.0)
    with patch.object(me.model, "parameters", wraps=me.model.parameters) as walk:
        for missing in (0, 1, 4):
            expected = []
            for i, p in enumerate(params):
                p.grad = torch.randn_like(p) if p.requires_grad and i != missing else None
                if p.grad is not None:
                    expected.append(torch.nn.Parameter(p.detach()))
                    expected[-1].grad = p.grad.clone()
            norm = torch.nn.utils.clip_grad_norm_(expected, 1.0)
            assert torch.equal(me._clip_grad_norm(me.model), norm)
            grads = [p.grad for p in params if p.grad is not None]
            assert all(torch.equal(g, p.grad) for g, p in zip(grads, expected, strict=True))
        assert walk.call_count == 1


def test_local_step_and_log_do_not_stage_numbers_or_drop_padding():
    me = object.__new__(DistributedSFTTrainer)
    me.model = SimpleNamespace(training=True)
    me._attention_work_bound = True
    me._attention_layout = AttentionLayout((LayerAttention("full", 128.0),))
    me.parallelism_config = SimpleNamespace(non_dp_replication_factor=1)
    me.args = SimpleNamespace(include_num_input_tokens_seen="all")
    me.state = SimpleNamespace(global_step=1, num_input_tokens_seen=0, total_flos=0)
    me.current_flos = 101
    me._data_wait_seconds = 0.125
    me._metrics = {"train": defaultdict(list)}
    me._total_train_tokens = 0
    metrics = WorldMetrics()
    me._loss_metrics = {"train": metrics}
    with patch.object(world_metrics, "_staged", side_effect=AssertionError("staged a host number")):
        for length in (4, 4, 2):
            inputs = {"input_ids": torch.arange(4)[None, :]}
            if length != 4:
                inputs["attention_mask"] = torch.tensor([[1, 1, 0, 0]])
            me._track_num_input_tokens(inputs)
            me._accumulate_attention_flops(inputs)
            me._accumulate_unmasked_output_tokens(torch.tensor(length - 1))
            metrics.sum("attended_tokens", length)
            metrics.fraction("mean_token_accuracy", torch.tensor(1), length - 1)
        expected = me._attention_layout.flops_for_documents(torch.tensor([4, 4, 2])).item()
        assert me.drain_step_work() == (expected, 3, 0.125)
        me._drain_loss_metrics()
        me._drain_token_counts()
        assert me._metrics["train"] == {"num_attended_tokens_seen": [10], "mean_token_accuracy": [3 / 7]}
        assert me.state.num_input_tokens_seen == 10 and me.state.total_flos == 101
        assert me._cumulative_unmasked_output_tokens == 7
        assert me.drain_step_work() == (0, 0, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
