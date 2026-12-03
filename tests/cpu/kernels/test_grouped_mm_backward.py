"""The ``halo/kernels/grouped_mm.py`` autograd wrapper, with a CPU reference for the CUDA-only ``F.grouped_mm``.
The reference enforces the kernel's matching-dtype and int32-offsets contracts, so a leak fails as on device."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional
from torch.utils.checkpoint import checkpoint

from halo.kernels import grouped_mm as grouped_mm_module
from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


def test_reentrant_checkpoint_builds_the_custom_backward_only_on_replay():
    mat_a, mat_b, _ = _inputs()
    mat_b.requires_grad_(False)
    offs = torch.tensor([0, 6])  # Expert zero is idle.
    expected = _reference_grouped_mm(mat_a, mat_b, offs.int())
    grad = torch.randn_like(expected)
    (expected_dx,) = torch.autograd.grad(expected, mat_a, grad)

    function = grouped_mm_module._GroupedMMFunction
    with patch.object(function, "apply", wraps=function.apply) as apply:
        out = checkpoint(lambda x: grouped_mm(x, mat_b, offs=offs), mat_a, use_reentrant=True)
        apply.assert_not_called()
        out.backward(grad)
        apply.assert_called_once()
    assert torch.equal(out, expected)
    assert torch.equal(mat_a.grad, expected_dx)


def _saved_during_forward(mat_a, mat_b, offs):
    saved: list[int] = []

    def pack(tensor):
        saved.append(id(tensor))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = grouped_mm(mat_a, mat_b, offs=offs)
    return out, saved


def test_frozen_weight_does_not_save_activations_for_backward():
    """Frozen-expert LoRA keeps ``mat_b.requires_grad`` off; saving ``mat_a`` would pin every routed activation."""
    ref_a, ref_b, offs = _inputs()
    out_ref, saved_both = _saved_during_forward(ref_a, ref_b, offs)
    out_ref.float().sum().backward()
    assert id(ref_a) in saved_both and id(ref_b) in saved_both, "premise: hook observes saved operands"

    mat_a, mat_b, offs = _inputs()
    mat_b.requires_grad_(False)
    out, saved = _saved_during_forward(mat_a, mat_b, offs)
    assert id(mat_a) not in saved, "mat_a was saved even though mat_b takes no gradient"
    assert id(mat_b) in saved
    out.float().sum().backward()
    assert mat_b.grad is None
    assert mat_a.grad is not None and torch.equal(mat_a.grad, ref_a.grad)


def test_frozen_activations_do_not_save_weight_for_backward():
    ref_a, ref_b, offs = _inputs()
    grouped_mm(ref_a, ref_b, offs=offs).float().sum().backward()

    mat_a, mat_b, offs = _inputs()
    mat_a.requires_grad_(False)
    out, saved = _saved_during_forward(mat_a, mat_b, offs)
    assert id(mat_b) not in saved, "mat_b was saved even though mat_a takes no gradient"
    assert id(mat_a) in saved
    out.float().sum().backward()
    assert mat_a.grad is None
    assert mat_b.grad is not None and torch.equal(mat_b.grad, ref_b.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
