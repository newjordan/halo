"""Numerical, cache and Hopper codegen checks for aligned softcap cross-entropy."""

import pytest
import torch
import torch.nn.functional as F
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.kernels import softcap_flce as flce

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@_cuda
@pytest.mark.parametrize("n_rows", [1023, 4095])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_shifted_bf16_matches_fp32(monkeypatch, n_rows, softcap):
    monkeypatch.setenv("HALO_SM90_FP8_LM_HEAD", "0")
    # A power-of-two diagonal makes both products exact apart from the BF16 output rounding.
    valid = 4099
    rows = torch.arange(n_rows, device="cuda")
    h = ((rows[:, None] + torch.arange(64, device="cuda")) % 16 - 8).bfloat16().requires_grad_()
    weight = h.new_zeros((4224, 64))
    weight[:64].fill_diagonal_(2)
    weight[valid:].fill_(100)
    targets = rows % 65
    targets[::13] = -100
    targets[-1] = valid - 1
    ref_h = h.detach().float().requires_grad_()
    logits = F.linear(ref_h, weight[:valid].float())
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    ref = F.cross_entropy(logits, targets, reduction="sum")
    ref.backward()
    loss, pred = flce.align64_softcap_flce_sum(h, weight, targets, valid_vocab=valid, softcap=softcap)
    loss.backward()
    assert (loss - ref).abs().item() / n_rows < 2.5e-5
    assert torch.equal(pred, torch.where(targets == -100, -1, logits.argmax(1)))
    assert torch.equal(h.grad, ref_h.grad.bfloat16())


def test_fp8_ce_compiles_for_hopper():
    kernel = flce._masked_softcap_ce_kernel
    src = ASTSource(
        fn=kernel,
        signature={
            "logits_ptr": "*bf16",
            "targets_ptr": "*i64",
            "loss_ptr": "*fp32",
            "pred_ptr": "*i64",
            "stride_row": "i32",
            "n_rows": "i32",
            "valid_vocab": "i32",
            "pad_vocab": "i32",
            "ignore_index": "i32",
            "softcap": "fp32",
            "inv_softcap": "fp32",
            "grad_fp8_ptr": "*fp8e4nv",
            "grad_scale_ptr": "*fp32",
        },
        constexprs={
            "HAS_SOFTCAP": True,
            "WRITE_GRAD": True,
            "RETURN_PRED": False,
            "BLOCK_V": flce._BLOCK_V,
            "WRITE_FP8_GRAD": True,
        },
    )
    asm = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 8}).asm
    assert asm["cubin"]
    assert "tanh.approx.f32" in asm["ptx"] and "ex2.approx" in asm["ptx"]
    assert "e4m3x2" in asm["ptx"]


@pytest.mark.parametrize("softcap", [None, 30.0])
def test_analytic_scale_and_dequantized_gradient(softcap):
    # Put the two non-negligible probabilities in different tiles. The fourth row needs the scale floor.
    valid, pad = 4097, 4160
    p = torch.tensor([0.99999, 1e-6, 0.25, 1 - 1e-9, 0.5], dtype=torch.float64)
    targets = torch.tensor([0, 0, 0, 0, -100])
    inputs = torch.stack([p.log(), torch.log1p(-p)], dim=1)
    if softcap is not None:
        inputs = softcap * torch.atanh(inputs / softcap)
    raw = torch.full((len(p), pad), -1000.0, dtype=torch.float64)
    raw[:, [0, valid - 1]] = inputs
    raw[:, valid:] = 1000.0
    raw.requires_grad_()
    logits = raw[:, :valid]
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    ref_loss = F.cross_entropy(logits, targets, reduction="none")
    ref_loss.sum().backward()
    bound = (1 - logits.softmax(1)[:, 0]).clamp_min(1e-6)
    assert torch.all(raw.grad.abs().amax(1) <= bound + 1e-14)
    ref_scale = torch.where(targets == -100, 1.0, bound / 448).detach().float()
    ref_q = (raw.grad.float() / ref_scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.all((ref_q.float() * ref_scale[:, None] - raw.grad).abs().amax(1) <= bound / 16)
    if not torch.cuda.is_available():
        return

    # SM86 cannot lower E4M3 stores. Exercise the same scaled/clamped values and cast them with PyTorch.
    dtype = torch.float8_e4m3fn if torch.cuda.get_device_capability() >= (8, 9) else torch.float32
    buf = raw.detach().float().cuda()
    grad = torch.empty_like(buf, dtype=dtype)
    scale = torch.empty(len(p), device="cuda")
    loss = torch.empty_like(scale)
    pred = torch.empty_like(targets, device="cuda")
    flce._masked_softcap_ce_kernel[(len(p),)](
        buf, targets.cuda(), loss, pred, pad, len(p), valid, pad, -100, softcap or 1.0, 1.0 / (softcap or 1.0),
        HAS_SOFTCAP=softcap is not None, WRITE_GRAD=True, RETURN_PRED=True, BLOCK_V=flce._BLOCK_V,
        WRITE_FP8_GRAD=True, grad_fp8_ptr=grad, grad_scale_ptr=scale, num_warps=8,
    )
    assert torch.equal(buf.cpu(), raw.detach().float())
    torch.testing.assert_close(loss.cpu(), ref_loss.float(), rtol=1e-5, atol=2.5e-5)
    assert pred.tolist() == [0, valid - 1, valid - 1, 0, -1]
    assert scale[-1].item() == 1 and loss[-1].item() == 0
    torch.testing.assert_close(scale.cpu() * 448, ref_scale * 448, rtol=1e-6, atol=5e-7)
    q = grad.to(torch.float8_e4m3fn).float().cpu()
    assert q[-1].count_nonzero() == 0 and q[:, valid:].count_nonzero() == 0
    assert torch.all((q * scale.cpu()[:, None] - raw.grad).abs().amax(1) <= bound / 16)


def test_frozen_weight_layouts_reused_until_update():
    weight = torch.arange(192 * 32).reshape(192, 32).bfloat16() - 512
    weight[:, 1] = 0
    weight[0] = 0
    pairs = flce._fp8_lm_head_weights(weight, 128)
    cached = flce._fp8_lm_head_weights(weight, 128)
    for i, expected in enumerate((weight[:128].t(), weight[:128])):
        q, scale = pairs[i]
        assert cached[i][0] is q and cached[i][1] is scale
        assert q.dtype == torch.float8_e4m3fn and q.t().is_contiguous()
        assert scale.dtype == torch.float32 and scale.shape == (1, expected.shape[1])
        ref_scale = expected.float().abs().amax(0, keepdim=True).clamp_min(1e-12) / 448
        torch.testing.assert_close(scale, ref_scale)
        torch.testing.assert_close(q.float() * scale, expected.float(), rtol=0.063, atol=0)
    assert flce._fp8_lm_head_weights(weight, 64)[0][0].shape == (32, 64)
    weight.zero_()
    for i, (q, scale) in enumerate(flce._fp8_lm_head_weights(weight, 128)):
        assert q is not pairs[i][0] and scale is not pairs[i][1]
        assert q.float().count_nonzero() == 0
        assert torch.all(scale > 0)


def test_chunk_workspace_budget():
    for fp8 in (False, True):
        rows = flce._chunk_rows(20475, 200064, 2, fp8=fp8)
        assert rows % 64 == 0 and rows > 0
        assert rows * 200064 * (3 if fp8 else 2) <= 1.2 * 1024**3
        assert flce._chunk_rows(1023, 200064, 2, fp8=fp8) == (1024 if fp8 else 1023)
