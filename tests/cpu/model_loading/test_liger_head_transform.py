#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec`` — logit scale,
softcap and vocabulary cut alike — and refuses heads the kernel cannot reproduce. The kernel is Triton-only, so torch
computes the same contraction here."""

import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.functional import CrossEntropyOutput
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM
from transformers.models.inkling2 import (
    Inkling2Config,
    Inkling2ForCausalLM,
    Inkling2ForConditionalGeneration,
    Inkling2TextConfig,
)
from transformers.models.inkling2_loop import (
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextConfig,
)

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, TINY_INKLING2_VISION
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
# Small enough that random-init logits saturate the cap, so dropping it moves the loss clearly.
SATURATED_SOFTCAP = 0.05
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    """``LigerForCausalLMLoss``'s contraction on any device."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _torch_fused_linear_cross_entropy(
    input,
    weight,
    target,
    bias=None,
    *,
    ignore_index,
    reduction,
    softcap,
    accum_dtype,
    return_predicted_tokens,
    chunk_mem_const: int = 1,
):
    """``liger_fused_linear_cross_entropy``'s contract in plain torch."""
    assert accum_dtype is torch.float32 and return_predicted_tokens and chunk_mem_const >= 1
    logits = F.linear(input, weight, bias).float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    predicted = torch.where(target == ignore_index, -1, logits.argmax(dim=-1))
    return CrossEntropyOutput(loss=loss, predicted_tokens=predicted)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)
    return model


def _tiny_inkling2_model(variant: str, monkeypatch):
    apply_inkling2_patches()
    torch.manual_seed(0)
    text_base = TINY_INKLING2_LOOP_TEXT if variant.startswith("inkling2_loop") else TINY_INKLING2_TEXT
    text_cfg = {**text_base, "final_logit_softcapping": SATURATED_SOFTCAP, "attn_implementation": "eager"}
    builders = {
        "inkling2_text": lambda: Inkling2ForCausalLM(Inkling2TextConfig(**text_cfg)),
        "inkling2": lambda: Inkling2ForConditionalGeneration(
            Inkling2Config(text_config=text_cfg, vision_config=dict(TINY_INKLING2_VISION))
        ),
        "inkling2_loop_text": lambda: Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**text_cfg)),
        "inkling2_loop": lambda: Inkling2LoopForConditionalGeneration(
            Inkling2LoopConfig(text_config=text_cfg, vision_config=dict(TINY_INKLING2_VISION))
        ),
    }
    model = builders[variant]().float().train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if variant in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)
    return model


def _batch(model, *, vocab_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    text = model.config.get_text_config()
    vocab = vocab_size or getattr(text, "unpadded_vocab_size", None) or text.vocab_size
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, vocab, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    return input_ids, labels


def _expected_accuracy(logits: torch.Tensor, labels: torch.Tensor, shift_labels: torch.Tensor | None = None):
    if shift_labels is None:
        shift_logits, targets = logits[..., :-1, :], labels[..., 1:]
    else:
        shift_logits, targets = logits, shift_labels
    valid = targets != LABEL_IGNORE_INDEX
    return ((shift_logits.argmax(dim=-1) == targets) & valid).sum().float() / valid.sum().clamp(min=1).float()


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def test_fused_loss_trains_a_softcapped_head(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=SATURATED_SOFTCAP)
    input_ids, labels = _batch(model)
    with torch.no_grad():
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
        fused = model(input_ids=input_ids, labels=labels, return_token_accuracy=True)
        uncapped_loss = ForCausalLMLoss(
            model.lm_head(model.model(input_ids=input_ids).last_hidden_state),
            labels,
            vocab_size=model.config.vocab_size,
        )
    assert fused.logits is None, "the forward did not take the fused path"
    assert not torch.isclose(fused.loss, uncapped_loss, atol=1e-2), "softcap was not load-bearing here"
    torch.testing.assert_close(fused.loss, unfused.loss)
    torch.testing.assert_close(fused.token_accuracy, _expected_accuracy(unfused.logits, labels))


def test_fused_loss_trains_a_vocabulary_cut(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    kept_vocab = model.config.vocab_size // 2
    truncating = types.SimpleNamespace(transform=lambda _config: HeadTransform(vocab_size=kept_vocab))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda _cls: truncating)
    input_ids, labels = _batch(model, vocab_size=kept_vocab)
    with torch.no_grad():
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
        fused = model(input_ids=input_ids, labels=labels, return_token_accuracy=True)
        full_vocab_loss = ForCausalLMLoss(
            model.lm_head(model.model(input_ids=input_ids).last_hidden_state),
            labels,
            vocab_size=model.config.vocab_size,
        )
    assert fused.logits is None, "the forward did not take the fused path"
    assert unfused.logits.shape[-1] == kept_vocab
    assert not torch.isclose(fused.loss, full_vocab_loss, atol=1e-2), "vocab cut was not load-bearing here"
    torch.testing.assert_close(fused.loss, unfused.loss)
    torch.testing.assert_close(fused.token_accuracy, _expected_accuracy(unfused.logits, labels))


@pytest.mark.parametrize("variant", ["inkling2_text", "inkling2", "inkling2_loop_text", "inkling2_loop"])
def test_inkling2_fused_loss_matches_native_loss_accuracy_and_gradients(variant, monkeypatch):
    """Both text-only and multimodal Inkling 2 / Inkling-2-Mini heads apply softcap + vocab truncation."""
    model = _tiny_inkling2_model(variant, monkeypatch)
    input_ids, labels = _batch(model)

    native = type(model).forward(model, input_ids=input_ids, labels=labels, use_cache=False)
    native.loss.backward()
    native_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    fused = model(input_ids=input_ids, labels=labels, use_cache=False, return_token_accuracy=True)
    fused.loss.backward()
    fused_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused.token_accuracy, _expected_accuracy(native.logits, labels))
    assert fused_grads.keys() == native_grads.keys()
    for name, grad in fused_grads.items():
        scale = native_grads[name].abs().max().item()
        torch.testing.assert_close(grad, native_grads[name], atol=1e-5 * max(scale, 1.0), rtol=1e-4, msg=name)


def test_transformed_fused_loss_normalizers_shift_labels_and_empty_targets(monkeypatch):
    model = _tiny_inkling2_model("inkling2_text", monkeypatch)
    input_ids, labels = _batch(model)
    valid_count = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item())

    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, use_cache=False)
        # num_items_in_batch as int and as 0-d tensor matches ForCausalLMLoss scaling.
        for num_items in (valid_count * 2, torch.tensor(valid_count * 2)):
            fused = model(input_ids=input_ids, labels=labels, use_cache=False, num_items_in_batch=num_items)
            torch.testing.assert_close(fused.loss, native.loss / 2.0, atol=1e-5, rtol=1e-5)
            assert fused.token_accuracy is None, "return_token_accuracy defaults False"

        # Pre-shifted labels align with hidden states without shifting again.
        shift_labels = torch.full_like(labels, LABEL_IGNORE_INDEX)
        shift_labels[:, :-1] = labels[:, 1:]
        fused_shifted = model(
            input_ids=input_ids, shift_labels=shift_labels, use_cache=False, return_token_accuracy=True
        )
        torch.testing.assert_close(fused_shifted.loss, native.loss, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            fused_shifted.token_accuracy, _expected_accuracy(native.logits, labels, shift_labels)
        )

    # All-ignored labels and length-1 sequence return finite zero loss & accuracy without NaN.
    all_ignored = torch.full_like(labels, LABEL_IGNORE_INDEX)
    out_ignored = model(input_ids=input_ids, labels=all_ignored, use_cache=False, return_token_accuracy=True)
    assert out_ignored.loss.item() == 0.0 and torch.isfinite(out_ignored.loss)
    assert out_ignored.token_accuracy.item() == 0.0 and torch.isfinite(out_ignored.token_accuracy)
    out_ignored.loss.backward()
    model.zero_grad(set_to_none=True)

    out_short = model(input_ids=input_ids[:, :1], labels=labels[:, :1], use_cache=False, return_token_accuracy=True)
    assert out_short.loss.item() == 0.0 and out_short.loss.requires_grad
    assert out_short.token_accuracy.item() == 0.0
    out_short.loss.backward()


def test_fused_loss_refuses_adapted_or_unsupported_head_configurations(monkeypatch):
    model = _tiny_inkling2_model("inkling2_text", monkeypatch)
    input_ids, labels = _batch(model)

    with pytest.raises(ValueError, match="use_token_scaling"):
        model(input_ids=input_ids, labels=labels, use_cache=False, use_token_scaling=True)

    with pytest.raises(ValueError, match="ignore_index"):
        model(input_ids=input_ids, labels=labels, use_cache=False, ignore_index=-1)

    class _Tuner(nn.Module):
        def __init__(self, base_layer: nn.Linear):
            super().__init__()
            self.base_layer = base_layer

    model.head_tuner = _Tuner(model.lm_head)
    with pytest.raises(ValueError, match="PEFT tuner wraps"):
        model(input_ids=input_ids, labels=labels, use_cache=False)
    del model.head_tuner

    class _OwnForwardLinear(nn.Linear):
        def forward(self, input):
            return super().forward(input) * 2

    model.lm_head = _OwnForwardLinear(model.lm_head.in_features, model.lm_head.out_features, bias=False)
    with pytest.raises(ValueError, match="not a plain nn.Linear"):
        model(input_ids=input_ids, labels=labels, use_cache=False)

    cohere = _tiny_fused_model("cohere2", monkeypatch, logit_scale=LOGIT_SCALE)
    cohere.lm_head = nn.Linear(cohere.lm_head.in_features, cohere.lm_head.out_features, bias=True)
    cohere_ids, cohere_labels = _batch(cohere)
    with pytest.raises(ValueError, match="biased head"):
        cohere(input_ids=cohere_ids, labels=cohere_labels)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
