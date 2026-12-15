"""Tests for bidirectional attention with a Gemma 4 decoder-kv backbone (tiny random weights)."""

import torch
import pytest

pytest.importorskip("transformers.models.gemma4")

from transformers import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4 import Gemma4Model

from gliclass import GLiClassModel, GLiClassModelConfig

LABEL, SEP, PAD = 97, 98, 0
WINDOW = 8


def backbone_config(**text_kwargs):
    text_config = Gemma4TextConfig(
        vocab_size=100,
        vocab_size_per_layer_input=100,
        hidden_size=32,
        hidden_size_per_layer_input=8,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=WINDOW,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        num_kv_shared_layers=0,
        pad_token_id=PAD,
        **text_kwargs,
    )
    return Gemma4Config(text_config=text_config, vision_config=None, audio_config=None)


def make_model(bidirectional, from_pretrained=None, scorer_layers=2, **text_kwargs):
    torch.manual_seed(0)
    config = GLiClassModelConfig(
        encoder_config=backbone_config(**text_kwargs) if from_pretrained is None else None,
        encoder_model=from_pretrained,
        architecture_type="decoder-kv",
        multimodal=True,
        bidirectional_decoder=bidirectional,
        class_token_index=LABEL,
        sep_token_index=SEP,
        vocab_size=100,
        pad_token_id=PAD,
        scorer_encoder_num_layers=scorer_layers,
        problem_type="multi_label_classification",
    )
    if from_pretrained is not None:
        config.encoder_config = None
    return GLiClassModel(config, from_pretrained=from_pretrained is not None).float().eval()


def hidden_states(model, input_ids, attention_mask=None):
    backbone = model.model.decoder_model
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        return backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state


def sees_later_tokens(model):
    tokens = torch.arange(5, 25)[None]
    changed = tokens.clone()
    changed[0, -1] = 50
    delta = (hidden_states(model, tokens) - hidden_states(model, changed))[0, :-1].abs()
    return bool((delta.amax(-1) > 1e-5).all())


@pytest.mark.parametrize("native", [None, "vision"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_flag_makes_every_token_see_the_whole_sequence(bidirectional, native):
    model = make_model(bidirectional, use_bidirectional_attention=native)
    assert sees_later_tokens(model) is bidirectional


def test_padding_does_not_change_the_states():
    model = make_model(True).double()  # float32 rounding is amplified by the random weights
    tokens = torch.arange(5, 15)[None]
    padded = torch.cat([tokens, torch.full((1, 6), PAD)], dim=1)
    mask = (padded != PAD).long()
    torch.testing.assert_close(
        hidden_states(model, padded, mask)[:, :10], hidden_states(model, tokens), atol=1e-10, rtol=1e-8
    )


def test_gradients_are_finite_with_padding_longer_than_the_window():
    model = make_model(True)
    prompt = [10, 11, SEP, 20, LABEL, 21, LABEL, SEP]
    tokens = torch.tensor([prompt + [PAD] * 30, [10] * 30 + prompt])
    output = model(input_ids=tokens, attention_mask=(tokens != PAD).long(), labels=torch.tensor([[1.0, 0.0]] * 2))
    output.loss.backward()
    assert output.loss.isfinite()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("scorer_layers", [0, 2])
def test_forward_backward_and_no_kv_cache(scorer_layers):
    model = make_model(True, scorer_layers=scorer_layers)
    assert (model.model.scorer.scorer_encoder is None) is (scorer_layers == 0)
    tokens = torch.tensor([[10, 11, 12, SEP, 20, LABEL, 21, LABEL, SEP]])
    mask = torch.ones_like(tokens)
    output = model(input_ids=tokens, attention_mask=mask, labels=torch.tensor([[1.0, 0.0]]))
    assert output.logits.shape == (1, 2)
    output.loss.backward()
    assert model.model.decoder_model.language_model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="no KV cache"):
        model(input_ids=tokens, attention_mask=mask, use_cache=True)


def test_loading_a_pretrained_backbone(tmp_path):
    Gemma4Model(backbone_config()).save_pretrained(tmp_path)
    assert not sees_later_tokens(make_model(False, from_pretrained=str(tmp_path)))
    assert sees_later_tokens(make_model(True, from_pretrained=str(tmp_path)))


def test_save_and_reload_keeps_the_model(tmp_path):
    model = make_model(True)
    tokens = torch.arange(5, 25)[None]
    expected = hidden_states(model, tokens)
    for i in range(2):  # the sliding window must not shrink with every round trip
        path = tmp_path / str(i)
        model.save_pretrained(path)
        model = GLiClassModel.from_pretrained(path).eval()
        assert model.model.decoder_model.config.text_config.sliding_window == WINDOW // 2 + 1
        torch.testing.assert_close(hidden_states(model, tokens), expected)


def test_mlp_head_survives_save_and_reload(tmp_path):
    model = make_model(True, scorer_layers=0)
    tokens = torch.tensor([[10, 11, 12, SEP, 20, LABEL, 21, LABEL, SEP]])
    model.save_pretrained(tmp_path)
    reloaded = GLiClassModel.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        expected = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits
        logits = reloaded(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits
    torch.testing.assert_close(logits, expected)
