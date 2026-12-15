"""Tests for anchored looping of text-encoder layers (gliclass/looping.py), on tiny random backbones."""

import copy
import threading
from types import SimpleNamespace

import torch
import pytest
from torch import nn

from gliclass import GLiClassModel, GLiClassModelConfig
from gliclass.looping import AnchoredLoop, find_text_layers

COMMON = {
    "class_token_index": 60,
    "text_token_index": 61,
    "problem_type": "multi_label_classification",
    "max_num_classes": 4,
}


def deberta(layers=4):
    return {
        "model_type": "deberta-v2",
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": layers,
        "num_attention_heads": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
    }


def uni_encoder(**loop):
    return GLiClassModelConfig(
        encoder_config=deberta(), encoder_model="x", architecture_type="uni-encoder", **COMMON, **loop
    )


def bi_encoder(**loop):
    return GLiClassModelConfig(
        encoder_config=deberta(),
        encoder_model="x",
        label_model_config=deberta(3),
        label_model_name="y",
        architecture_type="bi-encoder",
        **COMMON,
        **loop,
    )


def encoder_decoder(**loop):
    t5 = {
        "model_type": "t5",
        "vocab_size": 64,
        "d_model": 32,
        "d_kv": 16,
        "d_ff": 64,
        "num_layers": 4,
        "num_decoder_layers": 2,
        "num_heads": 2,
    }
    return GLiClassModelConfig(
        encoder_config=t5, encoder_model="x", architecture_type="encoder-decoder", **COMMON, **loop
    )


def qwen3_decoder(**loop):
    from transformers import Qwen3Config

    backbone = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    return GLiClassModelConfig(
        encoder_config=backbone,
        encoder_model="x",
        architecture_type="decoder-kv",
        sep_token_index=59,
        vocab_size=64,
        **COMMON,
        **loop,
    )


def gemma4_moe(**loop):
    gemma4 = pytest.importorskip("transformers.models.gemma4")
    text = gemma4.Gemma4TextConfig(
        vocab_size=64,
        vocab_size_per_layer_input=64,
        hidden_size=32,
        hidden_size_per_layer_input=8,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=2,
        pad_token_id=0,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=16,
    )
    backbone = gemma4.Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    return GLiClassModelConfig(
        encoder_config=backbone,
        encoder_model="x",
        architecture_type="decoder-kv",
        multimodal=True,
        bidirectional_decoder=True,
        sep_token_index=59,
        vocab_size=64,
        pad_token_id=0,
        **COMMON,
        **loop,
    )


ARCHITECTURES = {
    "uni-encoder": uni_encoder,
    "bi-encoder": bi_encoder,
    "encoder-decoder": encoder_decoder,
    "decoder-kv-qwen3": qwen3_decoder,
    "decoder-kv-gemma4-moe": gemma4_moe,
}


def build(make, **loop):
    torch.manual_seed(0)
    return GLiClassModel(make(**loop)).float().eval()


def text_hidden(model, input_ids):
    """Last hidden state of the text backbone (the stack that is looped)."""
    arch, inner = model.config.architecture_type, model.model
    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        if arch == "decoder-kv":
            return inner.decoder_model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
        if arch.startswith("encoder-decoder"):
            encoder = inner.encoder_decoder_model.get_encoder()
            return encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state
        return inner.encoder_model(input_ids=input_ids, attention_mask=mask).last_hidden_state


def relative_change(a, b):
    return ((a - b).norm() / b.norm()).item()


IDS = torch.randint(5, 59, (2, 12), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("name", list(ARCHITECTURES))
def test_loop_is_identity_at_one_step_and_switchable(name):
    make = ARCHITECTURES[name]
    plain = text_hidden(build(make), IDS)
    model = build(make, loop_layers=[1, -1], loop_steps=1)
    assert torch.equal(text_hidden(model, IDS), plain)

    model.set_loop(steps=4)
    looped = text_hidden(model, IDS)
    assert relative_change(looped, plain) > 1e-6

    with model.looping(steps=1):
        assert torch.equal(text_hidden(model, IDS), plain)
    assert torch.equal(text_hidden(model, IDS), looped)

    model.disable_loop()
    assert torch.equal(text_hidden(model, IDS), plain)
    assert model.config.loop_steps == 1 and model.config.loop_layers == [1, -1]


@pytest.mark.parametrize("name", list(ARCHITECTURES))
def test_loop_adds_nothing_to_the_state_dict(name):
    make = ARCHITECTURES[name]
    assert list(build(make).state_dict()) == list(build(make, loop_layers=[0, 2], loop_steps=3).state_dict())


def test_models_without_loop_layers_are_not_patched():
    model = build(uni_encoder)
    assert model._loop is None
    assert all("forward" not in layer.__dict__ for layer in find_text_layers(model))


def test_bi_encoder_loops_only_the_text_encoder():
    model = build(bi_encoder, loop_layers=[0, 1, 2], loop_steps=3)
    assert all("_gliclass_loop" in layer.__dict__ for layer in model.model.encoder_model.encoder.layer)
    assert not any("_gliclass_loop" in layer.__dict__ for layer in model.model.label_encoder.encoder.layer)


def test_matches_the_anchored_update():
    """Toy stack: the patched forward is beta * L(x0) + (1 - beta) * x_K, x_k = x_{k-1} + (L(x_{k-1}) - x_{k-1}) / K."""
    torch.manual_seed(0)
    layers = nn.ModuleList(nn.Sequential(nn.Linear(4, 4), nn.Tanh()) for _ in range(3))
    reference = copy.deepcopy(layers)
    config = SimpleNamespace(loop_layers=[1], loop_steps=3, loop_beta=0.25, loop_pin_routing=True)
    AnchoredLoop(config, layers)
    x0 = torch.randn(2, 4)

    anchor = reference[1](x0)
    x = x0
    for _ in range(3):
        x = x + (reference[1](x) - x) / 3
    expected = 0.25 * anchor + 0.75 * x
    torch.testing.assert_close(layers[1](x0), expected)
    torch.testing.assert_close(layers[0](x0), reference[0](x0))  # not looped


def test_moe_routing_is_pinned_to_the_anchor_pass():
    model = build(gemma4_moe, loop_layers=[1], loop_steps=3)
    router = find_text_layers(model)[1].router
    seen = []
    router.register_forward_hook(lambda module, args, output: seen.append(output))  # runs after the pinning hook

    text_hidden(model, IDS)
    assert len(seen) == 3
    for output in seen[1:]:
        for got, anchor in zip(output, seen[0]):
            assert torch.equal(got, anchor)

    pinned = text_hidden(model, IDS)
    with model.looping(pin_routing=False):
        assert relative_change(text_hidden(model, IDS), pinned) > 1e-6


def test_from_pretrained_takes_loop_settings_and_save_keeps_them(tmp_path):
    plain = build(uni_encoder)
    plain.save_pretrained(tmp_path / "plain")
    loaded = GLiClassModel.from_pretrained(tmp_path / "plain", loop_layers=[1, 2], loop_steps=4, loop_beta=0.3).eval()
    assert loaded.loop_settings == {"loop_layers": [1, 2], "loop_steps": 4, "loop_beta": 0.3, "loop_pin_routing": True}

    expected = build(uni_encoder, loop_layers=[1, 2], loop_steps=4, loop_beta=0.3)
    torch.testing.assert_close(text_hidden(loaded, IDS), text_hidden(expected, IDS))

    loaded.save_pretrained(tmp_path / "looped")
    reloaded = GLiClassModel.from_pretrained(tmp_path / "looped").eval()
    assert reloaded.loop_settings == loaded.loop_settings
    torch.testing.assert_close(text_hidden(reloaded, IDS), text_hidden(expected, IDS))

    # old checkpoints (no loop fields) load unlooped
    assert GLiClassModel.from_pretrained(tmp_path / "plain")._loop is None


def test_set_loop_on_an_unlooped_model_and_per_call_settings():
    model = build(uni_encoder)
    input_ids = torch.tensor([[60, 5, 60, 6, 61, 10, 11, 12]])
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "max_num_classes": 2}
    with torch.no_grad():
        plain = model(**inputs).logits
        with model.looping(layers=[1, 2], steps=4):
            looped = model(**inputs).logits
        assert model.config.loop_layers is None and model.config.loop_steps == 1
        torch.testing.assert_close(model(**inputs, loop_layers=[1, 2], loop_steps=4).logits, looped)
        assert torch.equal(model(**inputs).logits, plain)

    model.set_loop(layers=[1, 2], steps=4)
    assert model.config.loop_layers == [1, 2]
    model.set_loop(layers=None)
    assert torch.equal(text_hidden(model, IDS), text_hidden(build(uni_encoder), IDS))


def test_overrides_are_per_thread():
    model = build(qwen3_decoder, loop_layers=[1, 2], loop_steps=1)
    plain = text_hidden(model, IDS)
    with model.looping(steps=4):
        looped = text_hidden(model, IDS)
    results = {}
    barrier = threading.Barrier(2)

    def run(steps):
        with model.looping(steps=steps):
            barrier.wait()
            results[steps] = text_hidden(model, IDS)

    threads = [threading.Thread(target=run, args=(k,)) for k in (1, 4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert torch.equal(results[1], plain) and torch.equal(results[4], looped)


def test_deepcopy_is_independent():
    model = build(qwen3_decoder, loop_layers=[1], loop_steps=3)
    looped = text_hidden(model, IDS)
    clone = copy.deepcopy(model)
    assert torch.equal(text_hidden(clone, IDS), looped)
    clone.disable_loop()
    assert torch.equal(text_hidden(model, IDS), looped)
    assert relative_change(text_hidden(clone, IDS), looped) > 1e-6


def test_kv_cache_is_rejected_while_looping():
    model = build(qwen3_decoder, loop_layers=[1], loop_steps=3)
    with pytest.raises(ValueError, match="KV cache"):
        model.model.decoder_model(input_ids=IDS, use_cache=True)
    with model.looping(steps=1):
        model.model.decoder_model(input_ids=IDS, use_cache=True)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="out of range"):
        build(uni_encoder, loop_layers=[4], loop_steps=2)
    with pytest.raises(ValueError, match="loop_steps"):
        uni_encoder(loop_layers=[1], loop_steps=0)
    model = build(uni_encoder)
    with pytest.raises(ValueError, match="loop_beta"):
        model.set_loop(layers=[1], beta=1.5)
    with pytest.raises(ValueError, match="No loop layers"), model.looping(steps=3):
        pass


def test_gradients_flow_through_the_loop_with_checkpointing():
    model = build(uni_encoder, loop_layers=[1, 2], loop_steps=3).train()
    model.model.encoder_model.gradient_checkpointing_enable()
    hidden = model.model.encoder_model(input_ids=IDS, attention_mask=torch.ones_like(IDS)).last_hidden_state
    hidden.sum().backward()
    grad = find_text_layers(model)[1].attention.self.query_proj.weight.grad
    assert grad is not None and grad.abs().sum() > 0
