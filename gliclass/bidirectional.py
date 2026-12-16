"""Bidirectional attention for the decoder backbones of decoder-kv (Qwen3, Qwen3.5 / 3.8, Qwen4, Gemma 4).

The Qwen backbones are causal language models. The newer ones are hybrids that mix three kinds of token
mixers, listed per layer in ``config.layer_types``:

* ``full_attention`` -- softmax attention under a causal mask (Qwen3, every 4th layer of Qwen3.5 / 3.8);
* ``indexed_attention`` -- Qwen4: softmax attention over the tokens an indexer selects among the
  *preceding* compressed key blocks (every 4th layer);
* ``linear_attention`` -- a gated delta rule: a causal convolution and a left-to-right recurrence
  (the other layers of Qwen3.5 / 3.8 / Qwen4).

``enable_bidirectional_attention`` makes the attention layers see the whole sequence:

* ``full_attention`` gets a padding-only mask instead of the causal one;
* ``indexed_attention`` attends to every valid token. The indexer is replaced: its selection is causal
  by construction, and below its token budget (2048 tokens in the released checkpoints) it selects
  every preceding token anyway, so dense attention is its bidirectional counterpart.

Linear-attention layers have no mask to lift. They stay left-to-right by default, which already lets
every token see the whole sequence after the first attention layer. With ``linear_attention=True`` each
of them also runs right-to-left with the same weights, and the result is added through a per-layer gate
that starts at zero, so a pretrained backbone behaves exactly as without it until the gates are trained.

Everything is done with module hooks and attributes, so the parameter names of the backbone do not
change (the gates are the only new parameters), and the backbone is still loaded and saved as usual.
A bidirectional backbone has no KV cache: the whole sequence is encoded in one pass.

Still causal: the hashed n-gram embeddings and their short convolution in Qwen4-MoE (PLE), which only
look a few tokens back.

Gemma 4 needs no hooks: transformers implements its bidirectional mode, for the sliding-window and the
full-attention layers alike. It is a setting of the text config (see ``make_gemma4_config_bidirectional``)
that must be in place before the backbone is built.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers.masking_utils import create_bidirectional_mask

ATTENTION_LAYER_TYPES = frozenset({"full_attention", "indexed_attention"})
SUPPORTED_LAYER_TYPES = ATTENTION_LAYER_TYPES | {"linear_attention"}


class DenseIndexer(nn.Module):
    """Stands in for the Qwen4 token indexer: every query selects every valid token."""

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch_size, seq_length = hidden_states.shape[:2]
        indices = torch.arange(seq_length, device=hidden_states.device, dtype=torch.int32).expand(batch_size, -1)
        if attention_mask is not None:
            indices = indices.masked_fill(~attention_mask.to(indices.device).bool(), -1)  # -1: not selected
        return indices.unsqueeze(1).expand(batch_size, seq_length, seq_length)


def _bidirectional_masks(module, args, kwargs):
    """Forward pre-hook of the text model: replace the 2D padding mask by one mask per layer type.

    The text models accept such a mapping in place of the mask and then skip building their causal masks.
    """
    attention_mask = kwargs.get("attention_mask")
    if isinstance(attention_mask, dict):
        return None
    if args:
        raise ValueError("A bidirectional decoder must be called with keyword arguments.")
    if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
        raise ValueError("A bidirectional decoder has no KV cache; encode the whole sequence in one pass.")

    reference = kwargs.get("inputs_embeds") if kwargs.get("inputs_embeds") is not None else kwargs["input_ids"]
    batch_size, seq_length = reference.shape[:2]
    if attention_mask is not None and attention_mask.ndim != 2:
        raise ValueError("A bidirectional decoder takes a 2D attention mask (batch, sequence).")
    padding_mask = attention_mask
    if padding_mask is None:
        padding_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=reference.device)

    masks = {
        # zeroes the padding inputs of the recurrence (and of its right-to-left pass)
        "linear_attention": attention_mask,
        "indexed_attention": padding_mask.bool(),
    }
    if "full_attention" in module.config.layer_types:
        # the mask builder reads only batch size, length, dtype and device from the embeddings
        probe = torch.empty(batch_size, seq_length, 0, dtype=module.dtype, device=reference.device)
        masks["full_attention"] = create_bidirectional_mask(
            config=module.config,
            inputs_embeds=probe,
            attention_mask=padding_mask,
            # no mask at all would make the attention backend fall back to its causal default
            allow_is_bidirectional_skip=False,
        )
    kwargs = {**kwargs, "attention_mask": masks, "use_cache": False}
    kwargs.pop("past_key_values", None)
    return args, kwargs


def _add_backward_pass(module, args, kwargs, output):
    """Forward hook of a linear-attention layer: add its right-to-left pass through the layer's gate.

    Flipping a padded batch is safe: the padding inputs are zeroed, and zeros leave the recurrent state
    and the convolution untouched, so leading padding behaves like no tokens at all.
    """
    kwargs = dict(kwargs)
    hidden_states = args[0] if args else kwargs.pop("hidden_states")
    attention_mask = kwargs.pop("attention_mask", None)
    kwargs.pop("cache", None)
    backward = type(module).forward(
        module,
        hidden_states.flip(1),
        cache=None,
        attention_mask=None if attention_mask is None else attention_mask.flip(1),
        **kwargs,
    )
    return output + module.backward_gate.to(output.dtype) * backward.flip(1)


def make_gemma4_config_bidirectional(config) -> None:
    """Switch a ``Gemma4Config`` to bidirectional attention in place; call it before building the backbone.

    The text config is rebuilt rather than edited, because the settings that follow from the flag (no causal
    masks, a sliding window split between both directions) are derived when the config is constructed.
    """
    text_config = config.text_config
    if text_config.use_bidirectional_attention != "all":
        values = {**text_config.to_dict(), "use_bidirectional_attention": "all"}
        config.text_config = type(text_config)(**values)


def text_model_of(decoder_model):
    """The text decoder: the model itself, or the language model of a multi-modal one."""
    return getattr(decoder_model, "language_model", decoder_model)


def enable_bidirectional_attention(decoder_model, linear_attention: bool = False) -> None:
    """Make a causal decoder backbone attend in both directions (see the module docstring).

    Args:
        decoder_model: a Qwen3 / Qwen3.5 / Qwen4 text model, or a multi-modal model that wraps one.
        linear_attention: also run the linear-attention layers right-to-left (gated, starts at zero).
    """
    text_model = text_model_of(decoder_model)
    layer_types = getattr(text_model.config, "layer_types", None)
    unsupported = sorted(set(layer_types or ["unknown"]) - SUPPORTED_LAYER_TYPES)
    if unsupported:
        raise ValueError(
            f"Bidirectional attention is not implemented for {type(text_model).__name__} with layer types "
            f"{unsupported}; supported: {sorted(SUPPORTED_LAYER_TYPES)}."
        )

    text_model.register_forward_pre_hook(_bidirectional_masks, with_kwargs=True)
    for layer in text_model.layers:
        attention = getattr(layer, "self_attn", None)
        if attention is not None:
            attention.is_causal = False
            if hasattr(attention, "indexer"):
                attention.indexer = DenseIndexer()
        linear = getattr(layer, "linear_attn", None)
        if linear is not None and linear_attention:
            linear.register_parameter("backward_gate", nn.Parameter(torch.zeros(())))
            linear.register_forward_hook(_add_backward_pass, with_kwargs=True)


def backward_gates(decoder_model) -> list[nn.Parameter]:
    """The gates of the right-to-left linear-attention passes (empty when they are not enabled)."""
    return [
        layer.linear_attn.backward_gate
        for layer in text_model_of(decoder_model).layers
        if hasattr(getattr(layer, "linear_attn", None), "backward_gate")
    ]
