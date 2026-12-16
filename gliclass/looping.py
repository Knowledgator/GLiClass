"""Training-free anchored looping of transformer layers, for every GLiClass backbone.

Each looped layer L (a map of the residual stream, h -> L(h)) is applied K times as damped Euler sub-steps on
R(x) = L(x) - x, anchored to its ordinary output:

    a = L(x0)                                  # anchor, also sub-step 1; its MoE routing is recorded
    x, y = x0, a
    for k in range(K):                         # K damped Euler sub-steps of size 1/K
        if k > 0: y = L(x)                     # MoE routing pinned to the anchor's (top-k experts and weights)
        x = x + (y - x) / K
    out = beta * a + (1 - beta) * x

K = 1 is the unmodified layer, exactly. Layers are looped one after the other (L_i^K o L_j^K o ...). Nothing is
added to the parameters or the state dict: a looped layer only gets an instance-level `forward`.

Which layers: those of the text encoder only. uni-encoder / bi-encoder / bi-encoder-fused: `encoder_model`
(never the label encoder); encoder-decoder(-cls): the encoder stack of `encoder_decoder_model`; decoder-kv: the
text decoder of `decoder_model`. Indices may be negative (-1 = last layer).

Settings live in the model config (`loop_layers`, `loop_steps`, `loop_beta`, `loop_pin_routing`), so they are
saved with the model and can be given to `from_pretrained`. `GLiClassModel.set_loop` changes them in place;
`GLiClassModel.looping(...)` overrides them for a block of code (per thread / asyncio task, the config is untouched).

Not supported: a looped layer that reads or writes a KV cache (the streaming decoder-kv path). Gemma 4 KV sharing
is supported: a looped layer hands the anchor pass's keys / values to the layers that reuse them.
"""

from __future__ import annotations

import types
import functools
import contextlib
from typing import Any, Iterator
from contextvars import ContextVar
from collections.abc import MutableMapping

import torch
from torch import nn

LOOP_FIELDS = ("loop_layers", "loop_steps", "loop_beta", "loop_pin_routing")
# names of the KV cache argument of a layer across transformers versions and model families
_CACHE_KWARGS = ("cache", "past_key_values", "past_key_value", "cache_params", "layer_past")
_ROUTER_NAMES = ("gate", "router")

# per-context overrides: {id(controller): settings}; set by AnchoredLoop.override
_OVERRIDES: ContextVar[dict | None] = ContextVar("gliclass_loop_overrides", default=None)
# routing of the looped layer calls running in this context: {layer key: (mode, {router slot: output})}.
# A context variable (not a layer attribute) so concurrent threads looping the same layer do not mix routings.
_ROUTING: ContextVar[dict | None] = ContextVar("gliclass_loop_routing", default=None)


def validate_loop_settings(layers, steps, beta, pin_routing) -> None:
    if layers is not None:
        if isinstance(layers, (int, str)) or not all(isinstance(i, int) and not isinstance(i, bool) for i in layers):
            raise ValueError(f"loop_layers must be a list of layer indices or None, got {layers!r}")
        if len(set(layers)) != len(list(layers)):
            raise ValueError(f"loop_layers has repeated indices: {layers!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"loop_steps must be an integer >= 1, got {steps!r}")
    if not isinstance(beta, (int, float)) or isinstance(beta, bool) or not 0.0 <= float(beta) <= 1.0:
        raise ValueError(f"loop_beta must be a number in [0, 1], got {beta!r}")
    if not isinstance(pin_routing, bool):
        raise ValueError(f"loop_pin_routing must be a bool, got {pin_routing!r}")


def _unwrap(module: nn.Module) -> nn.Module:
    """Look through PEFT / PolyLoRA style wrappers to the transformers model."""
    for _ in range(8):
        inner = None
        if hasattr(module, "get_base_model"):
            inner = module.get_base_model()
        elif isinstance(getattr(module, "base_model", None), nn.Module):
            inner = module.base_model
        if inner is None or inner is module:
            return module
        module = inner
    return module


_STACK_PATHS = (
    ("layers",),
    ("encoder", "layer"),
    ("encoder", "layers"),
    ("encoder", "block"),
    ("block",),
    ("layer",),
    ("model", "layers"),
)


def _homogeneous_lists(module: nn.Module):
    for name, child in module.named_modules():
        if isinstance(child, nn.ModuleList) and len(child) > 1 and len({type(m) for m in child}) == 1:
            yield name, child


def find_text_layers(gliclass_model) -> nn.ModuleList:
    """The decoder / encoder layers of the text backbone of a GLiClassModel (see the module docstring)."""
    arch = gliclass_model.config.architecture_type
    inner = gliclass_model.model
    attr = {
        "uni-encoder": "encoder_model",
        "bi-encoder": "encoder_model",
        "bi-encoder-fused": "encoder_model",
        "encoder-decoder": "encoder_decoder_model",
        "encoder-decoder-cls": "encoder_decoder_model",
        "decoder-kv": "decoder_model",
    }.get(arch)
    if attr is None or not hasattr(inner, attr):
        raise ValueError(f"Anchored looping does not know the text backbone of architecture_type={arch!r}.")
    backbone = _unwrap(getattr(inner, attr))
    if arch in {"encoder-decoder", "encoder-decoder-cls"} and hasattr(backbone, "get_encoder"):
        backbone = _unwrap(backbone.get_encoder())
    backbone = getattr(backbone, "language_model", backbone)  # multi-modal: the text decoder
    backbone = _unwrap(backbone)

    for path in _STACK_PATHS:
        node = backbone
        for name in path:
            node = getattr(node, name, None)
            if node is None:
                break
        if isinstance(node, nn.ModuleList) and len(node) > 0:
            return node
    candidates = sorted(_homogeneous_lists(backbone), key=lambda item: len(item[1]), reverse=True)
    if not candidates:
        raise ValueError(f"No transformer layer stack found in {type(backbone).__name__}.")
    return candidates[0][1]


def _find_routers(layer: nn.Module) -> list[nn.Module]:
    """MoE routers of a layer: a submodule named gate / router next to an `experts` module."""
    routers = []
    for parent in layer.modules():
        if not hasattr(parent, "experts"):
            continue
        for name in _ROUTER_NAMES:
            child = getattr(parent, name, None)
            if isinstance(child, nn.Module) and child not in routers:
                routers.append(child)
    return routers


class _LayerKey:
    """Identity of a patched layer in _ROUTING (copied along with the layer by deepcopy)."""


def _router_hook(key: _LayerKey, slot: int, _module, _args, output):
    entry = (_ROUTING.get() or {}).get(key)
    if entry is None:
        return None
    mode, routing = entry
    if mode == "record":
        routing[slot] = output
    elif mode == "pinned" and slot in routing:
        return routing[slot]
    return None


def _split(output):
    """(hidden states, extra outputs or None) of a layer's return value."""
    if isinstance(output, torch.Tensor):
        return output, None
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0], tuple(output[1:])
    raise TypeError(f"Anchored looping cannot handle a layer that returns {type(output).__name__}.")


def _looped_forward(self, *args, **kwargs):
    """Instance-level forward of a patched layer (bound with types.MethodType so deepcopy keeps it per copy)."""
    controller, index = self._gliclass_loop
    original = self._gliclass_loop_original
    call = original if original is not None else functools.partial(type(self).forward, self)
    steps, beta, pin = controller.layer_settings(index)
    if steps <= 1:
        return call(*args, **kwargs)
    for name in _CACHE_KWARGS:
        if kwargs.get(name) is not None:
            raise ValueError(
                "Anchored looping does not support a KV cache (the streaming decoder-kv path): run without a cache, "
                "or turn looping off for this call with model.looping(steps=1) / model.set_loop(steps=1)."
            )

    if args:
        x0, rest = args[0], args[1:]

        def run(hidden):
            return call(hidden, *rest, **kwargs)

    else:
        x0 = kwargs.pop("hidden_states")

        def run(hidden):
            return call(hidden_states=hidden, **kwargs)

    shared = kwargs.get("shared_kv_states")  # Gemma 4 KV sharing
    shared = shared if isinstance(shared, MutableMapping) else None

    pin = pin and self._gliclass_loop_routers > 0
    if pin:
        # MoE: record the anchor pass's routing and replay it in the sub-steps (see _router_hook). Setting a
        # context variable breaks a torch.compile graph, so dense layers (nothing to pin) never do it.
        routing = {}
        entries = dict(_ROUTING.get() or {})
        entries[self._gliclass_loop_key] = ("record", routing)
        token = _ROUTING.set(entries)
    try:
        anchor, extra = _split(run(x0))
        shared_after_anchor = dict(shared) if shared is not None else None
        if pin:
            entries[self._gliclass_loop_key] = ("pinned", routing)
        x, y = x0, anchor
        for step in range(steps):
            if step > 0:
                y, _ = _split(run(x))
            x = x + (y - x) / steps
    finally:
        if pin:
            _ROUTING.reset(token)
    if shared is not None:
        shared.clear()
        shared.update(shared_after_anchor)
    out = beta * anchor + (1.0 - beta) * x
    if extra is None:
        return out
    return (out, *extra)


class AnchoredLoop:
    """Patches the text layers of a GLiClassModel and resolves the active loop settings for each call.

    All layers of the stack are patched once; a layer whose index is not in the active loop_layers (or with
    loop_steps == 1) runs its original forward. Settings come from the config unless overridden by
    `override(...)` in the current context.
    """

    def __init__(self, config, layers: nn.ModuleList):
        self.config = config
        self.num_layers = len(layers)
        self._layers = list(layers)
        for index, layer in enumerate(layers):
            if getattr(layer, "_gliclass_loop", None) is not None:
                raise ValueError(f"layer {index} is already patched for anchored looping")
            layer._gliclass_loop_original = layer.__dict__.get("forward")
            layer._gliclass_loop = (self, index)
            layer._gliclass_loop_key = _LayerKey()
            routers = _find_routers(layer)
            layer._gliclass_loop_routers = len(routers)
            for slot, router in enumerate(routers):
                router.register_forward_hook(functools.partial(_router_hook, layer._gliclass_loop_key, slot))
            layer.forward = types.MethodType(_looped_forward, layer)

    def uninstall(self) -> None:
        """Restore the original layers (also on a deep copy: the hooks are found by their function)."""
        for layer in self._layers:
            for module in layer.modules():
                for hook_id, hook in list(module._forward_hooks.items()):
                    if isinstance(hook, functools.partial) and hook.func is _router_hook:
                        del module._forward_hooks[hook_id]
            del layer.forward
            if layer._gliclass_loop_original is not None:
                layer.forward = layer._gliclass_loop_original
            for name in ("_gliclass_loop", "_gliclass_loop_original", "_gliclass_loop_key", "_gliclass_loop_routers"):
                delattr(layer, name)
        self._layers = []

    def config_settings(self) -> dict[str, Any]:
        return {name: getattr(self.config, name) for name in LOOP_FIELDS}

    def settings(self) -> dict[str, Any]:
        """The settings in effect here: the config's, with this context's overrides applied."""
        values = self.config_settings()
        overrides = (_OVERRIDES.get() or {}).get(id(self))
        if overrides:
            values.update(overrides)
        return values

    def normalize_layers(self, layers) -> tuple[int, ...]:
        if layers is None:
            return ()
        out = []
        for index in layers:
            if not -self.num_layers <= index < self.num_layers:
                raise ValueError(f"loop layer {index} is out of range for a stack of {self.num_layers} layers")
            out.append(index % self.num_layers)
        if len(set(out)) != len(out):
            raise ValueError(f"loop_layers {list(layers)} name the same layer twice")
        return tuple(out)

    def layer_settings(self, index: int) -> tuple[int, float, bool]:
        values = self.settings()
        if values["loop_steps"] <= 1 or index not in self.normalize_layers(values["loop_layers"]):
            return 1, 1.0, False
        return int(values["loop_steps"]), float(values["loop_beta"]), bool(values["loop_pin_routing"])

    @contextlib.contextmanager
    def override(self, **values) -> Iterator[None]:
        """Use these settings (any of LOOP_FIELDS) in this context, on top of outer overrides and the config."""
        unknown = set(values) - set(LOOP_FIELDS)
        if unknown:
            raise TypeError(f"unknown loop settings: {sorted(unknown)}")
        current = dict(_OVERRIDES.get() or {})
        merged = {**current.get(id(self), {}), **values}
        settings = {**self.config_settings(), **merged}
        validate_loop_settings(
            settings["loop_layers"], settings["loop_steps"], settings["loop_beta"], settings["loop_pin_routing"]
        )
        self.normalize_layers(settings["loop_layers"])
        current[id(self)] = merged
        token = _OVERRIDES.set(current)
        try:
            yield
        finally:
            _OVERRIDES.reset(token)
