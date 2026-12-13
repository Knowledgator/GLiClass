"""Serve a decoder-kv model with its backbone running in vLLM.

vLLM (with the ``gliclass_vllm`` plugin, see ``integrations/vllm``) runs the decoder backbone on its native
kernels and returns the hidden states of each prompt's label section. Everything else stays here: prompt
building, the scorer, calibration and the HTTP routes. Only the scorer's weights are loaded in this process.
"""

import json
import base64
from typing import Any
from pathlib import Path
from dataclasses import dataclass

import torch
import requests
from torch import nn
from safetensors import safe_open
from torch.nn.utils.rnn import pad_sequence

from ..model import GLiClassModel
from ..config import GLiClassModelConfig

BACKBONE_PREFIX = "model.decoder_model."
# Inputs of a local backbone that the remote one has no use for.
IGNORED_INPUTS = {"return_dict", "use_cache", "past_key_values", "mm_token_type_ids"}


@dataclass
class RemoteBackboneOutput:
    """What ``GLiClassDecoderKV.forward`` reads from a backbone that returns the label section only."""

    label_section: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    last_hidden_state: torch.Tensor | None = None
    past_key_values: Any = None


def label_section_start(token_ids: torch.Tensor, sep_token_id: int, class_token_id: int) -> int:
    """First position of the label section (the rule of ``GLiClassDecoderKV._extract_label_section``)."""
    class_positions = (token_ids == class_token_id).nonzero(as_tuple=True)[0]
    if class_positions.numel() == 0:
        return 0
    separators = (token_ids[: int(class_positions[0])] == sep_token_id).nonzero(as_tuple=True)[0]
    return int(separators[-1]) + 1 if separators.numel() else 0


class VLLMBackbone(nn.Module):
    """Stands in for the decoder backbone: sends token ids to vLLM's pooling route."""

    def __init__(
        self,
        url: str,
        model: str,
        hidden_size: int,
        sep_token_id: int,
        class_token_id: int,
        timeout_s: float = 600.0,
        api_key: str | None = None,
    ) -> None:
        super().__init__()
        self.url = url.rstrip("/")
        self.served_model = model
        self.hidden_size = hidden_size
        self.sep_token_id = sep_token_id
        self.class_token_id = class_token_id
        self.timeout_s = timeout_s
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        # Follows the scorer through ``model.to(...)``: where and in what dtype to hand the states over.
        self.register_buffer("_placement", torch.zeros((), dtype=torch.bfloat16), persistent=False)

    def tie_weights(self, **kwargs) -> None:
        """Nothing to tie: the weights live in vLLM."""

    def health(self) -> None:
        """Raise unless vLLM answers and serves the expected model."""
        response = self.session.get(f"{self.url}/v1/models", timeout=30)
        response.raise_for_status()
        served = [entry["id"] for entry in response.json().get("data", [])]
        if self.served_model not in served:
            raise RuntimeError(f"vLLM at {self.url} serves {served}, not {self.served_model!r}.")

    def forward(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None, **kwargs
    ) -> RemoteBackboneOutput:
        extra = sorted(key for key, value in kwargs.items() if value is not None and key not in IGNORED_INPUTS)
        if input_ids is None or extra:
            raise ValueError(f"The vLLM backbone takes token ids only; got unsupported inputs {extra}.")
        ids = input_ids.cpu()
        if attention_mask is None:
            rows = list(ids)
        else:
            mask = attention_mask.cpu().bool()
            rows = [row[row_mask] for row, row_mask in zip(ids, mask)]  # vLLM takes prompts without padding
        body = {
            "model": self.served_model,
            "task": "token_embed",
            "input": [row.tolist() for row in rows],
            "encoding_format": "base64",
            "embed_dtype": "bfloat16",  # the backbone's own dtype: nothing is lost in transit
            "endianness": "little",
        }
        response = self.session.post(f"{self.url}/pooling", json=body, timeout=self.timeout_s)
        if response.status_code != 200:
            raise RuntimeError(f"vLLM backbone request failed ({response.status_code}): {response.text[:500]}")
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        if len(data) != len(rows):
            raise RuntimeError(f"vLLM returned {len(data)} results for {len(rows)} prompts.")

        device, dtype = self._placement.device, self._placement.dtype
        states, section_ids = [], []
        for row, item in zip(rows, data):
            start = label_section_start(row, self.sep_token_id, self.class_token_id)
            hidden = torch.frombuffer(bytearray(base64.b64decode(item["data"])), dtype=torch.bfloat16)
            hidden = hidden.view(-1, self.hidden_size)
            if hidden.shape[0] != row.shape[0] - start:
                raise RuntimeError(
                    f"vLLM returned {hidden.shape[0]} label-section states, expected {row.shape[0] - start}. "
                    "Is it serving this checkpoint with the gliclass_vllm plugin?"
                )
            states.append(hidden)
            section_ids.append(row[start:])
        lengths = torch.tensor([section.shape[0] for section in section_ids], device=device)
        label_hidden = pad_sequence(states, batch_first=True).to(device=device, dtype=dtype)
        label_ids = pad_sequence(section_ids, batch_first=True).to(device)
        mask_dtype = attention_mask.dtype if attention_mask is not None else torch.long
        positions = torch.arange(label_ids.shape[1], device=device)
        label_mask = (positions.unsqueeze(0) < lengths.unsqueeze(1)).to(mask_dtype)
        return RemoteBackboneOutput(label_section=(label_hidden, label_ids, label_mask))


def _weight_files(model_dir: Path) -> dict[str, list[str]]:
    """Tensor names by safetensors file."""
    index = model_dir / "model.safetensors.index.json"
    files: dict[str, list[str]] = {}
    if index.exists():
        for name, file in json.loads(index.read_text())["weight_map"].items():
            files.setdefault(file, []).append(name)
        return files
    single = model_dir / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No safetensors weights in {model_dir}.")
    with safe_open(single, "pt") as handle:
        return {single.name: list(handle.keys())}


def load_model_with_vllm_backbone(
    model: str,
    url: str,
    served_model: str = "gliclass",
    dtype: torch.dtype = torch.bfloat16,
    timeout_s: float = 600.0,
    api_key: str | None = None,
) -> GLiClassModel:
    """Build a decoder-kv ``GLiClassModel`` whose backbone is a running vLLM server; loads the scorer weights only."""
    model_dir = Path(model)
    if not model_dir.is_dir():
        from huggingface_hub import snapshot_download

        model_dir = Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors"]))
    config = GLiClassModelConfig.from_pretrained(model_dir)
    if config.architecture_type != "decoder-kv":
        raise ValueError(f"A vLLM backbone needs a decoder-kv checkpoint, got {config.architecture_type!r}.")
    backbone = VLLMBackbone(
        url, served_model, config.hidden_size, config.sep_token_index, config.class_token_index, timeout_s, api_key
    )
    backbone.health()
    gliclass_model = GLiClassModel(config, decoder_model=backbone)
    state = {}
    for file, names in _weight_files(model_dir).items():
        names = [name for name in names if not name.startswith(BACKBONE_PREFIX)]
        if names:
            with safe_open(model_dir / file, "pt") as handle:
                state.update({name: handle.get_tensor(name) for name in names})
    gliclass_model.load_state_dict(state, strict=True)
    return gliclass_model.to(dtype)
