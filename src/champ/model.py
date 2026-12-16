"""Frozen Qwen3-VL features and strict action checkpoint initialization."""

from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoModelForImageTextToText

from .expert import ActionExpert
from .normalization import fold_state
from .prepare import DIMENSIONS


def load_expert(path, manifest, *, resume=False):
    robot = manifest["robot"]
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if not resume and metadata.get("stage") == "posttrain":
            raise ValueError(
                "Use a raw-state starting checkpoint. To continue a run, use --resume."
            )
        if not resume and metadata.get("adaptation"):
            raise ValueError("Expected raw-state weights. Do not apply the state conversion twice.")
        prefix = "action_expert."
        if not all(k.startswith(prefix) for k in checkpoint.keys()):
            raise ValueError(f"{Path(path).name} must have action_expert.* keys")
        state = {k.removeprefix(prefix): checkpoint.get_tensor(k) for k in checkpoint.keys()}
    with torch.device("meta"):
        expert = ActionExpert(*DIMENSIONS[robot])
    if not resume and robot == "wuji":
        fold_state(state, manifest["stats"])
    if any(x.dtype != torch.float32 for x in state.values()):
        raise ValueError("Expected FP32 action expert tensors")
    expert.load_state_dict(state, strict=True, assign=True)
    return expert


class FrozenBackbone(nn.Module):
    layers = (4, 12, 20, 28)

    def __init__(self, path, attention):
        super().__init__()
        vlm = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation=attention, local_files_only=True
        )
        config = vlm.config.text_config
        if config.hidden_size != 2048 or config.num_hidden_layers != 28:
            raise ValueError("Expected a 28-block Qwen3-VL backbone with width 2048")
        self.encoder = vlm.model.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, batch):
        # Capture block outputs before the terminal norm, including the last block.
        language = self.encoder.language_model
        captured, handles = {}, []
        for number in self.layers:

            def capture(module, inputs, output, index=number):
                raw = output[0] if isinstance(output, tuple) else output
                captured[index] = language.norm(raw)

            handles.append(language.layers[number - 1].register_forward_hook(capture))
        try:
            inputs = {
                k: batch[k]
                for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
            }
            self.encoder(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
            return torch.stack([captured[i] for i in self.layers], dim=2)
        finally:
            for handle in handles:
                handle.remove()
