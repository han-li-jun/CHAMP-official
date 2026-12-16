"""Atomic action-only checkpoints with optimizer state and per-rank RNG recovery."""

import hashlib
import json
from pathlib import Path
import tempfile

from safetensors.torch import save_file
import torch
import torch.distributed as dist


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def latest(output):
    candidates = [
        p
        for p in output.glob("step-*")
        if p.is_dir()
        and all(
            (p / name).is_file()
            for name in (
                "action_expert.safetensors",
                "trainer.pt",
                "normalization.json",
                "config.json",
            )
        )
    ]
    if not candidates:
        raise FileNotFoundError(f"No complete checkpoint in {output}")
    return max(candidates, key=lambda p: int(p.name.removeprefix("step-")))


def save(output, expert, optimizer, config, manifest, progress, device):
    local = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        local["cuda"] = torch.cuda.get_rng_state(device)
    states = [local]
    if dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local)
    if not dist.is_initialized() or dist.get_rank() == 0:
        target = output / f"step-{progress['updates']:06d}"
        with tempfile.TemporaryDirectory(prefix=".saving-", dir=output) as directory:
            temp = Path(directory)
            save_file(
                {"action_expert." + k: v for k, v in expert.state_dict().items()},
                str(temp / "action_expert.safetensors"),
                metadata={"stage": "posttrain", "robot": manifest["robot"]},
            )
            torch.save(
                {"optimizer": optimizer.state_dict(), "rng": states, "progress": progress},
                temp / "trainer.pt",
            )
            (temp / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            normalization = {
                "robot": manifest["robot"],
                "stats": manifest["stats"],
                "state_normalization": "minmax" if manifest["robot"] == "wuji" else "raw",
            }
            (temp / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n")
            temp.rename(target)
        print(f"Saved {target}", flush=True)
    if dist.is_initialized():
        dist.barrier()


def restore(folder, optimizer, device, rank):
    state = torch.load(folder / "trainer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    rng = state["rng"][rank]
    torch.set_rng_state(rng["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    return state["progress"]
