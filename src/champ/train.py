"""Post-train the CHAMP E7 projection and action expert with a frozen backbone."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from . import checkpoint
from .data import BatchStream, Collator, Episodes
from .model import FrozenBackbone, load_expert
from .objective import objective


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, required=True, help="Directory containing manifest.json"
    )
    parser.add_argument(
        "--vlm", type=Path, required=True, help="Local Qwen3-VL model and processor"
    )
    parser.add_argument("--expert", type=Path, required=True, help="Raw-state E7 .safetensors file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="Restore the last complete output checkpoint"
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Samples per process")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--attention", choices=("sdpa", "flash_attention_2"))
    return parser.parse_args()


def configure(args, world):
    cfg = json.loads(args.config.read_text())
    for name in ("steps", "batch_size", "workers", "attention"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if min(cfg["steps"], cfg["batch_size"], cfg["save_every"]) < 1 or cfg["workers"] < 0:
        raise ValueError(
            "Use positive steps, batch size and save interval, and nonnegative workers"
        )
    path = args.data / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest["robot"] != cfg["robot"] or manifest["fps"] != 30:
        raise ValueError("The manifest and training recipe must use the same robot and 30 Hz")
    if not (args.vlm / "config.json").is_file() or not args.expert.is_file():
        raise FileNotFoundError("Supply a local VLM directory and the matching action expert file")
    cfg.update(
        world_size=world,
        vlm=str(args.vlm.resolve()),
        expert=str(args.expert.resolve()),
        data=str(args.data.resolve()),
        manifest_sha256=checkpoint.digest(path),
        expert_sha256=checkpoint.digest(args.expert),
    )
    return cfg, manifest


def loader(args, cfg, manifest, processor, rank, start, split):
    training = split == "train"
    data = Episodes(args.data, manifest, split)
    stop = cfg["steps"] + cfg.get("max_skips", 0) if training else cfg["validation_batches"]
    seed = cfg["seed"] + (0 if training else 900000)
    stream = BatchStream(
        len(data), cfg["batch_size"], rank, cfg["world_size"], seed, cfg["robot"], start, stop
    )
    workers = cfg["workers"] if training else 0
    return DataLoader(
        data,
        batch_sampler=stream,
        collate_fn=Collator(processor, manifest, training),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed + rank),
        **({"multiprocessing_context": "spawn"} if workers else {}),
    )


def learning_rate(cfg, updates):
    # Dex3 schedules by the next successful update. Wuji starts with scheduler index zero.
    step = updates + int(cfg["robot"] == "dex3")
    warm = cfg["warmup"]
    if step < warm:
        return cfg["lr"] * step / warm
    ratio = (step - warm) / max(1, cfg["steps"] - warm)
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * ratio))


def compute(model, backbone, batch, device):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with torch.autocast(device.type, dtype=torch.bfloat16):
        features = backbone(batch)
        return objective(model, features, batch)


def reduce(value, op):
    if dist.is_initialized():
        dist.all_reduce(value, op=op)
    return value


def report(values, step, split, rank, cfg, output, **extra):
    averages = reduce(values, dist.ReduceOp.SUM) / cfg["world_size"]
    if rank == 0:
        metrics = dict(zip(("loss", "flow", "layer_balance", "expert_balance"), averages.tolist()))
        record = json.dumps(dict(step=step, split=split, **metrics, **extra), allow_nan=False)
        print(record, flush=True)
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(record + "\n")


@torch.no_grad()
def validate(model, backbone, batches, device, rank, cfg, step, output):
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        seed = cfg["seed"] + 100000 + rank
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        model.eval()
        sums = torch.zeros(4, device=device)
        for batch in batches:
            _, values = compute(model, backbone, batch, device)
            sums += values
        report(sums / len(batches), step, "val", rank, cfg, output)
        model.train()


def train(args, device, rank, world):
    cfg, manifest = configure(args, world)
    output = args.output
    source = args.expert
    if args.resume:
        folder = checkpoint.latest(output)
        if json.loads((folder / "config.json").read_text()) != cfg:
            raise ValueError("Resume requires the original configuration, data and world size")
        source = folder / "action_expert.safetensors"
    elif rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print(f"Training {cfg['robot']} with global batch {world * cfg['batch_size']}", flush=True)
    processor = AutoProcessor.from_pretrained(args.vlm, local_files_only=True)
    expert = load_expert(source, manifest, resume=args.resume).to(device)
    backbone = FrozenBackbone(args.vlm, cfg["attention"]).to(device)
    model = expert
    if world > 1:
        model = DistributedDataParallel(
            expert, device_ids=[device.index], find_unused_parameters=True, broadcast_buffers=False
        )
    params = [p for p in expert.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=(0.95, 0.999),
        weight_decay=1e-6,
        fused=device.type == "cuda" and cfg["robot"] == "dex3",
    )
    torch.manual_seed(cfg["seed"] + rank)
    progress = {"updates": 0, "attempts": 0, "consecutive_skips": 0}
    if args.resume:
        progress = checkpoint.restore(folder, optimizer, device, rank)
        if progress["updates"] >= cfg["steps"]:
            return
    batches = loader(args, cfg, manifest, processor, rank, progress["attempts"], "train")
    validation = None
    if cfg["robot"] == "dex3":
        validation = loader(args, cfg, manifest, processor, rank, 0, "val")
    model.train()
    for batch in batches:
        progress["attempts"] += 1
        lr = learning_rate(cfg, progress["updates"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss, values = compute(model, backbone, batch, device)
        if not reduce(torch.isfinite(loss).int(), dist.ReduceOp.MIN).item():
            raise FloatingPointError(f"Nonfinite loss at attempt {progress['attempts']}")
        loss.backward()
        gradients = [p.grad for p in params if p.grad is not None]
        norm = torch.nn.utils.get_total_norm(gradients)
        maximum = reduce(norm.detach().clone(), dist.ReduceOp.MAX).item()
        if not math.isfinite(maximum):
            raise FloatingPointError("Nonfinite gradient norm")
        if maximum > cfg.get("spike_threshold", math.inf):
            progress["consecutive_skips"] += 1
            skipped = progress["attempts"] - progress["updates"]
            if rank == 0:
                print(
                    f"Skipping attempt {progress['attempts']} with gradient norm {maximum}",
                    flush=True,
                )
            if (
                skipped > cfg["max_skips"]
                or progress["consecutive_skips"] >= cfg["max_consecutive_skips"]
            ):
                raise FloatingPointError("Too many rejected gradient updates")
            continue
        torch.nn.utils.clip_grads_with_norm_(params, 1.0, norm)
        optimizer.step()
        progress["consecutive_skips"] = 0
        progress["updates"] += 1
        step = progress["updates"]
        done = step == cfg["steps"]
        if step == 1 or step % 20 == 0 or done:
            report(values, step, "train", rank, cfg, output, lr=lr, grad_norm=maximum)
        if validation is not None and (step % cfg["validate_every"] == 0 or done):
            validate(model, backbone, validation, device, rank, cfg, step, output)
        if step % cfg["save_every"] == 0 or done:
            checkpoint.save(output, expert, optimizer, cfg, manifest, progress, device)
        if done:
            return
    raise RuntimeError("Input stream ended before the requested number of updates")


def main():
    args = arguments()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    else:
        if world > 1:
            raise RuntimeError("Distributed post-training requires CUDA")
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
