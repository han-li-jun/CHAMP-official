"""Index aligned episodes and fit training-only normalizers without loading RGB into RAM."""

import argparse
import json
from pathlib import Path

import numpy as np

CHANNELS = {
    name: json.loads((Path(__file__).parent / "channels" / f"{name}.json").read_text())
    for name in ("dex3", "wuji")
}
DIMENSIONS = {name: (len(keys["state"]), len(keys["action"])) for name, keys in CHANNELS.items()}


def arrays(path):
    return {
        key: np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("rgb", "states", "action", "geometry")
    }


def inspect_episode(path, robot):
    meta = json.loads((path / "episode.json").read_text())
    if "channels" in meta and meta["channels"] != CHANNELS[robot]:
        raise ValueError(f"{path}: channel order does not match the {robot} checkpoint")
    instruction = meta.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip() or meta.get("fps") != 30:
        raise ValueError(f"{path}: provide a nonempty instruction and fps=30")
    state_dim, action_dim = DIMENSIONS[robot]
    data = arrays(path)
    n = len(data["states"])
    if not n:
        raise ValueError(f"{path}: empty episode")
    rgb = data["rgb"]
    sizes = [(480, 640)] if robot == "dex3" else [(480, 640), (240, 320)]
    if rgb.dtype != np.uint8 or rgb.shape not in [(n, h, w, 3) for h, w in sizes]:
        raise ValueError(f"{path}: invalid RGB array {rgb.shape}, expected {n} frames at {sizes}")
    for name, dim in (("states", state_dim), ("action", action_dim), ("geometry", 27)):
        x = data[name]
        if x.dtype != np.float32 or x.shape != (n, dim) or not np.isfinite(x).all():
            raise ValueError(
                f"{path}/{name}.npy must contain finite float32 values of shape {(n, dim)}"
            )
    return data, {"path": path.name, "instruction": instruction.strip(), "frames": n}


def prepare(root, robot):
    folders = sorted(path.parent for path in root.glob("*/episode.json"))
    if not folders:
        raise ValueError(f"No episode directories found under {root}")
    if len({path.resolve() for path in folders}) != len(folders):
        raise ValueError("Duplicate episode directories")
    validation = set()
    if robot == "dex3":
        if len(folders) < 6:
            raise ValueError("Dex3 requires at least 6 episodes for the 90/10 split")
        ids = np.random.default_rng(20261012).permutation(len(folders))
        validation = set(ids[: round(len(folders) * 0.1)])
    records = []
    stats = {}
    for index, folder in enumerate(folders):
        data, record = inspect_episode(folder, robot)
        record["split"] = "val" if index in validation else "train"
        records.append(record)
        if record["split"] == "val":
            continue
        for key in ("states", "action"):
            low, high = data[key].min(0), data[key].max(0)
            if key in stats:
                low = np.minimum(low, stats[key]["min"])
                high = np.maximum(high, stats[key]["max"])
            stats[key] = {"min": low, "max": high}
    stats = {k: {name: arr.tolist() for name, arr in bounds.items()} for k, bounds in stats.items()}
    result = {"robot": robot, "fps": 30, "episodes": records, "stats": stats}
    output = root / "manifest.json"
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=DIMENSIONS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.data, args.robot)
    for split in ("train", "val"):
        episodes = [e for e in manifest["episodes"] if e["split"] == split]
        print(f"{split}: {len(episodes)} episodes, {sum(e['frames'] for e in episodes)} frames")
    print(args.data / "manifest.json")


if __name__ == "__main__":
    main()
