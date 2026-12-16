"""Bounded episode caching, frame-aligned chunks and the Qwen input pipeline."""

from bisect import bisect_right
from collections import OrderedDict

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from .normalization import bounds, normalize
from .prepare import arrays
from .prompt import build_prompt, build_state_text


class Episodes(Dataset):
    def __init__(self, root, manifest, split):
        self.root = root
        self.episodes = [e for e in manifest["episodes"] if e["split"] == split]
        if not self.episodes:
            raise ValueError(f"Empty {split} split")
        self.ends = np.cumsum([e["frames"] for e in self.episodes]).tolist()
        self.cache = OrderedDict()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, key):
        index, seed = key
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect_right(self.ends, index)
        frame = index - (self.ends[slot - 1] if slot else 0)
        episode = self.episodes[slot]
        if slot not in self.cache:
            self.cache[slot] = arrays(self.root / episode["path"])
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(slot)
        data = self.cache[slot]
        geometry = data["geometry"][frame]
        text = build_state_text(hand_state=geometry[:18], body_state=geometry[18:])
        indices = frame + np.arange(30)
        valid = indices < episode["frames"]
        indices = indices.clip(max=episode["frames"] - 1)
        return {
            "prompt": build_prompt(episode["instruction"], text),
            "image": Image.fromarray(np.array(data["rgb"][frame], copy=True)),
            "states": data["states"][frame : frame + 1].copy(),
            "actions": data["action"][indices],
            "valid": valid,
            "seed": seed,
        }


class BatchStream(Sampler):
    """Reconstruct a rank's sample and augmentation stream from its consumed batch count."""

    def __init__(self, n, batch_size, rank, world, seed, robot, start, stop):
        self.n, self.batch, self.rank, self.world = n, batch_size, rank, world
        self.seed, self.robot, self.start, self.stop = seed, robot, start, stop
        if robot == "wuji" and n < batch_size * world:
            raise ValueError("Wuji needs one full global batch. Reduce --batch-size or add frames.")

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        generator = torch.Generator()
        total = self.world * self.batch
        previous_epoch = None
        for step in range(self.start, self.stop):
            if self.robot == "dex3":
                generator.manual_seed(self.seed + step)
                indices = torch.randint(self.n, (self.world, self.batch), generator=generator)[
                    self.rank
                ]
            else:
                epoch, offset = divmod(step, self.n // total)
                if epoch != previous_epoch:
                    generator.manual_seed(self.seed + epoch)
                    order = torch.randperm(self.n, generator=generator)
                    previous_epoch = epoch
                start = offset * total + self.rank * self.batch
                indices = order[start : start + self.batch]
            first = self.seed + step * total + self.rank * self.batch
            yield [(index, first + slot) for slot, index in enumerate(indices.tolist())]


class Collator:
    def __init__(self, processor, manifest, augment):
        self.processor = processor
        self.wuji = manifest["robot"] == "wuji"
        self.states = bounds(manifest["stats"], "states")
        self.actions = bounds(manifest["stats"], "action")
        self.jitter = (
            v2.ColorJitter(brightness=0.2, contrast=(0.8, 1.2), saturation=(0.8, 1.2), hue=0.05)
            if augment
            else None
        )

    def image(self, sample):
        image = sample["image"]
        if self.wuji:
            image = image.resize((320, 240), Image.Resampling.LANCZOS)
        if self.jitter is not None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(sample["seed"])
                image = self.jitter(image)
        if not self.wuji:
            image = image.resize((320, 240), Image.Resampling.LANCZOS)
        return image

    def __call__(self, samples):
        from qwen_vl_utils import process_vision_info

        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self.image(sample)},
                        {"type": "text", "text": sample["prompt"]},
                    ],
                }
            ]
            for sample in samples
        ]
        texts = [
            self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            for message in messages
        ]
        images, videos = process_vision_info(messages, image_patch_size=16)
        encoded = self.processor(
            text=texts, images=images, videos=videos, padding=True, return_tensors="pt"
        )
        states = np.stack([s["states"] for s in samples])
        if self.wuji:
            states = normalize(states, *self.states, exact_constants=True)
        actions = normalize(
            np.stack([s["actions"] for s in samples]), *self.actions, exact_constants=self.wuji
        )
        return {
            **{
                key: encoded[key]
                for key in ("input_ids", "pixel_values", "image_grid_thw", "attention_mask")
            },
            "states": torch.from_numpy(states),
            "actions": torch.from_numpy(actions),
            "valid": torch.from_numpy(np.stack([s["valid"] for s in samples])),
        }
