<h1 align="center">CHAMP</h1>

<p align="center">
  <strong>Whole-body policy post-training for Unitree G1</strong><br>
  Dex3 &nbsp;·&nbsp; Wuji Hand 2 &nbsp;·&nbsp; Real-time chunking
</p>

<p align="center">
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#checkpoints">Checkpoints</a> &nbsp;·&nbsp;
  <a href="#demonstrations">Demonstrations</a> &nbsp;·&nbsp;
  <a href="#post-training">Post-training</a>
</p>

CHAMP learns coordinated body and hand actions from egocentric RGB, a task instruction, and measured robot state. This repository contains the official **post-training** code for adapting a CHAMP checkpoint to a new task.

The vision-language backbone stays frozen. A token-wise router selects two of four decoder layers and two projection experts per selected layer. The action expert predicts a **30-frame chunk at 30 Hz**. During real-time chunking (RTC) training, the first 0–7 frames are held clean and excluded from the flow loss.

| G1 configuration | State | Action per frame | Reference batch | Updates |
| --- | ---: | --- | ---: | ---: |
| [Dex3](configs/dex3.json) | 43 | 64 motion + 14 hand | 8 × 16 | 20,000 |
| [Wuji Hand 2](configs/wuji.json) | 69 | 64 motion + 40 hand | 16 × 16 | 80,000 |

## Installation

Use Linux, Python 3.10, and an NVIDIA GPU with BF16 support. Run the commands below from the repository root.

```bash
git clone https://github.com/han-li-jun/CHAMP-official.git
cd CHAMP-official
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

The Wuji recipe uses FlashAttention 2. Install it after PyTorch with `python -m pip install flash-attn==2.8.3.post1 --no-build-isolation`, or pass `--attention sdpa` to use PyTorch attention. Dex3 uses SDPA by default.

## Checkpoints

**Hugging Face release pending.** Training requires the CHAMP vision-language backbone and one matching action expert. The training commands read local files and do not download weights.

```text
weights/
├── vlm/                       # Model, tokenizer, chat template and image processor
├── dex3/action_expert.safetensors
└── wuji/action_expert.safetensors
```

Use the CHAMP Qwen3-VL backbone with 28 decoder blocks and hidden width 2048. The E7 checkpoint must contain the full FP32 `action_expert.*` state dict, including the router and projections. Start from the **raw joint-state** checkpoint for the selected hand. The trainer adapts Wuji weights to the new task automatically.

## Demonstrations

Export each independent demonstration as one directory under `data/dex3/` or `data/wuji/`. Align all arrays to the same 30 Hz clock. Row `t` contains the current observation and the command issued at that frame. Use one directory per original episode and zero-pad the episode numbers.

```text
data/dex3/episode_000000/
├── episode.json
├── rgb.npy
├── states.npy
├── action.npy
└── geometry.npy
```

An example `episode.json` for a single task

```json
{"fps": 30, "instruction": "Pick up the fruit and place it in the basket."}
```

| Array | dtype | Shape | Contents |
| --- | --- | --- | --- |
| `rgb.npy` | uint8 | T × 480 × 640 × 3 | RGB, channels last. Wuji also accepts a 320 × 240 Lanczos cache. |
| `states.npy` | float32 | T × 43 or T × 69 | Measured G1 body joints, left hand, right hand, in radians |
| `action.npy` | float32 | T × 78 or T × 104 | 64 SONIC motion coordinates, then left and right hand command angles |
| `geometry.npy` | float32 | T × 27 | Left wrist, right wrist, and relative root pose, nine values each |

Follow the exact channel order for [Dex3](src/champ/channels/dex3.json) or [Wuji Hand 2](src/champ/channels/wuji.json). To check names during preparation, include the corresponding JSON object as the optional `channels` field of `episode.json`.

Each pose contains translation in meters followed by the first two columns of its rotation matrix, concatenated column by column. Express both wrists in the current camera's OpenCV frame. For the root, use `inverse(T_world_root[t-6]) @ T_world_root[t]`. Use zero translation and identity rotation for the first six frames. The [prompt formatter](src/champ/prompt.py) quantizes these measured poses for the VLM.

Prepare the dataset for your hand configuration.

```bash
champ-prepare --robot dex3 --data data/dex3
# or
champ-prepare --robot wuji --data data/wuji
```

This writes `manifest.json` next to the episode directories. Both recipes fit action min/max on the new training frames. Chunks stop at episode boundaries and padded frames are masked.

- **Dex3** holds out 10% of episodes with a fixed seed and requires at least six episodes. Joint states remain in radians. Color jitter precedes Lanczos resizing.
- **Wuji Hand 2** shuffles all supplied training frames each epoch. It normalizes states with task min/max and folds the inverse transform into the first state projection once. Constant coordinates map to zero. Color jitter follows resizing.

## Post-training

### Single GPU

Run a short job with the same training entry point. Use a new output path for each fresh run.

```bash
champ-train --config configs/dex3.json --data data/dex3 \
  --vlm weights/vlm --expert weights/dex3/action_expert.safetensors \
  --output runs/dex3-example --batch-size 1 --workers 0 --steps 2
```

### Dex3 · one node

```bash
torchrun --standalone --nproc-per-node=8 -m champ.train \
  --config configs/dex3.json --data data/dex3 \
  --vlm weights/vlm --expert weights/dex3/action_expert.safetensors \
  --output runs/dex3
```

### Wuji Hand 2 · two nodes

Run on both nodes with `NODE_RANK` set to 0 or 1 and `MASTER_ADDR` set to the rank-zero host. Use the same absolute paths on both nodes and a shared output filesystem that supports directory renames.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 -m champ.train \
  --config configs/wuji.json --data data/wuji \
  --vlm weights/vlm --expert weights/wuji/action_expert.safetensors \
  --output runs/wuji
```

The global batch is the number of processes times `--batch-size`. Both recipes use AdamW, a peak learning rate of `1e-4`, 1,000 warmup steps, cosine decay, and gradient clipping at 1.0. The [flow objective](src/champ/objective.py) sums over valid time steps and averages over action coordinates and samples.

### Outputs and resume

Training writes `metrics.jsonl` and step directories under `--output`. Each checkpoint contains the action expert, task normalization, resolved configuration, optimizer state, update counters, and per-rank RNG state. Keep the matching VLM and task statistics with the trained expert.

To continue an interrupted run, repeat its command with `--resume` and the same data, configuration, and process count. For a new dataset, prepare a fresh manifest and start from the original raw-state expert in a new output directory.

## Acknowledgments

The [action expert](src/champ/expert.py) adapts the ψ₀ architecture from PSI-lab, USC, for CHAMP's routed features and RTC training. Its [upstream notice](licenses/Psi0.txt) and [Apache 2.0 license](licenses/Apache-2.0.txt) are included. The backbone uses Qwen3-VL through Hugging Face Transformers.
