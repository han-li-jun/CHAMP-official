<p align="center">
  <a href="https://han-li-jun.github.io/CHAMP/"><img src="docs/assets/champ.png" width="100%" alt="CHAMP · Whole-body Motion Intelligence. A Unitree G1 rises from a crouch over one second, with body and fingertip positions marked."></a>
</p>

<p align="center"><strong>Coordinated Humanoid Loco-Manipulation<br>with Whole-Body Motion Priors</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.30449"><img height="24" alt="arXiv 2611.30449" src="https://img.shields.io/badge/arXiv-2611.30449-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://han-li-jun.github.io/CHAMP/"><img height="24" alt="Project Page" src="https://img.shields.io/badge/%F0%9F%8C%90-Project_Page-4285F4?style=flat"></a>
  <a href="https://huggingface.co/CHAMP-D/CHAMP"><img height="24" alt="Hugging Face Models" src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?style=flat&amp;logo=huggingface"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#real-world-demos">Demos</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="docs/post-training.md">Training Guide</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

[![CHAMP architecture. Motion pretraining teaches the vision-language model to predict body and hand motion. During action grounding, a router selects layer features for the action expert.](docs/assets/architecture.png)](https://han-li-jun.github.io/CHAMP/#method)

**CHAMP** coordinates walking, reaching, and grasping on a humanoid robot. We pretrain a vision-language model to predict body and hand motion using about [2,298 hours of motion data](https://han-li-jun.github.io/CHAMP/#data) from humans, real robots, and simulated robots.

Given an egocentric RGB image and a task instruction, the Coordination-oriented Action Expert (CAE) selects features from multiple layers of the vision-language model. It combines these features with the measured robot state to jointly predict a whole-body motion latent and commands for both hands.

This repository provides the official **post-training code** for the Unitree G1 with **Dex3** or **Wuji Hand 2** hands. To adapt CHAMP to a new task, fine-tune the action expert on demonstrations and keep the vision-language model frozen.

<p align="center">
  <a href="https://huggingface.co/CHAMP-D/CHAMP/tree/main/dex3"><img src="docs/assets/dex3-1-pair.png" width="35%" alt="Left and right Dex3-1 hands — view the Dex3 checkpoint on Hugging Face"></a>&ensp;
  <a href="https://huggingface.co/CHAMP-D/CHAMP/tree/main/wuji"><img src="docs/assets/wuji-hand-2-pair.png" width="35%" alt="Left and right Wuji Hand 2 hands — view the Wuji checkpoint on Hugging Face"></a>
</p>

## Real-world Demos

<p align="center">
  <a href="https://han-li-jun.github.io/CHAMP/#demos"><img src="docs/assets/g1-demos.webp" width="100%" alt="Unitree G1 serving popcorn, making a bed, and collecting fruit at normal speed"></a>
  <br>
  <em>Popcorn serving · Bed making · Fruit collection</em> &nbsp; · &nbsp; <a href="https://han-li-jun.github.io/CHAMP/#demos">Watch all demos ↗</a>
</p>

On a Unitree G1 with Dex3 hands, CHAMP completed [**64 of 70 trials (91.4%)**](https://han-li-jun.github.io/CHAMP/#results) across seven tasks. For popcorn serving, a trial counted as successful only if the robot scooped popcorn into a paper cup and placed the cup on the table.

## Repository Layout

| Path | Contents |
| --- | --- |
| [`src/champ/`](src/champ/) | [Frozen backbone](src/champ/model.py), [token routing](src/champ/routing.py), [action expert](src/champ/expert.py), and [training loop](src/champ/train.py) |
| [`src/champ/channels/`](src/champ/channels/) | Joint and action channel order for each hand |
| [`configs/`](configs/) | Training recipes for Dex3 and Wuji Hand 2 |
| [`docs/post-training.md`](docs/post-training.md) | Checkpoint layout, demonstration format, and training commands |

## Getting Started

### Installation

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

### Checkpoints

See [CHAMP-D/CHAMP on Hugging Face](https://huggingface.co/CHAMP-D/CHAMP) for checkpoint releases. Training requires a local copy of the CHAMP vision-language backbone and the action expert for your hand configuration. The training commands do not download weights.

### Post-training

1. [Arrange the checkpoints](docs/post-training.md#checkpoints) for the backbone and your chosen hand.
2. [Prepare demonstrations](docs/post-training.md#demonstrations) with synchronized egocentric RGB, task instructions, robot states, and actions.
3. [Run post-training](docs/post-training.md#post-training) on a single GPU or a distributed setup. The guide also covers [outputs and resuming a run](docs/post-training.md#outputs-and-resume).

## Citation

```bibtex
@misc{han2026champ,
  title = {{CHAMP}: Coordinated Humanoid Loco-Manipulation with Whole-Body Motion Priors},
  author = {Lijun Han and Muyuan Ma and Zichen Wang and Siyuan Liu and
            Yuxi Liu and Yutong Wang and Bohao Zhang and Heng Zhou and Wei Sui},
  year = {2026},
  eprint = {2611.30449},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.30449}
}
```
