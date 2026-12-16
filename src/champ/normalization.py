"""Task-specific scaling and the raw-to-normalized Wuji state projection."""

import numpy as np
import torch


def bounds(stats, key):
    return tuple(np.asarray(stats[key][k], dtype=np.float32) for k in ("min", "max"))


def near_constant(lo, hi):
    return np.abs(hi - lo) < 1e-4 * (np.abs(hi) + np.abs(lo) + 1e-8)


def normalize(value, lo, hi, *, exact_constants):
    small = near_constant(lo, hi)
    span = np.where(small, 1.0, hi - lo)
    result = np.where(small, value, (value - lo) / span * 2 - 1)
    if exact_constants:
        result = np.where(hi == lo, 0.0, result)
    return np.clip(result, -1, 1).astype(np.float32)


def fold_state(state, stats):
    """Adapt a fresh raw-state expert once, before constructing the optimizer."""
    lo, hi = bounds(stats, "states")
    small = near_constant(lo, hi)
    scale = np.where(small, 1.0, (hi - lo) / 2)
    center = np.where(small, 0.0, (hi + lo) / 2)
    fixed = hi == lo
    scale[fixed], center[fixed] = 0.0, lo[fixed]
    if np.any(small & ~fixed & ((lo < -1) | (hi > 1))):
        raise ValueError(
            "Clipping a near-constant state outside [-1, 1] would break the affine conversion"
        )
    weight, bias = "obs_proj._obs_proc.1.weight", "obs_proj._obs_proc.1.bias"
    w, b = state[weight], state[bias]
    state[weight] = (w.float() * torch.from_numpy(scale)[None, :]).to(w.dtype)
    state[bias] = (b.float() + w.float() @ torch.from_numpy(center)).to(b.dtype)
