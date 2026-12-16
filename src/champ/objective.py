"""Real-time chunking (RTC) and flow matching on valid future actions."""

import torch


def mix_actions(actions, valid):
    """Noise only the uncommitted suffix. A different delay is drawn for each sample."""
    batch, horizon = actions.shape[:2]
    device = actions.device
    beta = torch.distributions.Beta(
        torch.tensor(1.5, device=device), torch.tensor(1.0, device=device)
    )
    sigma = beta.sample((batch,)) * 0.99 + 0.01
    delay = torch.randint(0, 8, (batch,), device=device)
    prefix = torch.arange(horizon, device=device)[None, :] < delay[:, None]
    sigma = torch.where(prefix, 0, sigma[:, None])
    noise = torch.randn_like(actions)
    mixed = (1 - sigma[..., None]) * actions + sigma[..., None] * noise
    return mixed, sigma * 1000, noise - actions, valid & ~prefix


def objective(expert, features, batch):
    mixed, time, target, mask = mix_actions(batch["actions"], batch["valid"])
    prediction, layer, router = expert(
        features, batch["states"], batch["attention_mask"], mixed, time
    )
    squared = (prediction.float() - target).square()
    # Sum over time, then average over the batch and all action coordinates.
    flow = (squared * mask[..., None]).sum(dim=1).mean()
    total = flow + 0.001 * (layer + router)
    return total, torch.stack((total.detach(), flow.detach(), layer.detach(), router.detach()))
