"""Token-wise routing across four decoder layers and their projection experts."""

import torch
from torch import nn
import torch.distributed as dist


def route(logits):
    """Select two layers, then use the two highest scoring experts per selected layer."""
    scores, indices = logits.float().topk(2, dim=-1)
    layer_scores = torch.logsumexp(scores, dim=-1)
    layers = layer_scores.topk(2, dim=-1).indices
    pairs = layers[..., None].expand(-1, -1, 2)
    ids = layers[..., None] * 8 + indices.gather(1, pairs)
    weights = scores.gather(1, pairs).flatten(1).softmax(-1)
    return layer_scores, layers, ids.flatten(1), weights


def balance(logits, layer_scores, layers, ids):
    """Compute global assignment frequencies, excluding padding and inactive layers."""
    active = torch.zeros_like(layer_scores).scatter_(1, layers, 1)
    layer_counts = active.sum(0)
    expert_counts = torch.bincount(ids.flatten(), minlength=32).float()
    layer_sum = layer_scores.softmax(-1).sum(0)
    expert_sum = (logits.softmax(-1) * active[..., None]).sum(0)
    local = torch.cat((layer_counts, expert_counts, layer_sum, expert_sum.flatten()))
    totals = local
    if dist.is_initialized():
        totals = local.detach().clone()
        dist.all_reduce(totals)
        # DDP averages gradients. Compensate even when ranks have different token counts.
        totals = totals + (local - local.detach()) * dist.get_world_size()
    counts, assignments, layer_sum, expert_sum = totals.split((4, 32, 4, 32))
    tokens = (counts.sum() / 2).clamp_min(1)
    layer_loss = 4 * ((counts / (tokens * 2)) * (layer_sum / tokens)).sum()
    frequency = assignments.view(4, 8) / (2 * counts[:, None]).clamp_min(1)
    probability = expert_sum.view(4, 8) / counts[:, None].clamp_min(1)
    per_layer = 8 * (frequency * probability).sum(-1)
    expert_loss = (per_layer * counts).sum() / counts.sum().clamp_min(1)
    return layer_loss, expert_loss


class GroupedProjection(nn.Module):
    """E7 projects each token from its own four Qwen-normalized feature vectors."""

    def __init__(self, feature_dim, width):
        super().__init__()
        self.experts = nn.ModuleList(nn.Linear(feature_dim, width) for _ in range(32))
        self.joint_router = nn.Sequential(
            nn.Linear(4 * feature_dim, 128), nn.SiLU(), nn.Linear(128, 32)
        )
        self.width = width

    def forward(self, features, mask):
        # [batch, tokens, 4, feature_dim] -> [batch, tokens, width]
        batch, tokens = mask.shape
        valid = mask.bool().flatten().nonzero(as_tuple=True)[0]
        x = features.flatten(0, 1).index_select(0, valid)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.joint_router(x.float().flatten(1)).view(-1, 4, 8)
            scores, layers, ids, weights = route(logits)
            layer_loss, expert_loss = balance(logits, scores, layers, ids)
        combined = logits.new_zeros(len(x), self.width)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where(ids == index)
            if rows.numel():
                values = expert(x[rows, index // 8])
                combined = combined.index_add(0, rows, values.float() * weights[rows, slots, None])
        out = logits.new_zeros(batch * tokens, self.width).index_copy(0, valid, combined)
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        return out.to(dtype).view(batch, tokens, self.width), layer_loss, expert_loss
