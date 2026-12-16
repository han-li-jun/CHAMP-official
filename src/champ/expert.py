# Copyright 2026 PSI-lab, USC
# SPDX-License-Identifier: Apache-2.0
"""Adapted from Psi0 for CHAMP. Keeps the six joint-attention blocks, RTC
timesteps and checkpoint names, with a single routed view and joint-state token.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .routing import GroupedProjection


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        frequencies = torch.exp(-torch.arange(128) * (math.log(10000) / 127))
        self.w = nn.Parameter(frequencies, requires_grad=False)
        self.out_net = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, time):
        phase = time[..., None] * self.w
        return self.out_net(torch.cat((phase.cos(), phase.sin()), dim=-1))


class PositionEncoding(nn.Module):
    def __init__(self, width):
        super().__init__()
        position = torch.arange(5000, dtype=torch.float32)[:, None]
        frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
        phase = position * frequency
        table = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        self.pe = nn.Parameter(table[:, None], requires_grad=False)

    def forward(self, tokens):
        return tokens + self.pe[: tokens.size(1)].transpose(0, 1)


class ObservationProjection(nn.Module):
    def __init__(self, state_dim, feature_dim, width):
        super().__init__()
        self.enc_pos = PositionEncoding(width)
        self.views_proj = GroupedProjection(feature_dim, width)
        self._obs_proc = nn.Sequential(nn.Dropout(0.2), nn.Linear(state_dim, width))
        self.dropout = nn.Dropout(0.1)

    def forward(self, features, states, mask):
        tokens, layer_loss, expert_loss = self.views_proj(features, mask)
        tokens = torch.cat((tokens, self._obs_proc(states)), dim=1)
        return self.enc_pos(self.dropout(tokens)), layer_loss, expert_loss


class ActionInput(nn.Module):
    def __init__(self, action_dim, width):
        super().__init__()
        self.ac_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, width),
        )
        self.dec_pos = nn.Parameter(torch.empty(30, width))
        nn.init.xavier_uniform_(self.dec_pos)

    def forward(self, actions):
        return self.ac_proj(actions) + self.dec_pos[None]


class ActionOutput(nn.Module):
    def __init__(self, action_dim, width):
        super().__init__()
        self.linear = nn.Linear(width, action_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x, time):
        shift, scale = self.adaLN_modulation(time).chunk(2, dim=-1)
        return self.linear(x * scale + shift)


def layer_norm(width):
    return nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)


class AdaptiveNorm(nn.Module):
    def __init__(self, width, final_context=False):
        super().__init__()
        self.norm = layer_norm(width)
        self.final_context = final_context
        self.linear = nn.Linear(width, (2 if final_context else 6) * width)

    def forward(self, x, time):
        if self.final_context:
            scale, shift = self.linear(F.silu(time).to(x.dtype)).chunk(2, dim=-1)
            return self.norm(x) * (1 + scale) + shift, None
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.linear(F.silu(time)).chunk(
            6, dim=-1
        )
        return self.norm(x) * (1 + scale) + shift, (gate, mlp_shift, mlp_scale, mlp_gate)


class JointAttention(nn.Module):
    """Attend jointly over action frames, routed VLM tokens and the measured state."""

    def __init__(self, width, heads, last):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(width, width)
        self.to_v = nn.Linear(width, width)
        self.add_q_proj = nn.Linear(width, width)
        self.add_k_proj = nn.Linear(width, width)
        self.add_v_proj = nn.Linear(width, width)
        self.to_out = nn.Sequential(nn.Linear(width, width))
        self.to_add_out = None if last else nn.Linear(width, width)

    def forward(self, action, context, mask):
        def project(a, c):
            tokens = torch.cat((a(action), c(context)), dim=1)
            return tokens.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = project(self.to_q, self.add_q_proj)
        k = project(self.to_k, self.add_k_proj)
        v = project(self.to_v, self.add_v_proj)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).flatten(2)
        act, obs = out.split((action.size(1), context.size(1)), dim=1)
        return self.to_out(act), self.to_add_out(obs) if self.to_add_out is not None else None


class GELUProjection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width * 4)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        # Keep the original module indices used in the action checkpoints.
        self.net = nn.Sequential(GELUProjection(width), nn.Identity(), nn.Linear(width * 4, width))

    def forward(self, x):
        return self.net(x)


def residual(x, attention, gates, norm, ff):
    gate, shift, scale, mlp_gate = gates
    x = x + gate * attention
    return x + mlp_gate * ff(norm(x) * (1 + scale) + shift)


class Block(nn.Module):
    def __init__(self, width, heads, last):
        super().__init__()
        self.last = last
        self.norm1_act = AdaptiveNorm(width)
        self.norm1_obs = AdaptiveNorm(width, final_context=last)
        self.attn = JointAttention(width, heads, last)
        self.norm2_act = layer_norm(width)
        self.ff_act = FeedForward(width)
        if not last:
            self.norm2_obs = layer_norm(width)
            self.ff_obs = FeedForward(width)

    def forward(self, act, obs, time, mask):
        a, ag = self.norm1_act(act, time)
        # RTC can give each action frame a different time. Context uses the last one.
        c, cg = self.norm1_obs(obs, time[:, -1:])
        a, c = self.attn(a, c, mask)
        act = residual(act, a, ag, self.norm2_act, self.ff_act)
        if not self.last:
            obs = residual(obs, c, cg, self.norm2_obs, self.ff_obs)
        return act, obs


class ActionExpert(nn.Module):
    """Predict the velocity of a 30-frame chunk and the two router losses."""

    def __init__(self, state_dim, action_dim, *, width=1536, feature_dim=2048, heads=24, depth=6):
        super().__init__()
        self.time_ins_embed = TimeEmbedding(width)
        self.obs_proj = ObservationProjection(state_dim, feature_dim, width)
        self.action_proj_in = ActionInput(action_dim, width)
        self.transformer_blocks = nn.ModuleList(
            Block(width, heads, i == depth - 1) for i in range(depth)
        )
        self.action_proj_out = ActionOutput(action_dim, width)

    def forward(self, features, states, token_mask, noisy_actions, timesteps):
        time = self.time_ins_embed(timesteps)
        act = self.action_proj_in(noisy_actions)
        obs, layer_loss, expert_loss = self.obs_proj(features, states, token_mask)
        mask = F.pad(token_mask.bool(), (act.size(1), 1), value=True)[:, None, None, :]
        for block in self.transformer_blocks:
            act, obs = block(act, obs, time, mask)
        return self.action_proj_out(act, time), layer_loss, expert_loss
