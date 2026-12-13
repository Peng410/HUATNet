"""Degradation, context, and uncertainty state organization."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .interaction import ContextInteraction
from .posterior import PosteriorState


class HUATNetStates(NamedTuple):
    degradation: torch.Tensor
    context: torch.Tensor
    uncertainty: torch.Tensor
    fused: torch.Tensor


class StateOrganization(nn.Module):
    """Read degradation and context states, then modulate them with the shared draw."""

    def __init__(self, width: int, state_width: int, latent_width: int, query_count: int):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, query_count, width) * 0.02)
        self.query_projection = nn.Linear(width, width)
        self.key_projection = nn.Linear(width, width)
        self.value_projection = nn.Linear(width, width)
        self.readout_norm = nn.LayerNorm(width)
        self.degradation_head = nn.Linear(query_count * width, state_width)
        self.context_head = nn.Sequential(
            nn.Linear(2 * width, state_width), nn.GELU(), nn.Linear(state_width, state_width)
        )
        self.degradation_projection = nn.Linear(state_width, state_width)
        self.context_projection = nn.Linear(state_width, state_width)
        self.degradation_modulation = nn.Linear(latent_width, state_width)
        self.context_modulation = nn.Linear(latent_width, state_width)

    def forward(self, interaction: ContextInteraction, evidence: torch.Tensor,
                posterior: PosteriorState, valid_mask: torch.Tensor) -> HUATNetStates:
        fused = interaction.fused
        queries = self.queries.expand(fused.size(0), -1, -1)
        scores = self.query_projection(queries) @ self.key_projection(fused).transpose(-1, -2)
        attention = (scores / math.sqrt(fused.size(-1))).softmax(dim=-1)
        readout = self.readout_norm(queries + attention @ self.value_projection(fused))
        degradation = self.degradation_head(readout.flatten(1))

        mask = valid_mask.unsqueeze(-1)
        count = valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        importance = (interaction.attention.mean(dim=1) * interaction.magnitude * mask).sum(1) / count
        selected = (evidence * importance.unsqueeze(-1)).mean(dim=1)
        injected = (interaction.injection * mask).sum(dim=1) / count
        context = self.context_head(torch.cat((selected, injected), dim=-1))

        uncertainty = posterior.sample
        degradation_feature = F.gelu(self.degradation_projection(degradation))
        context_feature = F.gelu(self.context_projection(context))
        degradation_feature = degradation_feature * (1 + self.degradation_modulation(uncertainty).tanh())
        context_feature = context_feature * (1 + self.context_modulation(uncertainty).tanh())
        return HUATNetStates(degradation, context, uncertainty,
                             torch.cat((degradation_feature, context_feature), dim=-1))
