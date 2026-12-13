"""Posterior-conditioned cross-attention and contextual injection."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .posterior import PosteriorState


class ContextPenalty(nn.Module):
    def __init__(self, width: int, latent_width: int):
        super().__init__()
        self.content = nn.Linear(width, width)
        self.latent = nn.Linear(latent_width, width)
        self.dispersion = nn.Linear(latent_width, width)
        self.readout = nn.Linear(5 * width, 1)

    def forward(self, evidence: torch.Tensor, posterior: PosteriorState) -> torch.Tensor:
        content = self.content(evidence)
        latent = self.latent(posterior.sample).unsqueeze(1).expand_as(content)
        dispersion = self.dispersion(posterior.log_variance).unsqueeze(1).expand_as(content)
        terms = (content, content * latent, latent, dispersion, content * dispersion)
        return F.softplus(self.readout(F.gelu(torch.cat(terms, dim=-1)))).squeeze(-1)


class PosteriorScoreCorrection(nn.Module):
    def __init__(self, width: int, latent_width: int, heads: int, rank: int, scale: float):
        super().__init__()
        self.latent_width = latent_width
        self.temporal_norm = nn.LayerNorm(width)
        self.evidence_norm = nn.LayerNorm(width)
        self.temporal_projection = nn.Linear(width, rank, bias=False)
        self.evidence_projection = nn.Linear(width, rank, bias=False)
        self.pair_projection = nn.Linear(width, rank, bias=False)
        self.head_embedding = nn.Parameter(torch.empty(heads, rank))
        self.head_projection = nn.Linear(rank, rank, bias=False)
        self.statistics_projection = nn.Linear(rank, 2 * latent_width, bias=False)
        self.sample_projection = nn.Linear(rank, latent_width, bias=False)
        self.register_buffer("scale", torch.tensor(float(scale)))
        nn.init.normal_(self.head_embedding, std=0.02)
        nn.init.normal_(self.statistics_projection.weight, std=0.02)
        nn.init.normal_(self.sample_projection.weight, std=0.02)

    def forward(self, temporal: torch.Tensor, evidence: torch.Tensor,
                posterior: PosteriorState) -> torch.Tensor:
        centered = evidence - evidence.mean(dim=1, keepdim=True)
        query = self.temporal_norm(temporal)[:, None, :, None, :]
        context = self.evidence_norm(centered)[:, None, None, :, :]
        head = self.head_projection(self.head_embedding)[None, :, None, None, :]
        pair = (self.temporal_projection(query) + self.evidence_projection(context)
                + self.pair_projection(query * context) + head).tanh()
        statistics = torch.cat((posterior.mean, posterior.log_variance), dim=-1)
        centered_sample = posterior.sample - posterior.mean
        deterministic = (self.statistics_projection(pair) * statistics[:, None, None, None, :]).sum(-1)
        stochastic = (self.sample_projection(pair) * centered_sample[:, None, None, None, :]).sum(-1)
        return self.scale * (deterministic / math.sqrt(2 * self.latent_width)
                             + stochastic / math.sqrt(self.latent_width))


class ContextInteraction(NamedTuple):
    fused: torch.Tensor
    attention: torch.Tensor
    injection: torch.Tensor
    magnitude: torch.Tensor


class PosteriorCrossAttention(nn.Module):
    """Retrieve context evidence and inject it through a posterior-conditioned gate."""

    def __init__(self, width: int, head_width: int, heads: int, latent_width: int,
                 correction_rank: int, correction_scale: float, dropout: float = 0.1):
        super().__init__()
        self.head_width = head_width
        self.heads = heads
        projection_width = head_width * heads
        self.query = nn.Linear(width, projection_width)
        self.key = nn.Linear(width, projection_width)
        self.value = nn.Linear(width, projection_width)
        self.output = nn.Linear(projection_width, width)
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.penalty_strength = nn.Parameter(torch.tensor(1.0))
        self.penalty = ContextPenalty(width, latent_width)
        self.correction = PosteriorScoreCorrection(
            width, latent_width, heads, correction_rank, correction_scale
        )
        self.gate = nn.Sequential(
            nn.Linear(3 * width + 2 * latent_width, width), nn.GELU(), nn.Linear(width, 1)
        )

    def _split_heads(self, features: torch.Tensor) -> torch.Tensor:
        batch, length, _ = features.shape
        return features.reshape(batch, length, self.heads, self.head_width).transpose(1, 2)

    def forward(self, temporal: torch.Tensor, evidence: torch.Tensor,
                posterior: PosteriorState, alpha: torch.Tensor) -> ContextInteraction:
        """Use the supplied learned injection scale and a shared posterior sample."""
        query = self._split_heads(self.query(temporal))
        key = self._split_heads(self.key(evidence))
        value = self._split_heads(self.value(evidence))
        penalty = F.softplus(self.penalty_strength) * self.penalty(evidence, posterior)
        content = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_width)
        scores = content - penalty[:, None, None, :] + self.correction(temporal, evidence, posterior)
        attention = scores.softmax(dim=-1)
        retrieved = (self.dropout(attention) @ value).transpose(1, 2).flatten(2)
        delta = self.output_norm(self.output(retrieved))
        latent = torch.cat((posterior.sample, posterior.log_variance), dim=-1)
        latent = latent.unsqueeze(1).expand(-1, temporal.size(1), -1)
        gate_inputs = torch.cat((temporal, delta, temporal * delta, latent), dim=-1)
        gate = self.gate(gate_inputs).sigmoid()
        injection = alpha * gate * delta
        return ContextInteraction(temporal + injection, attention, injection, alpha.abs() * gate)
