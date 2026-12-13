"""Shared Gaussian posterior and reparameterized latent state."""

from typing import NamedTuple

import torch
from torch import nn


class PosteriorState(NamedTuple):
    mean: torch.Tensor
    log_variance: torch.Tensor
    sample: torch.Tensor


class SharedPosterior(nn.Module):
    """Infer a diagonal Gaussian from temporal, evidence, and operating summaries."""

    def __init__(self, summary_width: int, hidden_width: int, latent_width: int):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(summary_width, hidden_width), nn.GELU())
        self.mean = nn.Linear(hidden_width, latent_width)
        self.log_variance = nn.Linear(hidden_width, latent_width)

    def forward(
        self, temporal_summary: torch.Tensor, evidence_summary: torch.Tensor,
        operating_summary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        summary = torch.cat((temporal_summary, evidence_summary, operating_summary), dim=-1)
        features = self.trunk(summary)
        return self.mean(features), self.log_variance(features)


def sample_posterior(
    mean: torch.Tensor, log_variance: torch.Tensor, *, noise: torch.Tensor | None = None,
) -> PosteriorState:
    """Draw one latent state for reuse across interaction and state organization."""
    noise = torch.randn_like(mean) if noise is None else noise
    sample = mean + (0.5 * log_variance).exp() * noise
    return PosteriorState(mean, log_variance, sample)
