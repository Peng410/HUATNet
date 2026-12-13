"""Temporal self-attention with learned key-side token penalties."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class TemporalTokenAttention(nn.Module):
    """Apply a shared nonnegative penalty to the key positions of each head."""

    def __init__(self, width: int, head_width: int, heads: int,
                 feedforward_width: int, dropout: float = 0.1):
        super().__init__()
        self.head_width = head_width
        self.queries = nn.ModuleList(nn.Linear(width, head_width) for _ in range(heads))
        self.keys = nn.ModuleList(nn.Linear(width, head_width) for _ in range(heads))
        self.values = nn.ModuleList(nn.Linear(width, head_width) for _ in range(heads))
        self.output = nn.Linear(heads * head_width, width)
        self.penalty = nn.Linear(width, 1)
        self.penalty_strength = nn.Parameter(torch.tensor(0.5))
        self.attention_norm = nn.LayerNorm(width)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward_width), nn.GELU(), nn.Linear(feedforward_width, width)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Map temporal tokens of shape (batch, time, width) to updated tokens."""
        penalty = F.softplus(self.penalty(tokens)).transpose(1, 2)
        penalty = penalty * F.softplus(self.penalty_strength)
        heads = []
        for query, key, value in zip(self.queries, self.keys, self.values):
            scores = query(tokens) @ key(tokens).transpose(-1, -2)
            weights = (scores / math.sqrt(self.head_width) - penalty).softmax(dim=-1)
            heads.append(weights @ value(tokens))
        attended = self.output(torch.cat(heads, dim=-1))
        updated = self.attention_norm(tokens + self.dropout(attended))
        return self.feedforward_norm(updated + self.dropout(self.feedforward(updated)))
