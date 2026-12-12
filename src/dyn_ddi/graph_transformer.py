"""Gated multi-head self-attention with accumulated 2D structural attention biases."""
from __future__ import annotations

import math
import torch
from torch import nn


class AttentionBlock(nn.Module):
    """Multi-head gated self-attention block supporting additive structural bias propagation."""

    def __init__(self, hidden: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must be divisible by heads')
        self.heads = heads
        self.width = hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
        )

    def finish(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.drop(self.out(torch.sigmoid(self.gate(x)) * context)))
        return self.norm2(x + self.drop(self.ffn(x)))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, bias: torch.Tensor):
        b, n, h = x.shape

        def split(layer):
            return layer(x).view(b, n, self.heads, self.width).transpose(1, 2)

        score = split(self.q) @ split(self.k).transpose(-1, -2) / math.sqrt(self.width) + bias
        score = score.masked_fill(~mask[:, None, None, :], -torch.inf)
        context = (self.attn_drop(score.softmax(-1)) @ split(self.v)).transpose(1, 2).reshape(b, n, h)
        return self.finish(x, context), score
