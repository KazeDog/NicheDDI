"""Stage-0 1D chiral Morgan fingerprint molecular encoder-decoder (Morgan-MLP)."""
from __future__ import annotations

import torch

from .models import PairModel


class MolecularMLP(PairModel):
    """Pluggable Stage-0 1D chiral Morgan fingerprint DDI encoder-decoder."""

    def __init__(self, labels: list[dict], n_relations: int = 172, hidden: int = 64, dropout: float = 0.1):
        super().__init__(labels, n_relations=n_relations, hidden=hidden, dropout=dropout)
        self.config = dict(labels=labels, n_relations=n_relations, hidden=hidden, dropout=dropout)

    def encode_queries(self, fingerprints: torch.Tensor, context=None):
        return self.encode(fingerprints), {}

    def forward(self, fingerprints: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(fingerprints), pairs)
