"""Swap-equivariant pair decoding and pure state_dict checkpoint utilities."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def swap_permutation(labels: list[dict]) -> list[int]:
    """Compute exact directional label involution pi_swap under (u, v) <-> (v, u)."""
    lookup = {(r['event_code'], r['orientation']): int(r['label_id']) for r in labels}
    reverse = {'a_to_b': 'b_to_a', 'b_to_a': 'a_to_b', 'symmetric': 'symmetric'}
    return [lookup[(r['event_code'], reverse[r['orientation']]) ] for r in labels]


def load_pure_state_dict(
    ckpt_path: str | Path,
    map_location: str | torch.device = 'cpu',
) -> OrderedDict[str, torch.Tensor]:
    """Load either a pure OrderedDict[str, Tensor] or a wrapped checkpoint dict safely."""
    raw: Any = torch.load(str(ckpt_path), map_location=map_location, weights_only=True)
    if isinstance(raw, dict):
        for key in ('model_state', 'model', 'state_dict', 'model_state_dict'):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    if not isinstance(raw, (dict, OrderedDict)):
        raise ValueError(f'Expected state_dict mapping in {ckpt_path}, got {type(raw).__name__}')
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in raw.items():
        if not torch.is_tensor(v):
            raise ValueError(f'Non-tensor entry {k!r} of type {type(v).__name__} in {ckpt_path}')
        out[str(k)] = v
    return out


class PairModel(nn.Module):
    """Direction-equivariant molecular pair encoder-decoder."""

    def __init__(self, labels: list[dict], n_relations: int = 172, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(1024, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
        )
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Sequential(
            nn.Linear(4 * hidden, 2 * hidden),
            nn.ReLU(),
            nn.Linear(2 * hidden, len(labels)),
        )
        self.register_buffer('swap', torch.tensor(swap_permutation(labels), dtype=torch.long))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(x)

    def decode(self, h: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        a, b = h[pairs[:, 0]], h[pairs[:, 1]]
        ab = torch.cat([a, b, a * b, a - b], dim=-1)
        ba = torch.cat([b, a, a * b, b - a], dim=-1)
        return 0.5 * (self.decoder(ab) + self.decoder(ba)[:, self.swap])


def sample_incoming(
    edge_index: np.ndarray,
    edge_type: np.ndarray,
    n_nodes: int,
    fanout: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform bounded-degree incoming edge subsampling per destination using topology and seed only."""
    if fanout <= 0:
        return edge_index, edge_type
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(edge_type)), edge_index[1]))
    destinations = edge_index[1, order]
    counts = np.bincount(destinations, minlength=n_nodes)
    starts = np.cumsum(counts) - counts
    rank = np.arange(len(order)) - np.repeat(starts, counts)
    selected = order[rank < fanout]
    return edge_index[:, selected], edge_type[selected]
