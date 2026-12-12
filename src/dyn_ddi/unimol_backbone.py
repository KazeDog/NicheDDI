"""Stage-0 3D pretrained Uni-Mol molecular adapter-decoder (UniMolBackboneDDI)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .models import swap_permutation


class UniMolBackboneDDI(nn.Module):
    """Pluggable swap-equivariant Stage-0 DDI encoder-decoder atop frozen 512-D 3D Uni-Mol embeddings."""

    def __init__(
        self,
        labels: list[dict],
        in_dim: int = 512,
        mid: int = 256,
        hidden: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.config = dict(in_dim=in_dim, mid=mid, hidden=hidden, dropout=dropout)
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, hidden),
            nn.LayerNorm(hidden),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4 * hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, len(labels)),
        )
        self.register_buffer('swap', torch.tensor(swap_permutation(labels), dtype=torch.long))

    def encode(self, x_512: torch.Tensor) -> torch.Tensor:
        return self.encoder(x_512)

    def decode(self, h: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        a, b = h[pairs[:, 0]], h[pairs[:, 1]]
        ab = torch.cat([a, b, a * b, a - b], dim=-1)
        ba = torch.cat([b, a, a * b, b - a], dim=-1)
        return 0.5 * (self.decoder(ab) + self.decoder(ba)[:, self.swap])

    def forward(self, x_512: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x_512), pairs)


def extract_unimol_3d_embeddings(smiles_list: list[str], remove_hs: bool = False) -> np.ndarray:
    """Extract 512-D 3D conformer representations using unimol_tools when installed."""
    try:
        from unimol_tools import UniMolRepr
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            '3D conformer extraction requires unimol_tools (`pip install "nicheddi[unimol]"`), '
            'or pass precomputed 512-D embeddings via --unimol-repr-npz.'
        ) from exc
    clf = UniMolRepr(data_type='molecule', remove_hs=remove_hs)
    reprs = clf.get_repr(list(smiles_list), return_atomic_reprs=False)
    return np.asarray(reprs, dtype=np.float32)
