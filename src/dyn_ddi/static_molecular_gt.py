"""Stage-0 2D all-atom Graph Transformer molecular encoder-decoder (Mol-GT)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .atom_features import (
    ATOM_DIMS,
    ATOM_SCHEMA,
    BOND_DIMS,
    BOND_SCHEMA,
    molecule_graph,
    shortest_path_distances,
)
from .atom_gnn import AtomDDI, CategoricalEmbedding
from .graph_transformer import AttentionBlock
from .models import PairModel


@dataclass
class DenseBucket:
    atoms: torch.Tensor
    bonds: torch.Tensor
    distances: torch.Tensor
    mask: torch.Tensor


@dataclass
class DenseBank:
    buckets: tuple[DenseBucket, ...]
    locations: np.ndarray

    def plan(self, ids, pair_budget: int):
        """Static power-of-two bucket chunking with zero atom or bond truncation."""
        ids = np.asarray(ids)
        loc = self.locations[ids]
        plan = []
        for b, bucket in enumerate(self.buckets):
            positions = np.flatnonzero(loc[:, 0] == b)
            chunk = max(1, pair_budget // ((bucket.mask.shape[1] + 1) ** 2))
            for start in range(0, len(positions), chunk):
                p = positions[start:start + chunk]
                dev = bucket.atoms.device
                plan.append((b, torch.tensor(loc[p, 1], device=dev), torch.tensor(p, device=dev)))
        return tuple(plan)


@dataclass
class StaticMolecularInputs:
    bank: DenseBank
    query_to_graph: torch.Tensor
    pair_budget: int
    metadata: dict
    fingerprints: torch.Tensor | None = None


def dense_inputs_from_smiles(
    smiles_list: list[str],
    device: str | torch.device = 'cpu',
    pair_budget: int = 262144,
) -> StaticMolecularInputs:
    """Build a DenseBank and StaticMolecularInputs directly from raw SMILES strings."""
    dev = torch.device(device)
    graphs = [molecule_graph(smi)[0] for smi in smiles_list]
    max_n = max(len(g['atoms']) for g in graphs)
    m = len(graphs)
    a = np.zeros((m, max_n, len(ATOM_DIMS)), dtype=np.int16)
    e = np.zeros((m, max_n, max_n, len(BOND_DIMS)), dtype=np.uint8)
    d = np.full((m, max_n, max_n), 17, dtype=np.uint8)
    mask = np.zeros((m, max_n), dtype=bool)
    for row, g in enumerate(graphs):
        sz = len(g['atoms'])
        a[row, :sz] = g['atoms']
        mask[row, :sz] = True
        ei = g['edge_index']
        if ei.size > 0:
            e[row, ei[0], ei[1]] = g['bonds'] + 1
        d[row, :sz, :sz] = shortest_path_distances(sz, ei)
    bucket = DenseBucket(
        atoms=torch.as_tensor(a, device=dev),
        bonds=torch.as_tensor(e, device=dev),
        distances=torch.as_tensor(d, device=dev),
        mask=torch.as_tensor(mask, device=dev),
    )
    locations = np.column_stack([np.zeros(m, dtype=np.int64), np.arange(m, dtype=np.int64)])
    bank = DenseBank(buckets=(bucket,), locations=locations)
    q2g = torch.arange(m, dtype=torch.long, device=dev)
    return StaticMolecularInputs(
        bank=bank,
        query_to_graph=q2g,
        pair_budget=pair_budget,
        metadata={'query_nodes': m, 'no_atom_truncation': True},
    )


@lru_cache(maxsize=4)
def load_dense_bank(atom_cache: str, topology_cache: str, device: str):
    ac = Path(atom_cache)
    tc = Path(topology_cache)
    am = json.loads((ac / 'manifest.json').read_text(encoding='utf-8'))
    tm = json.loads((tc / 'manifest.json').read_text(encoding='utf-8'))
    if am['atom_schema'] != ATOM_SCHEMA or am['bond_schema'] != BOND_SCHEMA:
        raise ValueError('Molecular schema mismatch')
    digest = hashlib.sha256((ac / 'graphs.npz').read_bytes()).hexdigest()
    if digest != am['files_sha256']['graphs.npz'] or digest != tm['source_graph_sha256']:
        raise ValueError('Topology/source mismatch')
    if hashlib.sha256((tc / 'topology.npz').read_bytes()).hexdigest() != tm['topology_sha256']:
        raise ValueError('Corrupt topology')
    with np.load(ac / 'graphs.npz') as z, np.load(tc / 'topology.npz') as t:
        ptr = z['atom_ptr']
        ep = z['edge_ptr']
        atoms = z['atoms']
        bonds = z['bonds']
        edges = z['edge_index']
        counts = np.diff(ptr)
        distance = t['distance']
        dp = t['ptr']
        buckets = []
        locations = np.zeros((len(counts), 2), np.int64)
        bounds = np.maximum(16, 2 ** np.ceil(np.log2(counts)).astype(int))
        for b, bound in enumerate(np.unique(bounds)):
            ids = np.flatnonzero(bounds == bound)
            n = int(counts[ids].max())
            a = np.zeros((len(ids), n, len(ATOM_DIMS)), np.int16)
            e = np.zeros((len(ids), n, n, len(BOND_DIMS)), np.uint8)
            d = np.full((len(ids), n, n), 17, np.uint8)
            mask = np.zeros((len(ids), n), bool)
            for row, i in enumerate(ids):
                size = int(counts[i])
                a[row, :size] = atoms[ptr[i]:ptr[i + 1]]
                mask[row, :size] = True
                ei = edges[:, ep[i]:ep[i + 1]]
                e[row, ei[0], ei[1]] = bonds[ep[i]:ep[i + 1]] + 1
                d[row, :size, :size] = distance[dp[i]:dp[i + 1]].reshape(size, size)
                locations[i] = [b, row]
            buckets.append(DenseBucket(*(torch.as_tensor(v, device=device) for v in (a, e, d, mask))))
    return DenseBank(tuple(buckets), locations), am


class MolecularTransformer(nn.Module):
    """All-atom 2D Graph Transformer with graph token, bond biases and 2D shortest-path biases."""

    def __init__(self, hidden: int = 64, layers: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if min(hidden, layers, heads) < 1 or hidden % heads:
            raise ValueError('MolecularTransformer requires positive dimensions and hidden divisible by heads')
        self.atoms = CategoricalEmbedding(ATOM_DIMS, hidden)
        self.bond_bias = nn.ModuleList([nn.Embedding(n + 1, heads, padding_idx=0) for n in BOND_DIMS])
        self.distance_bias = nn.Embedding(18, heads)
        self.token = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.token_bias = nn.Parameter(torch.zeros(heads))
        self.blocks = nn.ModuleList([AttentionBlock(hidden, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        atoms: torch.Tensor,
        bonds: torch.Tensor,
        distances: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.atoms(atoms.long())
        b, n, _ = x.shape
        x = torch.cat([self.token.expand(b, -1, -1), x], dim=1)
        bias = self.distance_bias(distances.long())
        for i, table in enumerate(self.bond_bias):
            bias = bias + table(bonds[:, :, :, i].long())
        bias = bias.permute(0, 3, 1, 2)
        full = self.token_bias[None, :, None, None].expand(b, -1, n + 1, n + 1).clone()
        full[:, :, 1:, 1:] = bias
        mask = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), mask], dim=1)
        for layer in self.blocks:
            x, full = layer(x, mask, full)
        return self.norm(x[:, 0])


class StaticMolecularGT(AtomDDI):
    """Pluggable Stage-0 2D all-atom Graph Transformer DDI encoder-decoder."""

    def __init__(
        self,
        labels: list[dict],
        n_relations: int = 172,
        hidden: int = 64,
        atom_layers: int = 3,
        dropout: float = 0.1,
        checkpoint_atoms: bool = False,
        molecular_fusion: str = 'none',
        atom_heads: int = 4,
    ):
        if molecular_fusion not in {'none', 'gated_residual'}:
            raise ValueError('Unknown molecular fusion')
        PairModel.__init__(self, labels, n_relations=n_relations, hidden=hidden, dropout=dropout)
        self.molecular_fusion = molecular_fusion
        if molecular_fusion == 'none':
            self.project = nn.Identity()
        self.molecular = MolecularTransformer(hidden, atom_layers, atom_heads, dropout)
        if molecular_fusion == 'gated_residual':
            self.fusion_gate = nn.Linear(2 * hidden, hidden)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.constant_(self.fusion_gate.bias, -2.0)
        self.checkpoint_atoms = checkpoint_atoms
        self.config = dict(
            labels=labels,
            n_relations=n_relations,
            hidden=hidden,
            atom_layers=atom_layers,
            dropout=dropout,
            checkpoint_atoms=checkpoint_atoms,
        )
        if molecular_fusion != 'none':
            self.config['molecular_fusion'] = molecular_fusion
        if atom_heads != 4:
            self.config['atom_heads'] = atom_heads

    def fuse(self, inputs: StaticMolecularInputs, atom: torch.Tensor, nodes=None) -> torch.Tensor:
        if self.molecular_fusion == 'none':
            return atom
        if inputs.fingerprints is None:
            raise ValueError('Fusion requires aligned as-of fingerprints')
        fp = self.project(inputs.fingerprints if nodes is None else inputs.fingerprints[nodes])
        return fp + torch.sigmoid(self.fusion_gate(torch.cat([fp, atom], dim=-1))) * atom

    def encode_structures(self, inputs: StaticMolecularInputs, ids: torch.Tensor) -> torch.Tensor:
        plan = inputs.bank.plan(ids.detach().cpu().numpy(), inputs.pair_budget)
        values = []
        positions = []
        for b, ix, pos in plan:
            bucket = inputs.bank.buckets[b]
            features = tuple(v[ix] for v in (bucket.atoms, bucket.bonds, bucket.distances, bucket.mask))
            h = (
                checkpoint(self.molecular, *features, use_reentrant=False)
                if self.training and self.checkpoint_atoms
                else self.molecular(*features)
            )
            values.append(h)
            positions.append(pos)
        if not values:
            raise ValueError('No molecular query')
        return torch.cat(values)[torch.argsort(torch.cat(positions))]

    def forward(self, inputs: StaticMolecularInputs, local_pairs: torch.Tensor) -> torch.Tensor:
        if self.molecular_fusion != 'none':
            nodes, pair_inverse = torch.unique(local_pairs.reshape(-1), sorted=True, return_inverse=True)
            ids, inverse = torch.unique(inputs.query_to_graph[nodes], sorted=True, return_inverse=True)
            atom = self.encode_structures(inputs, ids)[inverse]
            return self.decode(self.fuse(inputs, atom, nodes), pair_inverse.reshape(-1, 2))
        ids, inverse = torch.unique(inputs.query_to_graph[local_pairs].reshape(-1), sorted=True, return_inverse=True)
        return self.decode(self.encode_structures(inputs, ids), inverse.reshape(-1, 2))

    def encode_queries(self, inputs: StaticMolecularInputs, context=None):
        ids, inverse = torch.unique(inputs.query_to_graph, sorted=True, return_inverse=True)
        return self.fuse(inputs, self.encode_structures(inputs, ids)[inverse]), {}
