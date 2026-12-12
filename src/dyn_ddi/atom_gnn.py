"""Stage-0 2D atom/bond GINE molecular encoder-decoder (Atom-GINE)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .atom_features import ATOM_DIMS, ATOM_SCHEMA, BOND_DIMS, BOND_SCHEMA, molecule_graph
from .models import PairModel

try:
    from torch_geometric.nn import GINEConv as _PyGGINEConv
    from torch_geometric.nn import global_add_pool as _pyg_add_pool
    from torch_geometric.nn import global_mean_pool as _pyg_mean_pool
    _HAS_PYG = True
except Exception:  # pragma: no cover - clean pure-PyTorch fallback with identical parameter layout
    _HAS_PYG = False


class _PureGINEConv(nn.Module):
    """Parameter- and formula-identical pure-PyTorch GINEConv when torch_geometric is absent."""

    def __init__(self, mlp: nn.Module, train_eps: bool = True):
        super().__init__()
        self.nn = mlp
        if train_eps:
            self.eps = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer('eps', torch.zeros(1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        agg = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg = torch.relu(x[src] + edge_attr)
            agg.index_add_(0, dst, msg)
        return self.nn((1.0 + self.eps) * x + agg)


def _global_add_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    if _HAS_PYG:
        return _pyg_add_pool(x, batch)
    n_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    out = x.new_zeros((n_graphs, x.size(-1)))
    out.index_add_(0, batch, x)
    return out


def _global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    if _HAS_PYG:
        return _pyg_mean_pool(x, batch)
    sums = _global_add_pool(x, batch)
    counts = x.new_zeros((sums.size(0), 1))
    counts.index_add_(0, batch, x.new_ones((x.size(0), 1)))
    return sums / counts.clamp_min(1.0)


def _make_gine_conv(mlp: nn.Module) -> nn.Module:
    return _PyGGINEConv(mlp, train_eps=True) if _HAS_PYG else _PureGINEConv(mlp, train_eps=True)


@dataclass
class MolecularBank:
    atoms: torch.Tensor
    bonds: torch.Tensor
    edges: torch.Tensor
    atom_ptr: torch.Tensor
    edge_ptr: torch.Tensor

    def batch(self, graph_ids: torch.Tensor):
        def indices(ptr: torch.Tensor):
            counts = ptr[graph_ids + 1] - ptr[graph_ids]
            offset = counts.cumsum(0) - counts
            rows = torch.repeat_interleave(
                torch.arange(len(graph_ids), device=graph_ids.device), counts,
            )
            within = torch.arange(counts.sum(), device=graph_ids.device) - offset[rows]
            return ptr[graph_ids][rows] + within, rows, offset

        atom_indices, batch, offset = indices(self.atom_ptr)
        edge_indices, edge_batch, _ = indices(self.edge_ptr)
        edges = self.edges[:, edge_indices] + offset[edge_batch][None, :]
        return self.atoms[atom_indices], edges, self.bonds[edge_indices], batch


@dataclass
class MolecularInputs:
    bank: MolecularBank
    query_to_graph: torch.Tensor
    metadata: dict
    fingerprints: torch.Tensor | None = None


def inputs_from_smiles(smiles_list: list[str], device: str | torch.device = 'cpu') -> MolecularInputs:
    """Construct a MolecularInputs batch directly from raw SMILES strings."""
    dev = torch.device(device)
    atoms_all, bonds_all, edges_all = [], [], []
    atom_ptr = [0]
    edge_ptr = [0]
    for smi in smiles_list:
        g, _ = molecule_graph(smi)
        atoms_all.append(g['atoms'])
        bonds_all.append(g['bonds'])
        edges_all.append(g['edge_index'])
        atom_ptr.append(atom_ptr[-1] + len(g['atoms']))
        edge_ptr.append(edge_ptr[-1] + g['edge_index'].shape[1])

    atoms_t = torch.as_tensor(np.concatenate(atoms_all, axis=0), dtype=torch.long, device=dev)
    bonds_t = (
        torch.as_tensor(np.concatenate(bonds_all, axis=0), dtype=torch.long, device=dev)
        if edge_ptr[-1] > 0
        else torch.zeros((0, len(BOND_DIMS)), dtype=torch.long, device=dev)
    )
    edges_t = (
        torch.as_tensor(np.concatenate(edges_all, axis=1), dtype=torch.long, device=dev)
        if edge_ptr[-1] > 0
        else torch.zeros((2, 0), dtype=torch.long, device=dev)
    )
    bank = MolecularBank(
        atoms=atoms_t,
        bonds=bonds_t,
        edges=edges_t,
        atom_ptr=torch.as_tensor(atom_ptr, dtype=torch.long, device=dev),
        edge_ptr=torch.as_tensor(edge_ptr, dtype=torch.long, device=dev),
    )
    q2g = torch.arange(len(smiles_list), dtype=torch.long, device=dev)
    return MolecularInputs(bank=bank, query_to_graph=q2g, metadata={'query_nodes': len(smiles_list)})


@lru_cache(maxsize=8)
def read_bank(path: str, device: str):
    p = Path(path)
    manifest = json.loads((p / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['atom_schema'] != ATOM_SCHEMA or manifest['bond_schema'] != BOND_SCHEMA:
        raise ValueError('Molecular schema mismatch')
    if hashlib.sha256((p / 'graphs.npz').read_bytes()).hexdigest() != manifest['files_sha256']['graphs.npz']:
        raise ValueError('Corrupt molecular cache')
    with np.load(p / 'graphs.npz') as g:
        bank = MolecularBank(
            *(
                torch.as_tensor(g[k], dtype=torch.long, device=device)
                for k in ('atoms', 'bonds', 'edge_index', 'atom_ptr', 'edge_ptr')
            )
        )
    return bank, manifest


def load_molecular_inputs(path, context, device, package, include_fingerprints: bool = False) -> MolecularInputs:
    bank, manifest = read_bank(str(Path(path).resolve()), str(device))
    expected = hashlib.sha256((Path(package) / 'manifest.json').read_bytes()).hexdigest()
    if manifest['dataset_manifest_sha256'] != expected:
        raise ValueError('Molecular cache belongs to a different dataset')
    candidates = [
        v for v in manifest['mappings'].values()
        if v.get('cutoff') == context.cutoff and v.get('horizon') == context.horizon
    ]
    if len(candidates) != 1:
        raise ValueError('No unambiguous as-of molecular mapping')
    info = candidates[0]
    mapping = Path(path) / info['file']
    if hashlib.sha256(mapping.read_bytes()).hexdigest() != manifest['files_sha256'][info['file']]:
        raise ValueError('Corrupt molecular mapping')
    with np.load(mapping) as rows:
        if not np.array_equal(rows['node_ids'], context.node_ids):
            raise ValueError('Molecule/query row mismatch')
        ids = torch.as_tensor(rows['graph_ids'], dtype=torch.long, device=device)
    return MolecularInputs(
        bank,
        ids,
        {
            'cutoff': context.cutoff,
            'horizon': context.horizon,
            'mapping': info['file'],
            'query_nodes': len(ids),
        },
        torch.as_tensor(context.fingerprints, dtype=torch.float32, device=device) if include_fingerprints else None,
    )


class CategoricalEmbedding(nn.Module):
    def __init__(self, dimensions: list[int], hidden: int):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(n, hidden) for n in dimensions])
        for table in self.tables:
            nn.init.xavier_uniform_(table.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(table(x[..., i]) for i, table in enumerate(self.tables))


class AtomEncoder(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.atoms = CategoricalEmbedding(ATOM_DIMS, hidden)
        self.bonds = nn.ModuleList([CategoricalEmbedding(BOND_DIMS, hidden) for _ in range(layers)])
        self.convs = nn.ModuleList([
            _make_gine_conv(
                nn.Sequential(
                    nn.Linear(hidden, 2 * hidden),
                    nn.ReLU(),
                    nn.Linear(2 * hidden, hidden),
                )
            )
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden))

    def forward(self, batch) -> torch.Tensor:
        x, edges, bonds, assignment = batch
        h = self.atoms(x)
        for conv, edge_encoder, norm in zip(self.convs, self.bonds, self.norms):
            h = h + self.dropout(torch.relu(norm(conv(h, edges, edge_encoder(bonds)))))
        pooled = torch.cat([_global_mean_pool(h, assignment), _global_add_pool(h, assignment)], dim=1)
        return self.readout(pooled)


class AtomDDI(PairModel):
    """Pluggable Stage-0 2D Atom-GINE molecular encoder-decoder."""

    def __init__(
        self,
        labels: list[dict],
        n_relations: int = 172,
        hidden: int = 64,
        atom_layers: int = 3,
        dropout: float = 0.1,
        molecular_fusion: str = 'none',
    ):
        if molecular_fusion not in {'none', 'gated_residual'}:
            raise ValueError(molecular_fusion)
        super().__init__(labels, n_relations=n_relations, hidden=hidden, dropout=dropout)
        self.molecular_fusion = molecular_fusion
        if molecular_fusion == 'none':
            self.project = nn.Identity()
        self.encoder = AtomEncoder(hidden, atom_layers, dropout)
        if molecular_fusion == 'gated_residual':
            self.fusion_gate = nn.Linear(2 * hidden, hidden)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.constant_(self.fusion_gate.bias, -2.0)
        self.config = dict(
            labels=labels,
            n_relations=n_relations,
            hidden=hidden,
            atom_layers=atom_layers,
            dropout=dropout,
            molecular_fusion=molecular_fusion,
        )

    def forward(self, inputs: MolecularInputs, local_pairs: torch.Tensor) -> torch.Tensor:
        if self.molecular_fusion == 'gated_residual':
            if inputs.fingerprints is None:
                raise ValueError('Fusion requires aligned as-of fingerprints')
            nodes, pair_inverse = torch.unique(local_pairs.reshape(-1), sorted=True, return_inverse=True)
            ids, inverse = torch.unique(inputs.query_to_graph[nodes], sorted=True, return_inverse=True)
            atom = self.encoder(inputs.bank.batch(ids))[inverse]
            fp = self.project(inputs.fingerprints[nodes])
            gate = torch.sigmoid(self.fusion_gate(torch.cat([fp, atom], dim=-1)))
            return self.decode(fp + gate * atom, pair_inverse.reshape(-1, 2))
        ids, inverse = torch.unique(inputs.query_to_graph[local_pairs].reshape(-1), sorted=True, return_inverse=True)
        h = self.encoder(inputs.bank.batch(ids))
        return self.decode(h, inverse.reshape(-1, 2))
