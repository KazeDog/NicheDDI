"""Categorical atom/bond graph featurization and label-free 2D topological shortest-path distances."""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

ATOM_SCHEMA = {
    'atomic_number': [*range(1, 119), 'misc'],
    'chirality': ['CHI_UNSPECIFIED', 'CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW', 'CHI_OTHER', 'misc'],
    'total_degree': [*range(11), 'misc'],
    'formal_charge': [*range(-5, 6), 'misc'],
    'total_hydrogens': [*range(9), 'misc'],
    'radical_electrons': [*range(5), 'misc'],
    'hybridization': ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'misc'],
    'aromatic': [False, True],
    'in_ring': [False, True],
    'isotope': [*range(301), 'misc'],
}

BOND_SCHEMA = {
    'bond_type': ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC', 'misc'],
    'stereo': ['STEREONONE', 'STEREOZ', 'STEREOE', 'STEREOCIS', 'STEREOTRANS', 'STEREOANY', 'misc'],
    'conjugated': [False, True],
}

ATOM_DIMS = [len(x) for x in ATOM_SCHEMA.values()]
BOND_DIMS = [len(x) for x in BOND_SCHEMA.values()]


def categorical(values, schema) -> list[int]:
    return [
        choices.index(value) if value in choices else choices.index('misc')
        for value, choices in zip(values, schema.values())
    ]


def molecule_graph(smiles: str):
    """Convert a SMILES string into categorical atom and directed bond arrays."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('Invalid or empty molecular structure')
    atoms = []
    for a in mol.GetAtoms():
        atoms.append(
            categorical(
                [
                    a.GetAtomicNum(),
                    str(a.GetChiralTag()),
                    a.GetTotalDegree(),
                    a.GetFormalCharge(),
                    a.GetTotalNumHs(),
                    a.GetNumRadicalElectrons(),
                    str(a.GetHybridization()),
                    a.GetIsAromatic(),
                    a.IsInRing(),
                    a.GetIsotope(),
                ],
                ATOM_SCHEMA,
            )
        )
    edges = []
    bonds = []
    for b in mol.GetBonds():
        feature = categorical(
            [str(b.GetBondType()), str(b.GetStereo()), b.GetIsConjugated()],
            BOND_SCHEMA,
        )
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges.extend([(u, v), (v, u)])
        bonds.extend([feature, feature])
    edge_arr = (
        np.asarray(edges, dtype=np.int32).reshape(-1, 2).T
        if edges
        else np.zeros((2, 0), dtype=np.int32)
    )
    bond_arr = (
        np.asarray(bonds, dtype=np.int16).reshape(-1, len(BOND_SCHEMA))
        if bonds
        else np.zeros((0, len(BOND_SCHEMA)), dtype=np.int16)
    )
    return {
        'atoms': np.asarray(atoms, dtype=np.int16),
        'edge_index': edge_arr,
        'bonds': bond_arr,
    }, mol


def shortest_path_distances(n_atoms: int, edge_index: np.ndarray) -> np.ndarray:
    """Compute binned 2D shortest-path hop distances (0=self, 1..15=hops, 16=16+, 17=disconnected)."""
    if edge_index.size == 0:
        d = np.full((n_atoms, n_atoms), np.inf, dtype=np.float64)
        np.fill_diagonal(d, 0.0)
    else:
        graph = csr_matrix(
            (np.ones(edge_index.shape[1], dtype=np.float32), (edge_index[0], edge_index[1])),
            shape=(n_atoms, n_atoms),
        )
        d = shortest_path(graph, directed=False, unweighted=True)
    return np.where(np.isfinite(d), np.minimum(d, 16), 17).astype(np.uint8)
