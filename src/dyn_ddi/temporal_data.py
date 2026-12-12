"""Chronological cutoff snapshot and forecast context structures."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import gzip
import json
from pathlib import Path

import numpy as np


def day(value: str) -> int:
    return date.fromisoformat(value).toordinal()


def pair_keys(pairs) -> np.ndarray:
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) and (np.any(pairs < 0) or np.any(pairs >= 2 ** 32)):
        raise ValueError('Drug IDs must fit unsigned 32-bit encoding')
    ordered = np.sort(pairs, axis=1).astype(np.uint64)
    return (ordered[:, 0] << np.uint64(32)) | ordered[:, 1]


def unpack_keys(keys) -> np.ndarray:
    keys = np.asarray(keys, dtype=np.uint64)
    return np.column_stack([keys >> np.uint64(32), keys & np.uint64(2 ** 32 - 1)]).astype(np.int64)


@dataclass
class Snapshot:
    date: str
    node_ids: np.ndarray
    fingerprints: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray
    release_id: str = ''

    def __post_init__(self):
        day(self.date)
        self.node_ids = np.asarray(self.node_ids, np.int64)
        self.fingerprints = np.asarray(self.fingerprints, np.float32)
        self.edge_index = np.asarray(self.edge_index, np.int64).reshape(2, -1)
        self.edge_type = np.asarray(self.edge_type, np.int64)
        if len(self.node_ids) and not np.all(np.diff(self.node_ids) > 0):
            raise ValueError('Snapshot IDs must be sorted and unique')
        if self.fingerprints.shape != (len(self.node_ids), 1024):
            raise ValueError('Invalid snapshot fingerprint shape')
        if not np.isin(self.fingerprints, [0, 1]).all():
            raise ValueError('Tanimoto requires binary fingerprints')
        if self.edge_index.shape[1] != len(self.edge_type):
            raise ValueError('Edge types misaligned')
        if self.edge_index.size and (self.edge_index.min() < 0 or self.edge_index.max() >= len(self.node_ids)):
            raise ValueError('Invalid local edge index')
        self.edge_pair_keys = pair_keys(self.node_ids[self.edge_index.T])


@dataclass
class ForecastContext:
    cutoff: str
    horizon: str
    history: tuple[Snapshot, ...]
    node_ids: np.ndarray
    fingerprints: np.ndarray
    feature_dates: tuple[str, ...]

    def __post_init__(self):
        if day(self.horizon) <= day(self.cutoff):
            raise ValueError('Forecast horizon must follow cutoff')
        dates = [s.date for s in self.history]
        if not dates or dates[-1] != self.cutoff or any(a >= b for a, b in zip(dates, dates[1:])):
            raise ValueError('History must be strictly ordered and end at cutoff')
        self.node_ids = np.asarray(self.node_ids, np.int64)
        self.fingerprints = np.asarray(self.fingerprints, np.float32)
        if len(self.node_ids) and not np.all(np.diff(self.node_ids) > 0):
            raise ValueError('Query IDs must be sorted and unique')
        if self.fingerprints.shape != (len(self.node_ids), 1024) or len(self.feature_dates) != len(self.node_ids):
            raise ValueError('Query features/provenance misaligned')
        if not np.isin(self.fingerprints, [0, 1]).all():
            raise ValueError('Query fingerprints must be binary')
        latest = self.history[-1]
        if not np.isin(latest.node_ids, self.node_ids).all():
            raise ValueError('Latest eligible historical nodes must remain in query population')
        self.historical_mask = np.isin(self.node_ids, latest.node_ids)
        prior_ids = np.unique(np.concatenate([s.node_ids for s in self.history]))
        if np.isin(self.node_ids[~self.historical_mask], prior_ids).any():
            raise ValueError('A reappeared historical entity cannot be treated as new')
        for historic, available in zip(self.historical_mask, self.feature_dates):
            if day(available) > day(self.cutoff if historic else self.horizon):
                raise ValueError('Future structural feature leakage')
        historical_rows = np.searchsorted(self.node_ids, latest.node_ids)
        if not np.array_equal(self.fingerprints[historical_rows], latest.fingerprints):
            raise ValueError('Old-drug features differ from cutoff snapshot')

    def local_pairs(self, pairs) -> np.ndarray:
        pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        indices = np.searchsorted(self.node_ids, pairs)
        safe = np.minimum(indices, max(len(self.node_ids) - 1, 0))
        if len(pairs) and (not len(self.node_ids) or not np.array_equal(self.node_ids[safe], pairs)):
            raise ValueError('Pair endpoint unavailable in this as-of feature population')
        return indices


def load_snapshot(package: str | Path, release: str) -> Snapshot:
    folder = Path(package) / 'snapshots' / release
    with np.load(folder / 'graph.npz', allow_pickle=False) as g, np.load(folder / 'features.npz', allow_pickle=False) as f:
        if not np.array_equal(g['node_ids'], f['node_ids']):
            raise ValueError('Graph/feature ID mismatch')
        return Snapshot(release.split('_')[-1], f['node_ids'], f['fingerprints'], g['edge_index'], g['edge_type'], release)


def load_context(package: str | Path, split: str) -> ForecastContext:
    folder = Path(package) / 'splits' / split
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    snapshots = tuple(load_snapshot(package, r) for r in meta['available_history_snapshots'])
    with gzip.open(folder / 'feature_provenance.jsonl.gz', 'rt', encoding='utf-8') as f:
        provenance = sorted((json.loads(line) for line in f), key=lambda r: r['row_index'])
    with np.load(folder / 'features.npz', allow_pickle=False) as f:
        ids = f['node_ids']
        x = f['fingerprints']
    if [int(r['drug_id'][2:]) for r in provenance] != ids.tolist():
        raise ValueError('Feature provenance IDs mismatch')
    return ForecastContext(
        meta['cutoff'],
        meta['target_release'],
        snapshots,
        ids,
        x,
        tuple(r['source_release'].split('_')[-1] for r in provenance),
    )
