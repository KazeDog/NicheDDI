#!/usr/bin/env python3
"""Zero-retraining cutoff graph refresh and sub-50-ms Barber conformal quantile update.

Given an updated DDI release snapshot G_{<=t'} and frozen pure state_dict NicheDDI weights,
recomputes the 1,502-D 1/d(m) pharmacological niche and 444-D desalted virtual analog features
and evaluates forward topological logits with zero neural parameter retraining.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if str(Path(__file__).resolve().parents[1] / 'src') not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch

from dyn_ddi import (
    CrossModalKeyLockNetwork,
    descriptors_for_smiles_list,
    extract_pharmacological_niche_features,
    extract_pure_virtual_analog_features,
    load_pure_state_dict,
    load_vocabulary,
    update_barber_conformal_quantiles,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--niche-ckpt', type=Path, required=True, help='Pure state_dict NicheDDI .pt checkpoint.')
    ap.add_argument('--cutoff-graph', type=Path, required=True, help='Cutoff snapshot .npz (node_ids, edge_index, edge_type, smiles).')
    ap.add_argument('--query-npz', type=Path, required=True, help='Query batch .npz (query_ids, pairs, smiles).')
    ap.add_argument('--calibration-windows-npz', type=Path, default=None, help='Optional chronological calibration windows for Barber quantile refresh.')
    ap.add_argument('--recency-decay', type=float, default=0.85)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--output', type=Path, required=True, help='Output directory for refreshed logits and timing report.')
    args = ap.parse_args()

    device = torch.device(args.device)
    vocab = load_vocabulary()
    labels = vocab['labels']
    relations = vocab['relations']

    niche_sd = load_pure_state_dict(args.niche_ckpt, map_location=device)
    niche_net = CrossModalKeyLockNetwork(
        labels, n_relations=len(relations), chem_dim=64,
        hidden=192, virt_hidden=128, use_keylock=False, use_virtual=True,
    ).to(device).eval()
    niche_net.load_state_dict(niche_sd, strict=True)

    g = np.load(args.cutoff_graph, allow_pickle=True)
    q = np.load(args.query_npz, allow_pickle=True)
    snap = SimpleNamespace(
        node_ids=np.asarray(g['node_ids'], dtype=np.int64),
        edge_index=np.asarray(g['edge_index'], dtype=np.int64),
        edge_type=np.asarray(g['edge_type'], dtype=np.int64),
    )
    q_ids = np.asarray(q['query_ids'], dtype=np.int64)
    pairs = np.asarray(q['pairs'], dtype=np.int64)
    h_smiles = [str(s) for s in g['smiles']]
    q_smiles = [str(s) for s in q['smiles']]

    t0 = time.perf_counter()
    x_niche, niche_meta = extract_pharmacological_niche_features(snap, q_ids, pairs, relations, device=device)
    hm, hc, hpk, _ = descriptors_for_smiles_list(h_smiles)
    qm, qc, qpk, _ = descriptors_for_smiles_list(q_smiles)
    x_virt, virt_meta = extract_pure_virtual_analog_features(
        snap, hm, hc, hpk, q_ids, qm, qc, qpk, pairs, relations, device=device,
    )
    with torch.no_grad():
        z_niche = np.concatenate([
            niche_net.forward_topo(
                torch.as_tensor(x_niche[s:s + 16384], device=device),
                torch.as_tensor(x_virt[s:s + 16384], device=device),
            ).cpu().numpy()
            for s in range(0, len(x_niche), 16384)
        ])
    refresh_sec = time.perf_counter() - t0

    report = {
        'parameters_retrained': 0,
        'pairs_evaluated': int(len(pairs)),
        'cutoff_refresh_seconds': round(refresh_sec, 4),
        'niche_meta': niche_meta,
        'virtual_bridge_meta': virt_meta,
    }

    if args.calibration_windows_npz is not None:
        cw = np.load(args.calibration_windows_npz, allow_pickle=True)
        tb = time.perf_counter()
        barber_q = update_barber_conformal_quantiles(
            list(cw['probs_windows']),
            list(cw['y_windows']),
            list(cw['regimes_windows']),
            recency_decay=args.recency_decay,
        )
        report['barber_conformal_update_ms'] = round(1000.0 * (time.perf_counter() - tb), 3)
        report['barber_quantiles'] = barber_q

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / 'refreshed_niche_logits.npz', z_niche=z_niche.astype(np.float32))
    (args.output / 'refresh_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Zero-retraining cutoff refresh completed in {refresh_sec:.3f}s -> {args.output}')


if __name__ == '__main__':
    main()
