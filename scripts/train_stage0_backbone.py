#!/usr/bin/env python3
"""Train a pluggable Stage-0 1D-3D molecular backbone on chronological pre-cutoff DDI windows.

Saves a pure OrderedDict[str, torch.Tensor] state_dict checkpoint (weights_only=True compatible)
selected strictly on the chronological validation cohort alongside validation temperature and metrics.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import sys
import time

if str(Path(__file__).resolve().parents[1] / 'src') not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
from scipy.special import softmax
import torch
from torch import nn
import yaml

from dyn_ddi import (
    AtomDDI,
    MolecularMLP,
    StaticMolecularGT,
    UniMolBackboneDDI,
    fit_temperature,
    load_vocabulary,
)
from dyn_ddi.atom_gnn import MolecularInputs, read_bank
from dyn_ddi.metrics import choose_threshold, supported_macro_ap
from dyn_ddi.static_molecular_gt import StaticMolecularInputs, load_dense_bank


def _expand_path(raw: str) -> Path:
    expanded = os.path.expandvars(raw)
    if '${' in expanded:
        raise ValueError(f'Unset environment variable in config path: {raw}')
    return Path(expanded)


def _load_split_npz(split_dir: Path) -> dict:
    return {
        'pairs': np.load(split_dir / 'pairs.npy'),
        'labels': np.load(split_dir / 'labels.npy'),
        'fingerprints': np.load(split_dir / 'features.npz')['fingerprints'],
        'node_ids': np.load(split_dir / 'features.npz')['node_ids'],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True, help='Path to configs/backbones_stage0.yaml.')
    ap.add_argument('--backbone', choices=['morgan_mlp', 'atom_gine', 'mol_gt', 'unimol_3d'], required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--output', type=Path, required=True, help='Fresh output directory for checkpoint and metrics.')
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    data_cfg = cfg['data']
    bb_cfg = cfg['backbones'][args.backbone]
    dataset_root = _expand_path(data_cfg['dataset_root'])
    vocab = load_vocabulary(dataset_root / 'vocabulary.json' if (dataset_root / 'vocabulary.json').is_file() else None)
    labels = vocab['labels']

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    train_splits = [_load_split_npz(dataset_root / 'splits' / w) for w in data_cfg['train_windows']]
    val_split = _load_split_npz(dataset_root / 'splits' / data_cfg['valid_window'])
    train_counts = sum(sp['labels'].sum(axis=0) for sp in train_splits)

    if args.backbone == 'morgan_mlp':
        model = MolecularMLP(labels, hidden=bb_cfg['hidden'], dropout=bb_cfg['dropout']).to(device)
        tr_inputs = [torch.as_tensor(sp['fingerprints'], device=device, dtype=torch.float32) for sp in train_splits]
        va_input = torch.as_tensor(val_split['fingerprints'], device=device, dtype=torch.float32)
    elif args.backbone == 'atom_gine':
        atom_cache = _expand_path(data_cfg['atom_cache'])
        bank, _ = read_bank(str(atom_cache), str(device))
        model = AtomDDI(
            labels, hidden=bb_cfg['hidden'], atom_layers=bb_cfg['atom_layers'],
            dropout=bb_cfg['dropout'], molecular_fusion=bb_cfg.get('molecular_fusion', 'none'),
        ).to(device)
        tr_inputs = [
            MolecularInputs(bank, torch.as_tensor(np.load(atom_cache / f'{w}.npz')['graph_ids'], device=device, dtype=torch.long), {})
            for w in data_cfg['train_windows']
        ]
        va_input = MolecularInputs(
            bank, torch.as_tensor(np.load(atom_cache / f"{data_cfg['valid_window']}.npz")['graph_ids'], device=device, dtype=torch.long), {},
        )
    elif args.backbone == 'mol_gt':
        atom_cache = _expand_path(data_cfg['atom_cache'])
        topo_cache = _expand_path(data_cfg['topology_cache'])
        bank, _ = load_dense_bank(str(atom_cache), str(topo_cache), str(device))
        budget = int(bb_cfg.get('pair_budget', 262144))
        model = StaticMolecularGT(
            labels, hidden=bb_cfg['hidden'], atom_layers=bb_cfg['atom_layers'],
            dropout=bb_cfg['dropout'], atom_heads=bb_cfg.get('atom_heads', 4),
        ).to(device)
        tr_inputs = [
            StaticMolecularInputs(bank, torch.as_tensor(np.load(atom_cache / f'{w}.npz')['graph_ids'], device=device, dtype=torch.long), budget, {})
            for w in data_cfg['train_windows']
        ]
        va_input = StaticMolecularInputs(
            bank, torch.as_tensor(np.load(atom_cache / f"{data_cfg['valid_window']}.npz")['graph_ids'], device=device, dtype=torch.long), budget, {},
        )
    else:
        atom_cache = _expand_path(data_cfg['atom_cache'])
        uni_npz = np.load(_expand_path(data_cfg['unimol_repr_npz']), allow_pickle=True)
        g_embs = torch.as_tensor(uni_npz['graph_embs'], device=device, dtype=torch.float32)
        model = UniMolBackboneDDI(
            labels, in_dim=bb_cfg['in_dim'], mid=bb_cfg['mid'],
            hidden=bb_cfg['hidden'], dropout=bb_cfg['dropout'],
        ).to(device)
        tr_inputs = []
        for w in data_cfg['train_windows']:
            q2g = torch.as_tensor(np.load(atom_cache / f'{w}.npz')['graph_ids'], device=device, dtype=torch.long)
            tr_inputs.append(g_embs[q2g.clamp_min(0)] * (q2g >= 0).float()[:, None])
        q2g_v = torch.as_tensor(np.load(atom_cache / f"{data_cfg['valid_window']}.npz")['graph_ids'], device=device, dtype=torch.long)
        va_input = g_embs[q2g_v.clamp_min(0)] * (q2g_v >= 0).float()[:, None]

    epochs = int(bb_cfg['epochs'])
    bs = int(bb_cfg['batch_size'])
    opt = torch.optim.AdamW(model.parameters(), lr=float(bb_cfg['lr']), weight_decay=float(bb_cfg['weight_decay']))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device).manual_seed(args.seed)

    pairs_tr = [torch.as_tensor(sp['pairs'], device=device, dtype=torch.long) for sp in train_splits]
    y_tr = [torch.as_tensor(sp['labels'].argmax(-1), device=device, dtype=torch.long) for sp in train_splits]
    pairs_va = torch.as_tensor(val_split['pairs'], device=device, dtype=torch.long)
    y_va = val_split['labels']

    best_ap, best_ep = -1.0, 0
    best_sd: OrderedDict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for wk in torch.randperm(len(train_splits), device=device, generator=gen).tolist():
            pr_w, y_w, inp_w = pairs_tr[wk], y_tr[wk], tr_inputs[wk]
            perm = torch.randperm(len(pr_w), device=device, generator=gen)
            for s in range(0, len(pr_w), bs):
                idx = perm[s:s + bs]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(inp_w, pr_w[idx]), y_w[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            zv = np.concatenate([
                model(va_input, pairs_va[s:s + 8192]).cpu().numpy()
                for s in range(0, len(pairs_va), 8192)
            ])
        pv = softmax(zv.astype(np.float64), axis=-1).astype(np.float32)
        ap_val = float(supported_macro_ap(y_va, pv, train_counts) or 0.0)
        if ap_val > best_ap:
            best_ap, best_ep = ap_val, ep
            best_sd = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
        elif ep - best_ep >= int(bb_cfg.get('patience', 8)):
            break

    assert best_sd is not None
    model.load_state_dict(best_sd, strict=True)
    model.eval()
    with torch.no_grad():
        zv = np.concatenate([model(va_input, pairs_va[s:s + 8192]).cpu().numpy() for s in range(0, len(pairs_va), 8192)])
    t_cal = float(fit_temperature(zv, y_va.argmax(1)))
    pv_c = softmax(zv.astype(np.float64) / t_cal, axis=-1).astype(np.float32)
    tau_c, f1_c = choose_threshold(y_va, pv_c)

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_out = args.output / f'nicheddi_backbone_{args.backbone}.pt'
    torch.save(best_sd, ckpt_out)
    (args.output / 'metrics.json').write_text(
        json.dumps({
            'backbone': args.backbone,
            'seed': args.seed,
            'best_epoch': best_ep,
            'valid_supported_macro_ap': best_ap,
            'temperature': t_cal,
            'threshold_cal': tau_c,
            'valid_micro_f1': f1_c,
            'elapsed_seconds': round(time.perf_counter() - t0, 2),
        }, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'Saved pure state_dict to {ckpt_out} (valid_ap={best_ap:.4f}, temp={t_cal:.3f})')


if __name__ == '__main__':
    main()
