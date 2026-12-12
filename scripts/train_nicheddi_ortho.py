#!/usr/bin/env python3
"""Train orthogonal Stage-1A + Stage-1B NicheDDI and lock 2020 validation PoE & conformal sets.

Stage 1A learns the 1,502-D cutoff 1/d(m) pharmacological niche trunk; Stage 1B trains the
448-D desalted parent-deduplicated virtual analog bridge under 35% counterfactual cold-start
endpoint masking with zero access to Stage-0 molecular embeddings. Saves a pure state_dict
checkpoint (OrderedDict[str, torch.Tensor], weights_only=True compatible).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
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
    CrossModalKeyLockNetwork,
    apply_counterfactual_coldstart_mask,
    apply_v2_calibration,
    fit_regime_split_conformal,
    fit_temperature,
    load_vocabulary,
    select_best_v2_calibration_cv,
    swap_permutation,
)
from dyn_ddi.metrics import supported_macro_ap


def _symmetric_prior(counts: np.ndarray, total_pairs: int, labels: list[dict]) -> np.ndarray:
    sw = np.asarray(swap_permutation(labels), dtype=np.int64)
    sym = 0.5 * (counts + counts[sw])
    p = np.clip(sym / max(total_pairs, 1), 1e-4, 1.0)
    return (p / p.sum()).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True, help='Path to configs/nicheddi_ortho_full.yaml.')
    ap.add_argument(
        '--prepared-features-npz',
        type=Path,
        required=True,
        help='NPZ bundle holding x_niche_train, x_virt_train, y_train, x_niche_val, x_virt_val, y_val, z_chem_val.',
    )
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--output', type=Path, required=True, help='Fresh output directory.')
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    s1a_cfg = cfg['niche_stage1a']
    s1b_cfg = cfg['virtual_bridge_stage1b']
    cal_cfg = cfg['calibration_and_conformal']

    vocab = load_vocabulary()
    labels = vocab['labels']
    n_rel = int(cfg['data']['n_relations'])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.perf_counter()

    bundle = np.load(args.prepared_features_npz)
    xn_tr = torch.as_tensor(bundle['x_niche_train'], device=device, dtype=torch.float32)
    xv_tr = torch.as_tensor(bundle['x_virt_train'], device=device, dtype=torch.float32)
    y_tr_oh = np.asarray(bundle['y_train'], dtype=np.float32)
    y_tr = torch.as_tensor(y_tr_oh.argmax(-1), device=device, dtype=torch.long)

    xn_va_np = np.asarray(bundle['x_niche_val'], dtype=np.float32)
    xv_va_np = np.asarray(bundle['x_virt_val'], dtype=np.float32)
    y_va = np.asarray(bundle['y_val'], dtype=np.float32)
    zc_va = np.asarray(bundle['z_chem_val'], dtype=np.float32)

    xn_va = torch.as_tensor(xn_va_np, device=device, dtype=torch.float32)
    xv_va = torch.as_tensor(xv_va_np, device=device, dtype=torch.float32)
    counts = y_tr_oh.sum(axis=0)
    prior = _symmetric_prior(counts, len(y_tr_oh), labels)

    model = CrossModalKeyLockNetwork(
        labels, n_relations=n_rel, chem_dim=64,
        hidden=int(s1a_cfg['hidden']), virt_hidden=int(s1b_cfg['virt_hidden']),
        dropout=float(s1a_cfg['dropout']), use_keylock=False, use_virtual=True,
    ).to(device)
    for p in model.cold_kl_parameters():
        p.requires_grad_(False)

    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device).manual_seed(args.seed)

    # Stage 1A: Train observed 1,502-D 1/d(m) niche trunk
    opt_a = torch.optim.AdamW(list(model.obs_parameters()), lr=float(s1a_cfg['lr']), weight_decay=float(s1a_cfg['weight_decay']))
    bs_a = int(s1a_cfg['batch_size'])
    best_a, best_sd_a = -1.0, None
    for _ep in range(1, int(s1a_cfg['epochs']) + 1):
        model.train()
        perm = torch.randperm(len(xn_tr), device=device, generator=gen)
        for s in range(0, len(xn_tr), bs_a):
            idx = perm[s:s + bs_a]
            opt_a.zero_grad(set_to_none=True)
            loss = loss_fn(model.forward_obs(xn_tr[idx]), y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.obs_parameters()), 2.0)
            opt_a.step()
        model.eval()
        with torch.no_grad():
            zn = model.forward_obs(xn_va).cpu().numpy()
        ap_a = float(supported_macro_ap(y_va, softmax(zn.astype(np.float64), axis=-1), counts) or 0.0)
        if ap_a >= best_a:
            best_a = ap_a
            best_sd_a = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd_a)
    for p in model.obs_parameters():
        p.requires_grad_(False)

    # Stage 1B: Train 448-D virtual bridge under 35% counterfactual cold-start masking
    tc = fit_temperature(zc_va, y_va.argmax(1))
    pc_ref = softmax(zc_va.astype(np.float64) / tc, axis=-1)
    opt_b = torch.optim.AdamW(list(model.virt_parameters()), lr=float(s1b_cfg['lr']), weight_decay=float(s1b_cfg['weight_decay']))
    bs_b = int(s1b_cfg['batch_size'])
    mask_p = float(s1b_cfg['counterfactual_mask_prob'])

    best_b = -1.0
    best_sd: OrderedDict[str, torch.Tensor] = OrderedDict(
        (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
    )
    for _ep in range(1, int(s1b_cfg['epochs']) + 1):
        model.train()
        perm = torch.randperm(len(xn_tr), device=device, generator=gen)
        for s in range(0, len(xn_tr), bs_b):
            idx = perm[s:s + bs_b]
            xb = apply_counterfactual_coldstart_mask(xn_tr[idx], n_rel, mask_p, generator=gen)
            opt_b.zero_grad(set_to_none=True)
            loss = loss_fn(model.forward_topo(xb, xv_tr[idx]), y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.virt_parameters()), 2.0)
            opt_b.step()
        model.eval()
        with torch.no_grad():
            zn = model.forward_topo(xn_va, xv_va).cpu().numpy()
        tn = fit_temperature(zn, y_va.argmax(1))
        pn = softmax(zn.astype(np.float64) / tn, axis=-1)
        ap_b = float(supported_macro_ap(y_va, 0.5 * (pc_ref + pn), counts) or 0.0)
        if ap_b >= best_b:
            best_b = ap_b
            best_sd = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())

    model.load_state_dict(best_sd, strict=True)
    model.eval()
    with torch.no_grad():
        zn_val = model.forward_topo(xn_va, xv_va).cpu().numpy()

    sel = select_best_v2_calibration_cv(
        zc_va, zn_val, y_va, xn_va_np, xv_va_np, counts, prior,
        n_relations=n_rel, n_folds=int(cal_cfg['oof_folds']), seed=args.seed,
    )
    app = apply_v2_calibration(sel['locked_params'], zc_va, zn_val, xn_va_np, xv_va_np, n_relations=n_rel)
    conf = fit_regime_split_conformal(
        app['probabilities'], y_va, app['regimes_4'],
        alphas=tuple(float(a) for a in cal_cfg['conformal_alphas']),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_out = args.output / 'nicheddi_niche_ortho_full.pt'
    torch.save(best_sd, ckpt_out)
    (args.output / 'locked_calibration_conformal.json').write_text(
        json.dumps({
            'selected_family': sel['selected_family'],
            'valid_stage1a_ap': best_a,
            'valid_stage1b_fused_ap': best_b,
            'locked_params': sel['locked_params'],
            'conformal_lock': conf,
            'elapsed_seconds': round(time.perf_counter() - t0, 2),
        }, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'Saved pure orthogonal NicheDDI state_dict to {ckpt_out} (valid_fused_ap={best_b:.4f})')


if __name__ == '__main__':
    main()
