#!/usr/bin/env python3
"""Direct pure-state_dict CLI inference for NicheDDI across all four 1D-3D backbones.

Supports both zero-edge cold-start SMILES-pair forecasting (R0a, requiring no cutoff graph)
and cutoff-graph-conditioned orthogonal NicheDDI forecasting (R0a/R0b/R1/R2) with locked
Product-of-Experts calibration, 90% split conformal prediction sets, 1/d(m) 2-hop mediators
and optional 2D Integrated Gradients pharmacophore SVGs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

if str(Path(__file__).resolve().parents[1] / 'src') not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
from scipy.special import softmax
import torch
import yaml

from dyn_ddi import (
    AtomDDI,
    CrossModalKeyLockNetwork,
    MolecularMLP,
    REGIME_NAMES_4,
    StaticMolecularGT,
    UniMolBackboneDDI,
    apply_v2_calibration,
    compute_integrated_gradients_atom_gine,
    dense_inputs_from_smiles,
    descriptors_for_smiles_list,
    extract_2hop_ra_mediators,
    extract_pharmacological_niche_features,
    extract_pure_virtual_analog_features,
    extract_unimol_3d_embeddings,
    format_mechanism_label,
    inputs_from_smiles,
    load_pure_state_dict,
    load_vocabulary,
    morgan_fp_from_smiles,
    niche_feature_schema,
    predict_conformal_sets,
    render_molecule_attribution_svg,
    virtual_niche_schema,
)


def _load_backbone_logits(
    backbone: str,
    ckpt_path: Path,
    smiles_u: str,
    smiles_v: str,
    labels: list[dict],
    device: torch.device,
    unimol_emb_npz: Path | None = None,
):
    sd = load_pure_state_dict(ckpt_path, map_location=device)
    pair_t = torch.tensor([[0, 1]], dtype=torch.long, device=device)

    if backbone == 'morgan_mlp':
        model = MolecularMLP(labels, n_relations=len(labels), hidden=64, dropout=0.1).to(device).eval()
        model.load_state_dict(sd, strict=True)
        fps = np.stack([morgan_fp_from_smiles(smiles_u), morgan_fp_from_smiles(smiles_v)]).astype(np.float32)
        with torch.no_grad():
            z = model(torch.as_tensor(fps, device=device), pair_t).cpu().numpy()
        return z, model

    if backbone == 'atom_gine':
        model = AtomDDI(labels, n_relations=len(labels), hidden=64, atom_layers=3, dropout=0.1).to(device).eval()
        model.load_state_dict(sd, strict=True)
        inp = inputs_from_smiles([smiles_u, smiles_v], device=device)
        with torch.no_grad():
            z = model(inp, pair_t).cpu().numpy()
        return z, model

    if backbone == 'mol_gt':
        model = StaticMolecularGT(labels, n_relations=len(labels), hidden=64, atom_layers=3, dropout=0.1).to(device).eval()
        model.load_state_dict(sd, strict=True)
        inp = dense_inputs_from_smiles([smiles_u, smiles_v], device=device)
        with torch.no_grad():
            z = model(inp, pair_t).cpu().numpy()
        return z, model

    if backbone == 'unimol_3d':
        model = UniMolBackboneDDI(labels, in_dim=512, mid=256, hidden=64, dropout=0.15).to(device).eval()
        model.load_state_dict(sd, strict=True)
        if unimol_emb_npz is not None:
            z_npz = np.load(unimol_emb_npz)
            embs = np.asarray(z_npz['embeddings'], dtype=np.float32)[:2]
        else:
            embs = extract_unimol_3d_embeddings([smiles_u, smiles_v])
        with torch.no_grad():
            z = model(torch.as_tensor(embs, device=device), pair_t).cpu().numpy()
        return z, model

    raise ValueError(f'Unsupported backbone: {backbone}')


def main() -> None:
    root_dir = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backbone', choices=['morgan_mlp', 'atom_gine', 'mol_gt', 'unimol_3d'], default='atom_gine')
    ap.add_argument('--backbone-ckpt', type=Path, required=True, help='Path to pure state_dict Stage-0 backbone .pt file.')
    ap.add_argument('--niche-ckpt', type=Path, default=None, help='Optional pure state_dict Stage-1A/1B NicheDDI .pt file.')
    ap.add_argument('--cutoff-graph', type=Path, default=None, help='Optional cutoff snapshot .npz (node_ids, edge_index, edge_type, smiles).')
    ap.add_argument('--scope', choices=['full', 'sampled'], default='full')
    ap.add_argument(
        '--calibration-config',
        type=Path,
        default=root_dir / 'configs/calibration_2020_locked.yaml',
        help='Locked 2020 validation PoE and conformal configuration YAML.',
    )
    ap.add_argument('--smiles-u', required=True, help='SMILES string of query drug u.')
    ap.add_argument('--smiles-v', required=True, help='SMILES string of query drug v.')
    ap.add_argument('--drug-u', default='Drug_u', help='Display label for query drug u.')
    ap.add_argument('--drug-v', default='Drug_v', help='Display label for query drug v.')
    ap.add_argument('--id-u', type=int, default=-101, help='Integer entity ID for drug u (negative if unseen).')
    ap.add_argument('--id-v', type=int, default=-102, help='Integer entity ID for drug v (negative if unseen).')
    ap.add_argument('--unimol-emb-npz', type=Path, default=None, help='Optional precomputed 2x512 3D Uni-Mol embeddings .npz.')
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--ig-svg-dir', type=Path, default=None, help='Optional directory to export 2D atom-attribution SVGs (atom_gine).')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--output', type=Path, required=True, help='Output JSON prediction path.')
    args = ap.parse_args()

    device = torch.device(args.device)
    vocab = load_vocabulary()
    labels = vocab['labels']
    relations = vocab['relations']
    cal_doc = yaml.safe_load(args.calibration_config.read_text(encoding='utf-8'))
    bb_cal = cal_doc['backbones'][args.backbone]

    z_chem, bb_model = _load_backbone_logits(
        args.backbone, args.backbone_ckpt, args.smiles_u, args.smiles_v,
        labels, device, unimol_emb_npz=args.unimol_emb_npz,
    )

    mediators = []
    if args.niche_ckpt is not None:
        niche_sd = load_pure_state_dict(args.niche_ckpt, map_location=device)
        niche_net = CrossModalKeyLockNetwork(
            labels, n_relations=len(relations), chem_dim=64,
            hidden=192, virt_hidden=128, use_keylock=False, use_virtual=True,
        ).to(device).eval()
        niche_net.load_state_dict(niche_sd, strict=True)

        if args.cutoff_graph is not None:
            g = np.load(args.cutoff_graph, allow_pickle=True)
            h_smiles = [str(s) for s in g['smiles']]
            snap = SimpleNamespace(
                node_ids=np.asarray(g['node_ids'], dtype=np.int64),
                edge_index=np.asarray(g['edge_index'], dtype=np.int64),
                edge_type=np.asarray(g['edge_type'], dtype=np.int64),
            )
            q_ids = np.array([args.id_u, args.id_v], dtype=np.int64)
            order = np.argsort(q_ids)
            q_sorted = q_ids[order]
            sm_sorted = [[args.smiles_u, args.smiles_v][i] for i in order]
            u_pos = int(np.where(order == 0)[0][0])
            v_pos = int(np.where(order == 1)[0][0])
            pair_arr = np.array([[u_pos, v_pos]], dtype=np.int64)

            x_niche, _ = extract_pharmacological_niche_features(snap, q_sorted, pair_arr, relations, device='cpu')
            hm, hc, hpk, _ = descriptors_for_smiles_list(h_smiles)
            qm, qc, qpk, _ = descriptors_for_smiles_list(sm_sorted)
            x_virt, _ = extract_pure_virtual_analog_features(
                snap, hm, hc, hpk, q_sorted, qm, qc, qpk, pair_arr, relations, device=device,
            )
            mediators = extract_2hop_ra_mediators(snap, args.id_u, args.id_v, relations, top_k=5)
        else:
            x_niche = np.zeros((1, niche_feature_schema(len(relations))['dimension']), dtype=np.float32)
            x_virt = np.zeros((1, virtual_niche_schema(20)['dimension']), dtype=np.float32)

        with torch.no_grad():
            z_niche = niche_net.forward_topo(
                torch.as_tensor(x_niche, device=device),
                torch.as_tensor(x_virt, device=device),
            ).cpu().numpy()

        arm_cfg = bb_cal[f'{args.scope}_nicheddi']
        cal_out = apply_v2_calibration(arm_cfg['locked_params'], z_chem, z_niche, x_niche, x_virt, n_relations=len(relations))
        probs = cal_out['probabilities'][0]
        reg_4 = int(cal_out['regimes_4'][0])
        conf_90 = predict_conformal_sets(cal_out['probabilities'], cal_out['regimes_4'], arm_cfg['conformal_lock'], 'alpha_0.10')[0]
        mode_used = f'{args.scope}_nicheddi'
    else:
        only_cfg = bb_cal['backbone_only']
        probs = softmax(z_chem.astype(np.float64) / float(only_cfg['temperature']), axis=-1).astype(np.float32)[0]
        reg_4 = 0
        conf_90 = predict_conformal_sets(
            probs[None, :], np.array([0], dtype=np.int64), only_cfg['conformal_cal'], 'alpha_0.10',
        )[0]
        mode_used = 'backbone_only'

    top_indices = np.argsort(-probs)[:args.top_k]
    top_predictions = [
        {
            'rank': int(rank + 1),
            'label_id': int(idx),
            'mechanism': format_mechanism_label(labels[int(idx)], args.drug_u, args.drug_v),
            'event_code': labels[int(idx)]['event_code'],
            'orientation': labels[int(idx)]['orientation'],
            'calibrated_probability': round(float(probs[int(idx)]), 6),
            'in_90pct_conformal_set': bool(conf_90[int(idx)]),
        }
        for rank, idx in enumerate(top_indices)
    ]

    conformal_ids = np.flatnonzero(conf_90).tolist()
    result = {
        'backbone': args.backbone,
        'mode': mode_used,
        'observable_regime': REGIME_NAMES_4[reg_4],
        'drug_u': {'name': args.drug_u, 'smiles': args.smiles_u, 'id': args.id_u},
        'drug_v': {'name': args.drug_v, 'smiles': args.smiles_v, 'id': args.id_v},
        'conformal_90pct_set_size': len(conformal_ids),
        'top_predictions': top_predictions,
        'top_2hop_ra_mediators': mediators,
    }

    if args.ig_svg_dir is not None and args.backbone == 'atom_gine':
        top_lid = int(top_indices[0])
        ig = compute_integrated_gradients_atom_gine([bb_model], args.smiles_u, args.smiles_v, top_lid, device=device)
        args.ig_svg_dir.mkdir(parents=True, exist_ok=True)
        svg_u = args.ig_svg_dir / 'drug_u_attribution.svg'
        svg_v = args.ig_svg_dir / 'drug_v_attribution.svg'
        render_molecule_attribution_svg(args.smiles_u, ig['atom_scores_a'], svg_u)
        render_molecule_attribution_svg(args.smiles_v, ig['atom_scores_b'], svg_v)
        result['attribution_svgs'] = {'drug_u': str(svg_u), 'drug_v': str(svg_v)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(
        f'Saved predictions to {args.output} | mode={mode_used} | regime={REGIME_NAMES_4[reg_4]} | '
        f'top1="{top_predictions[0]["mechanism"]}" (p={top_predictions[0]["calibrated_probability"]:.4f}) | '
        f'|C_0.90|={len(conformal_ids)}'
    )


if __name__ == '__main__':
    main()
