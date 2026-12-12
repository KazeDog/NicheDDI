#!/usr/bin/env python3
"""Self-contained CPU synthetic verification suite exercising all core methodological pillars of NicheDDI.

Runs on CPU in <10 seconds with zero external datasets and zero network downloads:
  1. Desalted, phosphate-prodrug-cleaved, 14-char parent-InChIKey-deduplicated chemical standardization.
  2. Cutoff-snapshot 1,502-D 1/d(m) pharmacological niche extraction and 444-D hybrid virtual analog bridge
     across all 20 semantic channels and 172 directed mechanisms.
  3. All four pluggable 1D-3D Stage-0 backbones (Morgan-MLP, Atom-GINE, Mol-GT, 3D Uni-Mol) plus orthogonal
     Stage-1A + Stage-1B CrossModalKeyLockNetwork with counterfactual cold-start masking, verifying exact
     swap-equivariance (<2e-6) and exact zero-Jacobian cross-modal decoupling.
  4. 8-D continuous topological evidence-gated Product-of-Experts calibration, 4-regime (R0a/R0b/R1/R2) split
     conformal prediction and sub-50-ms Barber recency-weighted non-exchangeable quantile refresh.
  5. Swap-equivariant Integrated Gradients atom attribution, 1/d(m) 2-hop mediator extraction and pure
     state_dict (weights_only=True) round-trip loading.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path as _Path
import sys
import tempfile
import time
from types import SimpleNamespace

if str(_Path(__file__).resolve().parents[1] / 'src') not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch
from torch import nn

from dyn_ddi import (
    AtomDDI,
    CrossModalKeyLockNetwork,
    MolecularMLP,
    REGIME_NAMES_4,
    StaticMolecularGT,
    UniMolBackboneDDI,
    apply_counterfactual_coldstart_mask,
    apply_v2_calibration,
    compute_desalted_parent_descriptors,
    compute_integrated_gradients_atom_gine,
    compute_semantic_motif_attribution,
    dense_inputs_from_smiles,
    descriptors_for_smiles_list,
    evaluate_conformal_sets,
    extract_2hop_ra_mediators,
    extract_pharmacological_niche_features,
    extract_pure_virtual_analog_features,
    fit_continuous_evidence_calibration,
    fit_regime_split_conformal,
    inputs_from_smiles,
    load_pure_state_dict,
    load_vocabulary,
    morgan_fp_from_smiles,
    swap_permutation,
    update_barber_conformal_quantiles,
)


SYNTHETIC_SMILES = [
    'CC(C)Cc1ccc(cc1)C(C)C(=O)O',                     # 0: propionic acid scaffold
    'COc1ccc2cc(ccc2c1)C(C)C(=O)O',                   # 1: naphthyl analog
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',                   # 2: methylxanthine
    'CN1C=NC2=C1C(=O)NC(=O)N2C',                      # 3: dimethylxanthine analog
    'CC(=O)Oc1ccccc1C(=O)O',                          # 4: salicylate
    'Nc1ccc(O)cc1',                                   # 5: aminophenol
    'CC(=O)Nc1ccc(O)cc1',                             # 6: acetanilide analog
    'CCOC(=O)c1ccc(N)cc1',                            # 7: benzoate
    'Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)Cl)cc1',             # 8: chlorinated diphenyl
    'CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O',     # 9: beta-lactam
    'CC1(C)SC2C(NC(=O)C(N)c3ccccc3)C(=O)N2C1C(=O)O',  # 10: aminopenicillin analog
    'c1ccc2c(c1)nc(s2)S(=O)(=O)N',                    # 11: benzothiazole sulfonamide
    # Unseen zero-edge cold-start query molecules (indices 12..14):
    'CC(C)Cc1ccc(cc1)C(C)C(=O)[O-].[Na+]',            # 12: sodium salt of 0 (tests parent dedup!)
    'CC(=O)Nc1ccc(OP(=O)(O)O)cc1',                    # 13: phosphate prodrug of 6 (tests cleavage!)
    'Fc1ccc(cc1)C2CCNCC2',                            # 14: novel fluorophenyl-piperidine
]


def _build_reciprocal_synthetic_snapshot(node_ids: np.ndarray, smiles_list: list[str], relations: list[dict]):
    inv_lookup = {}
    for rel in relations:
        inv_lookup[(rel['event_code'], rel['orientation'])] = int(rel['relation_id'])
    rev_ori = {'forward': 'inverse', 'inverse': 'forward', 'symmetric': 'symmetric'}

    directed_triples = [
        (0, 2, 10), (2, 4, 10), (0, 5, 12), (5, 4, 14),
        (1, 3, 10), (3, 6, 18), (6, 8, 22), (7, 9, 30),
        (9, 11, 34), (10, 2, 10), (8, 4, 10), (1, 5, 12),
    ]
    src_list, dst_list, et_list = [], [], []
    seen = set()
    for u, v, r in directed_triples:
        rel = relations[r]
        r_inv = inv_lookup[(rel['event_code'], rev_ori[rel['orientation']])]
        if (u, v, r) not in seen:
            src_list.append(u); dst_list.append(v); et_list.append(r); seen.add((u, v, r))
        if (v, u, r_inv) not in seen:
            src_list.append(v); dst_list.append(u); et_list.append(r_inv); seen.add((v, u, r_inv))

    fps = np.stack([morgan_fp_from_smiles(s) for s in smiles_list]).astype(np.float32)
    return SimpleNamespace(
        date='2020-07-02',
        node_ids=node_ids,
        fingerprints=fps,
        edge_index=np.asarray([src_list, dst_list], dtype=np.int64),
        edge_type=np.asarray(et_list, dtype=np.int64),
    )


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cpu')

    vocab = load_vocabulary()
    labels = vocab['labels']
    relations = vocab['relations']
    swap_idx = torch.tensor(swap_permutation(labels), dtype=torch.long)

    # 1. Desalting + phosphate-ester prodrug cleavage parent-InChIKey verification
    _, _, pk_parent, _ = compute_desalted_parent_descriptors(SYNTHETIC_SMILES[0])
    _, _, pk_salt, _ = compute_desalted_parent_descriptors(SYNTHETIC_SMILES[12])
    _, _, pk_phenol, _ = compute_desalted_parent_descriptors(SYNTHETIC_SMILES[6])
    _, _, pk_prodrug, _ = compute_desalted_parent_descriptors(SYNTHETIC_SMILES[13])
    assert pk_parent and pk_parent == pk_salt, 'Salt stripping failed to recover identical 14-char parent InChIKey'
    assert pk_phenol and pk_phenol == pk_prodrug, 'Phosphate prodrug cleavage failed to recover parent InChIKey'

    # 2. Cutoff 1,502-D 1/d(m) niche & 444-D desalted hybrid virtual bridge extraction
    hist_ids = np.arange(1, 13, dtype=np.int64) * 10
    query_ids = np.arange(1, 16, dtype=np.int64) * 10
    snap = _build_reciprocal_synthetic_snapshot(hist_ids, SYNTHETIC_SMILES[:12], relations)

    rng = np.random.default_rng(42)
    pairs = np.array(
        [[i, j] for i in range(15) for j in range(15) if i != j][:64],
        dtype=np.int64,
    )
    pairs_rev = pairs[:, [1, 0]]

    x_niche, niche_meta = extract_pharmacological_niche_features(snap, query_ids, pairs, relations, device='cpu')
    x_niche_rev, _ = extract_pharmacological_niche_features(snap, query_ids, pairs_rev, relations, device='cpu')
    assert x_niche.shape == (len(pairs), 1502) and niche_meta['strict_new_nodes'] == 3

    hm, hc, hpk, _ = descriptors_for_smiles_list(SYNTHETIC_SMILES[:12])
    qm, qc, qpk, _ = descriptors_for_smiles_list(SYNTHETIC_SMILES)
    x_virt, virt_meta = extract_pure_virtual_analog_features(
        snap, hm, hc, hpk, query_ids, qm, qc, qpk, pairs, relations, device='cpu',
    )
    x_virt_rev, _ = extract_pure_virtual_analog_features(
        snap, hm, hc, hpk, query_ids, qm, qc, qpk, pairs_rev, relations, device='cpu',
    )
    assert x_virt.shape == (len(pairs), 444) and virt_meta['deduplicated_parent_analogs'] > 0

    # 3. Four 1D-3D Stage-0 backbones + Orthogonal NicheDDI swap-equivariance & zero-Jacobian checks
    q_fps = torch.as_tensor(np.stack([morgan_fp_from_smiles(s) for s in SYNTHETIC_SMILES]), dtype=torch.float32)
    q_atom = inputs_from_smiles(SYNTHETIC_SMILES, device=device)
    q_dense = dense_inputs_from_smiles(SYNTHETIC_SMILES, device=device)
    q_uni = torch.randn((len(SYNTHETIC_SMILES), 512), dtype=torch.float32)
    pairs_t = torch.as_tensor(pairs, dtype=torch.long)
    pairs_rev_t = torch.as_tensor(pairs_rev, dtype=torch.long)

    m_morgan = MolecularMLP(labels, hidden=64).eval()
    m_gine = AtomDDI(labels, hidden=64, atom_layers=3).eval()
    m_gt = StaticMolecularGT(labels, hidden=64, atom_layers=3).eval()
    m_uni = UniMolBackboneDDI(labels, in_dim=512, mid=256, hidden=64).eval()

    with torch.no_grad():
        for name, z_ab, z_ba in (
            ('Morgan-MLP', m_morgan(q_fps, pairs_t), m_morgan(q_fps, pairs_rev_t)),
            ('Atom-GINE', m_gine(q_atom, pairs_t), m_gine(q_atom, pairs_rev_t)),
            ('Mol-GT', m_gt(q_dense, pairs_t), m_gt(q_dense, pairs_rev_t)),
            ('3D-Uni-Mol', m_uni(q_uni, pairs_t), m_uni(q_uni, pairs_rev_t)),
        ):
            err = float((z_ab - z_ba[:, swap_idx]).abs().max().item())
            assert err < 2e-6, f'{name} swap-equivariance violation: {err}'

    niche_net = CrossModalKeyLockNetwork(
        labels, n_relations=172, chem_dim=64, hidden=192, virt_hidden=128,
        use_keylock=False, use_virtual=True,
    )
    opt = torch.optim.AdamW(niche_net.parameters(), lr=8e-4, weight_decay=3e-4)
    loss_fn = nn.CrossEntropyLoss()
    xn_t = torch.as_tensor(x_niche, dtype=torch.float32)
    xv_t = torch.as_tensor(x_virt, dtype=torch.float32)
    y_idx = torch.as_tensor(rng.integers(0, 172, size=len(pairs)), dtype=torch.long)

    niche_net.train()
    gen = torch.Generator().manual_seed(42)
    xn_masked = apply_counterfactual_coldstart_mask(xn_t, 172, 0.35, generator=gen)
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(niche_net.forward_topo(xn_masked, xv_t), y_idx)
    loss.backward()
    opt.step()

    niche_net.eval()
    hu_req = torch.randn((len(pairs), 64), requires_grad=True)
    hv_req = torch.randn((len(pairs), 64), requires_grad=True)
    z_ortho = niche_net(hu_req, hv_req, xn_t, xv_t)
    grad_hu, grad_hv = torch.autograd.grad(z_ortho.sum(), (hu_req, hv_req), allow_unused=True)
    assert grad_hu is None or float(grad_hu.abs().max().item()) == 0.0
    assert grad_hv is None or float(grad_hv.abs().max().item()) == 0.0

    with torch.no_grad():
        z_n_ab = niche_net.forward_topo(xn_t, xv_t)
        z_n_ba = niche_net.forward_topo(
            torch.as_tensor(x_niche_rev, dtype=torch.float32),
            torch.as_tensor(x_virt_rev, dtype=torch.float32),
        )
        niche_swap_err = float((z_n_ab - z_n_ba[:, swap_idx]).abs().max().item())
        assert niche_swap_err < 2e-6, f'NicheDDI swap-equivariance violation: {niche_swap_err}'

    # 4. Continuous evidence-gated PoE calibration & 4-regime + Barber split conformal verification
    with torch.no_grad():
        z_chem_np = m_gine(q_atom, pairs_t).numpy()
        z_niche_np = z_n_ab.numpy()
    y_onehot = np.eye(172, dtype=np.float32)[y_idx.numpy()]
    train_counts = np.full(172, 10, dtype=np.int64)
    prior = np.full(172, 1.0 / 172.0, dtype=np.float64)

    cal_params = fit_continuous_evidence_calibration(
        z_chem_np, z_niche_np, y_onehot, x_niche, x_virt, train_counts, prior,
    )
    cal_out = apply_v2_calibration(cal_params, z_chem_np, z_niche_np, x_niche, x_virt)
    conf_lock = fit_regime_split_conformal(cal_out['probabilities'], y_onehot, cal_out['regimes_4'])
    conf_eval = evaluate_conformal_sets(cal_out['probabilities'], y_onehot, cal_out['regimes_4'], conf_lock)
    barber_lock = update_barber_conformal_quantiles(
        [cal_out['probabilities'][:32], cal_out['probabilities'][32:]],
        [y_onehot[:32], y_onehot[32:]],
        [cal_out['regimes_4'][:32], cal_out['regimes_4'][32:]],
        recency_decay=0.85,
    )
    assert conf_eval['empirical_coverage'] >= 0.85 and 'alpha_0.10' in barber_lock

    # 5. Integrated Gradients atom attribution, 1/d(m) mediators & pure state_dict reload
    ig = compute_integrated_gradients_atom_gine([m_gine], SYNTHETIC_SMILES[0], SYNTHETIC_SMILES[4], 10, steps=8)
    mediators = extract_2hop_ra_mediators(snap, int(hist_ids[0]), int(hist_ids[4]), relations)
    motif_attr = compute_semantic_motif_attribution([niche_net], x_niche[:16], y_idx.numpy()[:16])
    assert len(ig['atom_scores_a']) > 0 and len(mediators) >= 1 and motif_attr['ra_matrix_abs'].shape == (20, 20)

    with tempfile.TemporaryDirectory() as tmpd:
        pure_p = _Path(tmpd) / 'pure_niche.pt'
        pure_sd = OrderedDict((k, v.detach().cpu()) for k, v in niche_net.state_dict().items())
        torch.save(pure_sd, pure_p)
        reloaded = load_pure_state_dict(pure_p, map_location='cpu')
        niche_net.load_state_dict(reloaded, strict=True)

    elapsed = time.perf_counter() - t0
    regimes_seen = [REGIME_NAMES_4[r] for r in sorted(set(cal_out['regimes_4'].tolist()))]
    print(
        f'NicheDDI synthetic CPU smoke check PASSED in {elapsed:.2f}s | '
        f'swap_err={niche_swap_err:.2e} | zero_jacobian=OK | '
        f'regimes={regimes_seen} | conformal_90_cov={conf_eval["empirical_coverage"]:.3f}'
    )


if __name__ == '__main__':
    main()
