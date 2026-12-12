"""Stage-1B desalted, parent-InChIKey-deduplicated hybrid chemical-analog virtual bridge."""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import coo_matrix
import torch

from .pharmacological_niche import CHANNEL_INVERSE, semantic_relation_channels

_PHOSPHATE_PRODRUG_RXN = AllChem.ReactionFromSmarts('[O,N:1][P](=O)([O-,OH])[O-,OH]>>[O,N:1]')
_GEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


def virtual_niche_schema(n_channels: int = 20) -> dict:
    """Return layout and exact swap permutation for the 444-dim virtual analog feature vector.

    Layout:
      [0 : 22]    -> u virtual slice: [20-ch weighted analog 1-hop probs, s_max_u, s_mean_u]
      [22 : 44]   -> v virtual slice: [20-ch weighted analog 1-hop probs, s_max_v, s_mean_v]
      [44 : 444]  -> 20x20 virtual 2-hop 1/d(m) Resource-Allocation motif tensor
    """
    side_w = n_channels + 2
    motif_start = 2 * side_w
    dim = motif_start + n_channels * n_channels

    swap = np.arange(dim, dtype=np.int64)
    swap[:side_w] = np.arange(side_w, 2 * side_w)
    swap[side_w:2 * side_w] = np.arange(side_w)
    for i in range(n_channels):
        for j in range(n_channels):
            swap[motif_start + i * n_channels + j] = (
                motif_start + int(CHANNEL_INVERSE[j]) * n_channels + int(CHANNEL_INVERSE[i])
            )
    return dict(
        side_width=side_w,
        motif_start=motif_start,
        n_channels=n_channels,
        dimension=dim,
        swap=swap.tolist(),
    )


def compute_desalted_parent_descriptors(smiles: str) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Return (2048-bit chiral Morgan FP, 167-bit MACCS FP, 14-char parent InChIKey, Murcko scaffold)."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return np.zeros(2048, dtype=np.float32), np.zeros(167, dtype=np.float32), '', ''
    try:
        mol_d = rdMolStandardize.LargestFragmentChooser().choose(mol)
    except Exception:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        mol_d = max(frags, key=lambda m: m.GetNumHeavyAtoms()) if frags else mol

    fp_m = np.asarray(_GEN_2048.GetFingerprintAsNumPy(mol_d), dtype=np.float32)
    fp_c = np.asarray(MACCSkeys.GenMACCSKeys(mol_d), dtype=np.float32)

    mol_core = mol_d
    try:
        prods = _PHOSPHATE_PRODRUG_RXN.RunReactants((mol_d,))
        if prods and prods[0]:
            cand = prods[0][0]
            Chem.SanitizeMol(cand)
            if cand.GetNumHeavyAtoms() >= 10:
                mol_core = cand
    except Exception:
        pass
    try:
        ik = Chem.MolToInchiKey(mol_core)
        pkey = ik[:14] if ik else Chem.MolToSmiles(mol_core, isomericSmiles=False)
    except Exception:
        pkey = Chem.MolToSmiles(mol_core, isomericSmiles=False)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_core, includeChirality=False)
    except Exception:
        scaf = ''
    return fp_m, fp_c, pkey, scaf


def descriptors_for_smiles_list(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch-compute desalted 2048-Morgan, MACCS, 14-char parent InChIKeys and Murcko scaffolds."""
    if not smiles_list:
        return (
            np.zeros((0, 2048), dtype=np.float32),
            np.zeros((0, 167), dtype=np.float32),
            np.zeros((0,), dtype=object),
            np.zeros((0,), dtype=object),
        )
    rows = [compute_desalted_parent_descriptors(s) for s in smiles_list]
    m2048 = np.stack([r[0] for r in rows]).astype(np.float32)
    maccs = np.stack([r[1] for r in rows]).astype(np.float32)
    pkeys = np.array([r[2] for r in rows], dtype=object)
    scafs = np.array([r[3] for r in rows], dtype=object)
    return m2048, maccs, pkeys, scafs


@torch.no_grad()
def extract_pure_virtual_analog_features(
    snapshot,
    hist_m2048: np.ndarray,
    hist_maccs: np.ndarray,
    hist_pkeys: np.ndarray,
    query_ids: np.ndarray,
    query_m2048: np.ndarray,
    query_maccs: np.ndarray,
    query_pkeys: np.ndarray,
    pairs: np.ndarray,
    relations: list[dict],
    top_k: int = 8,
    min_sim: float = 0.28,
    sim_floor: float = 0.26,
    device: str | torch.device = 'cpu',
) -> tuple[np.ndarray, dict]:
    """Compute desalted, parent-deduplicated hybrid (75% Morgan-2048 + 25% MACCS) virtual 2-hop bridges.

    Enforces dual leave-self-out exclusion by both DrugBank entity ID and 14-character
    parent InChIKey connectivity layer so salt forms and phosphate prodrugs cannot
    retrieve their own parent core as a pseudo-cold-start analog.
    """
    node_ids = np.asarray(snapshot.node_ids, dtype=np.int64)
    query_ids = np.asarray(query_ids, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    vschema = virtual_niche_schema(20)
    side_w, m_start, n_ch = vschema['side_width'], vschema['motif_start'], vschema['n_channels']

    ei = np.asarray(snapshot.edge_index, dtype=np.int64).reshape(2, -1)
    et = np.asarray(snapshot.edge_type, dtype=np.int64)
    if ei.size == 0 or len(pairs) == 0:
        return np.zeros((len(pairs), vschema['dimension']), dtype=np.float32), {'active_analogs': 0}

    active = np.unique(ei)
    n_act = len(active)
    active_ids = node_ids[active]
    active_map = np.full(len(node_ids), -1, dtype=np.int64)
    active_map[active] = np.arange(n_act, dtype=np.int64)
    src, dst = active_map[ei]

    adj = coo_matrix((np.ones(len(et), dtype=np.float32), (src, dst)), shape=(n_act, n_act)).tocsr()
    adj.data[:] = 1.0
    deg_act = np.maximum(np.asarray(adj.sum(1)).ravel(), 1.0).astype(np.float32)
    inv_deg = torch.as_tensor(1.0 / deg_act, device=device, dtype=torch.float32)

    act_pkeys = np.asarray(hist_pkeys)[active]
    best_by_parent: dict[str, int] = {}
    for a_idx in range(n_act):
        pk = str(act_pkeys[a_idx])
        if not pk:
            pk = f'__id_{active_ids[a_idx]}'
        if pk not in best_by_parent or deg_act[a_idx] > deg_act[best_by_parent[pk]]:
            best_by_parent[pk] = a_idx
    dedup_keep_mask = np.zeros(n_act, dtype=bool)
    for win_a in best_by_parent.values():
        dedup_keep_mask[win_a] = True
    dedup_keep_t = torch.as_tensor(dedup_keep_mask, device=device, dtype=torch.bool)[None, :]

    channels = semantic_relation_channels(relations)
    ch_mats = []
    ch_counts = np.zeros((n_act, n_ch), dtype=np.float32)
    for c in range(n_ch):
        keep = channels[et] == c
        if keep.any():
            np.add.at(ch_counts[:, c], src[keep], 1.0)
        m_csr = coo_matrix(
            (np.ones(int(keep.sum()), dtype=np.float32), (src[keep], dst[keep])),
            shape=(n_act, n_act),
        ).tocsr()
        ch_mats.append(torch.as_tensor(m_csr.toarray(), device=device, dtype=torch.float32))

    act_ch_probs = torch.as_tensor(
        ch_counts / np.maximum(ch_counts.sum(1, keepdims=True), 1.0),
        device=device,
        dtype=torch.float32,
    )

    fm_a = torch.as_tensor(np.asarray(hist_m2048)[active], device=device, dtype=torch.float32)
    fm_q = torch.as_tensor(np.asarray(query_m2048), device=device, dtype=torch.float32)
    im = fm_q @ fm_a.T
    tm = im / (fm_q.sum(1, keepdim=True) + fm_a.sum(1, keepdim=True).T - im).clamp_min(1.0)

    fc_a = torch.as_tensor(np.asarray(hist_maccs)[active], device=device, dtype=torch.float32)
    fc_q = torch.as_tensor(np.asarray(query_maccs), device=device, dtype=torch.float32)
    ic = fc_q @ fc_a.T
    tc = ic / (fc_q.sum(1, keepdim=True) + fc_a.sum(1, keepdim=True).T - ic).clamp_min(1.0)

    sim = 0.75 * tm + 0.25 * tc
    sim = sim.masked_fill(~dedup_keep_t, -1.0)

    q_ids_t = torch.as_tensor(query_ids, device=device)[:, None]
    a_ids_t = torch.as_tensor(active_ids, device=device)[None, :]
    sim = sim.masked_fill(q_ids_t == a_ids_t, -1.0)

    all_pk_vocab, inv_pk = np.unique(
        np.concatenate([np.asarray(query_pkeys, dtype=str), np.asarray(act_pkeys, dtype=str)]),
        return_inverse=True,
    )
    q_pk_int = torch.as_tensor(inv_pk[:len(query_pkeys)], device=device)
    a_pk_int = torch.as_tensor(inv_pk[len(query_pkeys):], device=device)
    empty_idx = int(np.where(all_pk_vocab == '')[0][0]) if '' in all_pk_vocab else -999
    same_parent = (q_pk_int[:, None] == a_pk_int[None, :]) & (q_pk_int[:, None] != empty_idx)
    sim = sim.masked_fill(same_parent, -1.0)

    k_eff = max(1, min(top_k, int(dedup_keep_mask.sum())))
    top_sims, top_idx = torch.topk(sim, k=k_eff, dim=1)
    valid_sim = top_sims >= min_sim
    s_max = top_sims[:, 0].clamp_min(0.0) * valid_sim[:, 0].float()

    excess = (top_sims - sim_floor).clamp_min(0.0) * valid_sim.float()
    raw_w = excess ** 3
    w_sum = raw_w.sum(1, keepdim=True)
    weights = torch.where(w_sum > 1e-10, raw_w / w_sum.clamp_min(1e-10), torch.zeros_like(raw_w))
    conf_gate = ((s_max - sim_floor) / (0.60 - sim_floor)).clamp(0.0, 1.0) ** 1.25
    s_mean = (weights * top_sims.clamp_min(0.0)).sum(1)

    gathered_probs = act_ch_probs[top_idx]
    virt_1hop = conf_gate[:, None] * (weights[:, :, None] * gathered_probs).sum(1)
    q_slice = torch.cat([virt_1hop, s_max[:, None], s_mean[:, None]], dim=1).cpu().numpy().astype(np.float32)

    out = np.zeros((len(pairs), vschema['dimension']), dtype=np.float32)
    out[:, :side_w] = q_slice[pairs[:, 0]]
    out[:, side_w:2 * side_w] = q_slice[pairs[:, 1]]

    pos_in_snap = np.searchsorted(node_ids, query_ids)
    safe_pos = np.minimum(pos_in_snap, max(len(node_ids) - 1, 0))
    in_snap = (pos_in_snap < len(node_ids)) & (node_ids[safe_pos] == query_ids)
    q_act = np.where(in_snap, active_map[safe_pos], -1)
    p_act = q_act[pairs]

    w_qry = torch.zeros((len(query_ids), n_act), device=device, dtype=torch.float32)
    w_qry.scatter_add_(1, top_idx, weights * conf_gate[:, None])

    u_q = torch.as_tensor(pairs[:, 0], device=device, dtype=torch.long)
    v_q = torch.as_tensor(pairs[:, 1], device=device, dtype=torch.long)
    u_a = torch.as_tensor(p_act[:, 0], device=device, dtype=torch.long)
    v_a = torch.as_tensor(p_act[:, 1], device=device, dtype=torch.long)
    u_has, v_has = u_a >= 0, v_a >= 0
    u_a_safe, v_a_safe = u_a.clamp_min(0), v_a.clamp_min(0)
    both_has = u_has & v_has
    only_v = (~u_has) & v_has
    only_u = u_has & (~v_has)
    neither = (~u_has) & (~v_has)

    w_mats = [m * inv_deg[None, :] for m in ch_mats]
    virt_motifs = np.zeros((len(pairs), n_ch * n_ch), dtype=np.float32)
    chunk = 32768
    for i in range(n_ch):
        wmi = w_mats[i]
        for j in range(n_ch):
            rij = wmi @ ch_mats[j]
            q_to_act = w_qry @ rij
            act_to_q = w_qry @ rij.T
            vals = torch.empty(len(pairs), device=device, dtype=torch.float32)
            for s in range(0, len(pairs), chunk):
                sl = slice(s, min(s + chunk, len(pairs)))
                uv_val = q_to_act[u_q[sl], v_a_safe[sl]]
                vu_val = act_to_q[v_q[sl], u_a_safe[sl]]
                c_val = torch.zeros_like(uv_val)
                if both_has[sl].any():
                    c_val = torch.where(both_has[sl], 0.5 * (uv_val + vu_val), c_val)
                if only_v[sl].any():
                    c_val = torch.where(only_v[sl], uv_val, c_val)
                if only_u[sl].any():
                    c_val = torch.where(only_u[sl], vu_val, c_val)
                if neither[sl].any():
                    nb = neither[sl]
                    c_val[nb] = (q_to_act[u_q[sl][nb]] * w_qry[v_q[sl][nb]]).sum(1)
                vals[sl] = torch.log1p(c_val.clamp_min(0.0)) / 5.0
            virt_motifs[:, i * n_ch + j] = vals.cpu().numpy()

    out[:, m_start:] = virt_motifs
    meta = dict(
        active_analogs=int(n_act),
        deduplicated_parent_analogs=int(dedup_keep_mask.sum()),
        top_k=int(top_k),
        min_sim=float(min_sim),
        mean_s_max=float(s_max.mean().item()),
        frac_with_pure_analog=float((s_max > 0).float().mean().item()),
    )
    return out, meta
