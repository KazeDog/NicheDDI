"""Mechanistic attribution utilities for pharmacophores, 1/d(m) mediators and 20x20 transitivity motifs."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
import torch

from .atom_features import molecule_graph
from .atom_gnn import _global_add_pool, _global_mean_pool
from .pharmacological_niche import (
    SEMANTIC_CHANNELS,
    extract_pharmacological_niche_features,
    niche_feature_schema,
    semantic_relation_channels,
)


def dbid_to_int(dbid: str) -> int:
    return int(str(dbid).strip()[2:])


def int_to_dbid(node_id: int) -> str:
    return f'DB{int(node_id):05d}'


def build_drug_metadata_map(package_dir: str | Path, entities_gz: str | Path | None = None):
    """Map integer drug IDs and DBxxxxx IDs to verified {db_id, name, smiles}."""
    pkg = Path(package_dir)
    meta_by_db = {}

    if entities_gz is not None:
        ent_path = Path(entities_gz)
        if ent_path.exists():
            with gzip.open(ent_path, 'rt', encoding='utf-8') as f:
                for line in f:
                    rec = json.loads(line)
                    dbid = rec['id']
                    meta_by_db[dbid] = {
                        'db_id': dbid,
                        'node_id': dbid_to_int(dbid),
                        'name': rec.get('name', dbid),
                        'smiles': rec.get('smiles', ''),
                        'type': rec.get('type', ''),
                    }

    snap_root = pkg / 'snapshots'
    if snap_root.exists():
        for snap_dir in sorted(snap_root.iterdir(), key=lambda p: p.name.split('_')[-1]):
            nodes_gz = snap_dir / 'nodes.jsonl.gz'
            if not nodes_gz.exists():
                continue
            with gzip.open(nodes_gz, 'rt', encoding='utf-8') as f:
                for line in f:
                    rec = json.loads(line)
                    dbid = rec['drug_id']
                    entry = meta_by_db.setdefault(
                        dbid,
                        {'db_id': dbid, 'node_id': dbid_to_int(dbid), 'name': dbid, 'smiles': '', 'type': 'small molecule'},
                    )
                    if rec.get('name'):
                        entry['name'] = rec['name']
                    if rec.get('canonical_smiles'):
                        entry['smiles'] = rec['canonical_smiles']

    splits_root = pkg / 'splits'
    if splits_root.exists():
        for split_dir in sorted(splits_root.iterdir()):
            prov_gz = split_dir / 'feature_provenance.jsonl.gz'
            if not prov_gz.exists():
                continue
            with gzip.open(prov_gz, 'rt', encoding='utf-8') as f:
                for line in f:
                    rec = json.loads(line)
                    dbid = rec['drug_id']
                    entry = meta_by_db.setdefault(
                        dbid,
                        {'db_id': dbid, 'node_id': dbid_to_int(dbid), 'name': dbid, 'smiles': '', 'type': 'small molecule'},
                    )
                    if rec.get('canonical_smiles') and not entry.get('smiles'):
                        entry['smiles'] = rec['canonical_smiles']

    by_int = {v['node_id']: v for v in meta_by_db.values()}
    return by_int, meta_by_db


def morgan_fp_from_smiles(smiles: str, radius: int = 2, fp_size: int = 1024) -> np.ndarray:
    """Compute binary chiral Morgan fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'Invalid SMILES: {smiles}')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size, includeChirality=True)
    return np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)


def _encode_atom_from_initial_emb(encoder, h0, edges, bonds, assignment):
    h = h0
    for conv, edge_encoder, norm in zip(encoder.convs, encoder.bonds, encoder.norms):
        h = h + encoder.dropout(torch.relu(norm(conv(h, edges, edge_encoder(bonds)))))
    pooled = torch.cat([_global_mean_pool(h, assignment), _global_add_pool(h, assignment)], dim=1)
    return encoder.readout(pooled)


def _mol_tensors_from_smiles(smiles: str, device: torch.device):
    graph, mol = molecule_graph(smiles)
    atoms = torch.as_tensor(graph['atoms'], dtype=torch.long, device=device)
    edges = torch.as_tensor(graph['edge_index'], dtype=torch.long, device=device)
    bonds = torch.as_tensor(graph['bonds'], dtype=torch.long, device=device)
    return atoms, edges, bonds, mol


def compute_integrated_gradients_atom_gine(
    models,
    smiles_a: str,
    smiles_b: str,
    target_rel_idx: int,
    device: str | torch.device = 'cpu',
    steps: int = 32,
) -> dict:
    """Swap-equivariant Integrated Gradients and leave-one-atom-out attribution on AtomDDI."""
    dev = torch.device(device)
    atoms_a, edges_a, bonds_a, mol_a = _mol_tensors_from_smiles(smiles_a, dev)
    atoms_b, edges_b, bonds_b, mol_b = _mol_tensors_from_smiles(smiles_b, dev)
    n_a, n_b = atoms_a.shape[0], atoms_b.shape[0]

    edges_cat = torch.cat([edges_a, edges_b + n_a], dim=1)
    bonds_cat = torch.cat([bonds_a, bonds_b], dim=0)
    assign_cat = torch.cat([
        torch.zeros(n_a, dtype=torch.long, device=dev),
        torch.ones(n_b, dtype=torch.long, device=dev),
    ])
    pair_tensor = torch.tensor([[0, 1]], dtype=torch.long, device=dev)

    ig_a_total = np.zeros(n_a, dtype=np.float64)
    ig_b_total = np.zeros(n_b, dtype=np.float64)
    loo_a_total = np.zeros(n_a, dtype=np.float64)
    loo_b_total = np.zeros(n_b, dtype=np.float64)

    alphas = torch.linspace(0.5 / steps, 1.0 - 0.5 / steps, steps, device=dev, dtype=torch.float32)

    for model in models:
        model.eval()
        h0_a_full = model.encoder.atoms(atoms_a).detach()
        h0_b_full = model.encoder.atoms(atoms_b).detach()
        h0_cat = torch.cat([h0_a_full, h0_b_full], dim=0)

        grad_accum = torch.zeros_like(h0_cat)
        for alpha in alphas:
            scaled = (alpha * h0_cat).detach().requires_grad_(True)
            h_mols = _encode_atom_from_initial_emb(model.encoder, scaled, edges_cat, bonds_cat, assign_cat)
            logits = model.decode(h_mols, pair_tensor)[0, target_rel_idx]
            grad = torch.autograd.grad(logits, scaled)[0]
            grad_accum += grad.detach()

        ig_all = ((h0_cat * (grad_accum / float(steps))).sum(dim=-1)).cpu().numpy()
        ig_a_total += ig_all[:n_a]
        ig_b_total += ig_all[n_a:]

        with torch.no_grad():
            h_base = _encode_atom_from_initial_emb(model.encoder, h0_cat, edges_cat, bonds_cat, assign_cat)
            z_base = float(model.decode(h_base, pair_tensor)[0, target_rel_idx])
            for idx in range(n_a):
                h_mask = h0_cat.clone()
                h_mask[idx] = 0.0
                hm = _encode_atom_from_initial_emb(model.encoder, h_mask, edges_cat, bonds_cat, assign_cat)
                loo_a_total[idx] += z_base - float(model.decode(hm, pair_tensor)[0, target_rel_idx])
            for idx in range(n_b):
                h_mask = h0_cat.clone()
                h_mask[n_a + idx] = 0.0
                hm = _encode_atom_from_initial_emb(model.encoder, h_mask, edges_cat, bonds_cat, assign_cat)
                loo_b_total[idx] += z_base - float(model.decode(hm, pair_tensor)[0, target_rel_idx])

    k = float(max(len(models), 1))
    return dict(
        atom_scores_a=(ig_a_total / k).tolist(),
        atom_scores_b=(ig_b_total / k).tolist(),
        loo_delta_a=(loo_a_total / k).tolist(),
        loo_delta_b=(loo_b_total / k).tolist(),
        atoms_a=[a.GetSymbol() for a in mol_a.GetAtoms()],
        atoms_b=[a.GetSymbol() for a in mol_b.GetAtoms()],
    )


def render_molecule_attribution_svg(smiles: str, atom_scores, out_svg_path=None, width: int = 420, height: int = 280) -> str:
    """Render clean vector 2D molecular SVG highlighting positive pharmacophore atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'Invalid SMILES: {smiles}')
    rdDepictor.Compute2DCoords(mol)
    mol_draw = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True)

    scores = np.asarray(atom_scores, dtype=np.float64)
    pos = np.maximum(scores, 0.0)
    max_pos = float(pos.max()) if len(pos) else 0.0

    atom_colors = {}
    atom_radii = {}
    highlight_atoms = []
    if max_pos > 1e-12:
        norm = pos / max_pos
        for idx, val in enumerate(norm):
            if val >= 0.18:
                highlight_atoms.append(int(idx))
                r = 0.96
                g = float(0.84 - 0.50 * val)
                b = float(0.55 - 0.36 * val)
                atom_colors[int(idx)] = (r, g, b, 0.72)
                atom_radii[int(idx)] = float(0.28 + 0.24 * val)

    bond_colors = {}
    highlight_bonds = []
    hl_set = set(highlight_atoms)
    for bond in mol_draw.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in hl_set and v in hl_set:
            bidx = bond.GetIdx()
            highlight_bonds.append(int(bidx))
            val = 0.5 * (pos[u] + pos[v]) / max_pos
            bond_colors[int(bidx)] = (0.93, float(0.72 - 0.42 * val), float(0.42 - 0.25 * val), 0.55)

    drawer = rdMolDraw2D.MolDraw2DSVG(int(width), int(height))
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.8
    opts.padding = 0.08
    opts.addStereoAnnotation = False
    opts.useBWAtomPalette()
    drawer.DrawMolecule(
        mol_draw,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=highlight_bonds,
        highlightBondColors=bond_colors,
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()
    svg_text = drawer.GetDrawingText()
    if out_svg_path is not None:
        out = Path(out_svg_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg_text, encoding='utf-8')
    return svg_text


def extract_2hop_ra_mediators(
    snapshot,
    u_node_id: int,
    v_node_id: int,
    relations: list[dict],
    metadata_by_int: dict | None = None,
    top_k: int = 12,
) -> list[dict]:
    """Extract top 1/d(m) 2-hop mediating drugs m along u -> m -> v strictly from the cutoff snapshot."""
    metadata_by_int = metadata_by_int or {}
    node_ids = np.asarray(snapshot.node_ids, dtype=np.int64)
    pos_u = int(np.searchsorted(node_ids, int(u_node_id)))
    pos_v = int(np.searchsorted(node_ids, int(v_node_id)))
    if pos_u >= len(node_ids) or node_ids[pos_u] != int(u_node_id):
        return []
    if pos_v >= len(node_ids) or node_ids[pos_v] != int(v_node_id):
        return []

    ei = np.asarray(snapshot.edge_index, dtype=np.int64).reshape(2, -1)
    et = np.asarray(snapshot.edge_type, dtype=np.int64)
    rel_channels = semantic_relation_channels(relations)

    unique_edges = set(zip(ei[0].tolist(), ei[1].tolist()))
    deg = np.zeros(len(node_ids), dtype=np.int64)
    for src, dst in unique_edges:
        deg[src] += 1

    u_out = {}
    v_in = {}
    for src, dst, r in zip(ei[0].tolist(), ei[1].tolist(), et.tolist()):
        if src == pos_u:
            u_out.setdefault(dst, []).append(r)
        if dst == pos_v:
            v_in.setdefault(src, []).append(r)

    common_pos = set(u_out.keys()) & set(v_in.keys())
    mediators = []
    for m_pos in common_pos:
        if m_pos == pos_u or m_pos == pos_v:
            continue
        m_nid = int(node_ids[m_pos])
        m_deg = int(max(deg[m_pos], 1))
        r1_list = u_out[m_pos]
        r2_list = v_in[m_pos]
        c1 = sorted({SEMANTIC_CHANNELS[int(rel_channels[r])] for r in r1_list})
        c2 = sorted({SEMANTIC_CHANNELS[int(rel_channels[r])] for r in r2_list})
        rel1_codes = [f"{relations[r]['event_code']} ({relations[r]['orientation']})" for r in r1_list[:4]]
        rel2_codes = [f"{relations[r]['event_code']} ({relations[r]['orientation']})" for r in r2_list[:4]]
        info = metadata_by_int.get(m_nid, {})
        mediators.append(dict(
            mediator_node_id=m_nid,
            mediator_dbid=info.get('db_id', int_to_dbid(m_nid)),
            mediator_name=info.get('name', int_to_dbid(m_nid)),
            degree=m_deg,
            ra_weight=float(1.0 / m_deg),
            channels_u_to_m=c1,
            channels_m_to_v=c2,
            relations_u_to_m=rel1_codes,
            relations_m_to_v=rel2_codes,
        ))
    mediators.sort(key=lambda item: (-item['ra_weight'], item['mediator_dbid']))
    return mediators[:top_k]


def compute_semantic_motif_attribution(
    models,
    features: np.ndarray,
    target_indices: np.ndarray,
    n_relations: int = 172,
    device: str | torch.device = 'cpu',
    batch_size: int = 4096,
) -> dict:
    """Compute Input x Gradient signed and absolute attribution across the 1,502-dim niche vector."""
    schema = niche_feature_schema(n_relations)
    dim = schema['dimension']
    dev = torch.device(device)

    signed_sum = np.zeros(dim, dtype=np.float64)
    abs_sum = np.zeros(dim, dtype=np.float64)
    total_n = len(target_indices)
    if total_n == 0:
        raise ValueError('Empty target set for motif attribution')

    for s in range(0, total_n, batch_size):
        xb_np = features[s:s + batch_size]
        tb_np = target_indices[s:s + batch_size]
        xb = torch.as_tensor(xb_np, device=dev, dtype=torch.float32)
        tb = torch.as_tensor(tb_np, device=dev, dtype=torch.long)
        rows = torch.arange(len(tb), device=dev)

        grad_batch = torch.zeros_like(xb)
        for model in models:
            model.eval()
            x_req = xb.detach().requires_grad_(True)
            out = model.forward_obs(x_req) if hasattr(model, 'forward_obs') else model(x_req)
            logits = out[rows, tb].sum()
            g = torch.autograd.grad(logits, x_req)[0]
            grad_batch += g.detach()
        grad_batch /= float(max(len(models), 1))
        ixg = (xb * grad_batch).cpu().numpy()
        signed_sum += ixg.sum(axis=0)
        abs_sum += np.abs(ixg).sum(axis=0)

    signed_mean = signed_sum / float(total_n)
    abs_mean = abs_sum / float(total_n)
    c0, r0 = schema['count_motif_start'], schema['ra_motif_start']
    nc = schema['n_channels']
    w = schema['node_width']
    t0 = schema['topo_start']

    group_abs = dict(
        endpoint_a_1hop=float(abs_mean[:w].sum()),
        endpoint_b_1hop=float(abs_mean[w:2 * w].sum()),
        pair_topology_scalars=float(abs_mean[t0:c0].sum()),
        count_2hop_motifs=float(abs_mean[c0:r0].sum()),
        ra_2hop_motifs=float(abs_mean[r0:].sum()),
    )
    return dict(
        signed_mean=signed_mean,
        abs_mean=abs_mean,
        ra_matrix_signed=signed_mean[r0:].reshape(nc, nc),
        ra_matrix_abs=abs_mean[r0:].reshape(nc, nc),
        count_matrix_signed=signed_mean[c0:r0].reshape(nc, nc),
        count_matrix_abs=abs_mean[c0:r0].reshape(nc, nc),
        group_abs_attribution=group_abs,
    )


def build_virtual_query_niche_for_unseen_mol(snapshot, partner_dbids, unseen_dbid, relations, device='cpu'):
    """Construct exact cutoff 1,502-dim niche features for a strict zero-edge unseen molecule."""
    unseen_nid = dbid_to_int(unseen_dbid)
    partner_nids = [dbid_to_int(d) for d in partner_dbids]
    query_ids = np.array(sorted(set(partner_nids + [unseen_nid])), dtype=np.int64)
    pairs = []
    u_pos = int(np.searchsorted(query_ids, unseen_nid))
    for p_nid in partner_nids:
        p_pos = int(np.searchsorted(query_ids, p_nid))
        pairs.append([p_pos, u_pos])
        pairs.append([u_pos, p_pos])
    pairs_arr = np.asarray(pairs, dtype=np.int64)
    feats, meta = extract_pharmacological_niche_features(snapshot, query_ids, pairs_arr, relations, device=device)
    return query_ids, pairs_arr, feats, meta
