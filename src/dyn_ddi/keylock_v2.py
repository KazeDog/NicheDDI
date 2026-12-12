"""Orthogonal NicheDDI network, counterfactual cold-start masking, continuous PoE gating and conformal prediction.

All components strictly obey:
  1. Exact swap-equivariance under (u, v) <-> (v, u) with directional label involution.
  2. Cross-modal zero-Jacobian decoupling d z_niche / d h_u = d z_niche / d h_v = 0 when use_keylock=False.
  3. Strict temporal cutoff isolation on G_{<=t} with leave-self-out virtual analog retrieval.
  4. Validation-locked PoE calibration and regime-adaptive / Barber recency-weighted split conformal sets.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.special import softmax
import torch
from torch import nn

from .calibrated_fusion import (
    _fast_macro_ap,
    _fit_calibration_params,
    _nll_loss,
    apply_calibration,
    extract_regime_info,
    select_best_calibration_cv,
)
from .metrics import choose_threshold, supported_macro_ap
from .models import swap_permutation
from .pharmacological_niche import niche_feature_schema, semantic_relation_channels
from .virtual_analog import virtual_niche_schema


@torch.no_grad()
def extract_virtual_analog_features(
    snapshot,
    hist_fingerprints: np.ndarray,
    query_ids: np.ndarray,
    query_fingerprints: np.ndarray,
    pairs: np.ndarray,
    relations: list[dict],
    top_k: int = 8,
    min_tanimoto: float = 0.20,
    sim_temp: float = 0.08,
    device: str | torch.device = 'cpu',
) -> tuple[np.ndarray, dict]:
    """Compute leak-free leave-self-out virtual niche and virtual 2-hop RA features from 1,024-bit Morgan FPs."""
    node_ids = np.asarray(snapshot.node_ids, dtype=np.int64)
    query_ids = np.asarray(query_ids, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    vschema = virtual_niche_schema(20)
    side_w = vschema['side_width']
    m_start = vschema['motif_start']
    n_ch = vschema['n_channels']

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

    ch_totals = np.maximum(ch_counts.sum(1, keepdims=True), 1.0)
    act_ch_probs = torch.as_tensor(ch_counts / ch_totals, device=device, dtype=torch.float32)

    fp_act = torch.as_tensor(np.asarray(hist_fingerprints[active], dtype=np.float32), device=device)
    fp_qry = torch.as_tensor(np.asarray(query_fingerprints, dtype=np.float32), device=device)
    inter = fp_qry @ fp_act.T
    q_bits = fp_qry.sum(1, keepdim=True)
    a_bits = fp_act.sum(1, keepdim=True).T
    denom = (q_bits + a_bits - inter).clamp_min(1.0)
    tanimoto = inter / denom

    q_ids_t = torch.as_tensor(query_ids, device=device)[:, None]
    a_ids_t = torch.as_tensor(active_ids, device=device)[None, :]
    tanimoto = tanimoto.masked_fill(q_ids_t == a_ids_t, -1.0)

    k_eff = max(1, min(top_k, n_act))
    top_sims, top_idx = torch.topk(tanimoto, k=k_eff, dim=1)
    valid_sim = top_sims >= min_tanimoto
    s_max = top_sims[:, 0].clamp_min(0.0) * valid_sim[:, 0].float()

    logits_w = torch.where(valid_sim, top_sims / sim_temp, torch.full_like(top_sims, -1e9))
    weights = torch.softmax(logits_w, dim=1) * valid_sim.float()
    w_sum = weights.sum(1, keepdim=True).clamp_min(1e-8)
    weights = weights / w_sum * valid_sim.any(dim=1, keepdim=True).float()
    s_mean = (weights * top_sims.clamp_min(0.0)).sum(1)

    gathered_probs = act_ch_probs[top_idx]
    virt_1hop = s_max[:, None] * (weights[:, :, None] * gathered_probs).sum(1)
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
    w_qry.scatter_add_(1, top_idx, weights * s_max[:, None])

    u_q = torch.as_tensor(pairs[:, 0], device=device, dtype=torch.long)
    v_q = torch.as_tensor(pairs[:, 1], device=device, dtype=torch.long)
    u_a = torch.as_tensor(p_act[:, 0], device=device, dtype=torch.long)
    v_a = torch.as_tensor(p_act[:, 1], device=device, dtype=torch.long)
    u_has = u_a >= 0
    v_has = v_a >= 0
    u_a_safe = u_a.clamp_min(0)
    v_a_safe = v_a.clamp_min(0)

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
        top_k=int(top_k),
        min_tanimoto=float(min_tanimoto),
        mean_s_max=float(s_max.mean().item()),
        frac_with_analog=float((s_max > 0).float().mean().item()),
    )
    return out, meta


def apply_counterfactual_coldstart_mask(
    x_niche: torch.Tensor,
    n_relations: int,
    mask_prob: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastically zero out one endpoint's observed historical niche and 2-hop motifs during training."""
    if mask_prob <= 0.0 or len(x_niche) == 0:
        return x_niche
    bsz = len(x_niche)
    dev = x_niche.device
    schema = niche_feature_schema(n_relations)
    w = schema['node_width']
    t_start = schema['topo_start']
    c_start = schema['count_motif_start']

    u_rand = torch.rand(bsz, device=dev, generator=generator)
    do_mask = u_rand < mask_prob
    if not do_mask.any():
        return x_niche

    x_out = x_niche.clone()
    mask_u = do_mask & (u_rand < 0.5 * mask_prob)
    mask_v = do_mask & (~mask_u)

    if mask_u.any():
        deg_v = x_out[mask_u, w + 2 * n_relations]
        x_out[mask_u, :w] = 0.0
        x_out[mask_u, t_start:t_start + 5] = 0.0
        x_out[mask_u, t_start + 5] = deg_v
        x_out[mask_u, c_start:] = 0.0

    if mask_v.any():
        deg_u = x_out[mask_v, 2 * n_relations]
        x_out[mask_v, w:2 * w] = 0.0
        x_out[mask_v, t_start:t_start + 5] = 0.0
        x_out[mask_v, t_start + 5] = deg_u
        x_out[mask_v, c_start:] = 0.0

    return x_out


class CrossModalKeyLockNetwork(nn.Module):
    """Orthogonally decoupled Stage-1A Niche + Stage-1B Virtual-Bridge (+ optional zero-degree Key-Lock) network.

    In pure orthogonal NicheDDI mode (``use_keylock=False, use_virtual=True``):
      z_niche(x_niche, x_virt) = z_obs(x_niche) + z_virt(x_niche, x_virt),
    guaranteeing exact first-order cross-modal Jacobian decoupling
    ``d z_niche / d h_u == 0`` and ``d z_niche / d h_v == 0`` across all regimes.
    """

    def __init__(
        self,
        labels: list[dict],
        n_relations: int = 172,
        chem_dim: int = 64,
        hidden: int = 192,
        virt_hidden: int = 128,
        kl_rank: int = 64,
        dropout: float = 0.2,
        key_dropout: float = 0.40,
        key_noise: float = 0.15,
        use_keylock: bool = False,
        use_virtual: bool = True,
        arch: str = 'cross_modal_keylock_v2',
    ):
        super().__init__()
        schema = niche_feature_schema(n_relations)
        vschema = virtual_niche_schema(20)
        self.n_relations = n_relations
        self.node_w = schema['node_width']
        self.niche_dim = schema['dimension']
        self.v_side_w = vschema['side_width']
        self.virt_dim = vschema['dimension']
        self.chem_dim = chem_dim
        self.key_noise = float(key_noise)
        self.use_keylock = bool(use_keylock)
        self.use_virtual = bool(use_virtual)

        self.config = dict(
            arch=arch,
            labels=labels,
            n_relations=n_relations,
            chem_dim=chem_dim,
            hidden=hidden,
            virt_hidden=virt_hidden,
            kl_rank=kl_rank,
            dropout=dropout,
            key_dropout=key_dropout,
            key_noise=self.key_noise,
            use_keylock=self.use_keylock,
            use_virtual=self.use_virtual,
        )
        self.register_buffer('swap', torch.tensor(swap_permutation(labels), dtype=torch.long))
        self.register_buffer('niche_swap', torch.tensor(schema['swap'], dtype=torch.long))
        self.register_buffer('virt_swap', torch.tensor(vschema['swap'], dtype=torch.long))

        # Stage 1A: Observed Pharmacological Niche & 1/d(m) 2-Hop Motif Residual Trunk (1,502 -> 192)
        self.obs_fc1 = nn.Linear(self.niche_dim, hidden)
        self.obs_ln1 = nn.LayerNorm(hidden)
        self.obs_fc2 = nn.Linear(hidden, hidden)
        self.obs_ln2 = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, len(labels))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Stage 1B: Desalted Analog Virtual Niche & Virtual 2-Hop RA Residual Adapter (448 -> 128)
        self.virt_fc1 = nn.Linear(self.virt_dim + 4, virt_hidden)
        self.virt_ln1 = nn.LayerNorm(virt_hidden)
        self.virt_fc2 = nn.Linear(virt_hidden, virt_hidden)
        self.virt_ln2 = nn.LayerNorm(virt_hidden)
        self.virt_head = nn.Linear(virt_hidden, len(labels))
        nn.init.zeros_(self.virt_head.weight)
        nn.init.zeros_(self.virt_head.bias)

        # Optional zero-degree bipartite Key-Lock parameters (retained for exact state_dict compatibility)
        self.key_norm = nn.LayerNorm(chem_dim)
        self.key_drop = nn.Dropout(key_dropout)
        self.key_proj = nn.Linear(chem_dim, kl_rank)
        self.partner_lock_proj = nn.Sequential(
            nn.Linear(self.node_w + self.v_side_w, kl_rank, bias=False),
            nn.LayerNorm(kl_rank),
            nn.GELU(),
        )
        v_motif_w = self.virt_dim - 2 * self.v_side_w
        self.cold_ctx_proj = nn.Sequential(
            nn.Linear(self.v_side_w + self.node_w + v_motif_w, kl_rank, bias=False),
            nn.LayerNorm(kl_rank),
            nn.GELU(),
        )
        self.kl_mlp = nn.Sequential(
            nn.Linear(2 * kl_rank, kl_rank, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.kl_head = nn.Linear(kl_rank, len(labels), bias=False)
        nn.init.zeros_(self.kl_head.weight)

    @property
    def output_layer(self):
        return self.head

    def obs_parameters(self):
        for m in (self.obs_fc1, self.obs_ln1, self.obs_fc2, self.obs_ln2, self.head):
            yield from m.parameters()

    def virt_parameters(self):
        for m in (self.virt_fc1, self.virt_ln1, self.virt_fc2, self.virt_ln2, self.virt_head):
            yield from m.parameters()

    def cold_kl_parameters(self):
        for m in (self.key_norm, self.key_proj, self.partner_lock_proj, self.cold_ctx_proj, self.kl_mlp, self.kl_head):
            yield from m.parameters()

    def _encode_obs_single(self, x_niche: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.obs_ln1(self.obs_fc1(x_niche))))
        h = h + self.drop(self.act(self.obs_ln2(self.obs_fc2(h))))
        return self.head(h)

    def forward_obs(self, x_niche: torch.Tensor) -> torch.Tensor:
        a = self._encode_obs_single(x_niche)
        b = self._encode_obs_single(x_niche[:, self.niche_swap])[:, self.swap]
        return 0.5 * (a + b)

    def _encode_virt_single(self, x_niche: torch.Tensor, x_virt: torch.Tensor) -> torch.Tensor:
        w = self.node_w
        deg_u = x_niche[:, 2 * self.n_relations:2 * self.n_relations + 1]
        hist_u = x_niche[:, 2 * self.n_relations + 3:2 * self.n_relations + 4]
        deg_v = x_niche[:, w + 2 * self.n_relations:w + 2 * self.n_relations + 1]
        hist_v = x_niche[:, w + 2 * self.n_relations + 3:w + 2 * self.n_relations + 4]
        inp = torch.cat([x_virt, deg_u, hist_u, deg_v, hist_v], dim=-1)
        h = self.drop(self.act(self.virt_ln1(self.virt_fc1(inp))))
        h = h + self.drop(self.act(self.virt_ln2(self.virt_fc2(h))))
        return self.virt_head(h)

    def forward_virt_residual(self, x_niche: torch.Tensor, x_virt: torch.Tensor) -> torch.Tensor:
        if not self.use_virtual:
            return torch.zeros((len(x_niche), len(self.swap)), device=x_niche.device, dtype=x_niche.dtype)
        a = self._encode_virt_single(x_niche, x_virt)
        b = self._encode_virt_single(
            x_niche[:, self.niche_swap], x_virt[:, self.virt_swap],
        )[:, self.swap]
        return 0.5 * (a + b)

    def forward_topo(self, x_niche: torch.Tensor, x_virt: torch.Tensor) -> torch.Tensor:
        return self.forward_obs(x_niche) + self.forward_virt_residual(x_niche, x_virt)

    def _encode_cold_one_way(
        self,
        h_cold: torch.Tensor,
        x_cold_node: torch.Tensor,
        v_cold_side: torch.Tensor,
        x_part_node: torch.Tensor,
        v_part_side: torch.Tensor,
        v_motifs: torch.Tensor,
    ) -> torch.Tensor:
        deg_cold = x_cold_node[:, 2 * self.n_relations:2 * self.n_relations + 1]
        is_cold = (deg_cold <= 0.0).float()
        if not bool((is_cold > 0.0).any()):
            return torch.zeros((len(h_cold), len(self.swap)), device=h_cold.device, dtype=h_cold.dtype)

        hk = self.key_norm(h_cold)
        if self.training and self.key_noise > 0.0:
            hk = hk + self.key_noise * torch.randn_like(hk)
        k_vec = torch.tanh(self.key_proj(self.key_drop(hk)))

        vw = v_part_side if self.use_virtual else torch.zeros_like(v_part_side)
        vc = v_cold_side if self.use_virtual else torch.zeros_like(v_cold_side)
        vm = v_motifs if self.use_virtual else torch.zeros_like(v_motifs)

        deg_part = x_part_node[:, 2 * self.n_relations:2 * self.n_relations + 1]
        has_part_signal = ((deg_part > 0.0) | (vw[:, -2:-1] > 0.0)).float()

        l_part = self.partner_lock_proj(torch.cat([x_part_node, vw], dim=-1))
        kl_coupled = has_part_signal * (k_vec * l_part)
        ctx = has_part_signal * self.cold_ctx_proj(torch.cat([vc, x_part_node, vm], dim=-1))
        delta = self.kl_head(self.kl_mlp(torch.cat([kl_coupled, ctx], dim=-1)))
        return is_cold * has_part_signal * delta

    def forward_cold_kl(
        self,
        h_u: torch.Tensor,
        h_v: torch.Tensor,
        x_niche: torch.Tensor,
        x_virt: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_keylock:
            return torch.zeros((len(x_niche), len(self.swap)), device=x_niche.device, dtype=x_niche.dtype)
        w = self.node_w
        vw = self.v_side_w
        v_swapped = x_virt[:, self.virt_swap]
        d_uv = self._encode_cold_one_way(
            h_u, x_niche[:, :w], x_virt[:, :vw],
            x_niche[:, w:2 * w], x_virt[:, vw:2 * vw], x_virt[:, 2 * vw:],
        )
        d_vu = self._encode_cold_one_way(
            h_v, x_niche[:, w:2 * w], x_virt[:, vw:2 * vw],
            x_niche[:, :w], x_virt[:, :vw], v_swapped[:, 2 * vw:],
        )[:, self.swap]
        return 0.5 * (d_uv + d_vu)

    def forward(
        self,
        h_u: torch.Tensor | None,
        h_v: torch.Tensor | None,
        x_niche: torch.Tensor,
        x_virt: torch.Tensor,
    ) -> torch.Tensor:
        z_topo = self.forward_topo(x_niche, x_virt)
        if not self.use_keylock or h_u is None or h_v is None:
            return z_topo
        return z_topo + self.forward_cold_kl(h_u, h_v, x_niche, x_virt)


def extract_continuous_evidence_descriptors(
    x_niche: np.ndarray,
    x_virt: np.ndarray,
    n_relations: int = 172,
) -> np.ndarray:
    """Extract 8-dim swap-invariant observable topological evidence vector psi(u, v)."""
    schema = niche_feature_schema(n_relations)
    vschema = virtual_niche_schema(20)
    w = schema['node_width']
    t_s = schema['topo_start']
    vw = vschema['side_width']

    deg_u = x_niche[:, 2 * n_relations]
    deg_v = x_niche[:, w + 2 * n_relations]
    ent_u = x_niche[:, 2 * n_relations + 2]
    ent_v = x_niche[:, w + 2 * n_relations + 2]
    hist_u = x_niche[:, 2 * n_relations + 3] > 0.5
    hist_v = x_niche[:, w + 2 * n_relations + 3] > 0.5

    min_deg = np.minimum(deg_u, deg_v)
    max_deg = np.maximum(deg_u, deg_v)
    has_min_deg = (min_deg > 0.0).astype(np.float64)
    both_hist = (hist_u & hist_v).astype(np.float64)
    ra_2hop = x_niche[:, t_s + 2].astype(np.float64)
    has_2hop = (x_niche[:, t_s] > 0.0).astype(np.float64)
    mean_ent = 0.5 * (ent_u + ent_v).astype(np.float64)

    s_max_u = x_virt[:, vw - 2].astype(np.float64)
    s_max_v = x_virt[:, 2 * vw - 2].astype(np.float64)
    analog_conf = np.maximum(s_max_u, s_max_v)

    return np.column_stack([
        np.ones(len(x_niche), dtype=np.float64),
        both_hist,
        has_min_deg,
        has_2hop,
        min_deg.astype(np.float64),
        max_deg.astype(np.float64),
        ra_2hop,
        analog_conf * (1.0 - has_min_deg) + mean_ent * has_min_deg,
    ])


def fit_continuous_evidence_calibration(
    z_chem: np.ndarray,
    z_niche: np.ndarray,
    y: np.ndarray,
    x_niche: np.ndarray,
    x_virt: np.ndarray,
    train_counts: np.ndarray,
    prior: np.ndarray,
    n_relations: int = 172,
    l2_reg: float = 0.05,
) -> dict:
    """Fit regime-anchored continuous evidence-density gate gamma(psi) + PoE calibration."""
    info = extract_regime_info(x_niche, n_relations=n_relations)
    regimes = info['regimes_4']
    base = _fit_calibration_params(
        z_chem, z_niche, y, train_counts, regimes, 4, prior, 'r4_hybrid_poe',
    )
    target_idx = y.argmax(axis=1)
    log_prior = np.asarray(base['log_prior'], dtype=np.float64)
    psi = extract_continuous_evidence_descriptors(x_niche, x_virt, n_relations=n_relations)
    psi_cont = psi[:, 4:].copy()
    c_mean = psi_cont.mean(axis=0)
    c_std = np.maximum(psi_cont.std(axis=0), 1e-3)
    psi_z = (psi_cont - c_mean[None, :]) / c_std[None, :]

    p_chem = softmax(z_chem / base['t_chem'], axis=-1)
    p_niche = np.empty_like(p_chem)
    base_logit_alpha = np.empty(len(z_chem), dtype=np.float64)
    lam_vec = np.empty((len(z_chem), 1), dtype=np.float64)
    gamma_vec = np.empty((len(z_chem), 1), dtype=np.float64)
    t_poe_vec = np.empty((len(z_chem), 1), dtype=np.float64)

    for r in range(4):
        m = regimes == r
        if m.any():
            p_niche[m] = softmax(z_niche[m] / base['t_niche'][r], axis=-1)
            a_r = float(np.clip(base['alphas'][r], 0.02, 0.98))
            base_logit_alpha[m] = np.log(a_r / (1.0 - a_r))
            lam_vec[m, 0] = base['lams'][r]
            gamma_vec[m, 0] = base['gammas'][r]
            t_poe_vec[m, 0] = max(base['t_poe'][r], 1e-3)

    eps = 1e-4
    exp_prior = np.exp(log_prior)[None, :]
    log_c = np.log((1.0 - eps) * p_chem + eps * exp_prior)
    log_n = np.log((1.0 - eps) * p_niche + eps * exp_prior)
    rows = np.arange(len(target_idx))
    ap_mask = (np.asarray(train_counts) >= 5) & (y.sum(axis=0) >= 5)
    has_ap = bool(ap_mask.any())
    y_ap = y[:, ap_mask] if has_ap else None

    p_diff_y = p_niche[rows, target_idx] - p_chem[rows, target_idx]
    p_chem_y = p_chem[rows, target_idx]
    lam_1d = lam_vec.ravel()
    poe_base = (log_c - gamma_vec * log_prior[None, :]) / t_poe_vec
    delta_mat = (log_n - log_c) / t_poe_vec
    delta_y = delta_mat[rows, target_idx]
    n_inv = 1.0 / max(len(target_idx), 1)

    w0 = np.zeros(psi_z.shape[1], dtype=np.float64)

    def nll_obj_and_grad(w_d):
        raw_z = base_logit_alpha + psi_z @ w_d
        in_bounds = (raw_z > -6.0) & (raw_z < 6.0)
        logit_a = np.clip(raw_z, -6.0, 6.0)
        alpha_1d = 1.0 / (1.0 + np.exp(-logit_a))
        alpha = alpha_1d[:, None]

        p_lin_y = p_chem_y + alpha_1d * p_diff_y
        poe_logits = poe_base + alpha * delta_mat
        p_poe = softmax(poe_logits, axis=-1)
        p_poe_y = p_poe[rows, target_idx]

        p_mix_y = (1.0 - lam_1d) * p_lin_y + lam_1d * p_poe_y
        p_safe = np.clip(p_mix_y, 1e-12, 1.0)
        nll = float(-np.log(p_safe).mean() + 0.5 * l2_reg * np.sum(w_d ** 2))

        exp_delta = (p_poe * delta_mat).sum(axis=1)
        dp_poe_da = p_poe_y * (delta_y - exp_delta)
        dp_mix_da = (1.0 - lam_1d) * p_diff_y + lam_1d * dp_poe_da
        dl_da = np.where(p_mix_y > 1e-12, -dp_mix_da / p_safe, 0.0)
        da_dz = np.where(in_bounds, alpha_1d * (1.0 - alpha_1d), 0.0)
        grad = (psi_z.T @ (dl_da * da_dz)) * n_inv + l2_reg * w_d
        return nll, grad

    res = minimize(nll_obj_and_grad, w0, method='BFGS', jac=True, options={'maxiter': 25, 'gtol': 1e-4})
    cand_w = res.x
    best_s = 0.0
    best_comp = -np.inf
    for s_scale in (0.0, 0.25, 0.5, 0.75, 1.0):
        w_try = s_scale * cand_w
        logit_a = np.clip(base_logit_alpha + psi_z @ w_try, -6.0, 6.0)
        alpha = (1.0 / (1.0 + np.exp(-logit_a)))[:, None]
        p_lin = (1.0 - alpha) * p_chem + alpha * p_niche
        poe_logits = ((1.0 - alpha) * log_c + alpha * log_n - gamma_vec * log_prior[None, :]) / t_poe_vec
        p_poe = softmax(poe_logits, axis=-1)
        p_mix = (1.0 - lam_vec) * p_lin + lam_vec * p_poe
        ap_val = _fast_macro_ap(y_ap, p_mix[:, ap_mask]) if has_ap else 0.0
        nll_val = -np.log(np.clip(p_mix[rows, target_idx], 1e-12, 1.0)).mean()
        comp = float(ap_val - 0.005 * nll_val)
        if comp > best_comp + 1e-9:
            best_comp = comp
            best_s = s_scale
    w_final = best_s * cand_w

    params = dict(
        family='continuous_evidence_poe',
        n_regimes=4,
        t_chem=float(base['t_chem']),
        t_niche=[float(v) for v in base['t_niche']],
        t_poe=[float(v) for v in base['t_poe']],
        alphas=[float(v) for v in base['alphas']],
        lams=[float(v) for v in base['lams']],
        gammas=[float(v) for v in base['gammas']],
        psi_mean=c_mean.tolist(),
        psi_std=c_std.tolist(),
        w_delta=w_final.tolist(),
        log_prior=log_prior.tolist(),
        global_threshold=0.25,
        regime_thresholds=[0.25] * 4,
    )
    probs_val = apply_v2_calibration(params, z_chem, z_niche, x_niche, x_virt, n_relations=n_relations)['probabilities']
    g_tau, _ = choose_threshold(y, probs_val)
    r_taus = []
    for r in range(4):
        m = regimes == r
        cnt = int(m.sum())
        if cnt >= 40:
            tr, _ = choose_threshold(y[m], probs_val[m])
            sh = cnt / (cnt + 120.0)
            r_taus.append(float(round(sh * tr + (1.0 - sh) * g_tau, 4)))
        else:
            r_taus.append(float(g_tau))
    params['global_threshold'] = float(g_tau)
    params['regime_thresholds'] = r_taus
    return params


def apply_v2_calibration(
    params: dict,
    z_chem: np.ndarray,
    z_niche: np.ndarray,
    x_niche: np.ndarray,
    x_virt: np.ndarray,
    n_relations: int = 172,
) -> dict:
    """Apply continuous_evidence_poe or discrete r3/r4 Product-of-Experts calibration."""
    if params['family'] != 'continuous_evidence_poe':
        out = apply_calibration(params, z_chem, z_niche, x_niche, n_relations=n_relations)
        reg = out['regimes']
        out['alphas'] = np.asarray(params['alphas'], dtype=np.float32)[reg]
        out['regimes_4'] = extract_regime_info(x_niche, n_relations=n_relations)['regimes_4']
        return out

    z_chem = np.asarray(z_chem, dtype=np.float64)
    z_niche = np.asarray(z_niche, dtype=np.float64)
    info = extract_regime_info(x_niche, n_relations=n_relations)
    regimes = info['regimes_4']
    psi = extract_continuous_evidence_descriptors(x_niche, x_virt, n_relations=n_relations)
    c_mean = np.asarray(params['psi_mean'], dtype=np.float64)
    c_std = np.asarray(params['psi_std'], dtype=np.float64)
    w_d = np.asarray(params['w_delta'], dtype=np.float64)
    psi_z = (psi[:, 4:] - c_mean[None, :]) / np.maximum(c_std[None, :], 1e-3)

    p_chem = softmax(z_chem / params['t_chem'], axis=-1)
    p_niche = np.empty_like(p_chem)
    base_logit_a = np.empty(len(z_chem), dtype=np.float64)
    lam_vec = np.empty((len(z_chem), 1), dtype=np.float64)
    gamma_vec = np.empty((len(z_chem), 1), dtype=np.float64)
    t_poe_vec = np.empty((len(z_chem), 1), dtype=np.float64)
    regime_taus = np.empty(len(z_chem), dtype=np.float64)

    for r in range(4):
        m = regimes == r
        if m.any():
            p_niche[m] = softmax(z_niche[m] / params['t_niche'][r], axis=-1)
            a_r = float(np.clip(params['alphas'][r], 0.02, 0.98))
            base_logit_a[m] = np.log(a_r / (1.0 - a_r))
            lam_vec[m, 0] = params['lams'][r]
            gamma_vec[m, 0] = params['gammas'][r]
            t_poe_vec[m, 0] = max(params['t_poe'][r], 1e-3)
            regime_taus[m] = params['regime_thresholds'][r]

    alpha = (1.0 / (1.0 + np.exp(-np.clip(base_logit_a + psi_z @ w_d, -6.0, 6.0))))[:, None]
    log_prior = np.asarray(params['log_prior'], dtype=np.float64)
    eps = 1e-4
    exp_prior = np.exp(log_prior)[None, :]
    log_c = np.log((1.0 - eps) * p_chem + eps * exp_prior)
    log_n = np.log((1.0 - eps) * p_niche + eps * exp_prior)

    p_lin = (1.0 - alpha) * p_chem + alpha * p_niche
    poe_logits = ((1.0 - alpha) * log_c + alpha * log_n - gamma_vec * log_prior[None, :]) / t_poe_vec
    p_poe = softmax(poe_logits, axis=-1)
    probs = ((1.0 - lam_vec) * p_lin + lam_vec * p_poe).astype(np.float32)

    return dict(
        probabilities=probs,
        alphas=alpha.ravel().astype(np.float32),
        regimes=regimes,
        regimes_4=regimes,
        global_threshold=float(params['global_threshold']),
        pair_thresholds=regime_taus.astype(np.float32),
        pred_global=(probs >= params['global_threshold']),
        pred_regime=(probs >= regime_taus[:, None]),
    )


def select_best_v2_calibration_cv(
    z_chem: np.ndarray,
    z_niche: np.ndarray,
    y: np.ndarray,
    x_niche: np.ndarray,
    x_virt: np.ndarray,
    train_counts: np.ndarray,
    prior: np.ndarray,
    n_relations: int = 172,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """5-fold out-of-fold validation CV comparing discrete PoE families against continuous evidence gating."""
    base_cv = select_best_calibration_cv(
        z_chem, z_niche, y, x_niche, train_counts, prior,
        n_relations=n_relations, n_folds=n_folds, seed=seed,
    )
    info = extract_regime_info(x_niche, n_relations=n_relations)
    n = len(y)
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(n, dtype=np.int64)
    for r in range(4):
        idx = np.flatnonzero(info['regimes_4'] == r)
        rng.shuffle(idx)
        for pos, row in enumerate(idx):
            fold_ids[row] = pos % n_folds

    oof_probs = np.empty((n, y.shape[1]), dtype=np.float32)
    oof_pred_g = np.empty_like(y, dtype=bool)
    oof_pred_r = np.empty_like(y, dtype=bool)
    for fold in range(n_folds):
        tr = fold_ids != fold
        te = fold_ids == fold
        fit_c = fit_continuous_evidence_calibration(
            z_chem[tr], z_niche[tr], y[tr], x_niche[tr], x_virt[tr],
            train_counts, prior, n_relations=n_relations,
        )
        out_c = apply_v2_calibration(fit_c, z_chem[te], z_niche[te], x_niche[te], x_virt[te], n_relations=n_relations)
        oof_probs[te] = out_c['probabilities']
        oof_pred_g[te] = out_c['pred_global']
        oof_pred_r[te] = out_c['pred_regime']

    target_idx = y.argmax(axis=1)
    ap_val = supported_macro_ap(y, oof_probs, train_counts)
    ap = float(ap_val if ap_val is not None else 0.0)
    nll = _nll_loss(oof_probs, target_idx)
    truth = y > 0
    f1_g = float(2 * (oof_pred_g & truth).sum() / max(oof_pred_g.sum() + truth.sum(), 1))
    f1_r = float(2 * (oof_pred_r & truth).sum() / max(oof_pred_r.sum() + truth.sum(), 1))
    s1_m = info['regimes_4'] == 0
    s1_f1_r = float(2 * (oof_pred_r[s1_m] & truth[s1_m]).sum() / max(oof_pred_r[s1_m].sum() + truth[s1_m].sum(), 1)) if s1_m.any() else 0.0

    cont_row = dict(
        family='continuous_evidence_poe',
        n_regimes=4,
        oof_macro_ap=ap,
        oof_nll=float(nll),
        oof_micro_f1_global=f1_g,
        oof_micro_f1_regime=f1_r,
        oof_r0a_s1_f1_regime=s1_f1_r,
        oof_abstention_regime=float((oof_pred_r.sum(1) == 0).mean()),
        composite_score=float(ap + 0.25 * f1_r - 0.005 * nll),
    )
    all_summary = list(base_cv['cv_summary']) + [cont_row]
    base_uncal_ap = next(r['oof_macro_ap'] for r in base_cv['cv_summary'] if r['family'] == 'uncalibrated_50_50')
    eligible = [r for r in all_summary if r['oof_macro_ap'] >= base_uncal_ap - 5e-4]
    winner = max(eligible or all_summary, key=lambda r: r['composite_score'])

    if winner['family'] == 'continuous_evidence_poe':
        locked = fit_continuous_evidence_calibration(
            z_chem, z_niche, y, x_niche, x_virt, train_counts, prior, n_relations=n_relations,
        )
    else:
        locked = base_cv['locked_params']
    return dict(
        selected_family=winner['family'],
        locked_params=locked,
        cv_summary=all_summary,
    )


def fit_regime_split_conformal(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    regimes_cal: np.ndarray,
    alphas: tuple[float, ...] = (0.10, 0.05),
) -> dict:
    """Fit finite-sample split conformal prediction quantiles per observable regime (R0a, R0b, R1, R2)."""
    target_idx = y_cal.argmax(axis=1)
    true_p = probs_cal[np.arange(len(target_idx)), target_idx]
    scores = 1.0 - true_p

    out = {}
    for alpha in alphas:
        n_all = len(scores)
        q_level_all = min(np.ceil((n_all + 1) * (1.0 - alpha)) / max(n_all, 1), 1.0)
        q_global = float(np.quantile(scores, q_level_all, method='higher'))
        q_regimes = []
        for r in range(4):
            m = regimes_cal == r
            nr = int(m.sum())
            if nr >= 30:
                ql = min(np.ceil((nr + 1) * (1.0 - alpha)) / nr, 1.0)
                qr = float(np.quantile(scores[m], ql, method='higher'))
            else:
                qr = q_global
            q_regimes.append(qr)
        out[f'alpha_{alpha:.2f}'] = dict(
            alpha=float(alpha),
            target_coverage=float(1.0 - alpha),
            global_q=q_global,
            regime_q=q_regimes,
        )
    return out


def weighted_quantile_barber(
    scores_by_window: list[np.ndarray],
    weights_by_window: list[float],
    alpha: float = 0.10,
) -> float:
    """Barber et al. (Ann. Stat. 2023) non-exchangeable recency-weighted split conformal quantile."""
    all_s = []
    all_w = []
    for s_arr, w_val in zip(scores_by_window, weights_by_window):
        if len(s_arr) == 0:
            continue
        all_s.append(np.asarray(s_arr, dtype=np.float64))
        all_w.append(np.full(len(s_arr), float(w_val), dtype=np.float64))
    if not all_s:
        return 1.0
    s_cat = np.concatenate(all_s)
    w_cat = np.concatenate(all_w)
    w_inf = float(np.max(w_cat))
    tot_w = float(np.sum(w_cat)) + w_inf
    ord_idx = np.argsort(s_cat)
    s_ord = s_cat[ord_idx]
    w_ord = w_cat[ord_idx]
    cum_w = np.cumsum(w_ord) / tot_w
    pos = int(np.searchsorted(cum_w, 1.0 - alpha, side='left'))
    return 1.0 if pos >= len(s_ord) else float(s_ord[pos])


def update_barber_conformal_quantiles(
    probs_windows: list[np.ndarray],
    y_windows: list[np.ndarray],
    regimes_windows: list[np.ndarray],
    recency_decay: float = 0.85,
    alphas: tuple[float, ...] = (0.10, 0.05),
) -> dict:
    """Sub-50-ms causal zero-retraining annual quantile refresh across chronological calibration windows."""
    n_win = len(probs_windows)
    weights = [float(recency_decay ** (n_win - 1 - idx)) for idx in range(n_win)]
    scores_win = []
    for p_w, y_w in zip(probs_windows, y_windows):
        t_idx = y_w.argmax(axis=1)
        scores_win.append(1.0 - p_w[np.arange(len(t_idx)), t_idx])

    out = {}
    for alpha in alphas:
        q_global = weighted_quantile_barber(scores_win, weights, alpha=alpha)
        q_regimes = []
        for r in range(4):
            r_scores = [sw[rw == r] for sw, rw in zip(scores_win, regimes_windows)]
            total_r = sum(len(s) for s in r_scores)
            qr = weighted_quantile_barber(r_scores, weights, alpha=alpha) if total_r >= 30 else q_global
            q_regimes.append(qr)
        out[f'alpha_{alpha:.2f}'] = dict(
            alpha=float(alpha),
            target_coverage=float(1.0 - alpha),
            recency_decay=float(recency_decay),
            global_q=q_global,
            regime_q=q_regimes,
        )
    return out


def predict_conformal_sets(
    probs: np.ndarray,
    regimes_4: np.ndarray,
    conformal_lock: dict,
    alpha_key: str = 'alpha_0.10',
) -> np.ndarray:
    """Construct boolean prediction sets C_{1-alpha}(u, v) from locked regime quantiles."""
    cfg = conformal_lock[alpha_key]
    q_arr = np.asarray(cfg['regime_q'], dtype=np.float32)
    idx = np.minimum(np.asarray(regimes_4, dtype=np.int64), len(q_arr) - 1)
    min_prob = (1.0 - q_arr[idx])[:, None]
    pred_set = probs >= min_prob
    empty = pred_set.sum(axis=1) == 0
    if empty.any():
        pred_set[empty, probs[empty].argmax(axis=1)] = True
    return pred_set


def evaluate_conformal_sets(
    probs_test: np.ndarray,
    y_test: np.ndarray,
    regimes_test: np.ndarray,
    conformal_lock: dict,
    alpha_key: str = 'alpha_0.10',
) -> dict:
    """Evaluate empirical coverage and prediction set size |C_{1-alpha}(u, v)| on prospective pairs."""
    cfg = conformal_lock[alpha_key]
    pred_set = predict_conformal_sets(probs_test, regimes_test, conformal_lock, alpha_key=alpha_key)
    target_idx = y_test.argmax(axis=1)
    covered = pred_set[np.arange(len(target_idx)), target_idx]
    sizes = pred_set.sum(axis=1)
    return dict(
        target_coverage=float(cfg['target_coverage']),
        empirical_coverage=float(covered.mean()),
        mean_set_size=float(sizes.mean()),
        median_set_size=float(np.median(sizes)),
        iqr_set_size=[float(np.quantile(sizes, 0.25)), float(np.quantile(sizes, 0.75))],
        singleton_fraction=float((sizes == 1).mean()),
    )
