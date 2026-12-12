"""Topology-evidence-aware Product-of-Experts probability calibration and expert fusion.

Fits temperature scaling, regime-specific fusion weights (alpha_r, lambda_r,
gamma_r) and operating thresholds strictly on the chronological validation cohort
via out-of-fold cross-validation without accessing prospective test labels.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import average_precision_score

from .metrics import choose_threshold, supported_macro_ap

REGIME_NAMES_3 = (
    'R0_cold_or_isolated',
    'R1_dual_niche_disjoint',
    'R2_connected_2hop',
)

REGIME_NAMES_4 = (
    'R0a_strict_new',
    'R0b_old_isolated',
    'R1_dual_niche_disjoint',
    'R2_connected_2hop',
)


def extract_regime_info(features, n_relations: int = 172) -> dict:
    """Extract observable cutoff-graph topological regimes R0a, R0b, R1 and R2 (never uses labels)."""
    x = np.asarray(features)
    legacy_dim = 2 * (2 * n_relations + 2) + 103
    niche_dim = 2 * (2 * n_relations + 4) + 806
    if x.shape[1] == legacy_dim:
        width = 2 * n_relations + 2
        hist_offset = 2 * n_relations + 1
    elif x.shape[1] == niche_dim:
        width = 2 * n_relations + 4
        hist_offset = 2 * n_relations + 3
    else:
        raise ValueError(f'Unsupported feature width {x.shape[1]} for n_relations={n_relations}')

    deg_a_pos = x[:, 2 * n_relations] > 0.0
    deg_b_pos = x[:, width + 2 * n_relations] > 0.0
    min_deg_pos = deg_a_pos & deg_b_pos
    has_common = x[:, 2 * width] > 0.0
    both_hist = (x[:, hist_offset] > 0.5) & (x[:, width + hist_offset] > 0.5)

    regimes_3 = np.where(~min_deg_pos, 0, np.where(has_common, 2, 1)).astype(np.int64)
    regimes_4 = np.where(
        ~min_deg_pos,
        np.where(~both_hist, 0, 1),
        np.where(has_common, 3, 2),
    ).astype(np.int64)

    return dict(
        min_deg_pos=min_deg_pos,
        has_common=has_common,
        both_historical=both_hist,
        regimes_3=regimes_3,
        regimes_4=regimes_4,
    )


def fit_temperature(logits, target_idx, bounds=(-1.5, 2.0)) -> float:
    """Convex 1D temperature scaling minimizing multinomial cross-entropy NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    target_idx = np.asarray(target_idx, dtype=np.int64)
    if len(target_idx) == 0:
        return 1.0
    rows = np.arange(len(target_idx))

    def nll(log_t):
        scaled = logits / np.exp(log_t)
        lp = log_softmax(scaled, axis=-1)
        return float(-lp[rows, target_idx].mean())

    res = minimize_scalar(nll, bounds=bounds, method='bounded', options={'xatol': 1e-3})
    return float(np.exp(res.x))


def _nll_loss(probs, target_idx) -> float:
    rows = np.arange(len(target_idx))
    return float(-np.log(np.clip(probs[rows, target_idx], 1e-12, 1.0)).mean())


def _fast_macro_ap(y_sub, s_sub) -> float:
    """Exact vectorized column-wise Macro AP matching sklearn.metrics.average_precision_score."""
    if y_sub.shape[0] == 0 or y_sub.shape[1] == 0:
        return 0.0
    order = np.argsort(-s_sub, axis=0, kind='mergesort')
    s_sorted = np.take_along_axis(s_sub, order, axis=0)
    tie_cols = (np.diff(s_sorted, axis=0) == 0).any(axis=0) if len(y_sub) > 1 else np.zeros(y_sub.shape[1], dtype=bool)
    aps = np.empty(y_sub.shape[1], dtype=np.float64)
    clean_cols = ~tie_cols
    if clean_cols.any():
        y_clean = np.take_along_axis(y_sub[:, clean_cols], order[:, clean_cols], axis=0).astype(np.float64)
        tps = np.cumsum(y_clean, axis=0)
        denom = np.maximum(tps[-1], 1.0)
        ranks = np.arange(1, len(y_sub) + 1, dtype=np.float64)[:, None]
        aps[clean_cols] = (y_clean * tps / ranks).sum(axis=0) / denom
        aps[clean_cols & (y_sub.sum(axis=0) == 0)] = 0.0
    if tie_cols.any():
        aps[tie_cols] = np.atleast_1d(average_precision_score(y_sub[:, tie_cols], s_sub[:, tie_cols], average=None))
    return float(aps.mean())


def _combine_pair_probs(p_chem, p_niche, log_prior, alpha, lam=0.0, gamma=0.0, t_poe=1.0, eps=1e-4, p_poe=None):
    p_lin = (1.0 - alpha) * p_chem + alpha * p_niche
    if lam <= 0.0:
        return p_lin
    if p_poe is None:
        log_c = np.log((1.0 - eps) * p_chem + eps * np.exp(log_prior)[None, :])
        log_n = np.log((1.0 - eps) * p_niche + eps * np.exp(log_prior)[None, :])
        poe_logits = (1.0 - alpha) * log_c + alpha * log_n - gamma * log_prior[None, :]
        p_poe = softmax(poe_logits / max(float(t_poe), 1e-3), axis=-1)
    return (1.0 - lam) * p_lin + lam * p_poe


def _fit_calibration_params(z_chem, z_niche, y, train_counts, regimes, n_regimes, prior, family):
    """Fit calibration and fusion parameters on a single validation fold or cohort."""
    target_idx = y.argmax(axis=1)
    log_prior = np.log(np.clip(prior, 1e-6, 1.0))

    if family == 'uncalibrated_50_50':
        p = 0.5 * softmax(z_chem, axis=-1) + 0.5 * softmax(z_niche, axis=-1)
        tau, _ = choose_threshold(y, p)
        return dict(
            family=family,
            n_regimes=1,
            t_chem=1.0,
            t_niche=[1.0],
            t_poe=[1.0],
            alphas=[0.5],
            lams=[0.0],
            gammas=[0.0],
            global_threshold=float(tau),
            regime_thresholds=[float(tau)],
            log_prior=log_prior.tolist(),
        )

    t_chem = fit_temperature(z_chem, target_idx)
    t_niche_global = fit_temperature(z_niche, target_idx)
    t_niche = []
    for r in range(n_regimes):
        mask = regimes == r
        count = int(mask.sum())
        if count >= 20:
            t_raw = fit_temperature(z_niche[mask], target_idx[mask])
            shrink = count / (count + 150.0)
            t_r = float(np.exp(shrink * np.log(t_raw) + (1.0 - shrink) * np.log(t_niche_global)))
        else:
            t_r = t_niche_global
        t_niche.append(t_r)

    p_chem = softmax(z_chem / t_chem, axis=-1)
    p_niche = np.empty_like(p_chem)
    for r in range(n_regimes):
        mask = regimes == r
        if mask.any():
            p_niche[mask] = softmax(z_niche[mask] / t_niche[r], axis=-1)

    ap_mask = (np.asarray(train_counts) >= 5) & (y.sum(axis=0) >= 5)
    has_ap_mask = bool(ap_mask.any())

    alphas = [0.5] * n_regimes
    lams = [0.0] * n_regimes
    gammas = [0.0] * n_regimes
    t_poes = [1.0] * n_regimes

    if family.endswith('_linear'):
        alpha_grid = (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8)
        candidates = [(a, 0.0, 0.0) for a in alpha_grid]
    elif family.endswith('_hybrid_poe'):
        alpha_grid = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
        lam_grid = (0.0, 0.25, 0.5, 1.0)
        gamma_grid = (0.0, 0.15, 0.3)
        candidates = [
            (a, lam, g if lam > 0.0 else 0.0)
            for a in alpha_grid
            for lam in lam_grid
            for g in (gamma_grid if lam > 0.0 else (0.0,))
        ]
    else:
        raise ValueError(f'Unknown calibration family: {family}')

    eps = 1e-4
    exp_prior = np.exp(log_prior)[None, :]
    log_c_all = np.log((1.0 - eps) * p_chem + eps * exp_prior)
    log_n_all = np.log((1.0 - eps) * p_niche + eps * exp_prior)

    current_probs = 0.5 * (p_chem + p_niche)
    y_ap = y[:, ap_mask] if has_ap_mask else None
    trial_ap = current_probs[:, ap_mask].copy() if has_ap_mask else None
    poe_cache = {}

    for _pass in range(2):
        for r in range(n_regimes):
            mask = regimes == r
            count = int(mask.sum())
            if not count:
                continue
            best_obj = -np.inf
            best_cfg = (alphas[r], lams[r], gammas[r], t_poes[r])
            best_slice = current_probs[mask]
            shrink_poe = count / (count + 100.0)
            p_c_r = p_chem[mask]
            p_n_r = p_niche[mask]
            t_idx_r = target_idx[mask]
            for a, lam, g in candidates:
                t_poe_r = 1.0
                p_poe_r = None
                if lam > 0.0:
                    key = (r, a, g)
                    if key not in poe_cache:
                        raw_poe = (1.0 - a) * log_c_all[mask] + a * log_n_all[mask] - g * log_prior[None, :]
                        if count >= 20:
                            t_raw = fit_temperature(raw_poe, t_idx_r)
                            t_cached = float(np.exp(shrink_poe * np.log(t_raw)))
                        else:
                            t_cached = 1.0
                        poe_cache[key] = (t_cached, softmax(raw_poe / max(t_cached, 1e-3), axis=-1))
                    t_poe_r, p_poe_r = poe_cache[key]
                slice_p = _combine_pair_probs(
                    p_c_r, p_n_r, log_prior, a, lam, g, t_poe=t_poe_r, p_poe=p_poe_r,
                )
                if has_ap_mask:
                    trial_ap[mask] = slice_p[:, ap_mask]
                    ap = _fast_macro_ap(y_ap, trial_ap)
                else:
                    ap = 0.0
                nll = _nll_loss(slice_p, t_idx_r)
                obj = ap - 0.005 * nll
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_cfg = (float(a), float(lam), float(g), float(t_poe_r))
                    best_slice = slice_p
            alphas[r], lams[r], gammas[r], t_poes[r] = best_cfg
            current_probs[mask] = best_slice
            if has_ap_mask:
                trial_ap[mask] = best_slice[:, ap_mask]

    global_tau, _ = choose_threshold(y, current_probs)
    regime_taus = []
    for r in range(n_regimes):
        mask = regimes == r
        count = int(mask.sum())
        if count >= 40:
            tau_r, _ = choose_threshold(y[mask], current_probs[mask])
            shrink = count / (count + 120.0)
            tau_shrunk = float(round(shrink * tau_r + (1.0 - shrink) * global_tau, 4))
        else:
            tau_shrunk = float(global_tau)
        regime_taus.append(tau_shrunk)

    return dict(
        family=family,
        n_regimes=int(n_regimes),
        t_chem=float(t_chem),
        t_niche=[float(v) for v in t_niche],
        t_poe=[float(v) for v in t_poes],
        alphas=[float(v) for v in alphas],
        lams=[float(v) for v in lams],
        gammas=[float(v) for v in gammas],
        global_threshold=float(global_tau),
        regime_thresholds=[float(v) for v in regime_taus],
        log_prior=log_prior.tolist(),
    )


def apply_calibration(params: dict, z_chem, z_niche, features, n_relations: int = 172) -> dict:
    """Apply locked calibration parameters to chemical and niche logits."""
    z_chem = np.asarray(z_chem, dtype=np.float64)
    z_niche = np.asarray(z_niche, dtype=np.float64)
    info = extract_regime_info(features, n_relations=n_relations)
    n_regimes = params['n_regimes']
    if n_regimes == 1:
        regimes = np.zeros(len(z_chem), dtype=np.int64)
    elif n_regimes == 3:
        regimes = info['regimes_3']
    elif n_regimes == 4:
        regimes = info['regimes_4']
    else:
        raise ValueError(f'Unsupported n_regimes: {n_regimes}')

    p_chem = softmax(z_chem / params['t_chem'], axis=-1)
    log_prior = np.asarray(params['log_prior'], dtype=np.float64)
    probs = np.empty_like(p_chem)
    regime_taus = np.empty(len(z_chem), dtype=np.float64)
    t_poe_list = params.get('t_poe', [1.0] * n_regimes)

    for r in range(n_regimes):
        mask = regimes == r
        if not mask.any():
            continue
        p_niche_r = softmax(z_niche[mask] / params['t_niche'][r], axis=-1)
        probs[mask] = _combine_pair_probs(
            p_chem[mask],
            p_niche_r,
            log_prior,
            params['alphas'][r],
            params['lams'][r],
            params['gammas'][r],
            t_poe=t_poe_list[r],
        )
        regime_taus[mask] = params['regime_thresholds'][r]

    probs = probs.astype(np.float32)
    return dict(
        probabilities=probs,
        regimes=regimes,
        global_threshold=float(params['global_threshold']),
        pair_thresholds=regime_taus.astype(np.float32),
        pred_global=(probs >= params['global_threshold']),
        pred_regime=(probs >= regime_taus[:, None]),
    )


def select_best_calibration_cv(
    z_chem,
    z_niche,
    y,
    features,
    train_counts,
    prior,
    n_relations: int = 172,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Select calibration family via 5-fold out-of-fold CV strictly inside the validation cohort."""
    z_chem = np.asarray(z_chem, dtype=np.float64)
    z_niche = np.asarray(z_niche, dtype=np.float64)
    y = np.asarray(y)
    info = extract_regime_info(features, n_relations=n_relations)
    n = len(y)
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(n, dtype=np.int64)
    for r in range(4):
        idx = np.flatnonzero(info['regimes_4'] == r)
        rng.shuffle(idx)
        for pos, row in enumerate(idx):
            fold_ids[row] = pos % n_folds

    specs = [
        ('uncalibrated_50_50', 1, np.zeros(n, dtype=np.int64)),
        ('r3_linear', 3, info['regimes_3']),
        ('r4_linear', 4, info['regimes_4']),
        ('r3_hybrid_poe', 3, info['regimes_3']),
        ('r4_hybrid_poe', 4, info['regimes_4']),
    ]

    cv_summary = []
    target_idx = y.argmax(axis=1)
    reference_ap = 0.0

    for name, n_reg, reg_arr in specs:
        oof_probs = np.empty((n, y.shape[1]), dtype=np.float32)
        oof_pred_global = np.empty_like(y, dtype=bool)
        oof_pred_regime = np.empty_like(y, dtype=bool)
        for fold in range(n_folds):
            tr = fold_ids != fold
            te = fold_ids == fold
            fitted = _fit_calibration_params(
                z_chem[tr], z_niche[tr], y[tr], train_counts,
                reg_arr[tr], n_reg, prior, name,
            )
            out = apply_calibration(fitted, z_chem[te], z_niche[te], features[te], n_relations=n_relations)
            oof_probs[te] = out['probabilities']
            oof_pred_global[te] = out['pred_global']
            oof_pred_regime[te] = out['pred_regime']

        ap_val = supported_macro_ap(y, oof_probs, train_counts)
        ap = float(ap_val if ap_val is not None else 0.0)
        nll = _nll_loss(oof_probs, target_idx)
        truth = y > 0
        f1_global = float(2 * (oof_pred_global & truth).sum() / max(oof_pred_global.sum() + truth.sum(), 1))
        f1_regime = float(2 * (oof_pred_regime & truth).sum() / max(oof_pred_regime.sum() + truth.sum(), 1))
        s1_mask = info['regimes_4'] == 0
        s1_f1_global = float(
            2 * (oof_pred_global[s1_mask] & truth[s1_mask]).sum()
            / max(oof_pred_global[s1_mask].sum() + truth[s1_mask].sum(), 1)
        ) if s1_mask.any() else 0.0
        s1_f1_regime = float(
            2 * (oof_pred_regime[s1_mask] & truth[s1_mask]).sum()
            / max(oof_pred_regime[s1_mask].sum() + truth[s1_mask].sum(), 1)
        ) if s1_mask.any() else 0.0

        if name == 'uncalibrated_50_50':
            reference_ap = ap
        cv_summary.append(dict(
            family=name,
            n_regimes=n_reg,
            oof_macro_ap=ap,
            oof_nll=nll,
            oof_micro_f1_global=f1_global,
            oof_micro_f1_regime=f1_regime,
            oof_r0a_s1_f1_global=s1_f1_global,
            oof_r0a_s1_f1_regime=s1_f1_regime,
            oof_abstention_global=float((oof_pred_global.sum(1) == 0).mean()),
            oof_abstention_regime=float((oof_pred_regime.sum(1) == 0).mean()),
            composite_score=float(ap + 0.25 * f1_regime - 0.005 * nll),
        ))

    eligible = [row for row in cv_summary if row['oof_macro_ap'] >= reference_ap - 5e-4]
    winner = max(eligible or cv_summary, key=lambda r: r['composite_score'])
    win_spec = next(s for s in specs if s[0] == winner['family'])
    locked = _fit_calibration_params(
        z_chem, z_niche, y, train_counts,
        win_spec[2], win_spec[1], prior, winner['family'],
    )
    return dict(
        selected_family=winner['family'],
        locked_params=locked,
        cv_summary=cv_summary,
    )


def fit_temperature_only_cv(z_chem, y, train_counts) -> dict:
    """Fit global temperature scaling for a single standalone molecular encoder."""
    z_chem = np.asarray(z_chem, dtype=np.float64)
    y = np.asarray(y)
    target_idx = y.argmax(axis=1)
    t_global = fit_temperature(z_chem, target_idx)
    p_cal = softmax(z_chem / t_global, axis=-1)
    tau, f1 = choose_threshold(y, p_cal)
    ap_val = supported_macro_ap(y, p_cal, train_counts)
    return dict(
        temperature=float(t_global),
        threshold=float(tau),
        valid_ap=float(ap_val if ap_val is not None else 0.0),
        valid_f1=float(f1),
        valid_nll=float(_nll_loss(p_cal, target_idx)),
    )
