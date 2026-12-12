"""Prospective recorded-mechanism evaluation metrics and drug-cluster bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def supported_macro_ap(y, prob, train_counts, min_support: int = 5) -> float | None:
    mask = (np.asarray(train_counts) >= min_support) & (np.asarray(y).sum(axis=0) >= min_support)
    if not mask.any():
        return None
    return float(average_precision_score(y[:, mask], prob[:, mask], average='macro'))


def choose_threshold(y, prob) -> tuple[float, float]:
    """Select an operating threshold exclusively on the chronological validation cohort."""
    grid = np.arange(0.05, 0.951, 0.05)
    truth = np.asarray(y, dtype=bool)
    positives = int(np.count_nonzero(truth))
    scores = []
    for threshold in grid:
        pred = prob >= threshold
        denominator = positives + int(np.count_nonzero(pred))
        scores.append(2 * int(np.count_nonzero(pred & truth)) / denominator if denominator else 0.0)
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def evaluate(y, prob, threshold: float, train_counts) -> dict:
    if len(y) == 0:
        return {'samples': 0}
    pred = prob >= threshold
    support = y.sum(axis=0)
    supported = (np.asarray(train_counts) >= 5) & (support >= 5)
    observed = support > 0
    top = prob.argmax(axis=1)
    return {
        'samples': len(y),
        'positive_labels': int(y.sum()),
        'observed_labels': int(observed.sum()),
        'supported_macro_ap_classes': int(supported.sum()),
        'micro_ap': float(average_precision_score(y, prob, average='micro')),
        'macro_ap_supported': supported_macro_ap(y, prob, train_counts),
        'micro_f1': float(f1_score(y, pred, average='micro', zero_division=0)),
        'macro_f1_all_vocabulary': float(f1_score(y, pred, average='macro', zero_division=0)),
        'macro_f1_observed': float(f1_score(y[:, observed], pred[:, observed], average='macro', zero_division=0)),
        'top1_hit_rate': float(y[np.arange(len(y)), top].mean()),
        'exact_match': float(np.all(y == pred, axis=1).mean()),
        'predicted_labels_per_pair': float(pred.sum(axis=1).mean()),
    }


def new_drug_macro(y, prob, drug_ids, new_mask, threshold: float, seed: int = 2718) -> dict:
    """Equal-weight average over unseen cold-start drugs with 1,000-replicate drug-cluster bootstrap CI."""
    assert (new_mask.sum(axis=1) == 1).all()
    new_ids = drug_ids[new_mask]
    rows = []
    for k in np.unique(new_ids):
        take = new_ids == k
        rows.append({
            'drug_id': f'DB{int(k):05d}',
            'pairs': int(take.sum()),
            'micro_f1': float(f1_score(y[take], prob[take] >= threshold, average='micro', zero_division=0)),
            'top1_hit_rate': float(y[take][np.arange(take.sum()), prob[take].argmax(axis=1)].mean()),
        })
    if not rows:
        return {'unique_new_drugs': 0, 'per_drug': []}
    rng = np.random.default_rng(seed)
    values = np.array([r['micro_f1'] for r in rows])
    means = values[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
    return {
        'unique_new_drugs': len(rows),
        'mean_drug_micro_f1': float(values.mean()),
        'drug_bootstrap_95_percentile_ci': np.quantile(means, [0.025, 0.975]).tolist(),
        'bootstrap_replicates': 1000,
        'per_drug': rows,
    }
