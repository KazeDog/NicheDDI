"""Stage-1A directional pharmacological niche and 1/d(m) hub-penalized 2-hop motif features.

Maps 172 typed directed DDI relations deterministically into 20 collision-free
pharmacological channels (8 forward, 8 inverse and 4 symmetric clinical outcomes),
pairing endpoint log-counts and channel probabilities with hub-penalized
Resource-Allocation 2-hop transitivity tensors and swap-equivariant encoders.
"""
from __future__ import annotations

import hashlib
import numpy as np
from scipy.sparse import coo_matrix
import torch
from torch import nn

from .models import swap_permutation

DIRECTED_BASES = (
    'pk_exposure_up',          # 0 (fwd) / 8 (inv): metabolism/excretion decr or conc/abs/bioavail incr
    'pk_exposure_down',        # 1 (fwd) / 9 (inv): metabolism/excretion incr or conc/abs/bioavail decr
    'pd_hemostasis',           # 2 (fwd) / 10 (inv): anticoagulant/antiplatelet/thrombogenic/ulcerogenic
    'pd_cardiovascular',       # 3 (fwd) / 11 (inv): qtc/arrhythmogenic/av_block/brady/tachy/bp/fluid
    'pd_cns_neuromuscular',    # 4 (fwd) / 12 (inv): cns/neuro/sedative/serotonin/analgesic/stim/nm_block
    'pd_metabolic_organ',      # 5 (fwd) / 13 (inv): electrolytes/glucose/nephro/hepato/myelo/immuno/hypersens
    'efficacy_up',             # 6 (fwd) / 14 (inv): therapeutic_efficacy increase
    'efficacy_down',           # 7 (fwd) / 15 (inv): therapeutic_efficacy / diagnostic_effectiveness decrease
)

SYMMETRIC_CHANNELS = (
    'sym_bleeding',                # 16: coadministration bleeding risk
    'sym_cardiac_qtc',             # 17: coadministration QTc prolongation / heart failure risk
    'sym_hemodynamic_electrolyte', # 18: coadministration hypotension / hypertension / hyperkalemia
    'sym_general_adverse',         # 19: coadministration adverse effects increase/decrease
)

SEMANTIC_CHANNELS = (
    tuple(f'{name}_fwd' for name in DIRECTED_BASES)
    + tuple(f'{name}_inv' for name in DIRECTED_BASES)
    + SYMMETRIC_CHANNELS
)

CHANNEL_INVERSE = np.array(
    list(range(8, 16)) + list(range(0, 8)) + list(range(16, 20)),
    dtype=np.int64,
)

_HEMOSTASIS_TOKENS = ('anticoagulant', 'antiplatelet', 'thrombogenic', 'ulcerogenic')
_CNS_NEURO_TOKENS = (
    'central_nervous_system_depressant', 'central_neurotoxic', 'neurotoxic',
    'neuroexcitatory', 'sedative', 'respiratory_depressant', 'serotonergic',
    'antipsychotic', 'analgesic', 'stimulatory', 'anticholinergic',
    'neuromuscular_blocking', 'adverse_neuromuscular', 'constipating',
    'bronchoconstrictory', 'bronchodilatory',
)
_CARDIO_TOKENS = (
    'qtc_prolonging', 'arrhythmogenic', 'atrioventricular_blocking',
    'bradycardic', 'tachycardic', 'cardiotoxic', 'hypotensive',
    'hypertensive', 'antihypertensive', 'vasoconstricting',
    'vasodilatory', 'vasopressor', 'fluid_retaining', 'diuretic',
)
_METABOLIC_ORGAN_TOKENS = (
    'hyperkalemic', 'hypokalemic', 'hyponatremic', 'hypercalcemic',
    'hypocalcemic', 'hypoglycemic', 'hyperglycemic', 'nephrotoxic',
    'hepatotoxic', 'myelosuppressive', 'immunosuppressive',
    'myopathic_rhabdomyolysis', 'ototoxic', 'photosensitizing',
    'dermatologic_adverse', 'hypersensitivity_reaction',
)

VARIANTS = (
    'full_semantic',
    'count_only_semantic',
    'ra_only_semantic',
    'niche_1hop_only',
)


def classify_event_base(event_code: str) -> int:
    """Map a normalized directed event_code deterministically to a semantic channel base 0..7."""
    parts = event_code.split('.')
    if len(parts) < 3:
        raise ValueError(f'Malformed event_code: {event_code}')
    domain, endpoint, change = parts[0], parts[1], parts[2]
    if domain == 'pharmacokinetic':
        if (
            (endpoint in {'metabolism', 'excretion_rate', 'protein_binding'} and change == 'decrease')
            or (endpoint in {
                'serum_concentration', 'serum_concentration_of_the_active_metabolites',
                'absorption', 'bioavailability',
            } and change == 'increase')
        ):
            return 0
        if (
            (endpoint in {'metabolism', 'excretion_rate'} and change == 'increase')
            or (endpoint in {
                'serum_concentration', 'serum_concentration_of_the_active_metabolites',
                'absorption', 'bioavailability',
            } and change == 'decrease')
        ):
            return 1
        raise ValueError(f'Unclassified pharmacokinetic event: {event_code}')
    if endpoint in {'therapeutic_efficacy', 'diagnostic_effectiveness'}:
        if change == 'increase':
            return 6
        if change == 'decrease':
            return 7
        raise ValueError(f'Unclassified efficacy change: {event_code}')
    if any(tok in endpoint for tok in _HEMOSTASIS_TOKENS):
        return 2
    if any(tok in endpoint for tok in _CNS_NEURO_TOKENS):
        return 4
    if any(tok in endpoint for tok in _CARDIO_TOKENS):
        return 3
    if any(tok in endpoint for tok in _METABOLIC_ORGAN_TOKENS):
        return 5
    raise ValueError(f'Unclassified directed event: {event_code}')


def classify_symmetric_event(event_code: str) -> int:
    """Map a symmetric coadministration_outcome event_code to channels 16..19."""
    parts = event_code.split('.')
    if len(parts) < 3:
        raise ValueError(f'Malformed symmetric event_code: {event_code}')
    endpoint = parts[1]
    if endpoint == 'bleeding':
        return 16
    if endpoint in {'qtc_prolongation', 'heart_failure'}:
        return 17
    if endpoint in {'hypotension', 'hypertension', 'hyperkalemia'}:
        return 18
    if endpoint == 'adverse_effects':
        return 19
    raise ValueError(f'Unclassified symmetric event: {event_code}')


def semantic_relation_channels(relations: list[dict]) -> np.ndarray:
    """Assign each of the R=172 typed directed relations to a semantic channel 0..19."""
    result = []
    for relation in relations:
        orientation = relation['orientation']
        code = relation['event_code']
        if orientation == 'symmetric':
            result.append(classify_symmetric_event(code))
        elif orientation in {'forward', 'a_to_b'}:
            result.append(classify_event_base(code))
        elif orientation in {'inverse', 'b_to_a'}:
            result.append(8 + classify_event_base(code))
        else:
            raise ValueError(f'Unknown relation orientation: {orientation}')
    return np.asarray(result, dtype=np.int64)


def niche_feature_schema(n_relations: int = 172, n_channels: int = 20) -> dict:
    """Return exact slice indices and swap permutation for the 1,502-dim niche vector."""
    if n_channels != len(SEMANTIC_CHANNELS):
        raise ValueError('Semantic channel count mismatch')
    node_width = 2 * n_relations + 4
    topo_start = 2 * node_width
    topo_width = 6
    count_motif_start = topo_start + topo_width
    motif_size = n_channels * n_channels
    ra_motif_start = count_motif_start + motif_size
    dim = ra_motif_start + motif_size

    swap = np.arange(dim, dtype=np.int64)
    swap[:node_width] = np.arange(node_width, 2 * node_width)
    swap[node_width:2 * node_width] = np.arange(node_width)
    for base in (count_motif_start, ra_motif_start):
        for i in range(n_channels):
            for j in range(n_channels):
                swap[base + i * n_channels + j] = (
                    base + int(CHANNEL_INVERSE[j]) * n_channels + int(CHANNEL_INVERSE[i])
                )
    return dict(
        node_width=node_width,
        topo_start=topo_start,
        topo_width=topo_width,
        count_motif_start=count_motif_start,
        ra_motif_start=ra_motif_start,
        n_channels=n_channels,
        dimension=dim,
        swap=swap.tolist(),
    )


def extract_pharmacological_niche_features(snapshot, query_ids, pairs, relations, device='cpu'):
    """Extract swap-equivariant 1,502-dim semantic niche and 1/d(m) 2-hop motif features.

    All statistics come strictly from the masked cutoff snapshot G_{<=t}. Unseen
    zero-edge drugs absent from ``snapshot.node_ids`` receive exact zero niche
    profiles and ``in_historical_snapshot=0``.
    """
    node_ids = np.asarray(snapshot.node_ids, dtype=np.int64)
    query_ids = np.asarray(query_ids, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    n = len(node_ids)
    r = len(relations)
    schema = niche_feature_schema(r)
    width = schema['node_width']
    topo_start = schema['topo_start']
    count_start = schema['count_motif_start']
    ra_start = schema['ra_motif_start']
    n_channels = schema['n_channels']

    ei = np.asarray(snapshot.edge_index, dtype=np.int64).reshape(2, -1)
    et = np.asarray(snapshot.edge_type, dtype=np.int64)
    if ei.size and np.any(ei[0] == ei[1]):
        raise ValueError('Self DDIs must be excluded')

    active = np.unique(ei)
    active_map = np.full(n, -1, dtype=np.int64)
    active_map[active] = np.arange(len(active), dtype=np.int64)
    src, dst = active_map[ei] if ei.size else (np.empty(0, np.int64), np.empty(0, np.int64))

    adjacency = coo_matrix(
        (np.ones(len(et), dtype=np.float32), (src, dst)),
        shape=(len(active), len(active)),
    ).tocsr()
    adjacency.data[:] = 1.0
    if (adjacency != adjacency.T).nnz:
        raise ValueError('Missing reciprocal DDI message edge')

    binary = torch.tensor(adjacency.toarray(), device=device, dtype=torch.float32)
    degree = np.zeros(n, dtype=np.float32)
    if len(active):
        degree[active] = np.asarray(adjacency.sum(1)).ravel()

    counts = np.zeros((n, r), dtype=np.float32)
    if len(et):
        np.add.at(counts, (ei[0], et), 1.0)
    total_typed = counts.sum(1, keepdims=True)
    probs = counts / np.maximum(total_typed, 1.0)
    entropy = np.zeros(n, dtype=np.float32)
    nonzero_mask = total_typed.ravel() > 0
    if nonzero_mask.any():
        p_nz = np.clip(probs[nonzero_mask], 1e-12, 1.0)
        raw_ent = -(probs[nonzero_mask] * np.log(p_nz)).sum(axis=1)
        entropy[nonzero_mask] = (raw_ent / np.log(max(r, 2))).astype(np.float32)

    node = np.column_stack([
        np.log1p(counts) / 10.0,
        probs,
        np.log1p(degree) / 10.0,
        np.log1p(total_typed.ravel()) / 10.0,
        entropy,
        np.ones(n, dtype=np.float32),
    ]).astype(np.float32)

    channels = semantic_relation_channels(relations)
    matrices = []
    for k in range(n_channels):
        keep = channels[et] == k
        matrix = coo_matrix(
            (np.ones(int(keep.sum()), dtype=np.float32), (src[keep], dst[keep])),
            shape=adjacency.shape,
        ).tocsr()
        matrices.append(torch.tensor(matrix.toarray(), device=device, dtype=torch.float32))
    for k in range(n_channels):
        if not torch.equal(matrices[k], matrices[int(CHANNEL_INVERSE[k])].T):
            raise ValueError(f'Semantic channel inverse mismatch at channel {k}')

    positions = np.searchsorted(node_ids, query_ids)
    safe = np.minimum(positions, max(n - 1, 0))
    old = (positions < n) & (node_ids[safe] == query_ids) if n else np.zeros(len(query_ids), dtype=bool)
    qrows = np.where(old, positions, -1)
    pair_rows = qrows[pairs]

    features = np.zeros((len(pairs), schema['dimension']), dtype=np.float32)
    for side in (0, 1):
        keep = pair_rows[:, side] >= 0
        if keep.any():
            features[keep, side * width:(side + 1) * width] = node[pair_rows[keep, side]]

    deg_a = np.where(pair_rows[:, 0] >= 0, degree[np.maximum(pair_rows[:, 0], 0)], 0.0)
    deg_b = np.where(pair_rows[:, 1] >= 0, degree[np.maximum(pair_rows[:, 1], 0)], 0.0)
    min_deg = np.minimum(deg_a, deg_b)
    max_deg = np.maximum(deg_a, deg_b)
    features[:, topo_start + 3] = (min_deg > 0).astype(np.float32)
    features[:, topo_start + 4] = np.log1p(min_deg) / 10.0
    features[:, topo_start + 5] = np.log1p(max_deg) / 10.0

    mapped = np.full(pair_rows.shape, -1, dtype=np.int64)
    keep_rows = pair_rows >= 0
    mapped[keep_rows] = active_map[pair_rows[keep_rows]]
    valid = np.flatnonzero((mapped >= 0).all(1))

    if len(valid):
        ix = torch.tensor(mapped[valid], device=device, dtype=torch.long)
        deg_active = torch.tensor(degree[active], device=device, dtype=torch.float32).clamp_min(1.0)
        inv_deg = 1.0 / deg_active
        common_mat = binary @ binary
        ra_mat = (binary * inv_deg[None, :]) @ binary
        common = common_mat[ix[:, 0], ix[:, 1]].cpu().numpy()
        ra = ra_mat[ix[:, 0], ix[:, 1]].cpu().numpy()
        denom = deg_a[valid] + deg_b[valid] - common
        features[valid, topo_start] = np.log1p(common) / 10.0
        features[valid, topo_start + 1] = common / np.maximum(denom, 1.0)
        features[valid, topo_start + 2] = np.log1p(ra) / 10.0

        weighted_matrices = [m * inv_deg[None, :] for m in matrices]
        for i in range(n_channels):
            mi = matrices[i]
            wmi = weighted_matrices[i]
            for j in range(n_channels):
                mj = matrices[j]
                c_vals = (mi @ mj)[ix[:, 0], ix[:, 1]].cpu().numpy()
                r_vals = (wmi @ mj)[ix[:, 0], ix[:, 1]].cpu().numpy()
                features[valid, count_start + i * n_channels + j] = np.log1p(c_vals) / 10.0
                features[valid, ra_start + i * n_channels + j] = np.log1p(r_vals) / 5.0

    metadata = {
        'active_historical_nodes': int(len(active)),
        'historical_nodes': int(n),
        'typed_edges': int(len(et)),
        'unique_directed_edges': int(adjacency.nnz),
        'n_channels': int(n_channels),
        'channel_names': list(SEMANTIC_CHANNELS),
        'relation_channels': channels.tolist(),
        'dimension': int(schema['dimension']),
        'strict_new_nodes': int((~old).sum()),
        'target_labels_used': False,
    }
    return features, metadata


def _variant_mask(schema, variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown niche variant: {variant}')
    dim = schema['dimension']
    mask = torch.ones(dim, dtype=torch.float32)
    c_start = schema['count_motif_start']
    r_start = schema['ra_motif_start']
    if variant == 'count_only_semantic':
        mask[r_start:] = 0.0
    elif variant == 'ra_only_semantic':
        mask[c_start:r_start] = 0.0
    elif variant == 'niche_1hop_only':
        mask[c_start:] = 0.0
    return mask


class SemanticNicheMLP(nn.Module):
    """Direction-equivariant residual MLP over semantic niche and 2-hop motif features."""

    def __init__(self, labels, n_relations=172, hidden=192, dropout=0.2, variant='full_semantic'):
        super().__init__()
        schema = niche_feature_schema(n_relations)
        dim = schema['dimension']
        self.config = dict(
            arch='semantic_mlp',
            labels=labels,
            n_relations=n_relations,
            hidden=hidden,
            dropout=dropout,
            variant=variant,
        )
        self.register_buffer('swap', torch.tensor(swap_permutation(labels), dtype=torch.long))
        self.register_buffer('feature_swap', torch.tensor(schema['swap'], dtype=torch.long))
        self.register_buffer('feature_mask', _variant_mask(schema, variant))

        self.fc1 = nn.Linear(dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, len(labels))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def output_layer(self):
        return self.head

    def _forward_single(self, x):
        h = self.drop(self.act(self.ln1(self.fc1(x))))
        h = h + self.drop(self.act(self.ln2(self.fc2(h))))
        return self.head(h)

    def forward(self, features):
        x = features * self.feature_mask
        a = self._forward_single(x)
        b = self._forward_single(x[:, self.feature_swap])[:, self.swap]
        return 0.5 * (a + b)


class AsymmetricNicheBilinear(nn.Module):
    """Endpoint-interaction and motif encoder capturing lock-and-key complementarity."""

    def __init__(self, labels, n_relations=172, hidden=192, dropout=0.2, variant='full_semantic'):
        super().__init__()
        schema = niche_feature_schema(n_relations)
        width = schema['node_width']
        pair_dim = schema['dimension'] - 2 * width
        self.width = width
        self.config = dict(
            arch='semantic_bilinear',
            labels=labels,
            n_relations=n_relations,
            hidden=hidden,
            dropout=dropout,
            variant=variant,
        )
        self.register_buffer('swap', torch.tensor(swap_permutation(labels), dtype=torch.long))
        self.register_buffer('feature_swap', torch.tensor(schema['swap'], dtype=torch.long))
        self.register_buffer('feature_mask', _variant_mask(schema, variant))

        self.node_enc = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )
        self.pair_enc = nn.Sequential(
            nn.Linear(pair_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(5 * hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, len(labels))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def output_layer(self):
        return self.head

    def _forward_single(self, x):
        w = self.width
        ua = self.node_enc(x[:, :w])
        ub = self.node_enc(x[:, w:2 * w])
        v = self.pair_enc(x[:, 2 * w:])
        joint = torch.cat([ua, ub, ua * ub, ua - ub, v], dim=-1)
        return self.head(self.fuse(joint))

    def forward(self, features):
        x = features * self.feature_mask
        a = self._forward_single(x)
        b = self._forward_single(x[:, self.feature_swap])[:, self.swap]
        return 0.5 * (a + b)


def make_niche_model(labels, n_relations=172, arch='semantic_mlp', hidden=192, dropout=0.2, variant='full_semantic'):
    """Construct a Stage-1A semantic niche model from configuration."""
    if arch == 'semantic_mlp':
        return SemanticNicheMLP(labels, n_relations, hidden=hidden, dropout=dropout, variant=variant)
    if arch == 'semantic_bilinear':
        return AsymmetricNicheBilinear(labels, n_relations, hidden=hidden, dropout=dropout, variant=variant)
    raise ValueError(f'Unknown niche architecture: {arch}')


def feature_digest(features: np.ndarray) -> str:
    """Deterministic SHA-256 over array bytes for provenance checks."""
    return hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()
