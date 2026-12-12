"""NicheDDI: Prospective drug interaction forecasting via orthogonal chemical-niche decoupling."""
from __future__ import annotations

from .atom_gnn import AtomDDI, inputs_from_smiles
from .calibrated_fusion import REGIME_NAMES_4, apply_calibration, extract_regime_info, fit_temperature
from .interpretability import (
    compute_integrated_gradients_atom_gine,
    compute_semantic_motif_attribution,
    extract_2hop_ra_mediators,
    morgan_fp_from_smiles,
    render_molecule_attribution_svg,
)
from .keylock_v2 import (
    CrossModalKeyLockNetwork,
    apply_counterfactual_coldstart_mask,
    apply_v2_calibration,
    evaluate_conformal_sets,
    extract_continuous_evidence_descriptors,
    fit_continuous_evidence_calibration,
    fit_regime_split_conformal,
    predict_conformal_sets,
    select_best_v2_calibration_cv,
    update_barber_conformal_quantiles,
)
from .models import PairModel, load_pure_state_dict, swap_permutation
from .molecular import MolecularMLP
from .pharmacological_niche import (
    SEMANTIC_CHANNELS,
    SemanticNicheMLP,
    extract_pharmacological_niche_features,
    niche_feature_schema,
    semantic_relation_channels,
)
from .static_molecular_gt import StaticMolecularGT, dense_inputs_from_smiles
from .temporal_data import ForecastContext, Snapshot
from .unimol_backbone import UniMolBackboneDDI, extract_unimol_3d_embeddings
from .virtual_analog import (
    compute_desalted_parent_descriptors,
    descriptors_for_smiles_list,
    extract_pure_virtual_analog_features,
    virtual_niche_schema,
)
from .vocabulary import DEFAULT_LABELS_172, DEFAULT_RELATIONS_172, format_mechanism_label, load_vocabulary

__version__ = '1.0.0'

__all__ = [
    '__version__',
    'AtomDDI',
    'CrossModalKeyLockNetwork',
    'DEFAULT_LABELS_172',
    'DEFAULT_RELATIONS_172',
    'ForecastContext',
    'MolecularMLP',
    'PairModel',
    'REGIME_NAMES_4',
    'SEMANTIC_CHANNELS',
    'SemanticNicheMLP',
    'Snapshot',
    'StaticMolecularGT',
    'UniMolBackboneDDI',
    'apply_calibration',
    'apply_counterfactual_coldstart_mask',
    'apply_v2_calibration',
    'compute_desalted_parent_descriptors',
    'compute_integrated_gradients_atom_gine',
    'compute_semantic_motif_attribution',
    'dense_inputs_from_smiles',
    'descriptors_for_smiles_list',
    'evaluate_conformal_sets',
    'extract_2hop_ra_mediators',
    'extract_continuous_evidence_descriptors',
    'extract_pharmacological_niche_features',
    'extract_pure_virtual_analog_features',
    'extract_regime_info',
    'extract_unimol_3d_embeddings',
    'fit_continuous_evidence_calibration',
    'fit_regime_split_conformal',
    'fit_temperature',
    'format_mechanism_label',
    'inputs_from_smiles',
    'load_pure_state_dict',
    'load_vocabulary',
    'morgan_fp_from_smiles',
    'niche_feature_schema',
    'predict_conformal_sets',
    'render_molecule_attribution_svg',
    'select_best_v2_calibration_cv',
    'semantic_relation_channels',
    'swap_permutation',
    'update_barber_conformal_quantiles',
    'virtual_niche_schema',
]
