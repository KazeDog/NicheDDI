# Zero-retraining orthogonal niche decoupling forecasts evolving drug interactions

![NicheDDI model architecture (Figure 1)](assets/figure1.png)

Minimal implementation of **NicheDDI** accompanying the paper.

NicheDDI is a backbone-agnostic prospective forecasting framework for directed
drug–drug interactions (DDIs) across 172 pharmacological mechanisms. Instead of
jointly training molecular representations inside sequential relational message
passing over discretely curated database snapshots, NicheDDI enforces
first-order cross-modal Jacobian decoupling ($\nabla_{h_u} z_{\mathrm{niche}} =
\nabla_{h_v} z_{\mathrm{niche}} = \mathbf{0}$) and exact directional
swap-equivariance ($\pi_{\mathrm{swap}}$) between frozen pluggable 1D–3D
molecular encoders (`Morgan-MLP`, `Atom-GINE`, `Mol-GT` and `3D Uni-Mol`) and a
cutoff-evolving directional pharmacological niche trunk (`Stage 1A`, 1,502
features with hub-penalized $1/d(m)$ two-hop transitivity tensors across 20
semantic channels) paired with a desalted, phosphate-prodrug-cleaved,
parent-InChIKey-deduplicated hybrid chemical-analog virtual bridge (`Stage 1B`,
448 features trained under 35% counterfactual cold-start endpoint masking). An
8-dimensional observable topological evidence vector $\psi(u, v)$ spanning four
regimes (`R0a` unseen zero-edge, `R0b` known zero-edge, `R1` disjoint 1-hop and
`R2` two-hop-bridged) drives Product-of-Experts (PoE) calibration and
regime-adaptive or Barber recency-weighted split conformal prediction while
enabling sub-two-second zero-retraining cutoff graph updates.

This package includes all four pluggable 1D–3D Stage-0 molecular backbones,
cutoff-isolated $1/d(m)$ pharmacological niche and desalted virtual-bridge
feature operators, orthogonal `Stage 1A + Stage 1B` training with counterfactual
cold-start masking, out-of-fold validation-locked PoE calibration, split and
recency-weighted conformal prediction, zero-retraining cutoff graph refresh and
mechanistic attribution (swap-equivariant Integrated Gradients pharmacophore
maps, $1/d(m)$ two-hop mediator ranking and $20 \times 20$ motif attribution).

The public model name is NicheDDI and the installation distribution is
`nicheddi`. The Python namespace `dyn_ddi`, the `DYNAMICDDI_DATA_ROOT` and
`NICHEDDI_CHECKPOINT` environment variables and the existing configuration
format identifiers are retained for compatibility with the original
implementation and stored checkpoints. Commands below use these unchanged
technical names. Model architecture, training objectives and numerical
hyperparameters are unchanged by the naming update.

## Installation

Use Python 3.12 (or >= 3.10) on Linux. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

The package declares the dependency versions used for verification, including
PyTorch 2.8.0, RDKit 2024.09.4, NumPy 1.26.4, SciPy 1.16.3 and scikit-learn
1.8.0. Optional extras `pip install ".[pyg]"` (`torch_geometric>=2.5`, with an
automatic parameter-identical pure-PyTorch `GINEConv` fallback when absent) and
`pip install ".[unimol]"` (`unimol_tools>=1.1.0` for on-the-fly 3D conformer
embedding extraction) are supported. PyTorch selects CPU execution when CUDA is
unavailable; full benchmark training is intended for CUDA GPUs.

Check the installation without downloading any datasets:

```bash
python scripts/smoke_nicheddi.py
```

This runs RDKit desalting and SMARTS phosphate-prodrug cleavage parent-InChIKey
deduplication, cutoff-snapshot 1,502-dimensional $1/d(m)$ niche extraction and
444-dimensional hybrid virtual-bridge extraction across all 20 semantic channels
and 172 directed mechanisms, forward passes across all four 1D–3D Stage-0
backbones, one counterfactual-masked optimization step of
`CrossModalKeyLockNetwork` (asserting $< 2 \times 10^{-6}$ swap-equivariance and
exact zero cross-modal gradients $\nabla_{h_u} z_{\mathrm{niche}} = \mathbf{0}$),
continuous evidence-gated PoE calibration, four-regime and Barber split
conformal prediction, Integrated Gradients atom attribution and `weights_only=True`
pure `state_dict` reloading on synthetic molecules using CPU. Synthetic graphs
and structures in this check carry no experimental or clinical interpretation.

## Paths

Run the following in this directory, including when the package is installed as
a wheel. None of the commands depend on the authors' workstation paths.

```bash
export DYNAMICDDI_DATA_ROOT="$PWD/data"
export NICHEDDI_CHECKPOINT="$PWD/checkpoints/niche/nicheddi_niche_ortho_full.pt"
```

Raw benchmark datasets are not bundled inside the Git repository; lightweight
pure `state_dict` checkpoints (`6.9 MiB` total) are included under
[`checkpoints/`](checkpoints/) and validation-locked 2020 PoE and split
conformal parameters are provided in
[configs/calibration_2020_locked.yaml](configs/calibration_2020_locked.yaml).
Always specify a fresh `--output` directory for each independent training or
evaluation run.

## Pretrained checkpoints

Core model weights are bundled directly under [`checkpoints/`](checkpoints/) as
pure PyTorch `state_dict` files (`OrderedDict[str, torch.Tensor]`,
`weights_only=True` compatible, with optimizer states, training step counters
and workstation metadata stripped).

### 1. Orthogonal topological niche and virtual-bridge trunks (`niche/`)

| Checkpoint | Task / modality | Size | SHA-256 |
| --- | --- | ---: | --- |
| `niche/nicheddi_niche_ortho_full.pt` | Full-cutoff orthogonal NicheDDI trunk (`Stage 1A` 1,502-D $1/d(m)$ niche ResBlock-192 + `Stage 1B` 448-D desalted hybrid virtual-bridge ResBlock-128) | 2.1 MiB | `e3dee7f00f27` |
| `niche/nicheddi_niche_ortho_sampled.pt` | Bounded-degree (`fanout=16`) orthogonal NicheDDI trunk (`Stage 1A` + `Stage 1B`) | 2.1 MiB | `7e11361c3d55` |

### 2. Pluggable Stage-0 1D–3D molecular backbones (`backbones/`)

| Checkpoint | Task / modality | Size | SHA-256 |
| --- | --- | ---: | --- |
| `backbones/nicheddi_backbone_morgan_mlp.pt` | 1D chiral Morgan fingerprint (`1,024-bit -> 64-D`) swap-equivariant pair encoder-decoder (`MolecularMLP`) | 0.5 MiB | `44d00b1cd922` |
| `backbones/nicheddi_backbone_atom_gine.pt` | 2D categorical atom/bond 3-layer `GINEConv` molecular encoder-decoder (`AtomDDI`) | 0.6 MiB | `8a979337d9fb` |
| `backbones/nicheddi_backbone_mol_gt.pt` | 2D all-atom Graph Transformer with bond and shortest-path 2D distance biases (`StaticMolecularGT`) | 0.8 MiB | `023570b41412` |
| `backbones/nicheddi_backbone_unimol_3d.pt` | 3D pretrained Uni-Mol Stage-0 adapter-decoder (`512-D -> 256 -> 64-D`, `UniMolBackboneDDI`) | 0.8 MiB | `c7ea3fa7fdef` |

Load pure `state_dict` tensors safely in Python with `weights_only=True`:

```python
import torch
from dyn_ddi import CrossModalKeyLockNetwork, load_vocabulary

vocab = load_vocabulary()
model = CrossModalKeyLockNetwork(
    vocab["labels"],
    n_relations=172,
    hidden=192,
    virt_hidden=128,
    use_keylock=False,
    use_virtual=True,
)
state_dict = torch.load(
    "checkpoints/niche/nicheddi_niche_ortho_full.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(state_dict, strict=True)
model.eval()
```

## Stage-0 molecular backbone training

Chronological pre-cutoff training (`2017–2019` windows) and `2020` validation
selection parameters for all four 1D–3D molecular backbones (`morgan_mlp`,
`atom_gine`, `mol_gt` and `unimol_3d`) are defined in
[configs/backbones_stage0.yaml](configs/backbones_stage0.yaml):

```bash
python scripts/train_stage0_backbone.py \
  --config configs/backbones_stage0.yaml \
  --backbone atom_gine \
  --output results/stage0_atom_gine
```

## Orthogonal NicheDDI training, calibration and zero-retraining refresh

1. **Orthogonal `Stage 1A + Stage 1B` training and 2020 validation PoE / conformal locking**
   (parameters in [configs/nicheddi_ortho_full.yaml](configs/nicheddi_ortho_full.yaml)):

   ```bash
   python scripts/train_nicheddi_ortho.py \
     --config configs/nicheddi_ortho_full.yaml \
     --prepared-features-npz "$DYNAMICDDI_DATA_ROOT/prepared_niche_2017_2020.npz" \
     --output results/nicheddi_ortho_full
   ```

2. **Sub-two-second zero-retraining cutoff graph refresh and Barber recency-weighted conformal update**:

   ```bash
   python scripts/refresh_cutoff_niche.py \
     --niche-ckpt "$NICHEDDI_CHECKPOINT" \
     --cutoff-graph "$DYNAMICDDI_DATA_ROOT/cutoff_2025.npz" \
     --query-npz "$DYNAMICDDI_DATA_ROOT/prospective_queries.npz" \
     --output results/refreshed_2025
   ```

## Direct SMILES-pair inference, conformal sets and pharmacophore attribution

Run calibrated 172-mechanism directional forecasting, 90% split conformal
prediction set construction and optional 2D Integrated Gradients pharmacophore
SVG rendering directly from pure `state_dict` checkpoints using
[configs/calibration_2020_locked.yaml](configs/calibration_2020_locked.yaml):

```bash
python scripts/predict_nicheddi.py \
  --backbone atom_gine \
  --backbone-ckpt checkpoints/backbones/nicheddi_backbone_atom_gine.pt \
  --niche-ckpt "$NICHEDDI_CHECKPOINT" \
  --calibration-config configs/calibration_2020_locked.yaml \
  --drug-u "Itraconazole" \
  --smiles-u "CCC(C)n1ncn(-c2ccc(N3CCN(c4ccc(OCC5COC(Cn6cncn6)(c6ccc(Cl)cc6Cl)O5)cc4)CC3)cc2)c1=O" \
  --drug-v "Midazolam" \
  --smiles-v "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2" \
  --ig-svg-dir results/attribution_svgs \
  --output results/itraconazole_midazolam_prediction.json
```

These entrypoints and configurations provide runnable reference examples of the
core methodology rather than an exhaustive sweep over every benchmark variant
reported in the manuscript.

## Package layout

```text
assets/                     Framework architecture figure (Figure 1)
checkpoints/                Pure weights_only=True state_dict weights for NicheDDI trunks and 1D-3D backbones
configs/                    Stage-0 backbone, orthogonal NicheDDI and locked 2020 calibration configurations
scripts/                    Training, zero-retraining cutoff refresh, SMILES inference and smoke entrypoints
src/dyn_ddi/                1D-3D backbones, 1/d(m) niche, desalted virtual bridge, PoE/conformal and attribution modules
```

The source package contains no ablation queue launchers, figure-plotting
scripts, benchmark result tables, training logs or manuscript files.
