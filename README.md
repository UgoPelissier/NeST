# NeST — Neighbor Slice Transformer

[![CI](https://github.com/UgoPelissier/NeST/actions/workflows/ci.yml/badge.svg)](https://github.com/UgoPelissier/NeST/actions/workflows/ci.yml)

NeST is a transformer that works directly on simulation meshes. Each mesh node
is a token. Given the mesh of a steady simulation (node positions, boundary
types, wall geometry) and, optionally, per-sample input scalars such as a load
or material parameters, it predicts the physical fields at every node and,
optionally, global output scalars.

The model alternates two kinds of attention:

- **Neighbor attention**: each node attends only to its mesh neighbours. This
  is local and cheap, and the mesh resolution is kept intact.
- **Slice attention** (from Transolver, Wu et al., ICML 2024): nodes are softly
  grouped into a few learned *slices*, the slices attend to each other, and the
  result is spread back to the nodes. This gives global interactions in
  O(N × slices).

The repository covers the whole pipeline, from raw PLAID datasets to a
submission file for the PLAID benchmarks on Hugging Face.

---

## The PLAID challenge

[PLAID](https://plaid-lib.readthedocs.io) (Physics-Learning AI Datamodel) is a
data format and a set of benchmarks for machine learning on physics
simulations. Each benchmark is a dataset of simulations on unstructured meshes,
published on Hugging Face (`PLAID-datasets/...`), with a competition
(`PLAIDcompetitions/...`). For each test sample, the competitor submits
predicted fields and scalars, and the server compares them with the hidden
reference solutions.

In every benchmark the **mesh geometry changes from sample to sample**, and so
does the number of nodes. A model must therefore work on arbitrary meshes, not
on a fixed grid.

## Results

PLAID benchmark leaderboards, as of November 2026:

| Dataset | total_error | Rank | Config |
|---|---|---|---|
| 2D_profile | 0.0148 | 4 / 30 | `configs/train/2d_profile.json` |
| Tensile2d | 0.002 | 8 / 30 | `configs/train/tensile2d.json` |

### Datasets supported

| Dataset | Physics | Inputs | Outputs scored | Splits used |
|---|---|---|---|---|
| **2D_profile** | steady RANS flow around an airfoil | geometry | `Mach`, `Pressure`, `Velocity-x`, `Velocity-y` | train → train/valid, `test` (100) |
| **Tensile2d** | quasi-static non-linear structural mechanics, plane strain | geometry + load `P`, material `p1..p5` | `U1`, `U2`, `sig11`, `sig22`, `sig12` + scalars `max_von_mises`, `max_U2_top`, `max_sig22_top` | `train_500` → train/valid, `test` (200), `OOD` |
| **2D_Multiscale_Hyperelasticity** | finite-strain hyperelastic periodic cell with 5–8 holes | geometry + macroscopic `C11`, `C12`, `C22` | `u1`, `u2`, `P11`, `P12`, `P22`, `P21`, `psi` + scalar `effective_energy` | `DOE_train` (764) → 688/76, `DOE_test` (376) |

### The metric

For a field U over n test samples, where sample i has N_i nodes:

```
RRMSE(U) = sqrt( 1/n Σ_i ||U_ref^i − U_pred^i||²₂ / (N_i · ||U_ref^i||²_∞) )
```

For an output scalar s, the same formula applies with N_i = 1, normalized by
(s_ref^i)². The score of a submission, **`total_error`**, is the mean of the
RRMSEs over all scored fields and scalars. Lower is better.

Each sample is normalized by the largest absolute value of its own reference
field. Every sample therefore counts the same whatever its scale, and a field
far from 0 (such as `Pressure`) is judged relative to its offset, not its
spread. The validation loop of the training computes exactly this metric, and
it selects `best.pt` ([`nest/inference/metric.py`](nest/inference/metric.py)).

---

## Installation

Python ≥ 3.10. Install PyTorch first, in the build for your CUDA version (see
[pytorch.org](https://pytorch.org/get-started/locally/)), then NeST:

```bash
pip install -e ".[plaid,viz]"   # + dataset conversion, .vtu export, learning curves
pip install -e ".[dev]"         # + tests and linter
```

The extras are defined in [`pyproject.toml`](pyproject.toml): `plaid` (pyarrow,
pyyaml, huggingface_hub), `viz` (meshio, matplotlib), `test` and `dev`.

A CUDA GPU is strongly recommended for training. By default, `torch.compile`,
bf16 autocast and an on-GPU dataset are enabled when available.

---

## Usage

Every script takes a `--config` JSON file whose keys are the option names
without `--`. Command-line options override the config, and keys starting with
`_` are comments. The `default.json` file of each `configs/` subfolder lists
every option with its default value.

```
configs/
├── plaid/       # conversion of the raw datasets
├── train/       # training
├── predict/     # prediction and scoring
└── submission/  # competition file
```

The example below uses 2D_profile. Replace `2d_profile` with `tensile2d` or
`2d_multiscale_hyperelasticity` for the other datasets.

### 1. Download

```bash
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('PLAID-datasets/2D_profile', repo_type='dataset', local_dir='dataset/2D_profile')"
```

### 2. Convert to the NeST format (once)

```bash
python -m nest.preprocessing.plaid_dataset --config configs/plaid/2d_profile.json
```

This step reads the parquet/CGNS samples with a restricted unpickler, so a
tampered file cannot run code. It assigns a node type to each node from the
boundary conditions, computes the wall geometry features in float64, and
writes one folder per sample:

```
data/2d_profile/
├── splits.json              # sample order of each split (= submission order)
├── train/sample_000123/     # pos.npy, cells.npy, node_type.npy, <field>.npy,
├── valid/...                # fields.json, geometry.npy/.json, scalars.json,
└── test/...                 # baseline.npy/.json (test samples: no fields)
```

### 3. Train with validation, to choose the number of epochs

```bash
python -m nest.training.train --config configs/train/2d_profile.json
python -m nest.training.plot_log runs/2d_profile   # curves.png + best epoch
```

`runs/<name>/` contains `log.jsonl` (one line per epoch, with
`val_total_error` and per-field RRMSE/RMSE), `last.pt`, `best.pt` (the best
`val_total_error`), `best_train.pt`, and `.vtu` snapshots of the first
validation sample for ParaView.

Useful options: `--resume runs/x/last.pt`, `--ema 0.999`, `--data_on_cpu` (for
datasets that do not fit in GPU memory), `--no_compile`.

### 4. Train the final model on train + valid

```bash
python -m nest.training.train --config configs/train/2d_profile.json \
    --merge_val --epochs <best epoch + ~10%> --out runs/2d_profile_full
```

### 5. Predict and score

```bash
python -m nest.inference.predict --config configs/predict/2d_profile.json
```

This writes `pred.npz` per sample (and `.vtu` files with `--write_vtu`). On
labelled samples, it also writes `errors.csv` and `summary.json`, which
contains `total_error`.

### 6. Build the submission

```bash
# Rehearsal on the validation split: same file format, scored locally
python -m nest.inference.submission --config configs/submission/2d_profile.json \
    --data data/2d_profile/valid --out submissions/2d_profile_valid.pkl --expect 30
# The real file, on the test split
python -m nest.inference.submission --config configs/submission/2d_profile.json \
    --ckpt runs/2d_profile_full/best.pt
```

The output is a pickle with one dict per test sample, in the order of the
dataset card: `{field: float64 [N], scalar: float}`. The file is read back from
disk and checked before the script reports success. `--expect` refuses a file
with the wrong number of samples.

### Tests and continuous integration

```bash
make test    # CUDA_VISIBLE_DEVICES="" python -m pytest
make lint    # ruff check .
make ci      # both, as in the CI
```

The tests run on small synthetic 2D and 3D meshes ([`tests/synthetic.py`](tests/synthetic.py)),
in about 10 seconds. They need neither the datasets nor a GPU, but they do
need the `test` extra (meshio included).

[GitHub Actions](.github/workflows/ci.yml) runs on every push to `main` and on
every pull request:

- **Lint**: `ruff check`, with rules for bugs only (syntax errors, pyflakes,
  bugbear; see `[tool.ruff.lint]` in `pyproject.toml`). There is no style or
  formatting check.
- **Tests**: the full suite on CPU-only PyTorch, with Python 3.11, 3.12 and
  3.13. The JUnit report of each run is uploaded as an artifact.

---

## Model architecture

```
 per node: one-hot node type │ normalized position │ geometry features │ [input scalars]
                                         │
                                  Encoder (MLP)
                                         │                 input scalars ──► MLP ──► cond
                ┌────────────────────────┴───────────────────────┐                  │
                │  Neighbor block   (RoPE, mesh-neighbour attn)  │ ◄── AdaLN(cond) ─┤
                │  Neighbor block                                │                  │
                │  Slice block      (global, Transolver)         │ ◄── AdaLN(cond) ─┤
                │  … × depth / global_every                      │                  │
                └────────────────────────┬───────────────────────┘                  │
                                    RMSNorm  ◄────────────── AdaLN(cond) ───────────┘
                          ┌──────────────┴───────────────┐
                       Decoder                      ScalarHead
                (normalized fields [N, C])    (attention pooling → [H])
                          │
                    × std + mean
```

The code is in [`nest/model/transformer.py`](nest/model/transformer.py).

### Inputs

- **Node type**, one-hot over 16 types: fluid/interior, airfoil, inflow,
  outflow, fixed, roller, loaded, free, periodic, …
- **Position**, normalized with the training statistics.
- **Wall geometry features**, computed during conversion: distance to the
  closest wall point, plus its log (the distance goes down to ~1e-8 in the
  boundary layer); unit normal at that point; and, for an airfoil, the arc
  length of that point as cos/sin (periodic around the profile).
- **Input scalars** (optional), given to every node (`--scalar_cond concat`),
  used to modulate every block (`adaln`), or both (`both`).

### Neighbor blocks (local)

Pre-norm transformer blocks with RMSNorm, QK-norm and a SwiGLU MLP. Attention
is restricted to the mesh neighbours of each node (all the nodes it shares a
cell with, plus itself) through a padded neighbour table `[N, K]`. The cost is
O(N·K), and the model works on meshes of any size.

Positions enter the attention through **rotary embeddings (RoPE)**, with
log-spaced wavelengths per axis. There are three frames (`--rope_frame`):

- `cartesian`: x, y (and z).
- `body`: a body-fitted frame for airfoils. θ is the arc length as an angle,
  with integer harmonics so the encoding is exactly periodic. η is
  log(wall distance), which spreads the very thin boundary-layer cells evenly.
  These are the coordinates of boundary-layer theory.
- `mixed`: half the heads use the Cartesian frame, the other half the body
  frame.

### Slice blocks (global)

With `--global_every k`, a slice block is inserted after every k neighbor
blocks. For example, depth 8 with k = 2 gives `L L G L L G L L G L L G`. In
each head, every node is softly assigned to `n_slices` slices by a softmax with
a learned temperature. Slice tokens are assignment-weighted means of the node
values, they attend to each other, and each node receives the weighted sum of
the updated slice tokens. This propagates information across the whole domain
(for example from the far field to the wall) at a cost linear in N.

### Conditioning on scalars (AdaLN)

An MLP maps the normalized input scalars to a conditioning vector. Each block
derives from it a per-channel shift, scale and residual gate:
`h = norm(x)·(1+scale)+shift`, `x = x + (1+gate)·f(h)`. The projection is
initialized to zero, so training starts from the unconditioned network.

### Outputs and physics built in

- **Normalized targets**: the decoder predicts `(field − mean)/std` per
  channel. It is initialized to zero, so an untrained model predicts the
  training mean. The loss is the MSE on the real nodes, optionally weighted
  per field.
- **`zero_on`**: fields that are zero by construction (velocity on a no-slip
  wall, displacement on a clamped support) are set to exactly 0 on those node
  types. The training checks that the data agree.
- **Baseline**: for the periodic cells of 2D_Multiscale_Hyperelasticity,
  u = L(X−X0) + a periodic fluctuation, where L is the Cholesky factor of the
  macroscopic C. The known part L(X−X0) is computed from the inputs during
  conversion. The model learns only the fluctuation, and the baseline is added
  back at prediction time. `--no_baseline` disables this, for ablations.
- **Output scalars**: either derived from the predicted fields (`--out_scalars`,
  e.g. a max of von Mises stress over the mesh, or a max of U2 on the loaded
  edge), or predicted directly by a **ScalarHead** (`--head_scalars`). The head
  computes a per-node value and a pooling logit, and the scalar is the
  softmax-weighted sum of the values, which can learn an integral over the
  domain. `effective_energy` uses the head, because it is not an exact
  reduction of the predicted fields.

### Training

AdamW (no weight decay on 1-D parameters), linear warmup then cosine decay,
gradient clipping, bf16 autocast, `torch.compile`, and an optional EMA of the
weights. The whole dataset is padded once and kept on the GPU, so building a
batch is a few gathers, with no CPU sync and fixed shapes for compilation.

---

## Repository layout

```
nest/
├── config.py                    # --config JSON support shared by all scripts
├── preprocessing/plaid_dataset.py  # PLAID (HF parquet, CGNS) → .npy samples
├── data/storage.py              # on-disk sample format, node types
├── data/dataset.py              # Sample, SteadyDataset, batching, statistics
├── model/transformer.py         # NeST (MeshTransformer)
├── training/train.py            # training + validation with the PLAID metric
├── training/plot_log.py         # learning curves, best epoch
└── inference/
    ├── predict.py               # predictions, per-sample errors, .vtu
    ├── submission.py            # competition .pkl, local scoring
    ├── metric.py                # RRMSE / total_error
    └── scalars.py               # output scalars derived from the fields
configs/                         # one JSON per dataset and step
tests/                           # pytest suite on synthetic meshes
pyproject.toml                   # package, dependencies and extras, pytest and ruff config
Makefile                         # make lint / test / ci
.github/workflows/ci.yml         # GitHub Actions: lint + tests on CPU
```
