# Transformer-Regularised Inverse Problem

Small-scale dynamic CT reconstruction testbed implementing **L1 Transformer Causality Regularization (L1-TCR)**, architectural ablations, and weak-form causal/dynamics regularizers.

The reference paper PDF is included in [Transformer Causality regularisation.pdf](Transformer%20Causality%20regularisation.pdf).

## Overview

The pipeline reconstructs a sequence of dynamic 2D phantoms from sparse, noisy parallel-beam sinograms:

1. **Initial frames (0–1):** Measured from 12 equispaced angles, reconstructed with Landweber iteration, refined by a learned refinement network (`model_refine`), and solved with shifted-L1 FISTA.
2. **Dynamic frames (2–T−1):** Measured from 3 interleaved angles per frame. At each step, a separate causal prediction network (`model_pred`) predicts a prior from previously reconstructed frames, and FISTA solves the per-frame inverse problem regularized toward that prior (with optional weak-form causal and transport-dynamics penalties).

To avoid blank priors when switching from refined inputs to solver outputs at test time, `src/train.py` mixes reconstruction inputs into prediction training via a solver-context probability schedule (up to `0.5`).

## Setup

Python dependencies from [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

> **Note:** `scripts/run_clean_ablation.py` and `scripts/run_weak_ablation.py` also import `scipy` (`scipy.stats`) for paired Wilcoxon and t-tests. Install it with `pip install scipy` before running those scripts.

Devices are selected automatically in order: `cuda`, `mps`, `cpu`.

## Repository Structure

```text
.
├── src/
│   ├── phantoms.py        # Dynamic affine phantoms (3–5 shapes, 2–4 affine transforms)
│   ├── radon.py           # Pixel-driven parallel-beam Radon transform & matched adjoint
│   ├── reconstruct.py     # Landweber, shifted-L1 FISTA (with optional weak terms), weak_quadratic
│   ├── model.py           # NextFramePredictor, encoders, RoPE causal attention, UNETR decoder
│   ├── backbones.py       # BACKBONES registry & temporal stacks (transformer, looped, moe, ssm)
│   ├── stloop.py          # Deformable spatio-temporal loop, depth-programmed experts, HashINRDecoder
│   ├── weak.py            # Gaussian test functions, weak optical flow, weak/FD dynamics diagnostics
│   ├── train.py           # Two-stage refinement + autoregressive prediction training
│   └── evaluate.py        # Rollout, L1-TCR / weak-TCR loops, alpha validation, metrics & plots
├── scripts/
│   ├── run_small.py           # Generate data/small_tcr.npz, train one backbone, evaluate & plot
│   ├── compare_stdeform.py    # Compare transformer, moe, and stdeform (reuses saved 20-epoch runs)
│   ├── run_ablation.py        # Seed-42 architecture ablation table -> outputs/ablation.txt
│   ├── run_clean_ablation.py  # 5-seed clean ablation (Phases 0, 10, 3, 6) -> outputs/clean_ablation.txt
│   ├── run_weak_ablation.py   # Weak causal regularizer ablation (A0, A1, A2) on saved encpatch seeds
│   ├── run_weak_dynamics.py   # Weak dynamics ablation (A3, A4, A5) on saved encpatch seeds
│   ├── smoke_clean.py         # Shape, checkpoint, and causality-leak checks for clean variants
│   └── smoke_weak.py          # Normalization, shape, and solver consistency checks for weak operators
├── docs/
│   ├── architecture_directions.md  # Design proposals motivating the ablation variants
│   ├── ablation_report.md          # Seed-42 bundled ablation findings
│   ├── clean_ablation_report.md    # 5-seed clean ablation report (seeds 42–46)
│   └── weak_regularizer_report.md  # Weak-form regularizer ablation report
├── data/
│   └── small_tcr.npz          # Cached synthetic dataset (32×32, T=6, 200/10/20 split, seed 42)
├── outputs/                   # Saved checkpoints (.pt), metrics, figures, summaries, and text reports
├── comparison.ipynb           # Interactive comparison notebook
├── comparison_old.ipynb       # Earlier notebook snapshot
├── requirements.txt
└── Transformer Causality regularisation.pdf
```

## Quick Start

### Smoke checks

Verify model shapes, causality (no future leak for `enc2d`, `encpatch`, `enc2d1d`), and weak-form solver consistency:

```bash
python scripts/smoke_clean.py
python scripts/smoke_weak.py
```

### Train and evaluate a single backbone

`scripts/run_small.py` generates (and caches) `data/small_tcr.npz`, trains refinement and prediction networks, tunes `alpha_init` and `alpha_dyn` on the validation split from `logspace(-3, 0, 8)`, and writes outputs to `outputs/<backbone>/`:

```bash
python scripts/run_small.py --backbone encpatch
```

Default small-split configuration (`Config` in [scripts/run_small.py](scripts/run_small.py)):

- Image size `32×32`, `T = 6` frames, `64` detector bins
- Split: `200` train / `10` validation / `20` test (data seed `42`)
- Angles: `12` equispaced (frames 0–1), `3` interleaved (frames 2–5), noise level `0.05`
- Solvers: `19` Landweber iterations, `80` FISTA iterations
- Training: `20` epochs, batch size `4`

### Run ablations and comparisons

```bash
# Compare transformer, moe, and stdeform (reuses saved 20-epoch runs)
python scripts/compare_stdeform.py

# Single-seed (42) architecture ablation -> outputs/ablation.txt
python scripts/run_ablation.py

# 5-seed (42–46) clean ablation -> outputs/clean_ablation.txt & outputs/clean/summary.json
python scripts/run_clean_ablation.py

# Weak-form regularizer ablations on saved encpatch checkpoints (outputs/clean/encpatch/seed_*)
python scripts/run_weak_ablation.py
python scripts/run_weak_dynamics.py
```

## Available Backbones

Defined in `BACKBONES` ([src/backbones.py](src/backbones.py)):

| Group | Backbones |
|---|---|
| Baseline / temporal stacks | `transformer`, `looped`, `moe`, `ssm` |
| Deformable loop & decoder ablations | `stdeform`, `st_noexpert`, `st_noloop`, `st_unetr`, `st_conv` |
| Hash-decoder temporal stacks | `hashdec`, `hashdec2`, `hashdec1`, `loophash` |
| Clean encoder ablations | `enc2d`, `encpatch`, `enc2d1d` |
| Clean hash-decoder hyperparameter sweeps | `hash_l3`, `hash_l5`, `hash_t14`, `hash_w256`, `hash_b2`, `hash_b8`, `hash_p2` |
| Clean deformable attention ablations | `def_spatial`, `def_st` |

## Key Results (Small Split)

All multi-seed numbers are mean ± std across training seeds `42–46` on `data/small_tcr.npz` (last-frame test metrics). Landweber baseline on this test split is **20.18 ± 1.29 dB / SSIM 0.3351 ± 0.0892**.

### Clean architecture ablation ([docs/clean_ablation_report.md](docs/clean_ablation_report.md))

| Model | Role | Params | Last-frame L1-TCR PSNR | Last-frame L1-TCR SSIM |
|---|---|---:|---:|---:|
| `transformer` | Scaled paper baseline | 1,007,713 | 22.19 ± 0.94 | 0.437 ± 0.083 |
| `hashdec2` | 3D CNN + 2-layer transformer + hash decoder | 539,633 | 22.62 ± 0.27 | 0.539 ± 0.023 |
| `hash_w256` | `hashdec2` with hash MLP width 256 | 583,921 | 22.72 ± 0.15 | 0.567 ± 0.015 |
| `hash_p2` | `hashdec2` with patch size 2 | 490,481 | 22.85 ± 0.25 | 0.532 ± 0.032 |
| **`encpatch`** | **Patch embed + future token + 2-layer RoPE transformer + hash decoder** | **461,841** | **22.90 ± 0.11** | **0.570 ± 0.010** |
| `def_spatial` | Spatial-only deformable + 2-layer transformer | 713,137 | 22.76 ± 0.08 | 0.543 ± 0.012 |

### Weak-form regularizer ablation on `encpatch` ([docs/weak_regularizer_report.md](docs/weak_regularizer_report.md))

Using `M = 49` L1-normalized Gaussian test functions (`7×7` grid, `sigma = 2.0`) inside the per-frame solver, with weights scaled relative to `||A*A||`:

| Variant | Description | Last-frame PSNR | Last-frame SSIM | Data residual | Verdict |
|---|---|---:|---:|---:|---|
| A0 | L1-TCR baseline | 22.90 ± 0.11 | 0.570 ± 0.010 | 0.231 | reference |
| A1 | Weak causal consistency only | 20.95 ± 0.03 | 0.362 ± 0.001 | 0.227 ± 0.002 | rejected |
| A2 (`f=0.01`) | L1 + weak causal | 23.02 ± 0.11 | 0.582 ± 0.011 | 0.233 | small gain |
| A3 (`f=0.01`) | L1 + weak dynamics | 23.01 ± 0.10 | 0.580 ± 0.010 | 0.233 | small gain |
| **A5 (`f=0.01`)** | **L1 + weak causal + weak dynamics** | **23.07 ± 0.08** | **0.590 ± 0.009** | **0.235** | **accepted** |

## Reports and Notes

- [docs/architecture_directions.md](docs/architecture_directions.md) — Ten architecture ideas targeting autoregressive drift, space/time factoring, and fixed-grid decoding.
- [docs/ablation_report.md](docs/ablation_report.md) — Initial seed-42 screening ablation (note: `st_conv` is invalid due to a collapsed blank prior).
- [docs/clean_ablation_report.md](docs/clean_ablation_report.md) — Controlled 5-seed ablation selecting `encpatch`.
- [docs/weak_regularizer_report.md](docs/weak_regularizer_report.md) — Evaluation of weak causal consistency, weak dynamics, and weak field regularization on `encpatch`.
