# Ablation report: what each idea does on the small split

Protocol for every run: 20 epochs, batch 4, seed 42, `data/small_tcr.npz`, current solver-context trainer, L1-TCR with `alpha` from `logspace(-3, 0, 8)` on the 10-sequence validation split. Higher PSNR and SSIM are better. Lower residual is better. Landweber last frame is 20.18 dB / SSIM 0.335 on this test split.

The scaled paper transformer is the number to beat: last-frame L1-TCR **23.01 dB / SSIM 0.542**, 1,007,713 parameters.

`st_conv` is listed in the raw table and then discarded. Its predictor collapsed to a blank image (`pred_mean = 0`). The high L1-TCR number is FISTA shrinking toward zero, not a working prior.

## Scoreboard (valid priors only)

| model | ideas | params | last L1-TCR PSNR / SSIM | all-frame PSNR / SSIM | last rollout PSNR / SSIM | prior residual | notes |
|---|---|---|---|---|---|---|---|
| transformer | paper, scaled | 1,007,713 | 23.01 / 0.542 | 24.01 / 0.585 | 18.49 / 0.436 | 0.57 | baseline |
| **hashdec2** | 5, 2 layers | 539,633 | **23.09 / 0.572** | 24.22 / 0.668 | 18.54 / 0.516 | 0.55 | beats paper on both last-frame scores |
| hashdec | 5, 3 layers | 737,905 | 22.96 / **0.589** | 24.14 / 0.630 | 18.20 / 0.568 | 0.71 | best last-frame SSIM |
| stdeform | 2+3+4+5 | 633,693 | 22.78 / 0.567 | **24.26 / 0.676** | 19.24 / 0.558 | 0.42 | best all-frame scores |
| st_noexpert | 2+3+5 | 238,545 | 22.58 / 0.564 | 24.13 / 0.677 | **19.54 / 0.587** | 0.42 | 4× smaller than paper |
| loophash | 3+5 | 341,873 | 22.80 / 0.532 | 24.16 / 0.626 | 19.38 / 0.464 | 0.44 | loop without deformable |
| hashdec1 | 5, 1 layer | 341,361 | 22.51 / 0.531 | 24.02 / 0.634 | 18.82 / 0.481 | 0.51 | one layer is too thin |
| st_noloop | 2+4+5 | 633,693 | 22.74 / 0.508 | 24.13 / 0.632 | 19.48 / 0.411 | 0.41 | loop off, SSIM drops |
| st_unetr | 2+3+4 | 903,501 | 23.07 / 0.458 | 24.03 / 0.504 | 19.41 / 0.292 | 0.42 | PSNR up, structure down |
| moe | feed-forward MoE | 1,405,165 | 22.62 / 0.436 | 23.79 / 0.516 | 18.82 / 0.270 | 0.56 | worse than paper here |
| st_conv | 2+3+4, conv decode | 663,501 | 24.04 / 0.802 | 24.70 / 0.778 | 15.08 / 0.476 | **1.49** | **invalid: blank prior** |

## What each component does

### Idea 5, hash-grid decoder (`hashdec` vs transformer)

Replace UNETR with the hash INR decoder, keep the paper encoder and 3-layer transformer.

- Last-frame PSNR: 23.01 → 22.96 (−0.05 dB, a tie).
- Last-frame SSIM: 0.542 → **0.589** (+0.047).
- All-frame SSIM: 0.585 → 0.630.
- Parameters: 1.01 M → 0.74 M.

The decoder is the component that most clearly improves structure. The last-frame PSNR does not move. This is the smallest change that matches the paper transformer on PSNR and beats it on SSIM.

The hash prior is a bit darker (`pred_mean` 0.034 vs 0.058). Rollout PSNR is slightly worse, rollout SSIM is better. FISTA still uses the prior (residual 0.71, not a blank 1.5).

### Idea 2, deformable space-time attention (`st_unetr` vs transformer)

Same UNETR decoder, replace the 3D CNN plus temporal transformer with the deformable loop and experts.

- Last-frame PSNR: 23.01 → 23.07 (+0.06 dB).
- Last-frame SSIM: 0.542 → **0.458** (−0.084).
- Rollout last SSIM: 0.436 → 0.292.

Deformable attention with UNETR does not help the prior’s shape. It can pick up a little PSNR, and it loses structure. The UNETR skips are a poor match for the deformable features.

### Idea 3, looping (`stdeform` vs `st_noloop`)

Same deformable block, experts, and hash decoder. Four passes versus one pass.

- Last-frame SSIM: 0.508 → **0.567**.
- Last-frame PSNR: 22.74 → 22.78 (no change).
- Rollout last SSIM: 0.411 → 0.558.

The extra passes help the prior keep its shape over the rollout. They are not a PSNR trick. One pass is not enough for last-frame SSIM.

### Idea 4, depth-programmed experts (`stdeform` vs `st_noexpert`)

Same deformable loop and hash decoder. Four experts versus one feed-forward map.

- Last-frame PSNR: 22.58 → 22.78 (+0.20 dB).
- Last-frame SSIM: 0.564 → 0.567 (a tie).
- Parameters: 239 k → 634 k.

Experts buy a small PSNR gain at more than double the size. For a simple model, one feed-forward map is enough. `st_noexpert` is 24% of the paper transformer and still beats it on last-frame SSIM.

### Decoder choice inside the deformable loop

| decoder | last L1-TCR | last rollout | prior residual | verdict |
|---|---|---|---|---|
| hash (`stdeform`) | 22.78 / 0.567 | 19.24 / 0.558 | 0.42 | works |
| UNETR (`st_unetr`) | 23.07 / 0.458 | 19.41 / 0.292 | 0.42 | PSNR only |
| conv (`st_conv`) | 24.04 / 0.802 | 15.08 / 0.476 | 1.49 | collapsed |

The bilinear conv decoder never learned a next-frame map. Prediction loss froze at 0.0347, `pred_mean` went to 0, and both prior and rollout are black. L1-TCR then solves a sparse-view problem with a zero prior, which can look sharp on these mostly-empty phantoms. That number is not a model win.

Hash decoding is the decoder that keeps a usable prior **and** raises SSIM.

### MoE on the paper stack

MoE was the Colab winner under the old trainer. Under the current trainer it is behind the scaled paper transformer on last-frame SSIM (0.436 vs 0.542) and it is the largest model. Do not take it as the default next architecture.

## Follow-up: shrinking the temporal stack after Idea 5

Once the hash decoder is in place, the 3-layer transformer is thicker than it needs to be.

| model | layers | params | last L1-TCR | vs paper last PSNR / SSIM |
|---|---|---|---|---|
| hashdec | 3 | 737,905 | 22.96 / 0.589 | −0.05 / **+0.047** |
| **hashdec2** | 2 | 539,633 | **23.09 / 0.572** | **+0.08 / +0.030** |
| hashdec1 | 1 | 341,361 | 22.51 / 0.531 | −0.50 / −0.011 |
| loophash | 1 tied × 4 | 341,873 | 22.80 / 0.532 | −0.21 / −0.010 |

Two layers keep both last-frame scores at or above the paper transformer, at 54% of the parameter count. One layer falls below it. A plain looped transformer plus hash (`loophash`) is not a substitute for two untied layers: last-frame SSIM stays at the paper baseline.

Landweber-rollout means stayed near the phantom mean for all three follow-ups, so none of them are blank priors.

## Recommendation

No valid model beat the scaled paper transformer by a large last-frame PSNR margin. The PSNR gaps sit inside the test-set standard deviation (~1.9 dB). SSIM is the metric that moved. These seed-42 numbers are a screen. The 5-seed re-test is in `docs/clean_ablation_report.md`.

The 5-seed result revises the screening pick. `hashdec2` remains better than the paper transformer on SSIM, and `encpatch` is the model to take forward: 22.90 ± 0.11 dB / SSIM 0.570 ± 0.010, 461,841 parameters.

1. **Screening pick on seed 42: `hashdec2`.** Last frame **23.09 dB / SSIM 0.572**, 539,633 parameters. The 0.08 dB PSNR gap is inside noise.
2. **If SSIM is the only target on seed 42: `hashdec`.** Last-frame SSIM 0.589 is the best valid score on this seed.
3. **If size is the only target: `st_noexpert`.** 238,545 parameters, last-frame SSIM 0.564, PSNR 22.58 dB. Keep this as the tiny control, not as the accuracy pick.
4. **Do not use `st_conv`.** The 24 dB figure is a blank prior plus FISTA.
5. **Do not spend the next GPU run on full `stdeform` or MoE** unless the sequence gets longer. The clean deformable test in `docs/clean_ablation_report.md` also found no T=6 gain.

Figures: `outputs/<backbone>/last_frame_comparison.png`. Raw table: `outputs/ablation.txt`.
