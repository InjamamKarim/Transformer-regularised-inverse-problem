# Clean ablation report: ideas tried and their influence

This report follows the clean-architecture guide. It records what this codebase actually does, which earlier conclusions were confounded, and the influence of each new experiment. The target metrics are last-frame L1-TCR SSIM and PSNR. Prior residual and rollout SSIM are diagnostics.

Protocol: 32×32, T=6, 200/10/20, same `data/small_tcr.npz`, 20 epochs, batch 4, current solver-context trainer. Training seeds 42–46. Data generation stays at seed 42. Each run chooses `alpha_init` and `alpha_dyn` on the 10-sequence validation split from `logspace(-3, 0, 8)`. Reported scores are mean ± std across seeds. A gap smaller than 1 seed-std is not a win. Paired Wilcoxon and t-tests are computed across the five seeds.

Landweber last frame on this test split: 20.18 dB / SSIM 0.335.

## What the guide gets right, and what this code already does

The guide is right that the earlier table was mostly one-seed and bundled. The 0.08 dB PSNR gap between hashdec2 and the scaled paper transformer sits inside the test-set standard deviation (~1.9 dB). On that single seed, hashdec had the better last-frame SSIM (0.589 vs hashdec2 0.572). Deformable attention was never tested without loop and/or experts.

Four impurity claims need a correction against this repository:

1. **3D CNN temporal mixing is real.** `CrossFrameEncoder` is `Conv3d` with kernel 3 and padding 1, so it mixes adjacent frames. Padding keeps length T. It does not create the extra prediction slot.
2. **The prediction slot is already explicit.** After patch embedding the model concatenates a learned `future_token`. The encoder output length stays T. The +1 frame is that token, not causal CNN padding.
3. **The trainer is already split by task.** The refinement network is trained only on frames 0 and 1. The prediction network is trained only on the last predicted frame. The two networks are separate copies. The loss is not a multi-task sum over all T+1 frames.
4. **The hash decoder interface is known.** `HashINRDecoder` keeps a learned multi-resolution hash table (default 4 levels, resolutions 4/8/16/32, 2 features, table 4096). Patch features FiLM-modulate a bilinear sample of that table. Fourier features of the query coordinate and the patch feature go into a small MLP, then a sigmoid. The transformer output is not copied into the hash grid.

Alpha was already swept per architecture on validation. The missing piece was reporting those alphas next to a multi-seed score.

## Earlier ideas and their influence (seed 42 only)

These numbers are the previous ablation. They are useful as a screen. They are not confidence intervals.

| idea | comparison | last L1-TCR | influence |
|---|---|---|---|
| scaled paper transformer | baseline | 23.01 / 0.542 | number to beat |
| Idea 5, hash decoder, 3 layers (`hashdec`) | vs transformer | 22.96 / 0.589 | SSIM up, PSNR tied |
| Idea 5, hash decoder, 2 layers (`hashdec2`) | vs transformer | 23.09 / 0.572 | both scores at or above paper on this seed; PSNR gap is inside noise |
| Idea 5, 1 layer (`hashdec1`) | vs hashdec2 | 22.51 / 0.531 | one layer is too thin |
| Idea 3, looped transformer + hash (`loophash`) | vs hashdec2 | 22.80 / 0.532 | tied loop did not replace two untied layers |
| Ideas 2+3+4+5 (`stdeform`) | bundled | 22.78 / 0.567 | cannot attribute to deformable attention |
| Ideas 2+3+5 (`st_noexpert`) | bundled | 22.58 / 0.564 | tiny control |
| Ideas 2+4+5 (`st_noloop`) | bundled | 22.74 / 0.508 | SSIM dropped with the loop off, still bundled |
| Ideas 2+3+4, UNETR (`st_unetr`) | bundled | 23.07 / 0.458 | PSNR held, structure dropped |
| conv decode (`st_conv`) | invalid | 24.04 / 0.802 | blank prior; discard |
| MoE | vs transformer | 22.62 / 0.436 | worse SSIM, larger model |

The previous recommendation of hashdec2 used a PSNR gap that is not statistically meaningful. The clean program below re-tests that recommendation.

## Deferred during the four priority experiments

Experts, Mamba, loop-versus-untied-depth, residual prediction, explicit cross-attention query, separate heads, motion-field warping, and T=20 stayed parked while the baseline, the hash sweep, the encoder test, and the clean deformable test ran. The closing section lists what is still parked.

## Phase 0: 5-seed baseline

Status: done.

Seed 42 was the best seed for both models. The earlier single-seed table overstated both scores.

| model | params | last PSNR | last SSIM | rollout SSIM | prior residual |
|---|---|---|---|---|---|
| transformer | 1,007,713 | 22.19 ± 0.94 | 0.437 ± 0.083 | 0.290 ± 0.112 | 0.59 |
| hashdec2 | 539,633 | 22.62 ± 0.27 | 0.539 ± 0.023 | 0.500 ± 0.031 | 0.50 |

Per seed, last-frame L1-TCR:

| seed | transformer PSNR / SSIM | hashdec2 PSNR / SSIM |
|---|---|---|
| 42 | 23.01 / 0.542 | 23.09 / 0.572 |
| 43 | 22.51 / 0.418 | 22.46 / 0.535 |
| 44 | 22.76 / 0.500 | 22.47 / 0.514 |
| 45 | 20.63 / 0.342 | 22.47 / 0.521 |
| 46 | 22.06 / 0.384 | 22.59 / 0.551 |

Paired hashdec2 minus transformer: PSNR +0.42 ± 0.84 dB (Wilcoxon p=0.438, t p=0.324); SSIM +0.101 ± 0.076 (Wilcoxon p=0.062, t p=0.041). With five seeds, Wilcoxon cannot go below 0.0625 when every seed moves the same way. Hashdec2 won last-frame SSIM on all five seeds. PSNR moved both ways; the mean PSNR gap is inside 1 seed-std.

Alpha was stable. Transformer chose `alpha_init=0.001` on every seed and `alpha_dyn=0.002683` on four seeds; seed 45 chose `alpha_dyn=0.001`. Hashdec2 chose `0.007197 / 0.002683` on every seed.

Influence: the hash decoder plus 2-layer transformer is a more stable prior than the scaled paper stack. The reliable gain is SSIM, about +0.10, and a much smaller seed variance (0.023 vs 0.083). The PSNR ranking from seed 42 is not a reliable win. Transformer seed 45 is the weak run: last-frame 20.63 / 0.342, rollout SSIM 0.168, prior residual 0.73. Hashdec2 stayed between 22.46 and 23.09 dB and between SSIM 0.514 and 0.572.

The architecture to take forward after Phase 0 is still `hashdec2`, now because of SSIM and stability. The next question is whether its untuned hash decoder has more to give.

## Phase 10: hash decoder hyperparameters

Status: done.

One factor at a time from hashdec2. Default: 4 levels, base 4, table 2^12, MLP 128, patch 4.

| model | change | params | last PSNR | last SSIM | rollout SSIM | prior residual |
|---|---|---|---|---|---|---|
| hashdec2 | default | 539,633 | 22.62 ± 0.27 | 0.539 ± 0.023 | 0.500 ± 0.031 | 0.50 |
| hash_l3 | 3 levels | 530,669 | 22.71 ± 0.22 | 0.561 ± 0.021 | 0.537 ± 0.045 | 0.56 |
| hash_l5 | 5 levels | 548,597 | 22.72 ± 0.16 | 0.565 ± 0.019 | 0.554 ± 0.026 | 0.58 |
| hash_t14 | table 2^14 | 637,937 | 22.64 ± 0.16 | 0.556 ± 0.012 | 0.543 ± 0.024 | 0.51 |
| hash_w256 | MLP width 256 | 583,921 | 22.72 ± 0.15 | **0.567 ± 0.015** | **0.559 ± 0.018** | 0.55 |
| hash_b2 | base resolution 2 | 539,633 | 22.72 ± 0.14 | 0.552 ± 0.016 | 0.514 ± 0.035 | 0.52 |
| hash_b8 | base resolution 8 | 539,633 | 22.73 ± 0.14 | 0.553 ± 0.016 | 0.516 ± 0.036 | 0.53 |
| hash_p2 | patch size 2 | 490,481 | **22.85 ± 0.25** | 0.532 ± 0.032 | 0.472 ± 0.055 | 0.45 |

Paired versus hashdec2:

| model | PSNR Δ | SSIM Δ | SSIM Wilcoxon p |
|---|---|---|---|
| hash_l3 | +0.10 ± 0.33 | +0.022 ± 0.028 | 0.312 |
| hash_l5 | +0.10 ± 0.31 | +0.026 ± 0.027 | 0.125 |
| hash_t14 | +0.03 ± 0.17 | +0.017 ± 0.015 | 0.062 |
| hash_w256 | +0.10 ± 0.26 | +0.028 ± 0.027 | 0.062 |
| hash_b2 | +0.10 ± 0.37 | +0.013 ± 0.032 | 0.438 |
| hash_b8 | +0.11 ± 0.36 | +0.014 ± 0.032 | 0.438 |
| hash_p2 | +0.23 ± 0.22 | −0.007 ± 0.025 | 0.812 |

Influence: the untuned decoder was already close to this sweep. No setting cleared a paired p < 0.05 bar. With five seeds, Wilcoxon p=0.062 means every seed moved the same way.

- **MLP width 256** is the SSIM pick of this sweep: 0.567 ± 0.015, and it beat default SSIM on all five seeds. The gain is +0.028, about one hashdec2 seed-std. Rollout SSIM also rose, 0.500 → 0.559.
- **Table 2^14** also raised SSIM on every seed, by a smaller +0.017, and it is the most stable SSIM (std 0.012). It costs 98 k extra parameters.
- **Levels 3 and 5** both sit near SSIM 0.56. Level count is not the bottleneck.
- **Base resolution 2 and 8** barely moved the scores. On 32×32 the default base 4 is enough.
- **Patch size 2** is the PSNR pick: 22.85 ± 0.25, +0.23 dB, Wilcoxon p=0.062. Last-frame SSIM did not rise (0.532), and rollout SSIM fell to 0.472. Seed 45 was the weak SSIM run (0.479). A finer patch grid helps intensity error more than structure.

Alpha stayed near the hashdec2 values. Most runs chose 0.007197 / 0.002683. hash_l5 moved `alpha_init` on three seeds, and seed 46 of that model had prior residual 0.77, still a live prior.

The expected +0.1–0.3 dB showed up only as a PSNR shift from patch size 2, and that shift is about one seed-std. The SSIM gains from a wider MLP are real in direction and small in size. Phase 3 and Phase 6 stay on the default hashdec2 decoder so those tests remain one change from the Phase 0 winner. `hash_w256` is the decoder setting to carry if a later run wants the extra SSIM.

## Phase 3: encoder ablation

Status: done.

Fixed: 2-layer transformer, default hash decoder, explicit future token, no loop, no experts.

| model | encoder | params | last PSNR | last SSIM | rollout SSIM | prior residual |
|---|---|---|---|---|---|---|
| hashdec2 | 3D CNN | 539,633 | 22.62 ± 0.27 | 0.539 ± 0.023 | 0.500 ± 0.031 | 0.50 |
| enc2d | per-frame 2D CNN | 530,129 | 22.77 ± 0.17 | 0.556 ± 0.015 | 0.524 ± 0.039 | 0.47 |
| encpatch | patch embedding only | 461,841 | **22.90 ± 0.11** | **0.570 ± 0.010** | **0.556 ± 0.011** | **0.41** |
| enc2d1d | 2D CNN + causal 1D time mix | 533,233 | 22.64 ± 0.11 | 0.532 ± 0.020 | 0.482 ± 0.081 | 0.51 |

Paired versus hashdec2:

| model | PSNR Δ | SSIM Δ | SSIM Wilcoxon p | SSIM t p |
|---|---|---|---|---|
| enc2d | +0.15 ± 0.33 | +0.017 ± 0.028 | 0.438 | 0.244 |
| encpatch | +0.28 ± 0.30 | +0.032 ± 0.027 | 0.125 | 0.059 |
| enc2d1d | +0.03 ± 0.32 | −0.007 ± 0.034 | 0.812 | 0.656 |

Influence: the 3D CNN’s temporal mixing is not needed on T=6. Removing it does not hurt. The strongest encoder in this test is no CNN at all.

- **encpatch** has the best mean PSNR and SSIM, the smallest seed variance, the best rollout SSIM, and the lowest prior residual. It lost last-frame SSIM only on seed 42, the seed where hashdec2 itself was strongest. The paired SSIM t-test is p=0.059. The gain is +0.032 SSIM and +0.28 dB, and the model is 78 k parameters smaller.
- **enc2d** is also at least as good as the 3D CNN: 22.77 / 0.556. A per-frame spatial CNN is enough. The later patch-only result shows that this CNN is optional.
- **enc2d1d** matches hashdec2 on the mean and is less stable on rollout (SSIM std 0.081). Seed 46 rollout SSIM fell to 0.364. Adding an explicit causal time mix on top of the transformer did not help.
- Smoke check: `enc2d`, `encpatch`, and `enc2d1d` have future leak 0. The 3D CNN still leaks a little.

Alpha for enc2d and encpatch stayed at 0.007197 / 0.002683 on every seed. enc2d1d chose `alpha_init=0.002683` on three seeds.

The clean Variant A in the guide used a per-frame 2D CNN. On this split, patch embedding alone is the better clean encoder. The transformer can do the temporal work, and the hash decoder can do the spatial upsampling, without a convolutional encoder in front.

## Phase 6: clean deformable ablation

Status: done.

Fixed: 3D CNN encoder, default hash decoder, no loop, no experts. This is the clean test that the earlier bundled table did not have.

| model | attention | params | last PSNR | last SSIM | rollout SSIM | prior residual |
|---|---|---|---|---|---|---|
| hashdec2 | 2-layer temporal self-attention | 539,633 | 22.62 ± 0.27 | 0.539 ± 0.023 | 0.500 ± 0.031 | 0.50 |
| def_spatial | spatial-only deformable + that transformer | 713,137 | 22.76 ± 0.08 | 0.543 ± 0.012 | 0.502 ± 0.023 | 0.45 |
| def_st | 2 untied spatio-temporal deformable layers | 489,841 | 22.42 ± 0.11 | 0.530 ± 0.006 | 0.493 ± 0.004 | 0.47 |

Paired versus hashdec2:

| model | PSNR Δ | SSIM Δ | SSIM Wilcoxon p | SSIM t p |
|---|---|---|---|---|
| def_spatial | +0.14 ± 0.23 | +0.004 ± 0.017 | 0.812 | 0.623 |
| def_st | −0.19 ± 0.27 | −0.009 ± 0.025 | 0.625 | 0.480 |

Influence: on T=6, deformable attention does not beat standard temporal self-attention once loop and experts are removed.

- **def_spatial** is a stable near-tie: SSIM 0.543 ± 0.012, PSNR 22.76 ± 0.08. The SSIM gap is +0.004, far inside 1 seed-std. It costs 173 k extra parameters. Prior residual is a bit lower (0.45).
- **def_st** is also stable (SSIM std 0.006) and slightly behind: 22.42 / 0.530. Replacing the RoPE transformer with two deformable layers did not help.
- Both deformable models kept live priors. Landweber-rollout means stayed near the phantom mean.

The earlier bundled rows could not support “deformable didn’t work.” This clean test can: at T=6, with hash decoding and no loop or experts, deformable attention is not the missing gain. The line can stay closed until the sequence is longer.

## Scoreboard of the clean program

| model | role | params | last PSNR | last SSIM |
|---|---|---|---|---|
| transformer | scaled paper | 1,007,713 | 22.19 ± 0.94 | 0.437 ± 0.083 |
| hashdec2 | Phase 0 winner | 539,633 | 22.62 ± 0.27 | 0.539 ± 0.023 |
| hash_w256 | best hash SSIM tweak | 583,921 | 22.72 ± 0.15 | 0.567 ± 0.015 |
| hash_p2 | best hash PSNR tweak | 490,481 | 22.85 ± 0.25 | 0.532 ± 0.032 |
| encpatch | best encoder | 461,841 | **22.90 ± 0.11** | **0.570 ± 0.010** |
| def_spatial | clean deformable | 713,137 | 22.76 ± 0.08 | 0.543 ± 0.012 |

`encpatch` versus the scaled paper transformer: SSIM +0.133, Wilcoxon p=0.062, t p=0.024. It won last-frame SSIM on all five seeds.

## Recommendation

1. **Architecture to take forward: `encpatch`.** Patch embedding, the explicit future token, a 2-layer RoPE causal transformer, and the default hash decoder. Last frame **22.90 ± 0.11 dB / SSIM 0.570 ± 0.010**, 461,841 parameters. It is the best mean SSIM and PSNR in this program, the most stable encoder, and smaller than hashdec2.
2. **Decoder tweak if SSIM is the only extra target: MLP width 256.** On the 3D CNN stack that change raised SSIM on every seed, to 0.567. It has not yet been combined with `encpatch`.
3. **Keep the 3D CNN only if a later T=20 check needs it.** On T=6 the convolutional encoder is optional, and its temporal mixing is not helping.
4. **Do not take deformable attention forward at T=6.** The clean test is a tie or a small loss, and `def_spatial` is larger.
5. **Do not treat seed-42 PSNR ranks as wins.** The paper transformer’s seed-42 score was its best seed.

The clean stack that this ablation supports:

```
Input: T frames
  → patch embedding
  → append explicit prediction token
  → 2-layer RoPE causal transformer
  → hash INR decoder
  → T+1 frames
```

That is three modules, each with one job. The prediction slot is the learned token that this code already used.

## Still parked

Experts, Mamba, loop versus untied depth, residual prediction, cross-attention query, separate heads, motion-field warping, and T=20 remain parked. The next useful combination, if another run is spent, is `encpatch` with hash MLP width 256. After that, a T=20 regime check is the place to reopen deformable attention.

## Influence log

- Phase 0: hashdec2 beats the scaled paper transformer on last-frame SSIM on every seed (+0.101 ± 0.076). PSNR is a tie within seed variance. Hashdec2 is the stabler prior. Seed 42 was optimistic for both models.
- Phase 10: hash hyperparameter changes moved last-frame SSIM by at most +0.028. MLP width 256 is the directional SSIM winner. Patch size 2 is the directional PSNR winner and did not raise SSIM.
- Phase 3: dropping the 3D CNN does not hurt. Patch embedding only (`encpatch`) is the best encoder here: 22.90 ± 0.11 dB / SSIM 0.570 ± 0.010, 461,841 parameters. A causal 1D time mix on a 2D CNN did not help.
- Phase 6: clean deformable attention did not beat standard 2-layer self-attention. Spatial deformable is a stable SSIM tie at higher parameter count. Spatio-temporal deformable is slightly behind.

Raw tables: `outputs/clean_ablation.txt`. Per-seed runs: `outputs/clean/<model>/seed_<k>/`.
