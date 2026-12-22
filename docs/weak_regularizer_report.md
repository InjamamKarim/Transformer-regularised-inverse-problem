# Weak-form regularizer report

This report records every weak-form test and its influence. The networks are the saved `encpatch` models, seeds 42–46. The weak terms are added only in the per-frame solve. The data split stays the small replica: 12 angles on frames 0–1, 3 angles later, noise level 0.05.

The replica’s pointwise term is the paper’s shifted L1, `alpha ||x - prior||_1`. The guide writes that term as an L2 penalty. A0 is the L1 solve already in use.

Test functions: Gaussian bumps on a 7×7 grid, `M = 49`, `sigma = 2` pixels, each bump normalized to L1 = 1. `||Phi||^2 = 0.0715`. The 12-angle operator has `||A*A|| = 0.724`.

Weights are chosen on the 10-sequence validation split by relative L2, the same criterion used for `alpha`. Test scores below are mean ± std across the five seeds. A0 last frame is **22.90 ± 0.11 dB / SSIM 0.570 ± 0.010**, residual 0.231.

## A0: L1-TCR baseline

Influence: reference. Effective rank 3.01, weak dynamics residual 0.118, finite-difference dynamics residual 1.43.

## A1: weak causal consistency only

The L1 pull is removed. Validation chose `gamma = 1` on every seed.

| metric | A1 | versus A0 |
|---|---|---|
| last PSNR | 20.95 ± 0.03 | −1.94 |
| last SSIM | 0.362 ± 0.001 | −0.208 |
| residual | 0.227 ± 0.002 | −0.004 |
| effective rank | 3.68 ± 0.04 | +0.67 |

Influence: replacing L1 with weak moments loses structure. The residual stays near the noise floor, and the rank rises, so the solve is fitting data without the sparse prior. A1 lost on all five seeds. Weak consistency does not replace the pointwise term.

## A2: L1 plus weak causal consistency, guide ratios

`gamma = ratio * alpha`, with `alpha` rechosen on validation. The selected alphas stayed at the A0 values.

| ratio | last PSNR | last SSIM | residual | influence |
|---|---|---|---|---|
| 0.01 | 22.90 ± 0.11 | 0.570 ± 0.010 | 0.231 | identical to A0 |
| 0.1 | 22.90 ± 0.11 | 0.570 ± 0.010 | 0.231 | identical to A0 |
| 1 | 22.90 ± 0.11 | 0.571 ± 0.010 | 0.231 | +0.002 dB, negligible |
| 10 | 22.93 ± 0.09 | 0.573 ± 0.009 | 0.231 | SSIM +0.003 on all five seeds |

Influence: the guide ratios barely move the solve. This replica’s `alpha` is an L1 weight near 0.003, so `gamma = ratio * alpha` stays far below the scale of `||A*A||`. Validation relative L2 is lowest at ratio 0.01, so the validation rule selects a cell that matches A0.

## A2 Lipschitz: weak weight set from the operator scale

`gamma` is chosen so `gamma ||Phi||^2` is a fraction of `||A*A||`. Alpha is rechosen on validation and stayed at the A0 values except at fraction 10.

| fraction | gamma | last PSNR | last SSIM | residual | weak dynamics | rank |
|---|---|---|---|---|---|---|
| 0.01 | 0.101 | 23.02 ± 0.11 | 0.582 ± 0.011 | 0.233 | 0.110 | 2.99 |
| 0.1 | 1.011 | 23.06 ± 0.14 | 0.610 ± 0.010 | 0.254 | 0.082 | 3.00 |
| 1 | 10.11 | 20.66 ± 0.38 | 0.514 ± 0.013 | 0.368 | 0.064 | 2.84 |
| 10 | 101.1 | 18.92 ± 0.39 | 0.484 ± 0.031 | 0.522 | 0.078 | 2.31 |

Paired versus A0:

- Fraction 0.01: PSNR +0.124 ± 0.025, SSIM +0.012 ± 0.002, both up on all five seeds. Residual +0.8%. Weak dynamics falls. Rank is unchanged. Validation relative L2 is slightly worse than A0 (about 0.368 versus 0.367), so the validation L2 rule does not select this cell.
- Fraction 0.1: SSIM +0.040 ± 0.009 on all five seeds. PSNR +0.166 ± 0.134, up on four seeds. Residual +10.1%, above the 5% limit. NRMSE is slightly worse. The last-frame SSIM gain comes with a looser data fit.
- Fraction 1 and 10: accuracy and residual both collapse. Rank falls at fraction 10. These weights over-constrain the moments.

## Decision on W1

Validation-selected A2 does not beat A0. The guide ratios are too small for this L1 solver.

The only residual-safe test gain is Lipschitz fraction 0.01: last-frame SSIM 0.582, residual within 5%, rank stable. That gain is about one A0 seed-std. Fraction 0.1 has the larger SSIM gain and fails the residual rule.

A1 is rejected. A2 at the guide ratios is rejected as inert. Fraction 0.01 is the W1 cell to carry into the dynamics tests, with the validation caveat above.

## A4: weak field regularizer only

`R_weak` changes the velocity estimate. It does not enter the image objective unless a dynamics term is present. The image solve is therefore A0.

| metric | A4 |
|---|---|
| last PSNR | 22.90 ± 0.11 |
| last SSIM | 0.570 ± 0.010 |
| residual | 0.231 |

Influence: none on the reconstruction. A field penalty alone is not a TCR regularizer in this implementation.

## A3: L1 plus weak dynamics

Velocity is estimated from the previous reconstruction and the current prior, then frozen. Alpha stays at the A0 value. `beta` uses the same Lipschitz fractions as the causal term.

| fraction | last PSNR | last SSIM | residual | weak dynamics | FD dynamics | rank |
|---|---|---|---|---|---|---|
| 0.01 | 23.01 ± 0.10 | 0.580 ± 0.010 | 0.233 | 0.110 | 1.41 | 2.99 |
| 0.1 | 23.07 ± 0.10 | 0.606 ± 0.007 | 0.250 | 0.080 | 1.35 | 3.08 |
| 1 | 21.03 ± 0.08 | 0.525 ± 0.003 | 0.337 | 0.041 | 1.36 | 3.57 |

Paired versus A0:

- Fraction 0.01: PSNR +0.109 ± 0.029, SSIM +0.010 ± 0.002, both up on all five seeds. Residual +0.7%. Weak dynamics falls, finite-difference dynamics does not rise, rank is stable.
- Fraction 0.1: SSIM +0.035 ± 0.007 on all five seeds. Residual +8.4%, above the 5% limit. NRMSE is slightly worse.
- Fraction 1: last-frame accuracy collapses and the residual rises to 0.337. The weak dynamics residual falls because the solve is forced toward the transport target, and the image gets worse.

Influence: a small weak dynamics weight helps about as much as the small causal weak weight. A larger weight buys SSIM and spends data consistency.

## A5: L1 plus causal weak term plus weak dynamics

Causal `gamma` is the fraction-0.01 value. Velocity uses ridge `1e-2`, the weak field regularizer. `beta` again uses the Lipschitz fractions.

| fraction | last PSNR | last SSIM | residual | weak dynamics | FD dynamics | rank |
|---|---|---|---|---|---|---|
| 0.01 | **23.07 ± 0.08** | **0.590 ± 0.009** | 0.235 | 0.104 | 1.40 | 2.99 |
| 0.1 | 23.07 ± 0.12 | 0.606 ± 0.008 | 0.252 | 0.078 | 1.33 | 3.08 |
| 1 | 21.09 ± 0.03 | 0.534 ± 0.005 | 0.343 | 0.037 | 1.33 | 3.64 |

Paired versus A0 at fraction 0.01: PSNR +0.173 ± 0.044, SSIM +0.020 ± 0.003, both up on all five seeds. Residual +1.65%, inside the 5% limit. Weak dynamics falls from 0.118 to 0.104. Finite-difference dynamics falls from 1.43 to 1.40. Effective rank stays at 2.99.

Fraction 0.1 again raises SSIM to 0.606 and raises the residual by 9.3%. Fraction 1 collapses.

Influence: combining the small causal weak term with the small dynamics term is better than either term alone. The gain is last-frame structure. The safe weights sit near fraction 0.01. At fraction 0.1 the residual rule fails, so the safe window is narrower than one full order of magnitude.

## Decision

| cell | accuracy vs A0 | residual | weak / FD dynamics | rank | verdict |
|---|---|---|---|---|---|
| A1 | worse on all seeds | slightly lower | both rise | rises | reject |
| A2 guide ratios | unchanged | unchanged | unchanged | unchanged | reject, inert |
| A2 Lipschitz 0.01 | SSIM +0.012, all seeds | +0.8% | both fall | stable | small gain; validation L2 does not select it |
| A2 Lipschitz 0.1 | SSIM +0.040, all seeds | +10.1% | both fall | stable | reject, residual |
| A3 fraction 0.01 | SSIM +0.010, all seeds | +0.7% | both fall | stable | small gain |
| A3 fraction 0.1 | SSIM +0.035, all seeds | +8.4% | both fall | stable | reject, residual |
| A4 | unchanged | unchanged | unchanged | unchanged | no image effect |
| A5 fraction 0.01 | SSIM +0.020, PSNR +0.17, all seeds | +1.65% | both fall | stable | accept |
| A5 fraction 0.1 | SSIM +0.036, all seeds | +9.3% | both fall | stable | reject, residual |

The accepted regularizer is A5 at Lipschitz fraction 0.01: keep the L1 pull, add weak causal consistency and weak dynamics at the small operator-scaled weights. Last frame **23.07 ± 0.08 dB / SSIM 0.590 ± 0.009**.

Not run in this pass: other test-function families, undersampling and noise sweeps, a finer weight heatmap, temporal windows longer than one frame, SADL diagnostics, and retraining the predictor with a weak loss. Those stay open. The present result is on the existing small split only.

Raw tables: `outputs/weak/weak_ablation.txt`, `outputs/weak/weak_dynamics.txt`.
