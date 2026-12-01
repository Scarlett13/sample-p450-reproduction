# Report

**Status.** The simulation numbers below come from a 20-trial run labelled
"SMOKE RUN, not a result". They show that the pipeline works; they are not results. The
1,000-trial study and the 200-trial sensitivity runs have not been run yet. The
model-quality section is complete: it does not depend on the number of trials.
The result tables were read from `results/smoke20` by a script. Figures in the
text that come from elsewhere (the full-data kernel fit, the Matern MAEs, the
n_jobs timing table) are earlier one-off measurements and say so.

## How to read the intervals

Every interval states its method and its unit, in the tables and in every CSV
(spec 2.3). The label is part of the interval object in `src/intervals.py`, so
it cannot be left off.

- **bootstrap over trials**: percentile, 10,000 resamples of whole trials,
  seed 0. Used for curves, means, medians, paired differences and per-fit
  diagnostics. Fits inside one trial are not independent, so trials are resampled, never fits.
- **Wilson over trials**: fractions of trials.
- **Wilson over sequences**: accuracy, precision and recall of one seed or block.
- **t-interval over seeds**: model-quality means over 10 fold assignments.
- **range over blocks**: min to max over the 8 blocks. Not a confidence interval.
- **Welch t-interval over seeds**: the leaky gap.

## Targets

Both targets are constants in `src/dataset.py`, compared with >=. They are never
recomputed, so a numpy change cannot move them. The loader refuses a data set in
which the counts differ.

| Target | Value | Definition | Sequences meeting it |
|---|---|---|---|
| Paper | 61.88 C | 39.2 + 0.9 x 25.2 | 3 of 518 |
| Soft | 58.80 C | 95th percentile (58.71), rounded up to the nearest observed value | 10 of 518 |

## GP kernel: fitted, not tuned

Both models use `DotProduct(sigma_0=1) + WhiteKernel(noise_level=1)`. These are
starting values. Each fit maximises the log marginal likelihood of its own
training data, as the reference does. No setting is searched, and none is chosen
from a test fold. On the full data the regressor settles at sigma_0 = 41.5 and
noise_level = 6.4, and the classifier's probabilities span 0.0002 to 0.992
(earlier one-off measurement, quoted in spec 2.3). They are much narrower early in a trial, when few rows are revealed.

## Model quality (complete: seeds 0-9, all 24 holdouts considered)

Metrics are computed once over pooled out-of-fold predictions, never averaged over
folds. Random 10-fold is the LEAKY BASELINE, shown only as a contrast.
Skipped holdout: block 3 parent 2: 2 test rows, fewer than 20.

Intervals in this table: split-to-split variation only, NOT sampling variation of the 518 sequences; this is not a confidence interval on the model's accuracy.

| Split | Metric | GP | Baseline (logistic / ridge) | Interval |
|---|---|---|---|---|
| buffered grouped 10-fold | balanced_accuracy | 0.805 [0.802, 0.808] | 0.806 [0.803, 0.809] | t-interval over seeds |
| buffered grouped 10-fold | auroc | 0.884 [0.881, 0.886] | 0.883 [0.880, 0.885] | t-interval over seeds |
| buffered grouped 10-fold | accuracy | 0.827 [0.825, 0.829] | 0.828 [0.826, 0.830] | t-interval over seeds |
| buffered grouped 10-fold | precision | 0.780 [0.776, 0.784] | 0.782 [0.778, 0.785] | t-interval over seeds |
| buffered grouped 10-fold | recall | 0.726 [0.720, 0.731] | 0.727 [0.721, 0.733] | t-interval over seeds |
| buffered grouped 10-fold | mae | 2.171 [2.137, 2.206] | 2.178 [2.144, 2.213] | t-interval over seeds |
| buffered grouped 10-fold | rmse | 2.785 [2.748, 2.822] | 2.792 [2.754, 2.830] | t-interval over seeds |
| buffered grouped 10-fold | pearson_r | 0.796 [0.791, 0.802] | 0.796 [0.790, 0.801] | t-interval over seeds |
| buffered grouped 10-fold | spearman_rho | 0.782 [0.776, 0.787] | 0.782 [0.776, 0.788] | t-interval over seeds |
| block-holdout (23 usable holdouts, pooled per block) | balanced_accuracy | 0.721 [0.597, 0.798] | 0.723 [0.597, 0.798] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | auroc | 0.802 [0.647, 0.888] | 0.803 [0.646, 0.888] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | accuracy | 0.747 [0.629, 0.819] | 0.749 [0.629, 0.819] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | precision | 0.659 [0.486, 0.763] | 0.662 [0.486, 0.763] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | recall | 0.626 [0.471, 0.722] | 0.627 [0.465, 0.722] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | mae | 3.390 [2.379, 5.119] | 3.371 [2.404, 5.000] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | rmse | 4.174 [3.005, 5.975] | 4.145 [3.031, 5.849] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | pearson_r | 0.575 [0.243, 0.767] | 0.578 [0.267, 0.765] | range over blocks |
| block-holdout (23 usable holdouts, pooled per block) | spearman_rho | 0.564 [0.185, 0.760] | 0.566 [0.210, 0.760] | range over blocks |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | balanced_accuracy | 0.823 [0.818, 0.829] | 0.824 [0.818, 0.829] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | auroc | 0.895 [0.893, 0.897] | 0.894 [0.892, 0.895] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | accuracy | 0.842 [0.837, 0.846] | 0.842 [0.837, 0.847] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | precision | 0.794 [0.787, 0.801] | 0.794 [0.787, 0.801] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | recall | 0.758 [0.748, 0.767] | 0.758 [0.748, 0.768] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | mae | 2.085 [2.065, 2.104] | 2.089 [2.069, 2.108] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | rmse | 2.712 [2.684, 2.740] | 2.716 [2.688, 2.744] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | pearson_r | 0.806 [0.802, 0.810] | 0.806 [0.801, 0.810] | t-interval over seeds |
| plain random 10-fold - LEAKY BASELINE, a contrast only, never a result | spearman_rho | 0.791 [0.787, 0.795] | 0.791 [0.787, 0.795] | t-interval over seeds |

Sequence sampling is a different question and is kept apart. For example, GP
accuracy in buffered grouped CV, seed 0: 0.828 [0.793, 0.858]
(Wilson over sequences). Every per-seed and per-block row in the CSVs has its own.

### Block-holdout, all 8 values (GP)

| Block | Rows | Balanced acc. | AUROC | Accuracy, sequence sampling | MAE (C) | Pearson r |
|---|---|---|---|---|---|---|
| block 0 | 518 | 0.597 | 0.647 | 0.629 [0.587, 0.670] (Wilson over sequences) | 4.52 | 0.424 |
| block 1 | 518 | 0.759 | 0.843 | 0.788 [0.750, 0.821] (Wilson over sequences) | 3.09 | 0.640 |
| block 2 | 518 | 0.798 | 0.888 | 0.819 [0.783, 0.849] (Wilson over sequences) | 3.32 | 0.566 |
| block 3 | 516 | 0.751 | 0.838 | 0.779 [0.741, 0.813] (Wilson over sequences) | 5.12 | 0.243 |
| block 4 | 518 | 0.622 | 0.728 | 0.664 [0.622, 0.703] (Wilson over sequences) | 2.38 | 0.767 |
| block 5 | 518 | 0.771 | 0.859 | 0.795 [0.759, 0.828] (Wilson over sequences) | 2.66 | 0.704 |
| block 6 | 518 | 0.694 | 0.767 | 0.710 [0.670, 0.748] (Wilson over sequences) | 2.95 | 0.671 |
| block 7 | 518 | 0.776 | 0.848 | 0.795 [0.759, 0.828] (Wilson over sequences) | 3.09 | 0.588 |

### The leaky gap

Random 10-fold minus buffered grouped 10-fold. A positive gap in balanced accuracy,
AUROC or a correlation, and a negative gap in MAE or RMSE, is accuracy that comes
from near-duplicate matching. Welch, because the two splits' seeds are unrelated.
Split-to-split variation only.

| Model | Metric | Random (leaky) | Grouped | Gap | Interval |
|---|---|---|---|---|---|
| gp | balanced_accuracy | 0.823 | 0.805 | +0.018 | [+0.013, +0.024] (Welch t-interval over seeds) |
| gp | auroc | 0.895 | 0.884 | +0.011 | [+0.009, +0.014] (Welch t-interval over seeds) |
| gp | mae | 2.085 | 2.171 | -0.087 | [-0.124, -0.049] (Welch t-interval over seeds) |
| gp | rmse | 2.712 | 2.785 | -0.073 | [-0.116, -0.030] (Welch t-interval over seeds) |
| gp | pearson_r | 0.806 | 0.796 | +0.010 | [+0.003, +0.016] (Welch t-interval over seeds) |
| gp | spearman_rho | 0.791 | 0.782 | +0.009 | [+0.003, +0.016] (Welch t-interval over seeds) |
| baseline | balanced_accuracy | 0.824 | 0.806 | +0.018 | [+0.011, +0.024] (Welch t-interval over seeds) |
| baseline | auroc | 0.894 | 0.883 | +0.011 | [+0.008, +0.014] (Welch t-interval over seeds) |
| baseline | mae | 2.089 | 2.178 | -0.089 | [-0.127, -0.052] (Welch t-interval over seeds) |
| baseline | rmse | 2.716 | 2.792 | -0.076 | [-0.120, -0.032] (Welch t-interval over seeds) |
| baseline | pearson_r | 0.806 | 0.796 | +0.010 | [+0.003, +0.016] (Welch t-interval over seeds) |
| baseline | spearman_rho | 0.791 | 0.782 | +0.009 | [+0.003, +0.016] (Welch t-interval over seeds) |

Every one of the 892 model-quality fits is recorded in `model_quality_fits.csv`
and logged at INFO. ConvergenceWarnings caught: 0.

## Simulation (20 trials per strategy, SMOKE RUN, not a result)

Rounds before a trial's first active count as 39.2 C. `primary_curve.png` has the
primary panel, the reference-style secondary panel (only trials that have found
an active) and the number of trials behind each of its points.

### Means

| Statistic | Role | Strategy | Mean | Interval |
|---|---|---|---|---|
| area under the best-so-far curve (C) | primary | random | 59.09 | [57.96, 60.16] (bootstrap over trials) |
| area under the best-so-far curve (C) | primary | ucb | 55.98 | [54.74, 57.31] (bootstrap over trials) |
| area under the best-so-far curve (C) | primary | ucb_positive | 62.01 | [61.58, 62.44] (bootstrap over trials) |
| area under the best-so-far curve (C) | primary | expected_ucb | 61.39 | [60.83, 61.94] (bootstrap over trials) |
| final best T50 (C) | secondary | random | 61.75 | [60.75, 62.68] (bootstrap over trials) |
| final best T50 (C) | secondary | ucb | 60.38 | [58.17, 62.42] (bootstrap over trials) |
| final best T50 (C) | secondary | ucb_positive | 64.40 | [64.40, 64.40] (bootstrap over trials) |
| final best T50 (C) | secondary | expected_ucb | 64.40 | [64.40, 64.40] (bootstrap over trials) |

### Primary paired test: area under the best-so-far curve (C)

Wilcoxon signed-rank (Pratt), paired by seed, differences under 1e-9 C counted as
ties, one Holm family of six.

| Pair | Median difference | Interval | Ties | p (Pratt) | p Holm | p (drop zeros) | p Holm (drop zeros) | Rules disagree |
|---|---|---|---|---|---|---|---|---|
| random - ucb | +3.75 | [2.36, 6.24] (bootstrap over trials) | 0/20 | 0.0014 | 0.0029 | 0.0014 | 0.0029 | no |
| random - ucb_positive | -2.63 | [-4.34, -1.38] (bootstrap over trials) | 0/20 | 4.8e-05 | 0.00029 | 4.8e-05 | 0.00029 | no |
| random - expected_ucb | -1.88 | [-2.64, -1.08] (bootstrap over trials) | 0/20 | 0.00021 | 0.00063 | 0.00021 | 0.00063 | no |
| ucb - ucb_positive | -6.07 | [-7.74, -4.44] (bootstrap over trials) | 0/20 | 8.8e-05 | 0.00044 | 8.8e-05 | 0.00044 | no |
| ucb - expected_ucb | -5.28 | [-7.24, -3.81] (bootstrap over trials) | 0/20 | 0.0001 | 0.00044 | 0.0001 | 0.00044 | no |
| ucb_positive - expected_ucb | +0.19 | [-0.37, 1.35] (bootstrap over trials) | 0/20 | 0.17 | 0.17 | 0.17 | 0.17 | no |

### Secondary: final best T50 (C), own Holm family

Ties are expected here and are the result, not a defect. A pair that ties on every
seed has p = 1.

| Pair | Median difference | Interval | Ties | p (Pratt) | p Holm | p (drop zeros) | p Holm (drop zeros) | Rules disagree |
|---|---|---|---|---|---|---|---|---|
| random - ucb | +0.00 | [-2.00, 4.30] (bootstrap over trials) | 2/20 | 0.60 | 1.00 | 0.54 | 1.00 | no |
| random - ucb_positive | -2.00 | [-3.65, -1.20] (bootstrap over trials) | 4/20 | 0.00017 | 0.001 | 0.00041 | 0.0025 | no |
| random - expected_ucb | -2.00 | [-3.65, -1.20] (bootstrap over trials) | 4/20 | 0.00017 | 0.001 | 0.00041 | 0.0025 | no |
| ucb - ucb_positive | -0.60 | [-8.45, 0.00] (bootstrap over trials) | 10/20 | 0.0019 | 0.0075 | 0.0049 | 0.02 | no |
| ucb - expected_ucb | -0.60 | [-8.45, 0.00] (bootstrap over trials) | 10/20 | 0.0019 | 0.0075 | 0.0049 | 0.02 | no |
| ucb_positive - expected_ucb | +0.00 | [0.00, 0.00] (bootstrap over trials) | 20/20 | 1.00 | 1.00 | 1.00 | 1.00 | no |

In this run the two rules agree on every pair.

### Secondary: reached the target, exact McNemar, one Holm family per target

The number of experiments to a target is censored, so it gets no rank test.

| Target | Pair (A - B) | only A | only B | Difference in fraction | Interval | p | p Holm |
|---|---|---|---|---|---|---|---|
| 61.88 | random - ucb | 5 | 5 | +0.00 | [-0.30, 0.30] (bootstrap over trials) | 1.00 | 1.00 |
| 61.88 | random - ucb_positive | 0 | 8 | -0.40 | [-0.60, -0.20] (bootstrap over trials) | 0.0078 | 0.047 |
| 61.88 | random - expected_ucb | 0 | 8 | -0.40 | [-0.60, -0.20] (bootstrap over trials) | 0.0078 | 0.047 |
| 61.88 | ucb - ucb_positive | 0 | 8 | -0.40 | [-0.60, -0.20] (bootstrap over trials) | 0.0078 | 0.047 |
| 61.88 | ucb - expected_ucb | 0 | 8 | -0.40 | [-0.60, -0.20] (bootstrap over trials) | 0.0078 | 0.047 |
| 61.88 | ucb_positive - expected_ucb | 0 | 0 | +0.00 | [0.00, 0.00] (bootstrap over trials) | 1.00 | 1.00 |
| 58.80 | random - ucb | 7 | 2 | +0.25 | [-0.05, 0.50] (bootstrap over trials) | 0.18 | 0.72 |
| 58.80 | random - ucb_positive | 0 | 3 | -0.15 | [-0.30, 0.00] (bootstrap over trials) | 0.25 | 0.75 |
| 58.80 | random - expected_ucb | 0 | 3 | -0.15 | [-0.30, 0.00] (bootstrap over trials) | 0.25 | 0.75 |
| 58.80 | ucb - ucb_positive | 0 | 8 | -0.40 | [-0.60, -0.20] (bootstrap over trials) | 0.0078 | 0.047 |
| 58.80 | ucb - expected_ucb | 0 | 8 | -0.40 | [-0.60, -0.20] (bootstrap over trials) | 0.0078 | 0.047 |
| 58.80 | ucb_positive - expected_ucb | 0 | 0 | +0.00 | [0.00, 0.00] (bootstrap over trials) | 1.00 | 1.00 |

### Experiments to each target

| Strategy | Target | n_reached | Fraction | Median among reachers | Interval of the median |
|---|---|---|---|---|---|
| random | 61.88 | 12/20 | 0.60 [0.39, 0.78] (Wilson over trials) | 51.0 | too few to summarise (n_reached < 20) |
| random | 58.80 | 17/20 | 0.85 [0.64, 0.95] (Wilson over trials) | 27.0 | too few to summarise (n_reached < 20) |
| ucb | 61.88 | 12/20 | 0.60 [0.39, 0.78] (Wilson over trials) | 71.0 | too few to summarise (n_reached < 20) |
| ucb | 58.80 | 12/20 | 0.60 [0.39, 0.78] (Wilson over trials) | 64.5 | too few to summarise (n_reached < 20) |
| ucb_positive | 61.88 | 20/20 | 1.00 [0.84, 1.00] (Wilson over trials) | 24.0 | [15.5, 29.5] (bootstrap over trials) |
| ucb_positive | 58.80 | 20/20 | 1.00 [0.84, 1.00] (Wilson over trials) | 18.5 | [14.5, 23.5] (bootstrap over trials) |
| expected_ucb | 61.88 | 20/20 | 1.00 [0.84, 1.00] (Wilson over trials) | 24.5 | [21.5, 39.5] (bootstrap over trials) |
| expected_ucb | 58.80 | 20/20 | 1.00 [0.84, 1.00] (Wilson over trials) | 21.0 | [16.5, 30.5] (bootstrap over trials) |

### Fallbacks and blind start

Random fits no model, so no fallback applies to it. The expected number of draws
before the first active is 1.76 (spec 2.5). Per-trial values: `fallbacks_per_trial.csv`.

| Strategy | Quantity | Value | Interval | n |
|---|---|---|---|---|
| random | fraction of trials that never found an active | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |
| random | rounds before the first active, mean over trials that found one | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| random | rounds before the first active, median over trials that found one | 1.00 | [0.00, 1.50] (bootstrap over trials) | 20 |
| ucb | fraction of trials that never found an active | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |
| ucb | rounds before the first active, mean over trials that found one | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| ucb | rounds before the first active, median over trials that found one | 1.00 | [0.00, 1.50] (bootstrap over trials) | 20 |
| ucb | NO_ACTIVE_YET: mean rounds per trial | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| ucb | NO_ACTIVE_YET: fraction of trials in which it ever fired | 0.55 | [0.34, 0.74] (Wilson over trials) | 20 |
| ucb | ALL_ACTIVE: mean rounds per trial | 0.00 | [0.00, 0.00] (bootstrap over trials) | 20 |
| ucb | ALL_ACTIVE: fraction of trials in which it ever fired | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |
| ucb | EMPTY_POSITIVE_SET: mean rounds per trial | 0.00 | [0.00, 0.00] (bootstrap over trials) | 20 |
| ucb | EMPTY_POSITIVE_SET: fraction of trials in which it ever fired | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |
| ucb_positive | fraction of trials that never found an active | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |
| ucb_positive | rounds before the first active, mean over trials that found one | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| ucb_positive | rounds before the first active, median over trials that found one | 1.00 | [0.00, 1.50] (bootstrap over trials) | 20 |
| ucb_positive | NO_ACTIVE_YET: mean rounds per trial | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| ucb_positive | NO_ACTIVE_YET: fraction of trials in which it ever fired | 0.55 | [0.34, 0.74] (Wilson over trials) | 20 |
| ucb_positive | ALL_ACTIVE: mean rounds per trial | 0.60 | [0.25, 1.05] (bootstrap over trials) | 20 |
| ucb_positive | ALL_ACTIVE: fraction of trials in which it ever fired | 0.45 | [0.26, 0.66] (Wilson over trials) | 20 |
| ucb_positive | EMPTY_POSITIVE_SET: mean rounds per trial | 1.50 | [0.70, 2.55] (bootstrap over trials) | 20 |
| ucb_positive | EMPTY_POSITIVE_SET: fraction of trials in which it ever fired | 0.70 | [0.48, 0.85] (Wilson over trials) | 20 |
| expected_ucb | fraction of trials that never found an active | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |
| expected_ucb | rounds before the first active, mean over trials that found one | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| expected_ucb | rounds before the first active, median over trials that found one | 1.00 | [0.00, 1.50] (bootstrap over trials) | 20 |
| expected_ucb | NO_ACTIVE_YET: mean rounds per trial | 1.35 | [0.60, 2.25] (bootstrap over trials) | 20 |
| expected_ucb | NO_ACTIVE_YET: fraction of trials in which it ever fired | 0.55 | [0.34, 0.74] (Wilson over trials) | 20 |
| expected_ucb | ALL_ACTIVE: mean rounds per trial | 0.60 | [0.25, 1.05] (bootstrap over trials) | 20 |
| expected_ucb | ALL_ACTIVE: fraction of trials in which it ever fired | 0.45 | [0.26, 0.66] (Wilson over trials) | 20 |
| expected_ucb | EMPTY_POSITIVE_SET: mean rounds per trial | 0.00 | [0.00, 0.00] (bootstrap over trials) | 20 |
| expected_ucb | EMPTY_POSITIVE_SET: fraction of trials in which it ever fired | 0.00 | [0.00, 0.16] (Wilson over trials) | 20 |

## GP noise term at its lower bound (20 trials per strategy)

Every fit in the loop is in `fits.csv`. The kernel, its bounds and the optimiser are
unchanged, as in the reference. "At the bound" means within 1% of 1e-05.

| Strategy | Quantity | Value | Interval | Fits or rounds | Warnings caught |
|---|---|---|---|---|---|
| ucb | fraction of regressor fits with noise_level at its lower bound | 0.1418 | [0.0981, 0.1893] (bootstrap over trials) | 1953 | 277 |
| ucb | median predictive sigma over candidates (C) | 8.10 | [7.55, 8.67] (bootstrap over trials) | 1953 |  |
| ucb_positive | fraction of classifier fits with noise_level at its lower bound | 0.0005 | [0.0000, 0.0016] (bootstrap over trials) | 1941 | 1 |
| ucb_positive | fraction of regressor fits with noise_level at its lower bound | 0.0614 | [0.0435, 0.0809] (bootstrap over trials) | 1953 | 121 |
| ucb_positive | median predictive sigma over candidates (C) | 4.15 | [3.73, 4.56] (bootstrap over trials) | 1953 |  |
| expected_ucb | fraction of classifier fits with noise_level at its lower bound | 0.0000 | [0.0000, 0.0000] (bootstrap over trials) | 1941 | 0 |
| expected_ucb | fraction of regressor fits with noise_level at its lower bound | 0.0722 | [0.0495, 0.0961] (bootstrap over trials) | 1953 | 141 |
| expected_ucb | median predictive sigma over candidates (C) | 4.39 | [3.95, 4.61] (bootstrap over trials) | 1953 |  |

By round (`noise_bound_by_round.csv`, `noise_lower_bound_by_round.png`), regressor fits:

| Strategy | Peak fraction | Interval | At experiment | Last experiment with any |
|---|---|---|---|---|
| ucb | 0.35 | [0.15, 0.55] (bootstrap over trials) | 31 | 100 |
| ucb_positive | 0.40 | [0.20, 0.60] (bootstrap over trials) | 14 | 35 |
| expected_ucb | 0.45 | [0.25, 0.65] (bootstrap over trials) | 17 | 46 |

Regressor fits by the number of actives they were fitted on, strategies pooled
(descriptive counts of this run, no inference):

| Actives | Fits | within 1% of the bound | below 1e-3 | median sigma_0 |
|---|---|---|---|---|
| 1-2 | 590 | 9% | 38% | 46.7 |
| 3-5 | 747 | 27% | 95% | 45.5 |
| 6-10 | 772 | 26% | 81% | 44.6 |
| 11-25 | 1259 | 7% | 16% | 43.2 |
| 26-100 | 2491 | 0% | 0% | 40.2 |

The 1% flag undercounts the collapse: fits on few actives mostly have a noise_level
far below 1e-3 without being within 1% of 1e-05.

Median predictive sigma over candidates:

| Strategy | Experiment | Median sigma (C) | Interval |
|---|---|---|---|
| ucb | 10 | 10.8 | [10.2, 12.7] (bootstrap over trials) |
| ucb | 30 | 9.2 | [8.5, 9.8] (bootstrap over trials) |
| ucb | 100 | 4.3 | [4.1, 4.4] (bootstrap over trials) |
| ucb_positive | 10 | 11.2 | [10.2, 11.7] (bootstrap over trials) |
| ucb_positive | 30 | 4.8 | [4.2, 5.5] (bootstrap over trials) |
| ucb_positive | 100 | 2.9 | [2.7, 3.3] (bootstrap over trials) |
| expected_ucb | 10 | 11.2 | [10.5, 11.6] (bootstrap over trials) |
| expected_ucb | 30 | 6.3 | [5.7, 7.3] (bootstrap over trials) |
| expected_ucb | 100 | 3.2 | [2.8, 3.5] (bootstrap over trials) |

A collapsed noise term does not make sigma zero here. Most candidates lie in
directions the few training rows do not span, and there the prior variance, driven
by sigma_0, dominates. So UCB is not close to greedy on this measure. This is the
median over candidates; sigma at the chosen candidate is not recorded.

## Sensitivity runs

Seven runs change one thing each: the Matern kernel, the 24-dim encoding, and
N_init in {1, 3, 5, 10, 15}. Official runs use four strategies, 200 trials and seeds
0-199, are labelled as reduced-trial runs, and refuse a baseline that is not the
main study. Each is compared with the main study restricted to the same seeds.

**Criterion.** The ranking has moved when a pair's median AUC difference changes
sign. A p-value crossing 0.05 is a threshold artefact, so it is flagged and never
decides. Power is matched: both sides use the same seeds, so a change in
significance cannot come from trial count.

**Specification error found during implementation.** As first specified, the Matern
regressor could not work. The kernel has unit variance and a zero-mean prior while
T50 is near 50 C, so the fit called everything noise (noise_level 1,900-2,400, about
the mean square of T50) and predicted 0 C for every candidate, an MAE near 50 C. The
linear kernel never has this problem because the 259 constant columns act as an
intercept. The regressor is therefore fitted with normalize_y (spec 3.6). The reason
is structural: otherwise the two kernels would differ in mean handling as well as in
covariance form. The MAEs measured once during implementation (4.2 / 3.6 / 3.0 / 1.8 C at 5 / 10 / 30 / 100 actives)
confirm the argument and are not its basis. No other setting was searched, and the
collapsed version is not run. Under normalize_y the recorded noise_level is in
normalised-T50 units, not C^2.

The table below is **SMOKE RUN of a sensitivity check (20 trials), not a result**. It checks the code path, so whether a ranking
moved here says nothing yet. Ranking of the main smoke run on the same seeds:
ucb_positive > expected_ucb > random > ucb.

| Run | Ranking by mean AUC | Moved | Pairs that changed sign | Significance changed (flag only) |
|---|---|---|---|---|
| matern | ucb_positive > expected_ucb > ucb > random | yes | random - ucb | random - ucb; ucb - ucb_positive; ucb - expected_ucb |
| compact24 | expected_ucb > ucb_positive > ucb > random | yes | random - ucb; ucb_positive - expected_ucb | random - ucb; ucb_positive - expected_ucb |
| n_init_1 | ucb_positive > expected_ucb > random > ucb | no | none | none |
| n_init_3 | ucb_positive > expected_ucb > random > ucb | no | none | none |
| n_init_5 | expected_ucb > ucb_positive > random > ucb | yes | ucb_positive - expected_ucb | random - ucb |
| n_init_10 | expected_ucb > ucb_positive > random > ucb | yes | ucb_positive - expected_ucb | random - ucb |
| n_init_15 | expected_ucb > ucb_positive > ucb > random | yes | random - ucb; ucb_positive - expected_ucb | random - ucb |

| Run | Strategy | Main rank | Main mean AUC (C) | Run rank | Run mean AUC (C) |
|---|---|---|---|---|---|
| matern | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 4 | 59.09 [57.96, 60.16] (bootstrap over trials) |
| matern | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 3 | 61.19 [60.28, 62.03] (bootstrap over trials) |
| matern | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 1 | 61.81 [61.19, 62.39] (bootstrap over trials) |
| matern | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 2 | 61.63 [61.04, 62.25] (bootstrap over trials) |
| compact24 | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 4 | 59.09 [57.96, 60.16] (bootstrap over trials) |
| compact24 | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 3 | 59.48 [58.19, 60.76] (bootstrap over trials) |
| compact24 | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 2 | 61.55 [60.98, 62.13] (bootstrap over trials) |
| compact24 | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 1 | 62.66 [62.26, 63.06] (bootstrap over trials) |
| n_init_1 | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) |
| n_init_1 | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) |
| n_init_1 | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) |
| n_init_1 | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) |
| n_init_3 | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 3 | 59.28 [58.20, 60.35] (bootstrap over trials) |
| n_init_3 | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 4 | 57.07 [55.99, 58.26] (bootstrap over trials) |
| n_init_3 | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 1 | 61.85 [61.07, 62.51] (bootstrap over trials) |
| n_init_3 | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 2 | 61.78 [61.19, 62.35] (bootstrap over trials) |
| n_init_5 | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 3 | 59.41 [58.40, 60.40] (bootstrap over trials) |
| n_init_5 | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 4 | 58.72 [57.32, 60.00] (bootstrap over trials) |
| n_init_5 | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 2 | 61.99 [61.64, 62.33] (bootstrap over trials) |
| n_init_5 | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 1 | 62.11 [61.60, 62.60] (bootstrap over trials) |
| n_init_10 | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 3 | 58.53 [57.31, 59.69] (bootstrap over trials) |
| n_init_10 | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 4 | 56.94 [55.13, 58.73] (bootstrap over trials) |
| n_init_10 | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 2 | 61.08 [60.33, 61.73] (bootstrap over trials) |
| n_init_10 | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 1 | 61.41 [60.82, 61.95] (bootstrap over trials) |
| n_init_15 | random | 3 | 59.09 [57.96, 60.16] (bootstrap over trials) | 4 | 58.63 [57.82, 59.47] (bootstrap over trials) |
| n_init_15 | ucb | 4 | 55.98 [54.74, 57.31] (bootstrap over trials) | 3 | 59.75 [58.69, 60.76] (bootstrap over trials) |
| n_init_15 | ucb_positive | 1 | 62.01 [61.58, 62.44] (bootstrap over trials) | 2 | 61.67 [61.28, 62.06] (bootstrap over trials) |
| n_init_15 | expected_ucb | 2 | 61.39 [60.83, 61.94] (bootstrap over trials) | 1 | 61.88 [61.45, 62.28] (bootstrap over trials) |

All six pairs, both studies, median paired AUC difference (C) and Holm-adjusted p.
"SIGN CHANGED" is the criterion; "significance" is a flag only.

| Run | Pair | Main | Main p Holm | This run | Run p Holm | Flags |
|---|---|---|---|---|---|---|
| matern | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | -2.60 [-4.67, -0.07] (bootstrap over trials) | 0.13 | SIGN CHANGED; significance |
| matern | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.54 [-3.65, -1.16] (bootstrap over trials) | 0.0013 |  |
| matern | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -2.22 [-5.34, -0.55] (bootstrap over trials) | 0.021 |  |
| matern | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -0.10 [-1.52, 0.07] (bootstrap over trials) | 0.67 | significance |
| matern | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -0.21 [-1.19, 0.45] (bootstrap over trials) | 0.76 | significance |
| matern | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | +0.13 [-0.34, 0.75] (bootstrap over trials) | 0.76 |  |
| compact24 | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | -0.81 [-2.21, 1.12] (bootstrap over trials) | 0.45 | SIGN CHANGED; significance |
| compact24 | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.55 [-4.12, -0.48] (bootstrap over trials) | 0.0036 |  |
| compact24 | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -3.19 [-4.91, -2.08] (bootstrap over trials) | 1.1e-05 |  |
| compact24 | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -1.29 [-3.55, -0.15] (bootstrap over trials) | 0.0073 |  |
| compact24 | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -2.48 [-5.74, -1.15] (bootstrap over trials) | 0.00031 |  |
| compact24 | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | -0.97 [-1.32, -0.50] (bootstrap over trials) | 0.00067 | SIGN CHANGED; significance |
| n_init_1 | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 |  |
| n_init_1 | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 |  |
| n_init_1 | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 |  |
| n_init_1 | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 |  |
| n_init_1 | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 |  |
| n_init_1 | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 |  |
| n_init_3 | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | +2.26 [0.40, 4.12] (bootstrap over trials) | 0.0024 |  |
| n_init_3 | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.27 [-4.14, -1.38] (bootstrap over trials) | 0.00019 |  |
| n_init_3 | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -2.40 [-3.25, -1.39] (bootstrap over trials) | 0.00019 |  |
| n_init_3 | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -5.25 [-6.11, -4.00] (bootstrap over trials) | 1.9e-05 |  |
| n_init_3 | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -4.57 [-6.24, -3.33] (bootstrap over trials) | 1.1e-05 |  |
| n_init_3 | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | +0.10 [-0.71, 0.60] (bootstrap over trials) | 0.90 |  |
| n_init_5 | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | +1.10 [-1.64, 2.30] (bootstrap over trials) | 0.82 | significance |
| n_init_5 | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.40 [-3.49, -1.47] (bootstrap over trials) | 6.7e-05 |  |
| n_init_5 | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -2.25 [-4.24, -1.08] (bootstrap over trials) | 8e-05 |  |
| n_init_5 | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -2.55 [-4.12, -1.23] (bootstrap over trials) | 3.4e-05 |  |
| n_init_5 | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -2.40 [-4.27, -2.09] (bootstrap over trials) | 6.7e-05 |  |
| n_init_5 | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | -0.12 [-0.71, 0.32] (bootstrap over trials) | 0.82 | SIGN CHANGED |
| n_init_10 | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | +0.95 [-1.21, 4.98] (bootstrap over trials) | 0.18 | significance |
| n_init_10 | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.12 [-3.50, -0.82] (bootstrap over trials) | 0.00011 |  |
| n_init_10 | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -2.39 [-3.34, -1.61] (bootstrap over trials) | 3.8e-05 |  |
| n_init_10 | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -3.29 [-6.61, -1.89] (bootstrap over trials) | 1.9e-05 |  |
| n_init_10 | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -3.99 [-7.23, -1.92] (bootstrap over trials) | 1.1e-05 |  |
| n_init_10 | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | -0.35 [-0.81, -0.02] (bootstrap over trials) | 0.18 | SIGN CHANGED |
| n_init_15 | random - ucb | +3.75 [2.36, 6.24] (bootstrap over trials) | 0.0029 | -1.32 [-2.08, 0.04] (bootstrap over trials) | 0.053 | SIGN CHANGED; significance |
| n_init_15 | random - ucb_positive | -2.63 [-4.34, -1.38] (bootstrap over trials) | 0.00029 | -2.92 [-3.88, -2.33] (bootstrap over trials) | 0.00057 |  |
| n_init_15 | random - expected_ucb | -1.88 [-2.64, -1.08] (bootstrap over trials) | 0.00063 | -3.53 [-4.20, -2.36] (bootstrap over trials) | 0.00057 |  |
| n_init_15 | ucb - ucb_positive | -6.07 [-7.74, -4.44] (bootstrap over trials) | 0.00044 | -1.35 [-2.42, -0.68] (bootstrap over trials) | 0.00057 |  |
| n_init_15 | ucb - expected_ucb | -5.28 [-7.24, -3.81] (bootstrap over trials) | 0.00044 | -1.65 [-2.76, -1.00] (bootstrap over trials) | 0.00057 |  |
| n_init_15 | ucb_positive - expected_ucb | +0.19 [-0.37, 1.35] (bootstrap over trials) | 0.17 | -0.24 [-0.46, -0.01] (bootstrap over trials) | 0.053 | SIGN CHANGED |

The N_init = 1 run reproduces the main run bit for bit, as it must.

**Reading the criterion.** 4 of the 7 sign changes above are in a pair whose main-study
interval already contains zero (ucb_positive - expected_ucb). A near-tie can change sign by
chance, so each sign change should be read beside its two intervals, which
`pair_changes.csv` and `comparison.txt` print.

In the Matern smoke run, 9% of 5,859 regressor fits have
noise_level at its lower bound and 0% have the length scale at its upper bound.

## Runtime

Machine: i7-9850H (6 cores, 12 threads), 128 GB RAM. BLAS is pinned to one thread per
worker, and results are bit-identical for any --n-jobs. Earlier timing of 24 trials
per strategy on an idle machine:

| n_jobs | Simulation wall | Speedup |
|---|---|---|
| 1 | 345.8 s | 1.00x |
| 6 | 99.8 s | 3.46x |
| 10 | 88.6 s | 3.90x |

The shortfall from 6x is per-trial slowdown as workers are added. It is consistent
with contention for shared cache and memory bandwidth, which was not measured directly.

Simulation wall times of this run at n_jobs=6: main 106 s for 20 trials per strategy
(idle machine); matern 142 s, compact24 59 s, n_init_1 88 s, n_init_3 96 s, n_init_5 87 s, n_init_10 85 s, n_init_15 87 s. Scaled
linearly, the seven sensitivity runs at 200 trials take about 107 minutes and the main
study about 88 minutes, plus the model-quality study (about 6 minutes) and the
statistics. The earlier timing above predicts 69 minutes for the main study, so this run
was slower per trial; expect 70 to 90 minutes.

## Reproducing

    python -m src.main --out results --n-jobs 6
    python -m src.main --sensitivity all --main-results results --out results --n-jobs 6

A run with any other size is labelled a smoke run. The 20-trial trajectories match the
earlier 20-trial run exactly in every choice, activity, T50 and fallback. The recorded
median sigma differs by at most 9e-07 C, consistent with the earlier
run predating the one-thread BLAS pin; the cause was not isolated further.
