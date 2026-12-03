# Report



**Status.** The simulation numbers below come from the 1,000-trial main study.
The model-quality section is complete: it does not depend on the number of trials.
The result tables were read from `results` by a script. Figures in the
text that come from elsewhere (the full-data kernel fit, the Matern MAEs, the
n_jobs timing table) are earlier one-off measurements and say so.

## Traceability

A result is traceable when the run recorded its commit and nothing under src/, tests/,
data/, pyproject.toml or docs/specification.pdf differed from it. Runs refuse to start
otherwise, unless --allow-dirty is passed; this table records which results that applies to.
Each run also records the SHA-256 of the specification it implements (first 12 characters below).

| Result | Traceable | Code state | Commit | --allow-dirty | Specification SHA-256 |
|---|---|---|---|---|---|
| main study | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity matern | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity compact24 | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity n_init_1 | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity n_init_3 | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity n_init_5 | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity n_init_10 | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| sensitivity n_init_15 | traceable | clean | 7f11c74d8318a138eb27d58514c756562ab2271b | False | not recorded |
| report figures | traceable | clean | 80dcc4011eedcdad6ea77a5efcbd8c0fc7bef20b | False | f6f994f20873 |

The specification with SHA-256 `f6f994f20873da1cadca966569053eafb44e9178e30bf084caaac6f4c598bff1` governed 1 of 9 results. It is the `docs/specification.pdf` in this checkout.

8 of 9 results recorded no specification hash (the run predates specification recording).

## Reproducibility check

The same commands were run again with the same seeds (1000 trials per strategy from seed 0 in `results`; each sensitivity run with the trials and seeds its own settings.json records) at commit 7f11c74d8318a138eb27d58514c756562ab2271b, and compared with the earlier run kept in `results_untraceable`.

| Run | Started | Commit | Code state | CSVs last written | Folder |
|---|---|---|---|---|---|
| earlier | not recorded | not recorded | untraceable: settings.json records no commit (the run predates provenance recording) | 2026-12-02T00:12:08 | `results_untraceable` |
| this | 2026-12-02T21:45:34+01:00 | 7f11c74d8318a138eb27d58514c756562ab2271b | clean | 2026-12-02T23:02:24 | `results` |

Every file both runs wrote, CSVs, figures and text, is compared byte for byte. A CSV that differs is then compared value by value, each cell parsed exactly by Python's float().

Bit-for-bit: **yes**. All 167 files that both runs wrote are identical byte for byte.

settings.json, apart from the provenance and timing that only a run with provenance recording writes (allow_dirty, finished_at, provenance, started_at, status, traceable, wall_seconds): 

| File | Key | This run | Earlier |
|---|---|---|---|
| sensitivity/compact24/settings.json | n_jobs | 6 | "absent" |
| sensitivity/matern/settings.json | n_jobs | 6 | "absent" |
| sensitivity/n_init_1/settings.json | n_jobs | 6 | "absent" |
| sensitivity/n_init_10/settings.json | n_jobs | 6 | "absent" |
| sensitivity/n_init_15/settings.json | n_jobs | 6 | "absent" |
| sensitivity/n_init_3/settings.json | n_jobs | 6 | "absent" |
| sensitivity/n_init_5/settings.json | n_jobs | 6 | "absent" |

Only in this run: figures/ (11 files).

Only in the earlier folder: REPORT_old_10_trial_stale.md, results_block.txt, smoke.log, smoke20.err, smoke20.log, smoke20_sensitivity.err, smoke20_sensitivity.log, smoke/ (20 files), smoke20/ (175 files).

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

## Simulation (1000 trials per strategy, main study)

Rounds before a trial's first active count as 39.2 C. `primary_curve.png` has the
primary panel, the reference-style secondary panel (only trials that have found
an active) and the number of trials behind each of its points.

### Means

| Statistic | Role | Strategy | Mean | Interval |
|---|---|---|---|---|
| area under the best-so-far curve (C) | primary | random | 58.61 | [58.46, 58.75] (bootstrap over trials) |
| area under the best-so-far curve (C) | primary | ucb | 56.18 | [55.99, 56.36] (bootstrap over trials) |
| area under the best-so-far curve (C) | primary | ucb_positive | 61.62 | [61.55, 61.69] (bootstrap over trials) |
| area under the best-so-far curve (C) | primary | expected_ucb | 61.45 | [61.37, 61.52] (bootstrap over trials) |
| final best T50 (C) | secondary | random | 61.51 | [61.37, 61.64] (bootstrap over trials) |
| final best T50 (C) | secondary | ucb | 61.50 | [61.25, 61.74] (bootstrap over trials) |
| final best T50 (C) | secondary | ucb_positive | 64.39 | [64.38, 64.40] (bootstrap over trials) |
| final best T50 (C) | secondary | expected_ucb | 64.39 | [64.39, 64.40] (bootstrap over trials) |

### Primary paired test: area under the best-so-far curve (C)

Wilcoxon signed-rank (Pratt), paired by seed, differences under 1e-9 C counted as
ties, one Holm family of six.

| Pair | Median difference | Interval | Ties | p (Pratt) | p Holm | p (drop zeros) | p Holm (drop zeros) | Rules disagree |
|---|---|---|---|---|---|---|---|---|
| random - ucb | +2.45 | [2.12, 2.72] (bootstrap over trials) | 4/1000 | 7.9e-78 | 1.6e-77 | 7e-78 | 1.4e-77 | no |
| random - ucb_positive | -3.11 | [-3.33, -2.91] (bootstrap over trials) | 3/1000 | 5.5e-140 | 2.2e-139 | 7.7e-140 | 3.1e-139 | no |
| random - expected_ucb | -2.83 | [-3.03, -2.63] (bootstrap over trials) | 4/1000 | 2e-132 | 6e-132 | 3e-132 | 9e-132 | no |
| ucb - ucb_positive | -5.66 | [-5.96, -5.42] (bootstrap over trials) | 3/1000 | 3.9e-164 | 2.4e-163 | 1e-163 | 6.2e-163 | no |
| ucb - expected_ucb | -5.39 | [-5.58, -5.15] (bootstrap over trials) | 3/1000 | 5.9e-164 | 3e-163 | 1.5e-163 | 7.7e-163 | no |
| ucb_positive - expected_ucb | +0.13 | [0.04, 0.24] (bootstrap over trials) | 5/1000 | 1.2e-05 | 1.2e-05 | 1.2e-05 | 1.2e-05 | no |

### Secondary: final best T50 (C), own Holm family

Ties are expected here and are the result, not a defect. A pair that ties on every
seed has p = 1.

| Pair | Median difference | Interval | Ties | p (Pratt) | p Holm | p (drop zeros) | p Holm (drop zeros) | Rules disagree |
|---|---|---|---|---|---|---|---|---|
| random - ucb | -1.20 | [-1.20, 0.00] (bootstrap over trials) | 125/1000 | 0.046 | 0.091 | 0.31 | 0.57 | no |
| random - ucb_positive | -2.90 | [-2.90, -2.90] (bootstrap over trials) | 197/1000 | 1.5e-153 | 7.5e-153 | 2.2e-133 | 1.1e-132 | no |
| random - expected_ucb | -2.90 | [-2.90, -2.90] (bootstrap over trials) | 193/1000 | 5.6e-154 | 3.3e-153 | 5e-134 | 3e-133 | no |
| ucb - ucb_positive | -1.20 | [-1.20, 0.00] (bootstrap over trials) | 494/1000 | 1.6e-107 | 6.5e-107 | 4.6e-85 | 1.8e-84 | no |
| ucb - expected_ucb | -1.20 | [-1.20, 0.00] (bootstrap over trials) | 494/1000 | 6.3e-107 | 1.9e-106 | 5.2e-85 | 1.8e-84 | no |
| ucb_positive - expected_ucb | +0.00 | [0.00, 0.00] (bootstrap over trials) | 986/1000 | 0.29 | 0.29 | 0.29 | 0.57 | no |

In this run the two rules agree on every pair.

### Secondary: reached the target, exact McNemar, one Holm family per target

The number of experiments to a target is censored, so it gets no rank test.

| Target | Pair (A - B) | only A | only B | Difference in fraction | Interval | p | p Holm |
|---|---|---|---|---|---|---|---|
| 61.88 | random - ucb | 143 | 371 | -0.23 | [-0.27, -0.19] (bootstrap over trials) | 2.3e-24 | 4.6e-24 |
| 61.88 | random - ucb_positive | 0 | 544 | -0.54 | [-0.57, -0.51] (bootstrap over trials) | 3.5e-164 | 2.1e-163 |
| 61.88 | random - expected_ucb | 0 | 544 | -0.54 | [-0.57, -0.51] (bootstrap over trials) | 3.5e-164 | 2.1e-163 |
| 61.88 | ucb - ucb_positive | 0 | 316 | -0.32 | [-0.34, -0.29] (bootstrap over trials) | 1.5e-95 | 6e-95 |
| 61.88 | ucb - expected_ucb | 0 | 316 | -0.32 | [-0.34, -0.29] (bootstrap over trials) | 1.5e-95 | 6e-95 |
| 61.88 | ucb_positive - expected_ucb | 0 | 0 | +0.00 | [0.00, 0.00] (bootstrap over trials) | 1.00 | 1.00 |
| 58.80 | random - ucb | 217 | 83 | +0.13 | [0.10, 0.17] (bootstrap over trials) | 5.6e-15 | 1.1e-14 |
| 58.80 | random - ucb_positive | 0 | 110 | -0.11 | [-0.13, -0.09] (bootstrap over trials) | 1.5e-33 | 6.2e-33 |
| 58.80 | random - expected_ucb | 0 | 110 | -0.11 | [-0.13, -0.09] (bootstrap over trials) | 1.5e-33 | 6.2e-33 |
| 58.80 | ucb - ucb_positive | 0 | 244 | -0.24 | [-0.27, -0.22] (bootstrap over trials) | 7.1e-74 | 4.2e-73 |
| 58.80 | ucb - expected_ucb | 0 | 244 | -0.24 | [-0.27, -0.22] (bootstrap over trials) | 7.1e-74 | 4.2e-73 |
| 58.80 | ucb_positive - expected_ucb | 0 | 0 | +0.00 | [0.00, 0.00] (bootstrap over trials) | 1.00 | 1.00 |

### Experiments to each target

| Strategy | Target | n_reached | Fraction | Median among reachers | Interval of the median |
|---|---|---|---|---|---|
| random | 61.88 | 456/1000 | 0.46 [0.43, 0.49] (Wilson over trials) | 42.0 | [39.0, 47.0] (bootstrap over trials) |
| random | 58.80 | 890/1000 | 0.89 [0.87, 0.91] (Wilson over trials) | 31.0 | [29.0, 33.0] (bootstrap over trials) |
| ucb | 61.88 | 684/1000 | 0.68 [0.65, 0.71] (Wilson over trials) | 75.5 | [74.0, 77.0] (bootstrap over trials) |
| ucb | 58.80 | 756/1000 | 0.76 [0.73, 0.78] (Wilson over trials) | 66.0 | [63.5, 69.0] (bootstrap over trials) |
| ucb_positive | 61.88 | 1000/1000 | 1.00 [1.00, 1.00] (Wilson over trials) | 26.0 | [25.0, 27.0] (bootstrap over trials) |
| ucb_positive | 58.80 | 1000/1000 | 1.00 [1.00, 1.00] (Wilson over trials) | 20.0 | [19.0, 21.0] (bootstrap over trials) |
| expected_ucb | 61.88 | 1000/1000 | 1.00 [1.00, 1.00] (Wilson over trials) | 26.0 | [25.0, 27.0] (bootstrap over trials) |
| expected_ucb | 58.80 | 1000/1000 | 1.00 [1.00, 1.00] (Wilson over trials) | 21.0 | [20.0, 22.0] (bootstrap over trials) |

### Fallbacks and blind start

Random fits no model, so no fallback applies to it. The expected number of draws
before the first active is 1.76 (spec 2.5). Per-trial values: `fallbacks_per_trial.csv`.

| Strategy | Quantity | Value | Interval | n |
|---|---|---|---|---|
| random | fraction of trials that never found an active | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |
| random | rounds before the first active, mean over trials that found one | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| random | rounds before the first active, median over trials that found one | 1.00 | [1.00, 1.00] (bootstrap over trials) | 1000 |
| ucb | fraction of trials that never found an active | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |
| ucb | rounds before the first active, mean over trials that found one | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| ucb | rounds before the first active, median over trials that found one | 1.00 | [1.00, 1.00] (bootstrap over trials) | 1000 |
| ucb | NO_ACTIVE_YET: mean rounds per trial | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| ucb | NO_ACTIVE_YET: fraction of trials in which it ever fired | 0.63 | [0.60, 0.66] (Wilson over trials) | 1000 |
| ucb | ALL_ACTIVE: mean rounds per trial | 0.00 | [0.00, 0.00] (bootstrap over trials) | 1000 |
| ucb | ALL_ACTIVE: fraction of trials in which it ever fired | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |
| ucb | EMPTY_POSITIVE_SET: mean rounds per trial | 0.00 | [0.00, 0.00] (bootstrap over trials) | 1000 |
| ucb | EMPTY_POSITIVE_SET: fraction of trials in which it ever fired | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |
| ucb_positive | fraction of trials that never found an active | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |
| ucb_positive | rounds before the first active, mean over trials that found one | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| ucb_positive | rounds before the first active, median over trials that found one | 1.00 | [1.00, 1.00] (bootstrap over trials) | 1000 |
| ucb_positive | NO_ACTIVE_YET: mean rounds per trial | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| ucb_positive | NO_ACTIVE_YET: fraction of trials in which it ever fired | 0.63 | [0.60, 0.66] (Wilson over trials) | 1000 |
| ucb_positive | ALL_ACTIVE: mean rounds per trial | 0.49 | [0.45, 0.54] (bootstrap over trials) | 1000 |
| ucb_positive | ALL_ACTIVE: fraction of trials in which it ever fired | 0.37 | [0.34, 0.40] (Wilson over trials) | 1000 |
| ucb_positive | EMPTY_POSITIVE_SET: mean rounds per trial | 3.08 | [2.72, 3.45] (bootstrap over trials) | 1000 |
| ucb_positive | EMPTY_POSITIVE_SET: fraction of trials in which it ever fired | 0.70 | [0.67, 0.72] (Wilson over trials) | 1000 |
| expected_ucb | fraction of trials that never found an active | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |
| expected_ucb | rounds before the first active, mean over trials that found one | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| expected_ucb | rounds before the first active, median over trials that found one | 1.00 | [1.00, 1.00] (bootstrap over trials) | 1000 |
| expected_ucb | NO_ACTIVE_YET: mean rounds per trial | 1.72 | [1.59, 1.85] (bootstrap over trials) | 1000 |
| expected_ucb | NO_ACTIVE_YET: fraction of trials in which it ever fired | 0.63 | [0.60, 0.66] (Wilson over trials) | 1000 |
| expected_ucb | ALL_ACTIVE: mean rounds per trial | 0.49 | [0.45, 0.54] (bootstrap over trials) | 1000 |
| expected_ucb | ALL_ACTIVE: fraction of trials in which it ever fired | 0.37 | [0.34, 0.40] (Wilson over trials) | 1000 |
| expected_ucb | EMPTY_POSITIVE_SET: mean rounds per trial | 0.00 | [0.00, 0.00] (bootstrap over trials) | 1000 |
| expected_ucb | EMPTY_POSITIVE_SET: fraction of trials in which it ever fired | 0.00 | [0.00, 0.00] (Wilson over trials) | 1000 |

## GP noise term at its lower bound (1000 trials per strategy)

Every fit in the loop is in `fits.csv`. The kernel, its bounds and the optimiser are
unchanged, as in the reference. "At the bound" means within 1% of 1e-05.

| Strategy | Quantity | Value | Interval | Fits or rounds | Warnings caught |
|---|---|---|---|---|---|
| ucb | fraction of regressor fits with noise_level at its lower bound | 0.1838 | [0.1738, 0.1941] (bootstrap over trials) | 97282 | 17492 |
| ucb | median predictive sigma over candidates (C) | 7.67 | [7.57, 7.76] (bootstrap over trials) | 97282 |  |
| ucb_positive | fraction of classifier fits with noise_level at its lower bound | 0.0004 | [0.0002, 0.0005] (bootstrap over trials) | 96788 | 51 |
| ucb_positive | fraction of regressor fits with noise_level at its lower bound | 0.0700 | [0.0670, 0.0731] (bootstrap over trials) | 97282 | 6735 |
| ucb_positive | median predictive sigma over candidates (C) | 4.25 | [4.19, 4.30] (bootstrap over trials) | 97282 |  |
| expected_ucb | fraction of classifier fits with noise_level at its lower bound | 0.0000 | [0.0000, 0.0001] (bootstrap over trials) | 96788 | 5 |
| expected_ucb | fraction of regressor fits with noise_level at its lower bound | 0.0702 | [0.0669, 0.0736] (bootstrap over trials) | 97282 | 6734 |
| expected_ucb | median predictive sigma over candidates (C) | 4.35 | [4.30, 4.41] (bootstrap over trials) | 97282 |  |

By round (`noise_bound_by_round.csv`, `noise_lower_bound_by_round.png`), regressor fits:

| Strategy | Peak fraction | Interval | At experiment | Last experiment with any |
|---|---|---|---|---|
| ucb | 0.28 | [0.26, 0.31] (bootstrap over trials) | 60 | 100 |
| ucb_positive | 0.32 | [0.29, 0.35] (bootstrap over trials) | 14 | 56 |
| expected_ucb | 0.36 | [0.33, 0.39] (bootstrap over trials) | 20 | 61 |

Regressor fits by the number of actives they were fitted on, strategies pooled
(descriptive counts of this run, no inference):

| Actives | Fits | within 1% of the bound | below 1e-3 | median sigma_0 |
|---|---|---|---|---|
| 1-2 | 26555 | 8% | 41% | 45.9 |
| 3-5 | 36931 | 28% | 93% | 45.4 |
| 6-10 | 41426 | 33% | 84% | 44.5 |
| 11-25 | 64867 | 9% | 19% | 42.9 |
| 26-100 | 122067 | 0% | 0% | 40.1 |

The 1% flag undercounts the collapse: fits on few actives mostly have a noise_level
far below 1e-3 without being within 1% of 1e-05.

Median predictive sigma over candidates:

| Strategy | Experiment | Median sigma (C) | Interval |
|---|---|---|---|
| ucb | 10 | 10.7 | [10.6, 11.0] (bootstrap over trials) |
| ucb | 30 | 9.0 | [8.9, 9.2] (bootstrap over trials) |
| ucb | 100 | 4.4 | [4.4, 4.5] (bootstrap over trials) |
| ucb_positive | 10 | 10.8 | [10.7, 10.9] (bootstrap over trials) |
| ucb_positive | 30 | 5.6 | [5.5, 5.7] (bootstrap over trials) |
| ucb_positive | 100 | 3.1 | [3.1, 3.2] (bootstrap over trials) |
| expected_ucb | 10 | 10.7 | [10.6, 10.8] (bootstrap over trials) |
| expected_ucb | 30 | 6.0 | [5.9, 6.1] (bootstrap over trials) |
| expected_ucb | 100 | 3.1 | [3.0, 3.1] (bootstrap over trials) |

A collapsed noise term does not make sigma zero here. Most candidates lie in
directions the few training rows do not span, and there the prior variance, driven
by sigma_0, dominates. So UCB is not close to greedy on this measure. This is the
median over candidates; sigma at the chosen candidate is not recorded.

## Hypothesis rejected: the noise collapse is confined to early rounds

Hypothesis, formed after seeing the overall at-bound fractions (so it is post hoc):
the collapse of the regressor's noise term is confined to the early rounds. Test:
the at-bound fraction of regressor fits in experiments 1-10 against 11-100
(fits.csv round_number 0-9 against 10-99; no GP is fitted at experiment 1, the
initial draw). Fits at the bound / fits, all trials pooled; interval resamples
whole trials.

| Strategy | Experiments 1-10 | Fits | Experiments 11-100 | Fits | Change |
|---|---|---|---|---|---|
| ucb | 0.0864 [0.0741, 0.0992] (bootstrap over trials) | 631/7301 | 0.1917 [0.1811, 0.2027] (bootstrap over trials) | 17253/89981 | rises |
| ucb_positive | 0.1387 [0.1260, 0.1519] (bootstrap over trials) | 1013/7301 | 0.0645 [0.0615, 0.0675] (bootstrap over trials) | 5801/89981 | falls |
| expected_ucb | 0.1196 [0.1066, 0.1327] (bootstrap over trials) | 873/7301 | 0.0662 [0.0630, 0.0694] (bootstrap over trials) | 5953/89981 | falls |

"rises" and "falls" mean the two intervals do not overlap. **Rejected**: for ucb the fraction rises after experiment 10. The direction differs between strategies: ucb rises; ucb_positive falls; expected_ucb falls. The reversal between strategies is the finding, not the level.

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

Completed runs, labelled **REDUCED-TRIAL RUN: 200 trials (seeds 0-199), not the 1,000-trial main study**. Ranking of the main study on all its seeds: ucb_positive > expected_ucb > random > ucb.

| Run | Ranking by mean AUC | Moved | Pairs that changed sign | Significance changed (flag only) |
|---|---|---|---|---|
| matern | expected_ucb > ucb_positive > ucb > random | yes | random - ucb | ucb_positive - expected_ucb |
| compact24 | expected_ucb > ucb_positive > ucb > random | yes | random - ucb; ucb_positive - expected_ucb | none |
| n_init_1 | ucb_positive > expected_ucb > random > ucb | no | none | none |
| n_init_3 | expected_ucb > ucb_positive > random > ucb | no | none | ucb_positive - expected_ucb |
| n_init_5 | ucb_positive > expected_ucb > random > ucb | no | none | ucb_positive - expected_ucb |
| n_init_10 | expected_ucb > ucb_positive > random > ucb | yes | ucb_positive - expected_ucb | random - ucb |
| n_init_15 | expected_ucb > ucb_positive > ucb > random | yes | random - ucb; ucb_positive - expected_ucb | none |

| Run | Strategy | Main rank | Main mean AUC (C) | Run rank | Run mean AUC (C) |
|---|---|---|---|---|---|
| matern | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 4 | 58.71 [58.37, 59.05] (bootstrap over trials) |
| matern | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 3 | 61.43 [61.17, 61.68] (bootstrap over trials) |
| matern | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 2 | 61.89 [61.70, 62.08] (bootstrap over trials) |
| matern | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 1 | 61.91 [61.72, 62.10] (bootstrap over trials) |
| compact24 | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 4 | 58.71 [58.37, 59.05] (bootstrap over trials) |
| compact24 | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 3 | 59.78 [59.43, 60.12] (bootstrap over trials) |
| compact24 | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 2 | 61.87 [61.71, 62.04] (bootstrap over trials) |
| compact24 | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 1 | 62.17 [62.02, 62.32] (bootstrap over trials) |
| n_init_1 | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) |
| n_init_1 | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) |
| n_init_1 | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) |
| n_init_1 | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) |
| n_init_3 | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 3 | 58.93 [58.60, 59.25] (bootstrap over trials) |
| n_init_3 | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 4 | 56.63 [56.18, 57.07] (bootstrap over trials) |
| n_init_3 | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 2 | 61.67 [61.48, 61.84] (bootstrap over trials) |
| n_init_3 | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 1 | 61.67 [61.51, 61.82] (bootstrap over trials) |
| n_init_5 | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 3 | 58.91 [58.58, 59.22] (bootstrap over trials) |
| n_init_5 | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 4 | 57.32 [56.86, 57.77] (bootstrap over trials) |
| n_init_5 | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 1 | 61.86 [61.71, 62.01] (bootstrap over trials) |
| n_init_5 | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 2 | 61.78 [61.62, 61.94] (bootstrap over trials) |
| n_init_10 | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 3 | 58.73 [58.42, 59.05] (bootstrap over trials) |
| n_init_10 | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 4 | 58.31 [57.86, 58.75] (bootstrap over trials) |
| n_init_10 | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 2 | 61.70 [61.55, 61.86] (bootstrap over trials) |
| n_init_10 | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 1 | 61.88 [61.72, 62.04] (bootstrap over trials) |
| n_init_15 | random | 3 | 58.71 [58.37, 59.05] (bootstrap over trials) | 4 | 58.60 [58.29, 58.92] (bootstrap over trials) |
| n_init_15 | ucb | 4 | 56.17 [55.74, 56.61] (bootstrap over trials) | 3 | 58.87 [58.44, 59.30] (bootstrap over trials) |
| n_init_15 | ucb_positive | 1 | 61.70 [61.53, 61.86] (bootstrap over trials) | 2 | 61.48 [61.31, 61.65] (bootstrap over trials) |
| n_init_15 | expected_ucb | 2 | 61.45 [61.30, 61.60] (bootstrap over trials) | 1 | 61.68 [61.51, 61.84] (bootstrap over trials) |

All six pairs, both studies, median paired AUC difference (C) and Holm-adjusted p. "SIGN CHANGED" is the criterion; "significance" is a flag only.

| Run | Pair | Main | Main p Holm | This run | Run p Holm | Flags |
|---|---|---|---|---|---|---|
| matern | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | -2.80 [-3.15, -2.40] (bootstrap over trials) | 9.6e-22 | SIGN CHANGED |
| matern | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -3.32 [-3.77, -2.76] (bootstrap over trials) | 3.4e-27 |  |
| matern | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -3.26 [-3.81, -2.81] (bootstrap over trials) | 3.4e-27 |  |
| matern | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -0.10 [-0.39, 0.00] (bootstrap over trials) | 0.00075 |  |
| matern | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -0.20 [-0.40, -0.04] (bootstrap over trials) | 0.00075 |  |
| matern | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | +0.00 [-0.11, 0.10] (bootstrap over trials) | 0.89 | zero in one study; significance |
| compact24 | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | -1.11 [-1.64, -0.54] (bootstrap over trials) | 3.9e-06 | SIGN CHANGED |
| compact24 | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -3.16 [-3.75, -2.61] (bootstrap over trials) | 7.9e-29 |  |
| compact24 | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -3.34 [-3.85, -2.88] (bootstrap over trials) | 1.7e-30 |  |
| compact24 | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -1.90 [-2.28, -1.40] (bootstrap over trials) | 3.1e-23 |  |
| compact24 | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -2.14 [-2.56, -1.65] (bootstrap over trials) | 4.8e-27 |  |
| compact24 | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | -0.31 [-0.50, -0.20] (bootstrap over trials) | 5.9e-05 | SIGN CHANGED |
| n_init_1 | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 |  |
| n_init_1 | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 |  |
| n_init_1 | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 |  |
| n_init_1 | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 |  |
| n_init_1 | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 |  |
| n_init_1 | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 |  |
| n_init_3 | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | +2.09 [1.30, 3.11] (bootstrap over trials) | 4e-14 |  |
| n_init_3 | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -2.68 [-3.09, -2.35] (bootstrap over trials) | 4.4e-28 |  |
| n_init_3 | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -2.79 [-3.22, -2.52] (bootstrap over trials) | 4.1e-28 |  |
| n_init_3 | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -5.04 [-5.65, -4.49] (bootstrap over trials) | 4.6e-33 |  |
| n_init_3 | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -5.18 [-5.79, -4.48] (bootstrap over trials) | 4.6e-33 |  |
| n_init_3 | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | +0.00 [-0.13, 0.12] (bootstrap over trials) | 0.92 | zero in one study; significance |
| n_init_5 | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | +1.22 [0.82, 1.96] (bootstrap over trials) | 2.2e-08 |  |
| n_init_5 | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -2.88 [-3.13, -2.56] (bootstrap over trials) | 2.2e-30 |  |
| n_init_5 | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -3.03 [-3.37, -2.54] (bootstrap over trials) | 1.8e-29 |  |
| n_init_5 | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -4.32 [-4.96, -3.58] (bootstrap over trials) | 2e-33 |  |
| n_init_5 | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -4.14 [-4.84, -3.57] (bootstrap over trials) | 2e-33 |  |
| n_init_5 | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | +0.04 [-0.11, 0.27] (bootstrap over trials) | 0.34 | significance |
| n_init_10 | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | +0.00 [-0.61, 0.60] (bootstrap over trials) | 0.15 | zero in one study; significance |
| n_init_10 | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -3.11 [-3.46, -2.64] (bootstrap over trials) | 7.4e-32 |  |
| n_init_10 | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -3.10 [-3.61, -2.80] (bootstrap over trials) | 5.5e-32 |  |
| n_init_10 | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -3.17 [-3.84, -2.52] (bootstrap over trials) | 1.9e-32 |  |
| n_init_10 | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -3.27 [-3.77, -2.62] (bootstrap over trials) | 3.4e-33 |  |
| n_init_10 | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | -0.18 [-0.30, -0.04] (bootstrap over trials) | 0.0035 | SIGN CHANGED |
| n_init_15 | random - ucb | +2.36 [1.71, 3.02] (bootstrap over trials) | 2.9e-17 | -0.64 [-1.14, -0.13] (bootstrap over trials) | 0.019 | SIGN CHANGED |
| n_init_15 | random - ucb_positive | -2.95 [-3.37, -2.47] (bootstrap over trials) | 3e-28 | -2.79 [-3.26, -2.38] (bootstrap over trials) | 2.8e-31 |  |
| n_init_15 | random - expected_ucb | -2.87 [-3.20, -2.36] (bootstrap over trials) | 2.2e-26 | -3.14 [-3.57, -2.47] (bootstrap over trials) | 2.5e-32 |  |
| n_init_15 | ucb - ucb_positive | -5.92 [-6.45, -4.99] (bootstrap over trials) | 1.2e-33 | -1.95 [-2.41, -1.43] (bootstrap over trials) | 3.1e-33 |  |
| n_init_15 | ucb - expected_ucb | -5.45 [-6.14, -4.83] (bootstrap over trials) | 1.5e-33 | -2.04 [-2.57, -1.67] (bootstrap over trials) | 1.8e-33 |  |
| n_init_15 | ucb_positive - expected_ucb | +0.20 [0.03, 0.40] (bootstrap over trials) | 0.0033 | -0.19 [-0.25, -0.11] (bootstrap over trials) | 2e-06 | SIGN CHANGED |

The N_init = 1 run reproduces the main study on the same seeds bit for bit, as it must.

**Reading the criterion.** 0 of the 6 sign changes are in a pair whose main-study interval already contains zero (none). A near-tie can change sign by chance, so read each sign change beside its two intervals.

In the Matern run, 9% of 58,401 regressor fits have noise_level at its lower bound and 0% have the length scale at its upper bound (descriptive counts, no inference).

## Figures

PNGs at 300 dpi in `results/figures`, drawn by `python -m src.main --figures` (src/figures.py); every number in a caption is read from the figure's own CSV beside it or from the result CSVs. Each strategy has one colour in every figure. Each figure is drawn at the width it is placed at and shown here at that width, so its text is at its printed size.

<img src="../results/figures/fig1_best_so_far.png" alt="Fig 1" width="432">

**Fig 1.** Best active T50 so far against the number of experiments, mean over 1,000 trials per strategy with its 95% bootstrap band over trials; dashed lines mark the paper (61.88 °C) and soft (58.80 °C) targets. UCB's mean is below random's at 99 of 100 experiments; after experiment 100 it is 61.50 °C against random's 61.51 °C, and ucb_positive and expected_ucb are at 64.39 and 64.39 °C.

<img src="../results/figures/fig2_fraction_reached.png" alt="Fig 2" width="432">

**Fig 2.** Fraction of the 1,000 trials per strategy that have reached each target after each experiment, initial draw included, with 95% Wilson intervals over trials; one panel per target. After experiment 100: paper target (61.88 °C): random 45.6%, ucb 68.4%, ucb_positive 100.0%, expected_ucb 100.0%; soft target (58.80 °C): random 89.0%, ucb 75.6%, ucb_positive 100.0%, expected_ucb 100.0%.

<img src="../results/figures/fig3_model_quality.png" alt="Fig 3" width="317">

**Fig 3.** GP model quality under the three splits, pooled out of fold, one panel per metric, splits labelled buffered grouped, block-holdout and random (leaky). Buffered grouped and random 10-fold show the mean over 10 fold-assignment seeds with its 95% t-interval, block-holdout the mean with its range over 8 blocks; both are split-to-split variation, not a confidence interval on accuracy. Random 10-fold, drawn hollow, is the leaky baseline, a contrast only. Buffered grouped / block-holdout / random: balanced accuracy 0.805 / 0.721 / 0.823, AUROC 0.884 / 0.802 / 0.895, Pearson r 0.796 / 0.575 / 0.806, MAE 2.171 / 3.390 / 2.085 °C.

<img src="../results/figures/fig4_noise_bound_binned.png" alt="Fig 4" width="432">

**Fig 4.** Fraction of GP regressor fits with noise_level at its lower bound, fits pooled in bins of 10 experiments, with 95% bootstrap intervals over trials (random fits no model): ucb 0.09 in experiments 1-10, highest 0.26 in 51-60, 0.07 in 91-100; ucb_positive 0.14 in experiments 1-10, highest 0.29 in 11-20, 0.00 in 91-100; expected_ucb 0.12 in experiments 1-10, highest 0.29 in 11-20, 0.00 in 91-100. The hypothesis test above compares only experiments 1-10 with 11-100; the bins show the shape inside the second window.

<img src="../results/figures/fig5_sensitivity_ucb_auc.png" alt="Fig 5" width="432">

**Fig 5.** UCB's mean AUC with its 95% bootstrap interval over trials in each sensitivity configuration (200 trials each); hollow markers are that configuration's own random, the dashed line random in the main study on the same seeds (58.71 °C). UCB's mean is higher than its configuration's random under N_init = 15, compact24 and Matérn and lower under N_init = 1, N_init = 3, N_init = 5 and N_init = 10; its marginal interval lies wholly higher than that random's mean only under compact24 and Matérn. The figure plots marginal means, while the reversals are established on paired differences, which are the correct and more powerful comparison when every strategy runs on the same seeds. Median paired AUC difference, random - ucb, °C with 95% bootstrap over trials: N_init = 1 +2.365 [+1.710, +3.020], N_init = 3 +2.092 [+1.304, +3.111], N_init = 5 +1.216 [+0.821, +1.957], N_init = 10 +0.000 [-0.610, +0.603], N_init = 15 -0.639 [-1.137, -0.134], compact24 -1.105 [-1.645, -0.540], Matérn -2.798 [-3.149, -2.395]. Under N_init = 15 the paired interval excludes zero although the marginal intervals overlap. Overlapping marginal intervals are not evidence against a paired result. Random fits no model, yet its mean AUC moves across the N_init runs from 58.60 to 58.93 °C (a range of 0.33 °C). The cause is the random streams, not its behaviour: a trial draws its N_init initial sequences in one draw without replacement from a stream of their own, which gives a different set for each N_init, and the selection stream then starts at experiment N_init + 1 over the 518 - N_init sequences left, so the same random numbers pick different sequences. Per seed it shares on average 38 to 61 of its 100 picks with the main study, but every run's 100 picks are a uniform draw without replacement from the 518 sequences, so the expected AUC is the same. Paired differences from the main study on the same seeds, °C with 95% bootstrap intervals over trials: N_init = 3 +0.22 [-0.11, +0.54], N_init = 5 +0.20 [-0.15, +0.56], N_init = 10 +0.03 [-0.37, +0.43], N_init = 15 -0.11 [-0.51, +0.30]; every interval contains 0, so no run differs from the main study beyond chance. Under N_init = 1, compact24 and Matérn random's picks are identical seed by seed to the main study's, so its AUC is 58.71 °C in each, as it should be: Matérn and compact24 change only the model, which random never uses, and N_init = 1 is the main study's own setting.

<img src="../results/figures/fig6_predicted_vs_measured.png" alt="Fig 6" width="288">

**Fig 6.** Predicted against measured T50 under buffered grouped 10-fold, fold-assignment seed 0, each sequence predicted by the fold model that held it out; the dashed line is identity. Pearson r = 0.794 for this assignment; over all 10 assignments the mean is 0.796 [0.791, 0.802] (95% t-interval over seeds). This is the regressor panel only, 187 active sequences, so it is comparable to the right-hand portion of the paper's Figure 1b, not to the whole figure with its inactive strips.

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

Recorded wall times (from settings.json; "not recorded" for runs that predate recording):

| Run | n_jobs | Wall seconds |
|---|---|---|
| main study | 6 | simulation 4238.9, simulation_statistics 67.8, model_quality 303.4, total 4610.1 |
| sensitivity matern | 6 | simulation 1236.6, simulation_statistics 13.4, comparison 3.7, total 1253.6 |
| sensitivity compact24 | 6 | simulation 484.1, simulation_statistics 13.5, comparison 3.2, total 500.8 |
| sensitivity n_init_1 | 6 | simulation 735.3, simulation_statistics 13.3, comparison 3.2, total 751.8 |
| sensitivity n_init_3 | 6 | simulation 792.4, simulation_statistics 13.0, comparison 3.2, total 808.6 |
| sensitivity n_init_5 | 6 | simulation 721.5, simulation_statistics 13.0, comparison 3.2, total 737.7 |
| sensitivity n_init_10 | 6 | simulation 699.9, simulation_statistics 12.7, comparison 3.2, total 715.8 |
| sensitivity n_init_15 | 6 | simulation 675.7, simulation_statistics 12.7, comparison 3.3, total 691.7 |

## Reproducing

    python -m src.main --out results --n-jobs 6
    python -m src.main --sensitivity all --main-results results --out results --n-jobs 6
    python -m src.main --figures --main-results results
    python tools/build_report.py . . --compare-with results_untraceable

A run with any other size is labelled a smoke run.
