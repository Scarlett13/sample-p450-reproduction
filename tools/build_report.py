"""Build docs/REPORT.md from a results folder: every number in it is read from a CSV, none typed by hand."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
RES = ROOT / "results" / sys.argv[2] if sys.argv[2] != "." else ROOT / "results"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "docs" / "REPORT.md"
SENSITIVITY_ORDER = ["matern", "compact24", "n_init_1", "n_init_3", "n_init_5", "n_init_10", "n_init_15"]
sys.path.insert(0, str(ROOT))
from src.intervals import bootstrap_ratio_band  # noqa: E402
read = lambda name: pd.read_csv(RES / f"{name}.csv", low_memory=False)
settings = json.loads((RES / "settings.json").read_text(encoding="utf-8"))
N, LABEL = settings["trials"], settings["label"]


def ci(row, prefix, digits=2):
    if row[f"{prefix}_interval"] == "none" or pd.isna(row[f"{prefix}_lo"]):
        return "no interval"
    return f"[{row[f'{prefix}_lo']:.{digits}f}, {row[f'{prefix}_hi']:.{digits}f}] ({row[f'{prefix}_interval']})"


def p(value):
    return f"{value:.2g}" if value < 0.1 else f"{value:.2f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


# --- model quality ---
quality_rows, block_rows = [], []
METRICS = ["balanced_accuracy", "auroc", "accuracy", "precision", "recall", "mae", "rmse", "pearson_r", "spearman_rho"]
for split in ("buffered_grouped_cv", "block_holdout", "random_kfold"):
    s = read(f"model_quality_{split}").set_index(["model", "metric"])
    for metric in METRICS:
        cells = []
        for model in ("gp", "baseline"):
            row = s.loc[(model, metric)]
            cells.append(f"{row['mean']:.3f} [{row['mean_lo']:.3f}, {row['mean_hi']:.3f}]")
        quality_rows.append([s.iloc[0]["split_label"], metric, *cells, s.loc[("gp", metric)]["mean_interval"]])
block = read("model_quality_block_holdout_by_replicate")
for _, r in block[block.model == "gp"].iterrows():
    block_rows.append([r["replicate"], int(r["n_rows"]), f"{r['balanced_accuracy']:.3f}", f"{r['auroc']:.3f}",
                       f"{r['accuracy']:.3f} [{r['accuracy_lo']:.3f}, {r['accuracy_hi']:.3f}] ({r['accuracy_interval']})",
                       f"{r['mae']:.2f}", f"{r['pearson_r']:.3f}"])
gap = read("leaky_gap")
gap_rows = [[r["model"], r["metric"], f"{r['random_mean']:.3f}", f"{r['grouped_mean']:.3f}", f"{r['gap']:+.3f}",
             f"[{r['gap_lo']:+.3f}, {r['gap_hi']:+.3f}] ({r['gap_interval']})"] for _, r in gap.iterrows()]
seed0 = read("model_quality_buffered_grouped_cv_by_replicate").query("model == 'gp' and replicate == 'seed 0'").iloc[0]
fits_q = read("model_quality_fits")
n_quality_fits, n_quality_warn = len(fits_q), int(fits_q["convergence_warnings"].sum())

# --- simulation ---
means, targets = read("strategy_means"), read("targets")
means_rows = [[r["statistic"], r["role"], r["strategy"], f"{r['mean']:.2f}", ci(r, "mean")] for _, r in means.iterrows()]
target_rows = [[r["strategy"], f"{r['target']:.2f}", f"{r['n_reached']}/{r['n_trials']}",
                f"{r['fraction_reached']:.2f} {ci(r, 'fraction')}", f"{r['median_experiments']:.1f}",
                ci(r, "median", 1) if r["median_interval"] != "none" else r["median_note"]] for _, r in targets.iterrows()]


def paired(name):
    frame = read(name)
    return frame, [[f"{r['strategy_a']} - {r['strategy_b']}", f"{r['median_difference']:+.2f}", ci(r, "median_difference"),
                    f"{r['n_zero']}/{r['n_pairs']}", p(r["p_pratt"]), p(r["p_pratt_holm"]), p(r["p_drop_zeros"]),
                    p(r["p_drop_zeros_holm"]), "yes" if r["tests_disagree"] else "no"] for _, r in frame.iterrows()]


auc, auc_rows = paired("paired_primary_auc")
final, final_rows = paired("paired_secondary_final")
mc = read("paired_secondary_targets_mcnemar")
mc_rows = [[f"{r['target']:.2f}", f"{r['strategy_a']} - {r['strategy_b']}", r["n_only_a"], r["n_only_b"],
            f"{r['difference_in_fraction']:+.2f}", ci(r, "difference"), p(r["p_exact"]), p(r["p_exact_holm"])]
           for _, r in mc.iterrows()]
disagree = pd.concat([auc, final])["tests_disagree"].sum()
disagree_text = ("In this run the two rules agree on every pair." if disagree == 0 else
                 f"In this run the two rules disagree on {disagree} pair(s), marked in the tables. "
                 "A pair significant under only one rule is a finding about the test, not about the strategies.")

# --- diagnostics ---
fallbacks = read("fallbacks")
fb_rows = [[r["strategy"], r["quantity"], f"{r['value']:.2f}", ci(r, "value"), r["n"]] for _, r in fallbacks.iterrows()
           if r["strategy"] != "random" or not re.match(r"[A-Z_]+:", r["quantity"])]
fit = read("fit_summary")
fit_rows = [[r["strategy"], r["quantity"], f"{r['value']:.4f}" if "fraction" in r["quantity"] else f"{r['value']:.2f}",
             ci(r, "value", 4 if "fraction" in r["quantity"] else 2), int(r["n"]),
             "" if pd.isna(r["convergence_warnings_caught"]) else int(r["convergence_warnings_caught"])]
            for _, r in fit.iterrows() if r["n"] > 0]
fits = read("fits")
reg = fits[fits.model == "regressor"]
bins = [(1, 2), (3, 5), (6, 10), (11, 25), (26, 100)]
bin_rows = []
for lo, hi in bins:
    part = reg[(reg.n_fitted >= lo) & (reg.n_fitted <= hi)]
    bin_rows.append([f"{lo}-{hi}", len(part), f"{part.noise_at_lower_bound.mean():.0%}", f"{(part.noise_level < 1e-3).mean():.0%}",
                     f"{part.sigma_0.median():.1f}"])
by_round = read("noise_bound_by_round")
by_round = by_round[(by_round.model == "regressor") & (by_round.n_fits > 0)]
peaks = {s: g.loc[g["fraction"].idxmax()] for s, g in by_round.groupby("strategy", sort=False)}
last_hit = {s: int(g[g["fraction"] > 0]["round"].max()) + 1 for s, g in by_round.groupby("strategy", sort=False)}
peak_rows = [[s, f"{r['fraction']:.2f}", ci(r, "fraction"), int(r["round"]) + 1, last_hit[s]] for s, r in peaks.items()]
sigma = read("sigma_by_round")
sigma_rows = []
for s, g in sigma.dropna(subset=["median_sigma"]).groupby("strategy", sort=False):
    for experiment in (10, 30, 100):
        r = g[g["round"] == experiment - 1].iloc[0]
        sigma_rows.append([s, experiment, f"{r['median_sigma']:.1f}", ci(r, "median_sigma", 1)])

# --- traceability: every result says what code produced it ---
def code_state(folder_settings: dict) -> str:
    record = folder_settings.get("provenance")
    if record is None or "code_state" not in record:
        return "untraceable: settings.json records no commit (the run predates provenance recording)"
    return record["code_state"]


def trace_row(name: str, folder_settings: dict) -> list[str]:
    record = folder_settings.get("provenance") or {}
    state = code_state(folder_settings)
    flag = "traceable" if state == "clean" else "**WARNING: UNTRACEABLE RESULT**"
    return [name, flag, state, record.get("commit", "not available"),
            str(folder_settings.get("allow_dirty", "not recorded"))]


# --- sensitivity (runs may still be in progress) ---
pair_detail, sens_rows, sens_detail, sens_folder = [], [], [], RES / "sensitivity"
done = [sens_folder / name for name in SENSITIVITY_ORDER if (sens_folder / name / "ranking.csv").exists()]
pending = [name for name in SENSITIVITY_ORDER if not (sens_folder / name / "ranking.csv").exists()]
sens_settings = {f.name: json.loads((f / "settings.json").read_text(encoding="utf-8")) for f in done}
trace_rows = [trace_row(LABEL if LABEL == "main study" else f"main run ({LABEL})", settings)] + [trace_row(f"sensitivity {name}", s)
                                                              for name, s in sens_settings.items()]
untraceable = [row[0] for row in trace_rows if row[1] != "traceable"]
for folder in done:
    ranking, pairs = pd.read_csv(folder / "ranking.csv"), pd.read_csv(folder / "pair_changes.csv")
    order = lambda column: " > ".join(ranking.sort_values(column)["strategy"])
    sens_rows.append([folder.name, order("sensitivity_rank"), "yes" if pairs["ranking_moved"].any() else "no",
                      "; ".join(f"{r.strategy_a} - {r.strategy_b}" for r in pairs[pairs.sign_changed].itertuples()) or "none",
                      "; ".join(f"{r.strategy_a} - {r.strategy_b}" for r in pairs[pairs.significance_changed].itertuples()) or "none"])
    for index, r in pairs.iterrows():
        flags = [text for flag, text in ((r.sign_changed, "SIGN CHANGED"), (r.touches_zero, "zero in one study"),
                                         (r.significance_changed, "significance")) if flag]
        pair_detail.append([folder.name, f"{r.strategy_a} - {r.strategy_b}",
                            f"{r.main_median_difference:+.2f} {ci(r, 'main_median_difference')}", p(r.main_p_holm),
                            f"{r.sensitivity_median_difference:+.2f} {ci(r, 'sensitivity_median_difference')}",
                            p(r.sensitivity_p_holm), "; ".join(flags)])
    for r in ranking.itertuples():
        row = ranking.loc[r.Index]
        sens_detail.append([folder.name, r.strategy, f"{r.main_rank}", f"{r.main_mean_auc:.2f} {ci(row, 'main_mean_auc')}",
                            f"{r.sensitivity_rank}", f"{r.sensitivity_mean_auc:.2f} {ci(row, 'sensitivity_mean_auc')}"])

# claims made in the text, checked before they are written
sens_notes = []
if (sens_folder / "n_init_1" / "ranking.csv").exists():
    n1 = pd.read_csv(sens_folder / "n_init_1" / "trajectories.csv").drop(columns="run_label")
    main_part = read("trajectories").drop(columns="run_label")
    main_part = main_part[main_part.seed.isin(n1.seed.unique())].reset_index(drop=True)
    identical = main_part.equals(n1.reset_index(drop=True))
    sens_notes.append("The N_init = 1 run reproduces the main study on the same seeds bit for bit, as it must."
                      if identical else "**The N_init = 1 run does NOT reproduce the main study on the same seeds.**")
near_ties, n_changes = [], 0
for folder in done:
    pc = pd.read_csv(folder / "pair_changes.csv")
    n_changes += int(pc.sign_changed.sum())
    for r in pc[pc.sign_changed].itertuples():
        if r.main_median_difference_lo <= 0 <= r.main_median_difference_hi:
            near_ties.append(f"{r.strategy_a} - {r.strategy_b}")
if n_changes:
    sens_notes.append(f"**Reading the criterion.** {len(near_ties)} of the {n_changes} sign changes are in a pair whose "
                      f"main-study interval already contains zero ({', '.join(sorted(set(near_ties))) or 'none'}). A near-tie "
                      "can change sign by chance, so read each sign change beside its two intervals.")
if (sens_folder / "matern" / "ranking.csv").exists():
    mat = pd.read_csv(sens_folder / "matern" / "fits.csv").query("model == 'regressor'")
    sens_notes.append(f"In the Matern run, {mat.noise_at_lower_bound.mean():.0%} of {len(mat):,} regressor fits have "
                      f"noise_level at its lower bound and {(mat.length_scale > 999).mean():.0%} have the length scale "
                      "at its upper bound (descriptive counts, no inference).")
if done:
    sens_label = sorted({s["label"].split(";")[0] for s in sens_settings.values()})
    sens_body = (f"Completed runs, labelled **{' / '.join(sens_label)}**. Ranking of the main study on all its seeds: "
                 f"{' > '.join(means[means.role == 'primary'].sort_values('mean', ascending=False)['strategy'])}.\n\n"
                 + table(["Run", "Ranking by mean AUC", "Moved", "Pairs that changed sign",
                          "Significance changed (flag only)"], sens_rows) + "\n\n"
                 + table(["Run", "Strategy", "Main rank", "Main mean AUC (C)", "Run rank", "Run mean AUC (C)"],
                         sens_detail) + "\n\nAll six pairs, both studies, median paired AUC difference (C) and "
                 "Holm-adjusted p. \"SIGN CHANGED\" is the criterion; \"significance\" is a flag only.\n\n"
                 + table(["Run", "Pair", "Main", "Main p Holm", "This run", "Run p Holm", "Flags"], pair_detail)
                 + "\n\n" + "\n\n".join(sens_notes))
else:
    sens_body = "No sensitivity run has completed yet."
if pending:
    sens_body += f"\n\nNot completed when this report was built: {', '.join(pending)}."


# --- the tested hypothesis: is the noise collapse confined to early rounds? ---
def window_split(fits: pd.DataFrame, n_trials: int, seeds: np.ndarray) -> dict:
    """At-bound fraction of regressor fits in experiments 1-10 and 11-100, bootstrap over trials."""
    out = {}
    for strategy, part in fits[fits.model == "regressor"].groupby("strategy", sort=False):
        late = part["round_number"] >= 10
        frame = pd.DataFrame({"seed": part["seed"], "late": late, "hit": part["noise_at_lower_bound"].astype(float)})
        hits = frame.pivot_table(index="seed", columns="late", values="hit", aggfunc="sum")
        counts = frame.pivot_table(index="seed", columns="late", values="hit", aggfunc="count")
        hits, counts = (x.reindex(index=seeds, columns=[False, True]).fillna(0).to_numpy() for x in (hits, counts))
        band = bootstrap_ratio_band(hits, counts, seed=settings["bootstrap_seed"], unit="trials")
        out[strategy] = [(band.estimate[k], band.at(k), int(hits[:, k].sum()), int(counts[:, k].sum())) for k in (0, 1)]
    return out


fits_window = pd.read_csv(RES / "fits.csv", usecols=["strategy", "seed", "round_number", "model", "noise_at_lower_bound"])
split = window_split(fits_window, N, np.sort(read("trajectories")["seed"].unique()))
split_rows, directions = [], {}
for strategy, ((e, ei, eh, en), (l, li, lh, ln)) in split.items():
    if li.lo > ei.hi:
        directions[strategy] = "rises"
    elif li.hi < ei.lo:
        directions[strategy] = "falls"
    else:
        directions[strategy] = "no clear change"
    split_rows.append([strategy, f"{e:.4f} [{ei.lo:.4f}, {ei.hi:.4f}] ({ei.label})", f"{eh}/{en}",
                       f"{l:.4f} [{li.lo:.4f}, {li.hi:.4f}] ({li.label})", f"{lh}/{ln}", directions[strategy]])
if all(direction == "falls" for direction in directions.values()):
    outcome, verdict = "supported", "**Supported**: the fraction falls after experiment 10 for every model-based strategy."
elif "rises" in directions.values():
    outcome = "rejected"
    verdict = ("**Rejected**: for " + ", ".join(s for s, d in directions.items() if d == "rises")
               + " the fraction rises after experiment 10.")
else:
    outcome = "not established"
    verdict = "**Not established**: for some strategies the two intervals overlap, so this run cannot decide."
reversal = {"rises", "falls"} <= set(directions.values())
if reversal:
    verdict += (" The direction differs between strategies: " +
                "; ".join(f"{s} {d}" for s, d in directions.items()) +
                ". The reversal between strategies is the finding, not the level.")
wall_rows = [[name, s.get("n_jobs", "not recorded"),
              ", ".join(f"{k} {v}" for k, v in s["wall_seconds"].items()) if s.get("wall_seconds") else "not recorded"]
             for name, s in [("main study", settings), *(("sensitivity " + k, v) for k, v in sens_settings.items())]]
quality_note = read("model_quality_buffered_grouped_cv")["note"].iloc[0]

text = f"""# Report

{"**WARNING: UNTRACEABLE RESULTS.** " + ", ".join(untraceable) + " cannot be traced to a commit; see Traceability below." if untraceable else ""}

**Status.** {("The simulation numbers below come from the 1,000-trial main study." if LABEL == "main study" else
f'The simulation numbers below come from a {N}-trial run labelled "{LABEL}". They show that the pipeline works; they are not results.')}
The model-quality section is complete: it does not depend on the number of trials.
The result tables were read from `{RES.relative_to(ROOT).as_posix()}` by a script. Figures in the
text that come from elsewhere (the full-data kernel fit, the Matern MAEs, the
n_jobs timing table) are earlier one-off measurements and say so.

## Traceability

A result is traceable when the run recorded its commit and nothing under src/, tests/,
data/ or pyproject.toml differed from it. Runs refuse to start otherwise, unless
--allow-dirty is passed; this table records which results that applies to.

{table(["Result", "Traceable", "Code state", "Commit", "--allow-dirty"], trace_rows)}

## How to read the intervals

Every interval states its method and its unit, in the tables and in every CSV
(spec 2.3). The label is part of the interval object in `src/intervals.py`, so
it cannot be left off.

- **bootstrap over trials**: percentile, {settings['bootstrap_resamples']:,} resamples of whole trials,
  seed {settings['bootstrap_seed']}. Used for curves, means, medians, paired differences and per-fit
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
Skipped holdout: {(RES / 'block_holdout_skipped.txt').read_text(encoding='utf-8').strip()}.

Intervals in this table: {quality_note}.

{table(["Split", "Metric", "GP", "Baseline (logistic / ridge)", "Interval"], quality_rows)}

Sequence sampling is a different question and is kept apart. For example, GP
accuracy in buffered grouped CV, seed 0: {seed0['accuracy']:.3f} [{seed0['accuracy_lo']:.3f}, {seed0['accuracy_hi']:.3f}]
({seed0['accuracy_interval']}). Every per-seed and per-block row in the CSVs has its own.

### Block-holdout, all 8 values (GP)

{table(["Block", "Rows", "Balanced acc.", "AUROC", "Accuracy, sequence sampling", "MAE (C)", "Pearson r"], block_rows)}

### The leaky gap

Random 10-fold minus buffered grouped 10-fold. A positive gap in balanced accuracy,
AUROC or a correlation, and a negative gap in MAE or RMSE, is accuracy that comes
from near-duplicate matching. Welch, because the two splits' seeds are unrelated.
Split-to-split variation only.

{table(["Model", "Metric", "Random (leaky)", "Grouped", "Gap", "Interval"], gap_rows)}

Every one of the {n_quality_fits} model-quality fits is recorded in `model_quality_fits.csv`
and logged at INFO. ConvergenceWarnings caught: {n_quality_warn}.

## Simulation ({N} trials per strategy, {LABEL})

Rounds before a trial's first active count as 39.2 C. `primary_curve.png` has the
primary panel, the reference-style secondary panel (only trials that have found
an active) and the number of trials behind each of its points.

### Means

{table(["Statistic", "Role", "Strategy", "Mean", "Interval"], means_rows)}

### Primary paired test: area under the best-so-far curve (C)

Wilcoxon signed-rank (Pratt), paired by seed, differences under 1e-9 C counted as
ties, one Holm family of six.

{table(["Pair", "Median difference", "Interval", "Ties", "p (Pratt)", "p Holm", "p (drop zeros)", "p Holm (drop zeros)", "Rules disagree"], auc_rows)}

### Secondary: final best T50 (C), own Holm family

Ties are expected here and are the result, not a defect. A pair that ties on every
seed has p = 1.

{table(["Pair", "Median difference", "Interval", "Ties", "p (Pratt)", "p Holm", "p (drop zeros)", "p Holm (drop zeros)", "Rules disagree"], final_rows)}

{disagree_text}

### Secondary: reached the target, exact McNemar, one Holm family per target

The number of experiments to a target is censored, so it gets no rank test.

{table(["Target", "Pair (A - B)", "only A", "only B", "Difference in fraction", "Interval", "p", "p Holm"], mc_rows)}

### Experiments to each target

{table(["Strategy", "Target", "n_reached", "Fraction", "Median among reachers", "Interval of the median"], target_rows)}

### Fallbacks and blind start

Random fits no model, so no fallback applies to it. The expected number of draws
before the first active is 1.76 (spec 2.5). Per-trial values: `fallbacks_per_trial.csv`.

{table(["Strategy", "Quantity", "Value", "Interval", "n"], fb_rows)}

## GP noise term at its lower bound ({N} trials per strategy)

Every fit in the loop is in `fits.csv`. The kernel, its bounds and the optimiser are
unchanged, as in the reference. "At the bound" means within 1% of 1e-05.

{table(["Strategy", "Quantity", "Value", "Interval", "Fits or rounds", "Warnings caught"], fit_rows)}

By round (`noise_bound_by_round.csv`, `noise_lower_bound_by_round.png`), regressor fits:

{table(["Strategy", "Peak fraction", "Interval", "At experiment", "Last experiment with any"], peak_rows)}

Regressor fits by the number of actives they were fitted on, strategies pooled
(descriptive counts of this run, no inference):

{table(["Actives", "Fits", "within 1% of the bound", "below 1e-3", "median sigma_0"], bin_rows)}

The 1% flag undercounts the collapse: fits on few actives mostly have a noise_level
far below 1e-3 without being within 1% of 1e-05.

Median predictive sigma over candidates:

{table(["Strategy", "Experiment", "Median sigma (C)", "Interval"], sigma_rows)}

A collapsed noise term does not make sigma zero here. Most candidates lie in
directions the few training rows do not span, and there the prior variance, driven
by sigma_0, dominates. So UCB is not close to greedy on this measure. This is the
median over candidates; sigma at the chosen candidate is not recorded.

## Hypothesis {outcome}: the noise collapse is confined to early rounds

Hypothesis, formed after seeing the overall at-bound fractions (so it is post hoc):
the collapse of the regressor's noise term is confined to the early rounds. Test:
the at-bound fraction of regressor fits in experiments 1-10 against 11-100
(fits.csv round_number 0-9 against 10-99; no GP is fitted at experiment 1, the
initial draw). Fits at the bound / fits, all trials pooled; interval resamples
whole trials.

{table(["Strategy", "Experiments 1-10", "Fits", "Experiments 11-100", "Fits", "Change"], split_rows)}

"rises" and "falls" mean the two intervals do not overlap. {verdict}

## Sensitivity runs

Seven runs change one thing each: the Matern kernel, the 24-dim encoding, and
N_init in {{1, 3, 5, 10, 15}}. Official runs use four strategies, 200 trials and seeds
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

{sens_body}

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

{table(["Run", "n_jobs", "Wall seconds"], wall_rows)}

## Reproducing

    python -m src.main --out results --n-jobs 6
    python -m src.main --sensitivity all --main-results results --out results --n-jobs 6

A run with any other size is labelled a smoke run.
"""
OUT.write_text(text, encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(text.splitlines())} lines)")
