"""The six report figures, assembled from the result CSVs of finished runs (spec 2.7, 3.3, 3.6, 6).

    python -m src.main --figures --main-results results

reads results/ (the main study) and results/sensitivity/ and writes
results/figures/: one PNG per figure at 300 dpi, a CSV of every number a
figure shows that is not already in a result CSV, and settings.json with the
commit that drew them. Drawing is src/report_plots.py; the statistics are the ones of
src/analyse.py, src/diagnostics.py and src/model_quality.py.

Where a figure recomputes a number a run already stored, the two are asserted
equal, so a figure can never quietly disagree with the tables.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import analyse
from src import diagnostics
from src import report_plots
from src import run
from src.dataset import StudySet
from src.intervals import Band, bootstrap_mean, t_interval
from src.model_quality import out_of_fold_t50, regression_metrics
from src.sensitivity import CONFIGS

FIGURES = {1: "fig1_best_so_far", 2: "fig2_fraction_reached", 3: "fig3_model_quality",
           4: "fig4_noise_bound_binned", 5: "fig5_sensitivity_ucb_auc", 6: "fig6_predicted_vs_measured"}
SENSITIVITY_ORDER = ("n_init_1", "n_init_3", "n_init_5", "n_init_10", "n_init_15", "compact24", "matern")
BIN_WIDTH = 10  # Fig 4: "binned in tens" (fixed with the user)
FIG6_FOLD_SEED = 0  # Fig 6: one fold assignment, seed 0 (fixed with the user)
MODEL_STRATEGIES = ("ucb", "ucb_positive", "expected_ucb")
assert set(SENSITIVITY_ORDER) == set(CONFIGS), "Fig 5 orders every sensitivity configuration"


def _csv(folder: Path, name: str, **options) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv", low_memory=False, **options)


def best_t50_by_trial(trajectories: pd.DataFrame, strategy: str) -> tuple[np.ndarray, np.ndarray]:
    """Seeds and the (trials x experiments) best active T50 so far, nan before the first active."""
    wide = trajectories[trajectories["strategy"] == strategy].pivot(index="seed", columns="round", values="best_t50")
    return wide.index.to_numpy(), wide.sort_index(axis=1).to_numpy(dtype=np.float64)


def auc_by_trial(best: np.ndarray) -> np.ndarray:
    """The primary statistic per trial: mean best so far, T50_FLOOR before the first active (spec 2.7)."""
    return np.where(np.isnan(best), analyse.T50_FLOOR, best).mean(axis=1)


def fig1_bands(results: Path) -> dict[str, Band]:
    """The primary curve exactly as the main study stored it."""
    curve = _csv(results, "primary_curve")
    bands = {}
    for strategy, part in curve.groupby("strategy", sort=False):
        part = part.sort_values("experiment")
        method, _, unit = part["mean_interval"].iloc[0].partition(" over ")
        bands[strategy] = Band(part["mean"].to_numpy(), part["mean_lo"].to_numpy(), part["mean_hi"].to_numpy(),
                               unit, method)
    return bands


def fig2_rows(trajectories: pd.DataFrame, targets: pd.DataFrame) -> tuple[list[dict], dict]:
    """Fraction of trials that have reached each target after each experiment (Wilson over trials)."""
    rows, bands = [], {name: {} for name in analyse.TARGETS}
    for strategy in trajectories["strategy"].unique():
        _, best = best_t50_by_trial(trajectories, strategy)
        for target_name, target in analyse.TARGETS.items():
            band = analyse.fraction_reached_by_experiment(best, target)
            stored = targets[(targets.strategy == strategy) & (targets.target_name == target_name)]
            assert band.estimate[-1] == stored["fraction_reached"].item(), \
                f"Fig 2 {strategy} {target_name}: last point disagrees with targets.csv"
            bands[target_name][strategy] = band
            rows += [{"strategy": strategy, "target_name": target_name, "target": target, "experiment": k + 1,
                      "n_trials": best.shape[0], "fraction": band.estimate[k], **band.at(k).columns("fraction")}
                     for k in range(best.shape[1])]
    return rows, bands


def fig4_rows(fits: pd.DataFrame, seeds: dict[str, np.ndarray], budget: int, *, seed: int) -> tuple[list[dict], dict]:
    """At-bound fraction of regressor fits per bin of BIN_WIDTH experiments, bootstrap over trials."""
    rows, bands = [], {}
    regressor = fits[fits["model"] == "regressor"]
    for strategy in MODEL_STRATEGIES:
        part = regressor[regressor["strategy"] == strategy]
        position = {s: row for row, s in enumerate(seeds[strategy])}
        hits, counts = np.zeros((len(position), budget)), np.zeros((len(position), budget))
        np.add.at(counts, (part["seed"].map(position).to_numpy(), part["round_number"].to_numpy()), 1.0)
        np.add.at(hits, (part["seed"].map(position).to_numpy(), part["round_number"].to_numpy()),
                  part["noise_at_lower_bound"].astype(float).to_numpy())
        band = diagnostics.binned_fraction(hits, counts, width=BIN_WIDTH, seed=seed)
        bands[strategy] = band
        per_bin = counts.reshape(len(position), -1, BIN_WIDTH).sum(axis=(0, 2))
        rows += [{"strategy": strategy, "first_experiment": BIN_WIDTH * b + 1, "last_experiment": BIN_WIDTH * (b + 1),
                  "n_trials": len(position), "n_fits": int(per_bin[b]), "fraction": band.estimate[b],
                  **band.at(b).columns("fraction")} for b in range(len(band.estimate))]
    return rows, bands


def _primary_mean(folder: Path, strategy: str) -> pd.Series:
    means = _csv(folder, "strategy_means")
    return means[(means.role == "primary") & (means.strategy == strategy)].iloc[0]


def fig5_rows(results: Path, main_trajectories: pd.DataFrame, *, seed: int) -> list[dict]:
    """UCB and random per finished sensitivity run; random against the main study on the same seeds."""
    main_random = main_trajectories[main_trajectories["strategy"] == "random"]
    main_seeds, main_best = best_t50_by_trial(main_random, "random")
    main_auc = dict(zip(main_seeds, auc_by_trial(main_best)))
    main_picks = main_random.sort_values("round").groupby("seed")["chosen"].apply(tuple)
    rows = []
    for name in SENSITIVITY_ORDER:
        folder = results / "sensitivity" / name
        if not (folder / "ranking.csv").exists():
            continue  # not finished; the report lists it
        trajectories = _csv(folder, "trajectories", usecols=["strategy", "seed", "round", "chosen", "best_t50"])
        seeds, best = best_t50_by_trial(trajectories, "random")
        auc = auc_by_trial(best)
        missing = set(seeds) - set(main_auc)
        assert not missing, f"{name}: seeds {sorted(missing)[:5]} are not in the main study"
        baseline = np.array([main_auc[s] for s in seeds])
        stored_random, stored_ucb = _primary_mean(folder, "random"), _primary_mean(folder, "ucb")
        assert abs(auc.mean() - stored_random["mean"]) < 1e-9, f"{name}: random AUC disagrees with strategy_means.csv"
        picks = trajectories[trajectories["strategy"] == "random"].sort_values("round").groupby("seed")["chosen"]
        identical = np.mean([picks.get_group(s).tolist() == list(main_picks[s]) for s in seeds])
        shared = np.mean([len(set(picks.get_group(s)) & set(main_picks[s])) for s in seeds])
        difference = analyse.snap_zeros(auc - baseline)
        rows.append({"config": name, "n_trials": len(seeds),
                     "ucb_mean": stored_ucb["mean"], "ucb_lo": stored_ucb["mean_lo"], "ucb_hi": stored_ucb["mean_hi"],
                     "ucb_interval": stored_ucb["mean_interval"],
                     "random_mean": auc.mean(), "random_lo": stored_random["mean_lo"],
                     "random_hi": stored_random["mean_hi"], "random_interval": stored_random["mean_interval"],
                     "baseline_random_mean": baseline.mean(), "random_identical_picks": identical,
                     "random_shared_picks_mean": shared,
                     "random_minus_baseline": difference.mean(),
                     **bootstrap_mean(difference, seed=seed, unit="trials").columns("random_minus_baseline")})
    return rows


def fig6_rows(results: Path, study: StudySet, features: np.ndarray) -> tuple[list[dict], dict]:
    """Seed FIG6_FOLD_SEED's out-of-fold T50 predictions; its r must be the stored one."""
    with threadpool_limits(limits=1):  # as in run.write_model_quality, so the fits are the stored ones
        rows, measured, predicted = out_of_fold_t50(features, study, seed=FIG6_FOLD_SEED, model="gp")
    r = regression_metrics(measured, predicted)["pearson_r"]
    replicates = _csv(results, "model_quality_buffered_grouped_cv_by_replicate")
    stored = replicates[(replicates.model == "gp") & (replicates.replicate == f"seed {FIG6_FOLD_SEED}")]
    assert r == stored["pearson_r"].item(), f"Fig 6 r {r!r} is not the stored {stored['pearson_r'].item()!r}"
    by_seed = replicates[replicates.model == "gp"]["pearson_r"].to_numpy()
    summary = {"r_seed": r, "r_mean": float(by_seed.mean()), "r_interval": t_interval(by_seed, unit="seeds"),
               "n_seeds": len(by_seed)}
    table = [{"row": int(i), "measured_t50": m, "predicted_t50": p, "fold_seed": FIG6_FOLD_SEED, "pearson_r": r,
              "mean_pearson_r_over_seeds": summary["r_mean"], **summary["r_interval"].columns("mean_pearson_r"),
              "n_seeds": summary["n_seeds"]} for i, m, p in zip(rows, measured, predicted)]
    return table, {**summary, "measured": measured, "predicted": predicted}


def write_figures(results: Path, study: StudySet, features: np.ndarray, *, seed: int, record: dict,
                  allow_dirty: bool) -> Path:
    """All six figures and their data into results/figures; returns that folder."""
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    label = f"report figures from {results.as_posix()}"
    settings = {"seed": seed, "source": results.as_posix(), "dpi": report_plots.REPORT_DPI, "bin_width": BIN_WIDTH,
                "fig6_fold_seed": FIG6_FOLD_SEED, "figures": {str(k): v for k, v in FIGURES.items()}}
    started_at, start = run.now(), time.perf_counter()
    run.write_settings(out, label, settings, started_at=started_at, record=record, allow_dirty=allow_dirty)
    budget = int(_csv(results, "primary_curve")["experiment"].max())
    trajectories = _csv(results, "trajectories", usecols=["strategy", "seed", "round", "chosen", "best_t50"])

    report_plots.plot_report_best_so_far(fig1_bands(results), out / f"{FIGURES[1]}.png")
    rows, bands = fig2_rows(trajectories, _csv(results, "targets"))
    run.write_csv(rows, out / f"{FIGURES[2]}.csv", label)
    report_plots.plot_report_fraction_reached(bands, out / f"{FIGURES[2]}.png")
    quality = pd.concat([_csv(results, f"model_quality_{split}")
                         for split in ("buffered_grouped_cv", "block_holdout", "random_kfold")])
    report_plots.plot_report_model_quality(quality[quality.model == "gp"], out / f"{FIGURES[3]}.png")
    seeds = {s: np.sort(trajectories.loc[trajectories.strategy == s, "seed"].unique()) for s in MODEL_STRATEGIES}
    fits = _csv(results, "fits", usecols=["strategy", "seed", "round_number", "model", "noise_at_lower_bound"])
    rows, bands = fig4_rows(fits, seeds, budget, seed=seed)
    run.write_csv(rows, out / f"{FIGURES[4]}.csv", label)
    report_plots.plot_report_noise_bound(bands, out / f"{FIGURES[4]}.png", bin_width=BIN_WIDTH)
    rows = fig5_rows(results, trajectories, seed=seed)
    run.write_csv(rows, out / f"{FIGURES[5]}.csv", label)
    if rows:
        points = pd.DataFrame(rows)
        baseline = points["baseline_random_mean"].unique()
        assert len(baseline) == 1, f"every sensitivity run uses the same seeds, so one baseline; got {baseline}"
        report_plots.plot_report_sensitivity(points, out / f"{FIGURES[5]}.png", baseline=float(baseline[0]))
    rows, scatter = fig6_rows(results, study, features)
    run.write_csv(rows, out / f"{FIGURES[6]}.csv", label)
    report_plots.plot_report_predicted_vs_measured(scatter["measured"], scatter["predicted"], out / f"{FIGURES[6]}.png",
                                            r_seed=scatter["r_seed"], r_mean=scatter["r_mean"],
                                            r_interval=scatter["r_interval"])
    run.write_settings(out, label, settings, started_at=started_at, record=record, allow_dirty=allow_dirty,
                       wall_seconds={"total": time.perf_counter() - start})
    return out
