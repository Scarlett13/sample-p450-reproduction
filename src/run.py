"""Run the trials, aggregate the results, write the CSVs and figures (spec 3, 6).

Trial i of every strategy uses seed + i, so trials are paired by seed across
strategies (spec 2.6 test 6). Trials run in n_jobs worker processes (joblib,
spec 3.7). Each worker pins BLAS/OpenMP to one thread, so workers do not
contend for cores; that also makes every trial's arithmetic independent of
n_jobs, so results are bit-identical for any value.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from src import analyse
from src import diagnostics
from src import plots
from src import sensitivity
from src.acquisition import STRATEGIES
from src.dataset import StudySet
from src.intervals import CI_LEVEL, N_RESAMPLES, Band, flat_row
from src.model_quality import evaluate_block_holdout, evaluate_cv, leaky_gap
from src.models import DOT_PRODUCT, Fallback
from src.sensitivity import Comparison, SensitivityConfig
from src.simulate import Trajectory, run_trial

MAIN_STUDY, SMOKE_RUN = "main study", "SMOKE RUN, not a result"
MODEL_QUALITY = "model-quality study, complete (seeds 0-9)"
NOT_AVAILABLE = "not available"
ROOT = Path(__file__).resolve().parent.parent
SPECIFICATION = Path("docs") / "specification.pdf"  # the design the code implements (CLAUDE.md: the spec decides)
# What a result depends on: code, data and the specification. The rest of docs/, and results/, do not.
RESULT_INPUTS = ("src", "tests", "data", "pyproject.toml", SPECIFICATION.as_posix())
LIBRARIES = ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "joblib", "threadpoolctl")

FLOAT_COLUMNS = ("t50", "best_t50", "median_sigma")

logger = logging.getLogger("run")


def write_csv(rows: list[dict], path: Path, label: str, columns: list[str] | None = None) -> None:
    """One CSV; run_label says which study every row belongs to."""
    frame = pd.DataFrame(rows, columns=columns)
    frame.insert(0, "run_label", label)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)


def _trajectory_rows(t: Trajectory) -> list[dict]:
    return [{"strategy": t.strategy, "seed": t.seed, "round": r, "chosen": int(t.chosen[r]),
             "is_initial": bool(t.is_initial[r]), "active": bool(t.active[r]), "t50": t.t50[r],
             "best_t50": t.best_t50[r], "fallback": t.fallback[r].name if t.fallback[r] else "",
             "median_sigma": t.median_sigma[r]} for r in range(t.budget)]


def _run_one(study: StudySet, features: np.ndarray, strategy: str, budget: int, seed: int, n_init: int,
             kernel: str = DOT_PRODUCT) -> Trajectory:
    """One trial, with BLAS/OpenMP pinned to one thread for its whole duration."""
    with threadpool_limits(limits=1):
        return run_trial(study, features, strategy, budget, seed, n_init=n_init, kernel=kernel)


def run_simulation(
    study: StudySet, features: np.ndarray, *, strategies: Sequence[str], trials: int, budget: int,
    seed: int, n_init: int, n_jobs: int, kernel: str = DOT_PRODUCT,
) -> dict[str, list[Trajectory]]:
    """Trials seed..seed+trials-1 of every strategy, n_jobs at a time; ordered by seed."""
    tasks = [(strategy, seed + i) for i in range(trials) for strategy in strategies]
    start = time.perf_counter()
    # batch_size=1: trials differ ~10x in cost by strategy, so hand them out one at a time
    trajectories = Parallel(n_jobs=n_jobs, batch_size=1)(
        delayed(_run_one)(study, features, strategy, budget, trial_seed, n_init, kernel)
        for strategy, trial_seed in tasks)
    logger.info("simulation: %d trials in %.1f s wall with n_jobs=%d",
                len(tasks), time.perf_counter() - start, n_jobs)
    by_strategy: dict[str, list[Trajectory]] = {strategy: [] for strategy in strategies}
    for trajectory in trajectories:
        by_strategy[trajectory.strategy].append(trajectory)
    return by_strategy


def is_main_study(settings: dict) -> bool:
    """True only for the exact spec 2.7 settings; anything else is labelled a smoke run."""
    return (settings["trials"], settings["budget"], settings["n_init"], settings["seed"]) == (1000, 100, 1, 0) \
        and list(settings["strategies"]) == list(STRATEGIES)


def _git(root: Path, *arguments: str) -> list[str] | None:
    """Output lines of a git command run in root; None when git or the checkout is not there."""
    try:
        completed = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True,
                                   encoding="utf-8", check=False)
    except OSError:
        return None
    return completed.stdout.splitlines() if completed.returncode == 0 else None


class UntraceableRunError(RuntimeError):
    """The code or data that would produce a result is not committed (and --allow-dirty was not given)."""


def provenance(root: Path = ROOT) -> dict:
    """What produced the results: commit, code state, specification, Python and library versions.

    code_state is "clean" when nothing under RESULT_INPUTS differs from the
    commit, "dirty: <paths>" when something does (untracked files included),
    and "untraceable: not a git checkout" when there is no commit to name.
    The specification is in RESULT_INPUTS, and its SHA-256 is recorded too, so
    a result names the design it implements as well as the code (decided by the
    project owner on 2026-12-03; the spec itself is silent on provenance).
    """
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *RESULT_INPUTS)
    libraries = {}
    for name in LIBRARIES:
        try:
            libraries[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libraries[name] = NOT_AVAILABLE
    if head is None or status is None:
        dirty, state = NOT_AVAILABLE, "untraceable: not a git checkout"
    else:
        dirty = [line[3:] for line in status]  # porcelain v1: two status letters, a space, the path
        state = "clean" if not dirty else "dirty: " + ", ".join(dirty)
    return {"commit": head[0] if head else NOT_AVAILABLE, "code_state": state, "dirty_paths": dirty,
            "specification": specification_record(root),
            "python": platform.python_version(), "libraries": libraries, "platform": platform.platform()}


def specification_record(root: Path = ROOT) -> dict:
    """The specification's path and the SHA-256 of its bytes as they are on disk now."""
    spec = root / SPECIFICATION
    digest = hashlib.sha256(spec.read_bytes()).hexdigest() if spec.is_file() else NOT_AVAILABLE
    return {"path": SPECIFICATION.as_posix(), "sha256": digest}


def check_traceable(record: dict, *, allow_dirty: bool) -> None:
    """Refuse a run that cannot be traced to a commit, unless the caller allows it.

    An allowed run is not hidden: settings.json records allow_dirty, the code
    state and the dirty paths, and the report labels its results untraceable.
    """
    if record["code_state"] == "clean":
        return
    if allow_dirty:
        logger.warning("running anyway (--allow-dirty); results will be labelled untraceable: %s", record["code_state"])
        return
    raise UntraceableRunError(f"refusing to run, the result could not be traced to a commit: {record['code_state']}. "
                              "Commit first, or pass --allow-dirty to run with the result labelled untraceable.")


def now() -> str:
    """The local time with its UTC offset, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_settings(out: Path, label: str, settings: dict, *, started_at: str, record: dict, allow_dirty: bool,
                   wall_seconds: dict[str, float] | None = None) -> None:
    """Everything needed to rerun and read these results (spec 2.7), and what produced them.

    Written once when the run starts (status "running") and again when it ends
    (status "complete", with the wall time of each phase), so an interrupted
    run still leaves its start time and provenance behind.
    """
    everything = {"label": label, **settings, "bootstrap_resamples": N_RESAMPLES,
                  "bootstrap_method": "percentile", "bootstrap_unit": "trials (whole trials resampled)",
                  "bootstrap_seed": settings["seed"], "confidence_level": CI_LEVEL,
                  "status": "running" if wall_seconds is None else "complete", "started_at": started_at,
                  "finished_at": None if wall_seconds is None else now(),
                  "wall_seconds": {key: round(value, 1) for key, value in (wall_seconds or {}).items()},
                  "traceable": record["code_state"] == "clean", "allow_dirty": allow_dirty,
                  "provenance": record}
    with open(out / "settings.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(everything, handle, indent=2)
        handle.write("\n")


def _curve_rows(by_strategy: dict[str, list[Trajectory]], curves: dict[str, Band], n: dict[str, np.ndarray],
                kind: str) -> list[dict]:
    return [{"curve": kind, "strategy": name, "experiment": k + 1, "n_contributing": int(n[name][k]),
             "mean": band.estimate[k], **band.at(k).columns("mean")}
            for name, band in curves.items() for k in range(len(band.estimate))]


def _write_outcomes(by_strategy: dict[str, list[Trajectory]], out: Path, seed: int, label: str) -> None:
    """Curves, targets, means and paired tests. Every table names its statistic (spec 2.7)."""
    primary = {name: analyse.primary_curve(ts, seed=seed) for name, ts in by_strategy.items()}
    reference, contributing = {}, {}
    for name, ts in by_strategy.items():
        reference[name], contributing[name] = analyse.reference_curve(ts, seed=seed)
    everyone = {name: np.full(len(band.estimate), len(by_strategy[name])) for name, band in primary.items()}
    write_csv(_curve_rows(by_strategy, primary, everyone, "primary: all trials, 39.2 C before the first active"),
           out / "primary_curve.csv", label)
    write_csv(_curve_rows(by_strategy, reference, contributing,
                       "secondary, reference style: only trials that have found an active"),
           out / "reference_curve.csv", label)
    write_csv([{"strategy": name, "target_name": target_name,
             **flat_row(analyse.target_summary(ts, target, seed=seed))}
            for name, ts in by_strategy.items() for target_name, target in analyse.TARGETS.items()],
           out / "targets.csv", label)
    write_csv([flat_row(row) for statistic in (analyse.AUC, analyse.FINAL_BEST)
            for row in analyse.strategy_means(by_strategy, statistic, seed=seed)], out / "strategy_means.csv", label)
    if len(by_strategy) > 1:
        for statistic, name in ((analyse.AUC, "paired_primary_auc"), (analyse.FINAL_BEST, "paired_secondary_final")):
            write_csv([flat_row(r) for r in analyse.paired_comparisons(by_strategy, statistic, seed=seed)],
                   out / f"{name}.csv", label)
        write_csv([flat_row(r) for target in analyse.TARGETS.values()
                for r in analyse.mcnemar_comparisons(by_strategy, target, seed=seed)],
               out / "paired_secondary_targets_mcnemar.csv", label)
    plots.plot_primary_curves(primary, reference, contributing, out / "primary_curve.png", label=label)


def _write_diagnostics(by_strategy: dict[str, list[Trajectory]], out: Path, seed: int, label: str) -> None:
    """Fallbacks, noise-bound fractions and predictive sigma (spec 2.3, 2.5)."""
    write_csv([row for ts in by_strategy.values() for row in diagnostics.fallback_per_trial(ts)],
           out / "fallbacks_per_trial.csv", label)
    write_csv([{"strategy": name, **flat_row(e)} for name, ts in by_strategy.items()
            for e in diagnostics.fallback_summary(ts, seed=seed)], out / "fallbacks.csv", label)
    summary, bound_rows, sigma_rows, regressor_bound, sigma_bands = [], [], [], {}, {}
    for name, ts in by_strategy.items():
        for model in diagnostics.MODEL_NAMES:
            share = diagnostics.noise_lower_bound_fraction(ts, model, seed=seed)
            caught = sum(r.convergence_warnings for t in ts for r in t.fits if r.model == model)
            summary.append({"strategy": name, "model": model, **flat_row(share),
                            "convergence_warnings_caught": caught})
            band, fits = diagnostics.noise_lower_bound_by_round(ts, model, seed=seed)
            bound_rows += [{"strategy": name, "model": model, "round": r, "n_fits": int(fits[r]),
                            "fraction": band.estimate[r], **band.at(r).columns("fraction")} for r in range(len(fits))]
            if model == "regressor":
                regressor_bound[name] = band
        summary.append({"strategy": name, "model": "regressor",
                        **flat_row(diagnostics.overall_median_sigma(ts, seed=seed))})
        sigma, n_trials = diagnostics.median_sigma_by_round(ts, seed=seed)
        sigma_bands[name] = sigma
        sigma_rows += [{"strategy": name, "round": r, "n_trials_with_regressor": int(n_trials[r]),
                        "median_sigma": sigma.estimate[r], **sigma.at(r).columns("median_sigma")}
                       for r in range(len(n_trials))]
    write_csv(summary, out / "fit_summary.csv", label)
    write_csv(bound_rows, out / "noise_bound_by_round.csv", label)
    write_csv(sigma_rows, out / "sigma_by_round.csv", label)
    plots.plot_by_round(regressor_bound, out / "noise_lower_bound_by_round.png", label=label,
                        ylabel="fraction of regressor fits",
                        title="GP regressor fits with noise_level at its lower bound (within 1%)")
    plots.plot_by_round(sigma_bands, out / "median_sigma_by_round.png", label=label,
                        ylabel="predictive sigma (C)",
                        title="Median predictive sigma over candidates (median over trials)")


def write_simulation_results(by_strategy: dict[str, list[Trajectory]], out: Path, seed: int, label: str) -> None:
    """Every CSV and figure of one simulation study."""
    out.mkdir(parents=True, exist_ok=True)
    write_csv([row for ts in by_strategy.values() for t in ts for row in _trajectory_rows(t)],
           out / "trajectories.csv", label)
    write_csv([{"strategy": t.strategy, "seed": t.seed, **asdict(record)}
            for ts in by_strategy.values() for t in ts for record in t.fits], out / "fits.csv", label,
           columns=["strategy", "seed", *diagnostics.FitRecord.__dataclass_fields__])
    _write_outcomes(by_strategy, out, seed, label)
    _write_diagnostics(by_strategy, out, seed, label)


def write_model_quality(study: StudySet, features: np.ndarray, out: Path) -> float:
    """The three splits, the named leaky gap, and every model-quality fit (spec 2.1, 2.3).

    The study always runs in full, whatever --trials is, so it has its own
    label. Returns its wall time in seconds.
    """
    start = time.perf_counter()
    label = MODEL_QUALITY
    with threadpool_limits(limits=1):
        grouped = evaluate_cv(features, study, "buffered_grouped_cv")
        block_table, skipped = evaluate_block_holdout(features, study)
        leaky = evaluate_cv(features, study, "random_kfold")
    with open(out / "block_holdout_skipped.txt", "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(skipped) + "\n")
    summaries = []
    for table in (grouped, block_table, leaky):
        write_csv(table.replicate_rows(), out / f"model_quality_{table.split}_by_replicate.csv", label)
        summary = [{**row, "values": " ".join(f"{x:.4g}" for x in row["values"])} for row in table.summary()]
        write_csv(summary, out / f"model_quality_{table.split}.csv", label)
        summaries += summary
    write_csv(leaky_gap(leaky, grouped), out / "leaky_gap.csv", label)
    fits = pd.DataFrame([fit for table in (grouped, block_table, leaky) for fit in table.fits])
    write_csv(fits.to_dict("records"), out / "model_quality_fits.csv", label)
    counts = fits.groupby(["model_set", "model"]).agg(
        n_fits=("fold", "size"), n_noise_at_lower_bound=("noise_at_lower_bound", "sum"),
        convergence_warnings=("convergence_warnings", "sum")).reset_index()
    for row in counts.to_dict("records"):
        print(f"model quality, {row['model_set']} {row['model']}: {row['n_fits']} fits; "
              f"noise_level at its lower bound in {row['n_noise_at_lower_bound']}; "
              f"{row['convergence_warnings']} ConvergenceWarnings caught", flush=True)
    headline = pd.DataFrame(summaries)
    plots.plot_model_quality(headline[headline["metric"].isin(["balanced_accuracy", "auroc", "pearson_r"])],
                             out / "model_quality.png")
    return time.perf_counter() - start


# --- sensitivity runs (spec 3.6) --------------------------------------------------

def read_trajectories(folder: Path) -> dict[str, list[Trajectory]]:
    """The trajectories written by an earlier run, without their fit records."""
    with open(folder / "trajectories.csv", "r", encoding="utf-8", newline="") as handle:
        frame = pd.read_csv(handle, keep_default_na=False, dtype={column: str for column in FLOAT_COLUMNS})
    for column in FLOAT_COLUMNS:  # Python's float() parses exactly, whatever the pandas version
        frame[column] = [float(text) if text else np.nan for text in frame[column]]
    by_strategy: dict[str, list[Trajectory]] = {}
    for (strategy, seed), rows in frame.groupby(["strategy", "seed"], sort=False):
        rows = rows.sort_values("round")
        by_strategy.setdefault(strategy, []).append(Trajectory(
            strategy, int(seed), len(rows), int(rows["is_initial"].sum()), rows["chosen"].to_numpy(np.int64),
            rows["active"].to_numpy(bool), rows["t50"].to_numpy(np.float64), rows["best_t50"].to_numpy(np.float64),
            rows["is_initial"].to_numpy(bool),
            tuple(Fallback[name] if name else None for name in rows["fallback"]), (),
            rows["median_sigma"].to_numpy(np.float64)))
    return by_strategy


def run_sensitivity(
    study: StudySet, config: SensitivityConfig, main_dir: Path, out: Path, *, trials: int, budget: int, n_jobs: int,
    record: dict | None = None, allow_dirty: bool = False,
) -> Comparison:
    """One reduced-trial run, its results, and its comparison with the main study on the same seeds.

    record is the provenance taken when the command started (taken here if not given).
    """
    record = provenance() if record is None else record
    with open(main_dir / "settings.json", "r", encoding="utf-8") as handle:
        main_label = json.load(handle)["label"]
    if sensitivity.is_official(trials, budget) and main_label != MAIN_STUDY:
        raise ValueError(f"{main_dir} holds {main_label!r}; the sensitivity runs compare with the main study")
    seed, label = sensitivity.SENSITIVITY_SEED, sensitivity.run_label(config, trials, budget)
    folder = out / "sensitivity" / config.name
    folder.mkdir(parents=True, exist_ok=True)
    logger.info("%s", label)
    settings = {**asdict(config), "strategies": list(STRATEGIES), "trials": trials, "budget": budget,
                "seed": seed, "n_jobs": n_jobs, "main_results": str(main_dir)}
    started_at, start = now(), time.perf_counter()
    write_settings(folder, label, settings, started_at=started_at, record=record, allow_dirty=allow_dirty)
    by_strategy = run_simulation(study, sensitivity.features_for(config, study), strategies=list(STRATEGIES),
                                 trials=trials, budget=budget, seed=seed, n_init=config.n_init, n_jobs=n_jobs,
                                 kernel=config.kernel)
    simulated = time.perf_counter()
    write_simulation_results(by_strategy, folder, seed, label)
    written = time.perf_counter()
    comparison = sensitivity.compare(read_trajectories(main_dir), by_strategy, seed=seed)
    write_csv([flat_row(row) for row in comparison.ranking], folder / "ranking.csv", label)
    write_csv([{**flat_row(pair), "ranking_moved": comparison.ranking_moved} for pair in comparison.pairs],
           folder / "pair_changes.csv", label)
    text = sensitivity.comparison_text(comparison, label)
    with open(folder / "comparison.txt", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    end = time.perf_counter()
    write_settings(folder, label, settings, started_at=started_at, record=record, allow_dirty=allow_dirty,
                   wall_seconds={
        "simulation": simulated - start, "simulation_statistics": written - simulated,
        "comparison": end - written, "total": end - start})
    print(text, flush=True)
    return comparison
