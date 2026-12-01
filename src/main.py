"""The one CLI entry point: run the simulation, analyse it, write CSV and figures.

    python -m src.main --strategies random ucb --trials 1000 --budget 100 --n-init 1 --seed 0 --out results

Defaults are spec 2.7: 1,000 trials per strategy, a budget of 100 that counts
the initial draw (spec 2.5), N_init = 1, one sequence per round. Trial i of
every strategy uses seed + i, so trials are paired by seed across strategies
(spec 2.6 test 6). The same --seed also seeds every bootstrap. The
model-quality study (spec 3.3) runs too unless --skip-model-quality is given.

Trials run in --n-jobs worker processes (joblib, default 6 = the target
machine's physical cores). Each worker pins BLAS/OpenMP to one thread, so
workers do not contend for cores; that also makes every trial's arithmetic
independent of --n-jobs, so results are bit-identical for any value.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from src import analyse
from src import diagnostics
from src import plots
from src.acquisition import STRATEGIES
from src.dataset import load_study_set
from src.features import encode
from src.model_quality import evaluate_block_holdout, evaluate_cv
from src.simulate import N_INIT, Trajectory, run_trial

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
logger = logging.getLogger("main")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bayesian optimisation on the P450 chimera landscape")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--n-init", type=int, default=N_INIT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--n-jobs", type=_positive_int, default=6, help="worker processes for the trials")
    parser.add_argument("--skip-model-quality", action="store_true")
    return parser


def _write(frame: pd.DataFrame, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)


def _trajectory_rows(t: Trajectory) -> list[dict]:
    return [{"strategy": t.strategy, "seed": t.seed, "round": r, "chosen": int(t.chosen[r]),
             "is_initial": bool(t.is_initial[r]), "active": bool(t.active[r]), "t50": t.t50[r],
             "best_t50": t.best_t50[r], "fallback": t.fallback[r].name if t.fallback[r] else "",
             "median_sigma": t.median_sigma[r]} for r in range(t.budget)]


def _run_one(study, features, strategy: str, budget: int, seed: int, n_init: int) -> Trajectory:
    """One trial, with BLAS/OpenMP pinned to one thread for its whole duration."""
    with threadpool_limits(limits=1):
        return run_trial(study, features, strategy, budget, seed, n_init=n_init)


def run_simulation(study, features, args) -> dict[str, list[Trajectory]]:
    """All trials, args.n_jobs at a time; grouped by strategy, ordered by seed."""
    tasks = [(strategy, args.seed + i) for i in range(args.trials) for strategy in args.strategies]
    start = time.perf_counter()
    # batch_size=1: trials differ ~10x in cost by strategy, so hand them out one at a time
    trajectories = Parallel(n_jobs=args.n_jobs, batch_size=1)(
        delayed(_run_one)(study, features, strategy, args.budget, seed, args.n_init) for strategy, seed in tasks)
    logger.info("simulation: %d trials in %.1f s wall with n_jobs=%d",
                len(tasks), time.perf_counter() - start, args.n_jobs)
    by_strategy: dict[str, list[Trajectory]] = {strategy: [] for strategy in args.strategies}
    for trajectory in trajectories:
        by_strategy[trajectory.strategy].append(trajectory)
    return by_strategy


def write_simulation_results(by_strategy: dict[str, list[Trajectory]], out: Path, seed: int) -> None:
    _write(pd.DataFrame([row for ts in by_strategy.values() for t in ts for row in _trajectory_rows(t)]),
           out / "trajectories.csv")
    _write(pd.DataFrame([{"strategy": t.strategy, "seed": t.seed, **asdict(record)}
                         for ts in by_strategy.values() for t in ts for record in t.fits],
                        columns=["strategy", "seed", *diagnostics.FitRecord.__dataclass_fields__]), out / "fits.csv")

    curves = {name: analyse.primary_curve(ts, seed=seed) for name, ts in by_strategy.items()}
    _write(pd.DataFrame([{"strategy": name, "experiment": k + 1, "n_trials": len(by_strategy[name]),
                          "mean": band.mean[k], "low": band.low[k], "high": band.high[k]}
                         for name, band in curves.items() for k in range(len(band.mean))]), out / "primary_curve.csv")
    _write(pd.DataFrame([{"strategy": name, "target_name": target_name, **asdict(analyse.target_summary(ts, target))}
                         for name, ts in by_strategy.items()
                         for target_name, target in analyse.TARGETS.items()]), out / "targets.csv")
    if len(by_strategy) > 1:
        paired = analyse.paired_comparisons(by_strategy, seed=seed)
        _write(pd.DataFrame([asdict(r) for r in paired]), out / "paired_tests.csv")
    _write(pd.DataFrame([{"strategy": name, **analyse.fallback_summary(ts)} for name, ts in by_strategy.items()]),
           out / "fallbacks.csv")

    summary, bound_rows, sigma_rows, lower_regressor, sigma_median = [], [], [], {}, {}
    for name, ts in by_strategy.items():
        for model in diagnostics.MODEL_NAMES:
            n_fits = sum(r.model == model for t in ts for r in t.fits)
            summary.append({"strategy": name, "model": model, "n_fits": n_fits,
                            "fraction_noise_at_lower_bound": diagnostics.noise_lower_bound_fraction(ts, model),
                            "convergence_warnings_caught": sum(r.convergence_warnings for t in ts
                                                               for r in t.fits if r.model == model)})
            fraction, fits = diagnostics.noise_lower_bound_by_round(ts, model)
            bound_rows += [{"strategy": name, "model": model, "round": r, "n_fits": int(fits[r]),
                            "fraction_noise_at_lower_bound": fraction[r]} for r in range(len(fits))]
            if model == "regressor":
                lower_regressor[name] = fraction
        median, n_trials = diagnostics.median_sigma_by_round(ts)
        sigma_median[name] = median
        sigma_rows += [{"strategy": name, "round": r, "n_trials_with_regressor": int(n_trials[r]),
                        "median_of_median_sigma": median[r]} for r in range(len(median))]
    _write(pd.DataFrame(summary), out / "fit_summary.csv")
    _write(pd.DataFrame(bound_rows), out / "noise_bound_by_round.csv")
    _write(pd.DataFrame(sigma_rows), out / "sigma_by_round.csv")

    plots.plot_primary_curves(curves, out / "primary_curve.png")
    plots.plot_by_round(lower_regressor, out / "noise_lower_bound_by_round.png", ylabel="fraction of regressor fits",
                        title="GP regressor fits with noise_level at its lower bound (within 1%)")
    plots.plot_by_round(sigma_median, out / "median_sigma_by_round.png", ylabel="predictive sigma (C)",
                        title="Median predictive sigma over candidates (median over trials)")


def write_model_quality(study, features, out: Path) -> None:
    tables = [evaluate_cv(features, study, "buffered_grouped_cv")]
    block_table, skipped = evaluate_block_holdout(features, study)
    tables += [block_table, evaluate_cv(features, study, "random_kfold")]
    with open(out / "block_holdout_skipped.txt", "w", encoding="utf-8") as handle:
        handle.write("\n".join(skipped) + "\n")
    summaries = []
    for table in tables:
        _write(pd.DataFrame([{"split": row.split, "model": row.model, "replicate": row.replicate, **row.metrics}
                             for row in table.rows]), out / f"model_quality_{table.split}_by_replicate.csv")
        summary = pd.DataFrame(table.summary())
        summary["values"] = summary["values"].map(lambda v: " ".join(f"{x:.4g}" for x in v))
        _write(summary, out / f"model_quality_{table.split}.csv")
        summaries.append(summary)
    headline = pd.concat(summaries)
    plots.plot_model_quality(headline[headline["metric"].isin(["balanced_accuracy", "auroc", "pearson_r"])],
                             out / "model_quality.png")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    study = load_study_set(DATA_DIR)
    features = encode(study.blocks, study.polymorphic_positions, study.alignment)
    by_strategy = run_simulation(study, features, args)
    write_simulation_results(by_strategy, args.out, args.seed)
    for name, trajectories in by_strategy.items():
        print(diagnostics.summary_line(name, trajectories), flush=True)
    if not args.skip_model_quality:
        write_model_quality(study, features, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
