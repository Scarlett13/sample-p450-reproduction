"""The one CLI entry point: argument parsing and dispatch only (spec 6).

    python -m src.main --strategies random ucb --trials 1000 --budget 100 --n-init 1 --seed 0 --out results

Defaults are spec 2.7: 1,000 trials per strategy, a budget of 100 that counts
the initial draw (spec 2.5), N_init = 1, one sequence per round. The same
--seed also seeds every bootstrap. The model-quality study (spec 3.3) runs
too unless --skip-model-quality is given. The work is done by src/run.py.

    python -m src.main --sensitivity all --main-results results --out results

runs the reduced-trial sensitivity checks (spec 3.6) and compares each with a
finished main study. Strategies, seeds and N_init are then fixed by the spec.

    python -m src.main --figures --main-results results

draws the six report figures from a finished main study and its sensitivity
runs into results/figures (src/figures.py), with the main study's bootstrap seed.

Every run's settings.json records its start and end time, the wall time of each
phase, the commit, the code state (clean, or the dirty paths) and the library
versions. A run refuses to start when src/, tests/, data/, pyproject.toml or
docs/specification.pdf differ from the commit, unless --allow-dirty is given; it is then recorded and
reported as untraceable.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from src import diagnostics
from src import figures
from src import run
from src.acquisition import STRATEGIES
from src.dataset import load_study_set
from src.features import encode
from src.models import DOT_PRODUCT
from src.sensitivity import CONFIGS, SENSITIVITY_SEED, SENSITIVITY_TRIALS
from src.simulate import N_INIT

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAIN_TRIALS = 1000  # spec 2.7


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bayesian optimisation on the P450 chimera landscape")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    parser.add_argument("--trials", type=_positive_int, default=None,
                        help=f"default {MAIN_TRIALS}, or {SENSITIVITY_TRIALS} for a sensitivity run")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--n-init", type=int, default=N_INIT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--n-jobs", type=_positive_int, default=6, help="worker processes for the trials")
    parser.add_argument("--skip-model-quality", action="store_true")
    parser.add_argument("--sensitivity", nargs="+", choices=["all", *CONFIGS], default=None,
                        help="run these reduced-trial checks instead of the main study (spec 3.6)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run although src/, tests/, data/, pyproject.toml or the spec differ from the commit; "
                             "the result is then recorded and reported as untraceable")
    parser.add_argument("--main-results", type=Path, default=Path("results"),
                        help="folder of the finished main study the sensitivity runs compare with")
    parser.add_argument("--figures", action="store_true",
                        help="draw the six report figures from --main-results into its figures/ folder")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse argv; a sensitivity run may not override what spec 3.6 fixes."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.figures and args.sensitivity is not None:
        parser.error("--figures draws from finished runs; it cannot be combined with --sensitivity")
    if args.sensitivity is None:
        args.trials = MAIN_TRIALS if args.trials is None else args.trials
        return args
    if args.strategies != list(STRATEGIES) or args.seed != SENSITIVITY_SEED or args.n_init != N_INIT:
        parser.error("a sensitivity run fixes --strategies, --seed and --n-init (spec 3.6)")
    args.trials = SENSITIVITY_TRIALS if args.trials is None else args.trials
    if "all" in args.sensitivity:
        args.sensitivity = list(CONFIGS)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    record = run.provenance()  # once, at the start: what ran, even if the files change meanwhile
    try:
        run.check_traceable(record, allow_dirty=args.allow_dirty)
    except run.UntraceableRunError as refusal:
        print(refusal, file=sys.stderr)
        return 2
    study = load_study_set(DATA_DIR)
    if args.figures:
        main_settings = json.loads((args.main_results / "settings.json").read_text(encoding="utf-8"))
        figures.write_figures(args.main_results, study, encode(study.blocks, study.polymorphic_positions,
                                                               study.alignment),
                              seed=main_settings["bootstrap_seed"], record=record, allow_dirty=args.allow_dirty)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sensitivity is not None:
        for name in args.sensitivity:
            run.run_sensitivity(study, CONFIGS[name], args.main_results, args.out, trials=args.trials,
                                budget=args.budget, n_jobs=args.n_jobs, record=record, allow_dirty=args.allow_dirty)
        return 0
    features = encode(study.blocks, study.polymorphic_positions, study.alignment)
    label = run.MAIN_STUDY if run.is_main_study(vars(args)) else run.SMOKE_RUN
    settings = {"strategies": args.strategies, "trials": args.trials, "budget": args.budget, "n_init": args.n_init,
                "seed": args.seed, "n_jobs": args.n_jobs, "kernel": DOT_PRODUCT, "encoding": "one_hot_746"}
    started_at, start = run.now(), time.perf_counter()
    run.write_settings(args.out, label, settings, started_at=started_at, record=record, allow_dirty=args.allow_dirty)
    by_strategy = run.run_simulation(study, features, strategies=args.strategies, trials=args.trials,
                                     budget=args.budget, seed=args.seed, n_init=args.n_init, n_jobs=args.n_jobs)
    wall = {"simulation": time.perf_counter() - start}
    written = time.perf_counter()
    run.write_simulation_results(by_strategy, args.out, args.seed, label)
    for name, trajectories in by_strategy.items():
        print(diagnostics.summary_line(name, trajectories, seed=args.seed), flush=True)
    wall["simulation_statistics"] = time.perf_counter() - written
    if not args.skip_model_quality:
        wall["model_quality"] = run.write_model_quality(study, features, args.out)
    wall["total"] = time.perf_counter() - start
    run.write_settings(args.out, label, settings, started_at=started_at, record=record, allow_dirty=args.allow_dirty,
                       wall_seconds=wall)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
