"""The one CLI entry point: argument parsing and dispatch only (spec 6).

    python -m src.main --strategies random ucb --trials 1000 --budget 100 --n-init 1 --seed 0 --out results

Defaults are spec 2.7: 1,000 trials per strategy, a budget of 100 that counts
the initial draw (spec 2.5), N_init = 1, one sequence per round. The same
--seed also seeds every bootstrap. The model-quality study (spec 3.3) runs
too unless --skip-model-quality is given. The work is done by src/run.py.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src import diagnostics
from src import run
from src.acquisition import STRATEGIES
from src.dataset import load_study_set
from src.features import encode
from src.simulate import N_INIT

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    study = load_study_set(DATA_DIR)
    features = encode(study.blocks, study.polymorphic_positions, study.alignment)
    by_strategy = run.run_simulation(study, features, strategies=args.strategies, trials=args.trials,
                                     budget=args.budget, seed=args.seed, n_init=args.n_init, n_jobs=args.n_jobs)
    label = run.MAIN_STUDY if run.is_main_study(vars(args)) else run.SMOKE_RUN
    run.write_settings(args.out, label, {k: v for k, v in vars(args).items() if k != "out"})
    run.write_simulation_results(by_strategy, args.out, args.seed, label)
    for name, trajectories in by_strategy.items():
        print(diagnostics.summary_line(name, trajectories, seed=args.seed), flush=True)
    if not args.skip_model_quality:
        run.write_model_quality(study, features, args.out, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
