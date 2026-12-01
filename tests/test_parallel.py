"""Tests for the parallel trial runner in src/run.py (--n-jobs)."""

from pathlib import Path

import pytest
from threadpoolctl import threadpool_info

from src import main
from src import run
from src.acquisition import STRATEGIES
from src.dataset import load_study_set
from src.features import encode
from src.simulate import N_INIT

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRIALS, BUDGET = 5, 100  # spec 3.7 and 2.7


@pytest.fixture(scope="module")
def study():
    return load_study_set(DATA_DIR)


@pytest.fixture(scope="module")
def features(study):
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


def test_n_jobs_defaults_to_six() -> None:
    assert main.build_parser().parse_args([]).n_jobs == 6
    assert main.build_parser().parse_args(["--n-jobs", "2"]).n_jobs == 2


def test_worker_pins_blas_to_one_thread(monkeypatch) -> None:
    """Inside a trial every BLAS/OpenMP pool runs one thread, so workers do not contend."""
    def report_threads(*args, **kwargs):
        return max(pool["num_threads"] for pool in threadpool_info())

    monkeypatch.setattr(run, "run_trial", report_threads)
    assert run._run_one(None, None, "random", 1, 0, 1) == 1


def _fingerprints(study, features, n_jobs: int) -> dict[str, list[tuple[int, str]]]:
    by_strategy = run.run_simulation(study, features, strategies=STRATEGIES, trials=TRIALS, budget=BUDGET,
                                     seed=0, n_init=N_INIT, n_jobs=n_jobs)
    return {name: [(t.seed, t.fingerprint()) for t in ts] for name, ts in by_strategy.items()}


def test_serial_and_parallel_runs_are_identical(study, features) -> None:
    """Spec 3.7: a 5-trial serial and a 5-trial parallel run give identical trajectories.

    All four strategies, the real budget of 100 and the default six workers, so
    the GP fits, the fallbacks and the process boundary are all exercised.
    """
    serial = _fingerprints(study, features, n_jobs=1)
    parallel = _fingerprints(study, features, n_jobs=6)
    assert list(serial) == list(parallel) == list(STRATEGIES)
    for strategy in STRATEGIES:
        assert [seed for seed, _ in parallel[strategy]] == [0, 1, 2, 3, 4]
        assert serial[strategy] == parallel[strategy], strategy


def test_n_jobs_must_be_positive() -> None:
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--n-jobs", "0"])
