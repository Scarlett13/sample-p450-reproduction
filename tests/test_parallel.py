"""Tests for the parallel trial runner in src/main.py (--n-jobs)."""

from pathlib import Path

import pytest
from threadpoolctl import threadpool_info

from src import main
from src.dataset import load_study_set
from src.features import encode

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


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

    monkeypatch.setattr(main, "run_trial", report_threads)
    assert main._run_one(None, None, "random", 1, 0, 1) == 1


def test_results_do_not_depend_on_n_jobs(study, features) -> None:
    """Same seeds, same trajectories, bit for bit, whether run serially or in 2 workers;
    grouped by strategy and ordered by seed either way."""
    serial = main.run_simulation(study, features, main.build_parser().parse_args(
        ["--strategies", "random", "ucb", "--trials", "3", "--budget", "6", "--seed", "4", "--n-jobs", "1"]))
    parallel = main.run_simulation(study, features, main.build_parser().parse_args(
        ["--strategies", "random", "ucb", "--trials", "3", "--budget", "6", "--seed", "4", "--n-jobs", "2"]))
    assert list(serial) == list(parallel) == ["random", "ucb"]
    for strategy in serial:
        assert [t.seed for t in parallel[strategy]] == [4, 5, 6]
        assert [t.fingerprint() for t in serial[strategy]] == [t.fingerprint() for t in parallel[strategy]]


def test_n_jobs_must_be_positive() -> None:
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--n-jobs", "0"])
