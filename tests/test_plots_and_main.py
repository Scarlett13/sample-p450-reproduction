"""Tests for src/plots.py and the CLI in src/main.py."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import main
from src import plots
from src.analyse import Band

ROOT = Path(__file__).resolve().parent.parent
STRATEGIES = ["random", "ucb", "ucb_positive", "expected_ucb"]


def _is_png(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- plots ----------------------------------------------------------------------

def test_strategy_colours_follow_the_entity_in_fixed_order() -> None:
    assert list(plots.STRATEGY_COLOURS) == STRATEGIES
    assert len(set(plots.STRATEGY_COLOURS.values())) == 4


def test_primary_curve_figure_is_written(tmp_path: Path) -> None:
    x = np.linspace(40, 60, 10)
    curves = {name: Band(x + i, x + i - 1, x + i + 1) for i, name in enumerate(STRATEGIES)}
    path = tmp_path / "curve.png"
    plots.plot_primary_curves(curves, path)
    assert _is_png(path)


def test_by_round_figure_handles_nan_rounds(tmp_path: Path) -> None:
    series = {"ucb": np.array([np.nan, np.nan, 0.5, 0.2]), "expected_ucb": np.array([np.nan, 1.0, 0.4, 0.1])}
    path = tmp_path / "noise.png"
    plots.plot_by_round(series, path, ylabel="fraction of fits", title="noise at lower bound")
    assert _is_png(path)


def test_model_quality_figure_is_written(tmp_path: Path) -> None:
    rows = [{"split": split, "model": model, "metric": metric, "mean": 0.7, "low": 0.6, "high": 0.8}
            for split in ("buffered_grouped_cv", "block_holdout", "random_kfold")
            for model in ("gp", "baseline") for metric in ("balanced_accuracy", "auroc", "pearson_r")]
    path = tmp_path / "quality.png"
    plots.plot_model_quality(pd.DataFrame(rows), path)
    assert _is_png(path)


# --- CLI ------------------------------------------------------------------------

def test_defaults_come_from_spec_2_7() -> None:
    args = main.build_parser().parse_args([])
    assert args.trials == 1000
    assert args.budget == 100
    assert args.n_init == 1
    assert args.strategies == STRATEGIES
    assert args.out == Path("results")


def test_seed_is_required_to_be_an_int() -> None:
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--seed", "abc"])


def test_cli_end_to_end_in_a_second_process(tmp_path: Path) -> None:
    out = tmp_path / "run"
    command = [sys.executable, "-m", "src.main", "--strategies", "random", "ucb",
               "--trials", "3", "--budget", "8", "--seed", "4", "--out", str(out), "--skip-model-quality"]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert completed.returncode == 0, completed.stderr

    trajectories = pd.read_csv(out / "trajectories.csv")
    assert sorted(trajectories["strategy"].unique()) == ["random", "ucb"]
    assert sorted(trajectories["seed"].unique()) == [4, 5, 6]
    assert len(trajectories) == 2 * 3 * 8

    curves = pd.read_csv(out / "primary_curve.csv")
    assert list(curves["experiment"].unique()) == list(range(1, 9))
    paired = pd.read_csv(out / "paired_tests.csv")
    assert list(paired.columns[:2]) == ["strategy_a", "strategy_b"]
    assert {"n_zero", "p_pratt", "p_pratt_holm", "p_drop_zeros", "p_drop_zeros_holm", "tests_disagree"} <= set(paired)
    targets = pd.read_csv(out / "targets.csv")
    assert set(targets["target"]) == {61.88, 58.80}
    # one end-of-run summary line per strategy; Random fits no GP
    lines = completed.stdout.splitlines()
    assert "random: 0 GP fits (this strategy fits no model)" in lines
    assert any(line.startswith("ucb: ") and "ConvergenceWarnings caught" in line for line in lines)
    assert "ConvergenceWarning" not in completed.stderr, "warnings are counted per fit, not printed"
    fits = pd.read_csv(out / "fits.csv")
    assert {"strategy", "seed", "round_number", "model", "n_revealed", "n_fitted", "sigma_0", "noise_level",
            "noise_at_lower_bound", "convergence_warnings", "warned_noise_lower_bound"} <= set(fits.columns)
    for name in ("fallbacks.csv", "fit_summary.csv", "noise_bound_by_round.csv", "sigma_by_round.csv", "fits.csv"):
        assert (out / name).exists(), name
    for name in ("primary_curve.png", "noise_lower_bound_by_round.png", "median_sigma_by_round.png"):
        assert _is_png(out / name), name
