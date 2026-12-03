"""Tests for src/plots.py and the CLI in src/main.py."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import intervals
from src import main
from src import model_quality
from src import plots
from src import run
from src.dataset import load_study_set
from src.features import encode
from src.intervals import Band

ROOT = Path(__file__).resolve().parent.parent
STRATEGIES = ["random", "ucb", "ucb_positive", "expected_ucb"]


def _is_png(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- plots ----------------------------------------------------------------------

def test_strategy_colours_follow_the_entity_in_fixed_order() -> None:
    assert list(plots.STRATEGY_COLOURS) == STRATEGIES
    assert len(set(plots.STRATEGY_COLOURS.values())) == 4


def _band(estimate) -> Band:
    estimate = np.asarray(estimate, dtype=float)
    return Band(estimate, estimate - 1, estimate + 1, "trials", "bootstrap")


def test_primary_curve_figure_is_written(tmp_path: Path) -> None:
    x = np.linspace(40, 60, 10)
    curves = {name: _band(x + i) for i, name in enumerate(STRATEGIES)}
    late = np.where(np.arange(10) < 2, np.nan, x)
    path = tmp_path / "curve.png"
    plots.plot_primary_curves(curves, {name: _band(late) for name in STRATEGIES},
                              {name: np.arange(10) for name in STRATEGIES}, path, label="test")
    assert _is_png(path)


def test_primary_figure_has_a_labelled_secondary_panel_with_n_and_units(tmp_path: Path, monkeypatch) -> None:
    """Spec 2.7: the reference-style curve is a clearly labelled secondary panel, with n per experiment."""
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, path: figures.append(figure))
    bands = {name: _band(np.linspace(40, 60, 10)) for name in STRATEGIES}
    plots.plot_primary_curves(bands, bands, {name: np.arange(10) for name in STRATEGIES}, tmp_path / "x.png",
                              label="REDUCED")
    top, middle, bottom = figures[0].axes
    titles = [axis.get_title(loc="left") for axis in (top, middle, bottom)]
    assert titles[0].startswith("PRIMARY") and titles[1].startswith("SECONDARY, reference style")
    assert all("bootstrap over trials" in title for title in titles[:2])
    assert bottom.get_ylabel() == "contributing n" and len(bottom.lines) == 4
    for line in bottom.lines:
        assert line.get_xdata().tolist() == list(range(1, 11)) and line.get_ydata().tolist() == list(range(10))
    assert figures[0].get_suptitle() == "REDUCED"
    plots.plt.close(figures[0])


def test_by_round_figure_handles_nan_rounds(tmp_path: Path) -> None:
    bands = {"random": _band([np.nan] * 4), "ucb": _band([np.nan, np.nan, 0.5, 0.2]),
             "expected_ucb": _band([np.nan, 1.0, 0.4, 0.1])}
    path = tmp_path / "noise.png"
    plots.plot_by_round(bands, path, ylabel="fraction of fits", title="noise at lower bound", label="test")
    assert _is_png(path)


def test_model_quality_figure_is_written(tmp_path: Path) -> None:
    rows = [{"split": split, "model": model, "metric": metric, "mean": 0.7, "mean_lo": 0.6, "mean_hi": 0.8,
             "mean_interval": "t-interval over seeds"}
            for split in ("buffered_grouped_cv", "block_holdout", "random_kfold")
            for model in ("gp", "baseline") for metric in ("balanced_accuracy", "auroc", "pearson_r")]
    path = tmp_path / "quality.png"
    plots.plot_model_quality(pd.DataFrame(rows), path)
    assert _is_png(path)


def test_model_quality_figure_marks_the_leaky_baseline_and_the_units(tmp_path: Path, monkeypatch) -> None:
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, path: figures.append(figure))
    rows = [{"split": split, "model": model, "metric": "auroc", "mean": 0.7, "mean_lo": 0.6, "mean_hi": 0.8,
             "mean_interval": unit}
            for split, unit in (("buffered_grouped_cv", "t-interval over seeds"), ("block_holdout", "range over blocks"),
                                ("random_kfold", "t-interval over seeds")) for model in ("gp", "baseline")]
    plots.plot_model_quality(pd.DataFrame(rows), tmp_path / "x.png")
    labels = [tick.get_text() for tick in figures[0].axes[0].get_yticklabels()]
    assert labels == ["buffered grouped 10-fold\n(t-interval over seeds)", "block-holdout\n(range over blocks)",
                      "random 10-fold, LEAKY BASELINE\n(t-interval over seeds)"]
    plots.plt.close(figures[0])


# --- CLI ------------------------------------------------------------------------

def test_defaults_come_from_spec_2_7() -> None:
    args = main.parse_args([])
    assert args.trials == 1000
    assert args.budget == 100
    assert args.n_init == 1
    assert args.strategies == STRATEGIES
    assert args.out == Path("results")


def test_seed_is_required_to_be_an_int() -> None:
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--seed", "abc"])


def test_model_quality_files_have_their_own_label_and_the_named_gap(tmp_path: Path, monkeypatch) -> None:
    """The model-quality study is complete whatever --trials is, so it is never stamped a smoke run."""
    monkeypatch.setattr(run, "evaluate_cv", lambda f, s, split: model_quality.evaluate_cv(
        f, s, split, seeds=(0, 1, 2), models=("baseline",)))
    monkeypatch.setattr(run, "evaluate_block_holdout", lambda f, s: model_quality.evaluate_block_holdout(
        f, s, models=("baseline",)))
    monkeypatch.setattr(plots, "plot_model_quality", lambda *args: None)
    study = load_study_set(ROOT / "data")
    seconds = run.write_model_quality(study, encode(study.blocks, study.polymorphic_positions, study.alignment),
                                      tmp_path)
    assert seconds > 0
    names = {path.name for path in tmp_path.glob("*.csv")}
    assert {"leaky_gap.csv", "model_quality_fits.csv", "model_quality_block_holdout.csv"} <= names
    for name in names:
        assert set(pd.read_csv(tmp_path / name)["run_label"]) == {run.MODEL_QUALITY}, name
    _assert_every_interval_has_a_unit(tmp_path)
    assert (tmp_path / "block_holdout_skipped.txt").read_text(encoding="utf-8").startswith("block 3 parent 2")


def test_only_the_exact_spec_settings_are_called_the_main_study() -> None:
    settings = vars(main.parse_args([]))
    assert run.is_main_study(settings)
    for change in ({"trials": 20}, {"budget": 50}, {"n_init": 3}, {"seed": 1}, {"strategies": ["random", "ucb"]}):
        assert not run.is_main_study({**settings, **change}), change


KNOWN_LABELS = {f"{method} over {unit}" for method in intervals.METHODS for unit in intervals.UNITS} | {"none"}


def _assert_every_interval_has_a_unit(out: Path) -> None:
    """Spec 2.3: no *_lo / *_hi column without its *_interval column naming the unit."""
    checked = 0
    for path in out.glob("*.csv"):
        table = pd.read_csv(path)
        for column in [c for c in table.columns if c.endswith("_lo")]:
            prefix = column.removesuffix("_lo")
            assert f"{prefix}_hi" in table and f"{prefix}_interval" in table, (path.name, column)
            assert set(table[f"{prefix}_interval"]) <= KNOWN_LABELS, (path.name, column)
            checked += 1
        assert "run_label" in table, path.name
    assert checked >= 4, "the check must have looked at real interval columns"


def test_cli_end_to_end_in_a_second_process(tmp_path: Path) -> None:
    out = tmp_path / "run"
    command = [sys.executable, "-m", "src.main", "--strategies", "random", "ucb",
               "--trials", "3", "--budget", "8", "--seed", "4", "--out", str(out), "--skip-model-quality",
               "--allow-dirty"]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert completed.returncode == 0, completed.stderr

    trajectories = pd.read_csv(out / "trajectories.csv")
    assert sorted(trajectories["strategy"].unique()) == ["random", "ucb"]
    assert sorted(trajectories["seed"].unique()) == [4, 5, 6]
    assert len(trajectories) == 2 * 3 * 8

    curves = pd.read_csv(out / "primary_curve.csv")
    assert list(curves["experiment"].unique()) == list(range(1, 9))
    reference = pd.read_csv(out / "reference_curve.csv")
    assert set(reference["curve"]) == {"secondary, reference style: only trials that have found an active"}
    assert reference["n_contributing"].max() <= 3
    paired = pd.read_csv(out / "paired_primary_auc.csv")
    assert {"n_zero", "p_pratt", "p_pratt_holm", "p_drop_zeros", "p_drop_zeros_holm", "tests_disagree"} <= set(paired)
    for name, role in (("paired_primary_auc", "primary"), ("paired_secondary_final", "secondary"),
                       ("paired_secondary_targets_mcnemar", "secondary"), ("targets", "secondary")):
        table = pd.read_csv(out / f"{name}.csv")
        assert set(table["role"]) == {role} and table["statistic"].notna().all(), name
    targets = pd.read_csv(out / "targets.csv")
    assert set(targets["target"]) == {61.88, 58.80}
    assert set(targets["median_note"]) == {"too few to summarise (n_reached < 20)"}
    assert pd.read_csv(out / "strategy_means.csv").groupby("role")["statistic"].nunique().to_dict() == {
        "primary": 1, "secondary": 1}
    _assert_every_interval_has_a_unit(out)
    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    assert settings["bootstrap_resamples"] == 10_000 and settings["bootstrap_method"] == "percentile"
    assert settings["bootstrap_seed"] == 4 and settings["label"] == run.SMOKE_RUN
    _assert_complete_provenance(settings, phases={"simulation", "simulation_statistics", "total"})
    assert settings["allow_dirty"] is True
    assert settings["traceable"] == (settings["provenance"]["code_state"] == "clean")
    # one end-of-run summary line per strategy; Random fits no GP
    lines = completed.stdout.splitlines()
    assert "random: 0 GP fits (this strategy fits no model)" in lines
    assert any(line.startswith("ucb: ") and "ConvergenceWarnings caught" in line for line in lines)
    assert "ConvergenceWarning" not in completed.stderr, "warnings are counted per fit, not printed"
    fits = pd.read_csv(out / "fits.csv")
    assert {"strategy", "seed", "round_number", "model", "n_revealed", "n_fitted", "sigma_0", "noise_level",
            "noise_at_lower_bound", "convergence_warnings", "warned_noise_lower_bound"} <= set(fits.columns)
    for name in ("fallbacks.csv", "fallbacks_per_trial.csv", "fit_summary.csv", "noise_bound_by_round.csv", "sigma_by_round.csv", "fits.csv"):
        assert (out / name).exists(), name
    for name in ("primary_curve.png", "noise_lower_bound_by_round.png", "median_sigma_by_round.png"):
        assert _is_png(out / name), name


def _assert_complete_provenance(settings: dict, phases: set[str]) -> None:
    """A finished run says when it ran, how long each phase took, and what code produced it."""
    assert settings["status"] == "complete"
    started, finished = (datetime.fromisoformat(settings[key]) for key in ("started_at", "finished_at"))
    assert started.tzinfo is not None and started <= finished
    wall = settings["wall_seconds"]
    assert set(wall) == phases and all(value > 0 for value in wall.values())
    assert wall["total"] >= max(value for key, value in wall.items() if key != "total")
    assert settings["provenance"] == run.provenance()


def test_provenance_names_the_commit_the_dirty_paths_and_the_libraries() -> None:
    record = run.provenance()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert record["commit"] == head and len(head) == 40
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "src", "tests", "data",
                             "pyproject.toml", "docs/specification.pdf"],
                            cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    assert record["dirty_paths"] == [line[3:] for line in status]
    assert record["code_state"] == ("clean" if not status else "dirty: " + ", ".join(record["dirty_paths"]))
    assert record["python"] == platform.python_version()
    assert list(record["libraries"]) == list(run.LIBRARIES)
    assert set(run.LIBRARIES) >= {"numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "joblib", "threadpoolctl"}
    for name, version in record["libraries"].items():
        assert version == importlib.metadata.version(name)


def test_the_dirty_scope_is_code_data_and_the_specification() -> None:
    assert run.RESULT_INPUTS == ("src", "tests", "data", "pyproject.toml", "docs/specification.pdf")


def test_provenance_records_the_sha256_of_the_specification() -> None:
    record = run.provenance()
    expected = hashlib.sha256((ROOT / "docs" / "specification.pdf").read_bytes()).hexdigest()
    assert record["specification"] == {"path": "docs/specification.pdf", "sha256": expected}


def _git_in(folder: Path, *arguments: str) -> None:
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *arguments],
                   cwd=folder, check=True, capture_output=True)


def test_a_changed_specification_makes_the_tree_dirty(tmp_path: Path) -> None:
    """The design a run implements is part of what a result depends on."""
    spec = tmp_path / "docs" / "specification.pdf"
    spec.parent.mkdir()
    spec.write_bytes(b"%PDF committed")
    _git_in(tmp_path, "init", "-q")
    _git_in(tmp_path, "add", "-A")
    _git_in(tmp_path, "commit", "-q", "-m", "spec")
    clean = run.provenance(tmp_path)
    assert clean["code_state"] == "clean"
    assert clean["specification"]["sha256"] == hashlib.sha256(b"%PDF committed").hexdigest()
    spec.write_bytes(b"%PDF replaced")
    dirty = run.provenance(tmp_path)
    assert dirty["code_state"] == "dirty: docs/specification.pdf"
    assert dirty["specification"]["sha256"] == hashlib.sha256(b"%PDF replaced").hexdigest()


def test_provenance_outside_a_git_checkout_is_untraceable(tmp_path: Path) -> None:
    record = run.provenance(tmp_path)
    assert record["commit"] == "not available" and record["dirty_paths"] == "not available"
    assert record["code_state"] == "untraceable: not a git checkout"
    assert record["python"] == platform.python_version()
    assert record["specification"] == {"path": "docs/specification.pdf", "sha256": "not available"}


def _record(code_state: str, dirty: list[str] | str) -> dict:
    return {**run.provenance(), "code_state": code_state, "dirty_paths": dirty}


def test_a_clean_tree_passes_the_check() -> None:
    run.check_traceable(_record("clean", []), allow_dirty=False)


@pytest.mark.parametrize("record", [_record("dirty: src/models.py, data/x.data", ["src/models.py", "data/x.data"]),
                                    _record("untraceable: not a git checkout", "not available")])
def test_an_untraceable_tree_is_refused_unless_allowed(record: dict) -> None:
    with pytest.raises(run.UntraceableRunError, match="--allow-dirty") as refused:
        run.check_traceable(record, allow_dirty=False)
    assert record["code_state"] in str(refused.value)
    run.check_traceable(record, allow_dirty=True)


@pytest.mark.parametrize("extra", [[], ["--sensitivity", "matern"]])
def test_the_cli_refuses_a_dirty_tree_before_doing_anything(tmp_path: Path, monkeypatch, capsys, extra) -> None:
    dirty = _record("dirty: src/models.py", ["src/models.py"])
    monkeypatch.setattr(run, "provenance", lambda root=None: dirty)
    monkeypatch.setattr(run, "run_simulation", lambda *a, **k: pytest.fail("must refuse before running anything"))
    out = tmp_path / "out"
    assert main.main(["--trials", "2", "--budget", "4", "--out", str(out), "--skip-model-quality", *extra]) == 2
    assert "dirty: src/models.py" in capsys.readouterr().err and not out.exists()


def test_allow_dirty_runs_and_labels_the_result_untraceable(tmp_path: Path, monkeypatch) -> None:
    dirty = _record("dirty: src/models.py", ["src/models.py"])
    monkeypatch.setattr(run, "provenance", lambda root=None: dirty)
    assert main.main(["--trials", "2", "--budget", "4", "--strategies", "random", "ucb", "--out", str(tmp_path),
                      "--skip-model-quality", "--allow-dirty", "--n-jobs", "1"]) == 0
    settings = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert settings["allow_dirty"] is True and settings["traceable"] is False
    assert settings["provenance"]["code_state"] == "dirty: src/models.py"
    assert settings["provenance"]["dirty_paths"] == ["src/models.py"]


def test_provenance_is_taken_once_at_the_start(tmp_path: Path, monkeypatch) -> None:
    """Editing the code during a run must not change what the run says it ran."""
    states = iter([_record("clean", []), _record("dirty: src/run.py", ["src/run.py"])])
    monkeypatch.setattr(run, "provenance", lambda root=None: next(states))
    assert main.main(["--trials", "2", "--budget", "4", "--strategies", "random", "--out", str(tmp_path),
                      "--skip-model-quality", "--n-jobs", "1"]) == 0
    settings = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert settings["provenance"]["code_state"] == "clean" and settings["traceable"] is True


def test_settings_are_on_disk_before_the_run_finishes(tmp_path: Path, monkeypatch) -> None:
    """A crashed or interrupted run still leaves its start time and provenance behind."""
    def crash(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(run, "run_simulation", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        main.main(["--trials", "2", "--budget", "4", "--out", str(tmp_path), "--skip-model-quality",
                   "--allow-dirty"])
    settings = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert settings["status"] == "running" and settings["finished_at"] is None
    assert settings["wall_seconds"] == {} and settings["provenance"]["commit"] == run.provenance()["commit"]
