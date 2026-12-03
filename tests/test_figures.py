"""Tests for src/figures.py (the six report figures) and their drawing in src/report_plots.py.

The end-to-end tests read the shared small results folder (tests/conftest.py),
whose figures were written by `python -m src.main --figures`. Every number a
figure shows is checked against the CSV of the run it came from. The drawing
tests call each plot on synthetic data and inspect the figure before it closes.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import figures
from src import main
from src import plots
from src import report_plots
from src import run
from src.analyse import T50_FLOOR
from src.dataset import load_study_set
from src.intervals import Band, Interval
from tests.text_layout import measure

SMALL_RUN = "small"  # tests/conftest.py
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STRATEGIES = ("random", "ucb", "ucb_positive", "expected_ucb")


@pytest.fixture
def small(pristine: Path) -> Path:
    return pristine / "results" / SMALL_RUN


def png_dpi(path: Path) -> float:
    """Horizontal resolution from the PNG pHYs chunk, in dots per inch."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    position = 8
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        if kind == b"pHYs":
            per_metre, _, unit = struct.unpack(">IIB", data[position + 8:position + 17])
            assert unit == 1, "pHYs unit must be the metre"
            return per_metre * 0.0254
        position += 12 + length
    raise AssertionError(f"{path.name} records no resolution")


# --- end to end, on the small results folder ---

def test_the_six_figures_are_pngs_at_300_dpi(small: Path) -> None:
    assert len(figures.FIGURES) == 6
    for name in figures.FIGURES.values():
        assert round(png_dpi(small / "figures" / f"{name}.png")) == 300, name


def test_the_figures_record_what_produced_them(small: Path) -> None:
    settings = json.loads((small / "figures" / "settings.json").read_text(encoding="utf-8"))
    assert settings["status"] == "complete" and settings["provenance"] == run.provenance()
    assert settings["allow_dirty"] is True and settings["bootstrap_seed"] == 0
    assert settings["dpi"] == 300 and settings["bin_width"] == 10 and settings["fig6_fold_seed"] == 0
    assert settings["figures"] == {str(number): name for number, name in figures.FIGURES.items()}


def test_fig2_ends_at_the_fraction_in_targets_csv(small: Path) -> None:
    reached = pd.read_csv(small / "figures" / "fig2_fraction_reached.csv")
    targets = pd.read_csv(small / "targets.csv")
    assert set(reached["strategy"]) == set(STRATEGIES) and reached["experiment"].max() == 100
    for row in targets.itertuples():
        last = reached[(reached.strategy == row.strategy) & (reached.target_name == row.target_name)
                       & (reached.experiment == 100)]
        assert last["fraction"].item() == row.fraction_reached, (row.strategy, row.target_name)
        assert last["fraction_interval"].item() == "Wilson over trials"


def test_fig4_bins_are_tens_of_experiments_and_the_first_is_the_early_window(small: Path) -> None:
    binned = pd.read_csv(small / "figures" / "fig4_noise_bound_binned.csv")
    fits = pd.read_csv(small / "fits.csv", low_memory=False).query("model == 'regressor'")
    assert set(binned["strategy"]) == {"ucb", "ucb_positive", "expected_ucb"}, "random fits no model"
    assert list(binned.query("strategy == 'ucb'")["first_experiment"]) == list(range(1, 101, 10))
    for strategy, part in fits.groupby("strategy"):
        early = part[part.round_number < 10]
        row = binned[(binned.strategy == strategy) & (binned.first_experiment == 1)]
        assert row["n_fits"].item() == len(early)
        assert row["fraction"].item() == pytest.approx(early["noise_at_lower_bound"].mean(), abs=1e-12)


def test_fig5_takes_each_run_from_its_own_csv_and_the_baseline_from_the_main_study(small: Path) -> None:
    points = pd.read_csv(small / "figures" / "fig5_sensitivity_ucb_auc.csv")
    assert list(points["config"]) == ["n_init_1"], "only the runs that finished are drawn"
    means = pd.read_csv(small / "sensitivity" / "n_init_1" / "strategy_means.csv").query("role == 'primary'")
    for strategy in ("ucb", "random"):
        stored = means[means.strategy == strategy].iloc[0]
        assert points[f"{strategy}_mean"].item() == pytest.approx(stored["mean"], abs=1e-12)
        assert (points[f"{strategy}_lo"].item(), points[f"{strategy}_hi"].item()) == (stored.mean_lo, stored.mean_hi)
    trajectories = pd.read_csv(small / "trajectories.csv").query("strategy == 'random'")
    floor = trajectories["best_t50"].fillna(T50_FLOOR)
    assert points["baseline_random_mean"].item() == pytest.approx(floor.groupby(trajectories.seed).mean().mean(),
                                                                   abs=1e-12)
    assert points["random_identical_picks"].item() == 1.0, "N_init = 1 repeats the main study's random picks"
    assert points["random_shared_picks_mean"].item() == 100.0, "all 100 picks are the main study's, per seed"
    assert points["random_minus_baseline"].item() == 0.0


def test_fig6_reproduces_the_stored_seed_0_pearson_r(small: Path) -> None:
    scatter = pd.read_csv(small / "figures" / "fig6_predicted_vs_measured.csv")
    study = load_study_set(DATA_DIR)
    assert len(scatter) == 187 and np.array_equal(scatter["row"], np.flatnonzero(study.active))
    assert np.array_equal(scatter["measured_t50"], study.t50[study.active])
    stored = pd.read_csv(small / "model_quality_buffered_grouped_cv_by_replicate.csv")
    stored_r = stored[(stored.model == "gp") & (stored.replicate == "seed 0")]["pearson_r"].item()
    assert scatter["pearson_r"].unique().tolist() == [stored_r]


def test_figures_refuse_a_dirty_tree(tmp_path: Path, monkeypatch, capsys) -> None:
    dirty = {**run.provenance(), "code_state": "dirty: src/plots.py", "dirty_paths": ["src/plots.py"]}
    monkeypatch.setattr(run, "provenance", lambda root=None: dirty)
    monkeypatch.setattr(figures, "write_figures", lambda *a, **k: pytest.fail("must refuse before drawing"))
    assert main.main(["--figures", "--main-results", str(tmp_path)]) == 2
    assert "dirty: src/plots.py" in capsys.readouterr().err


def test_figures_are_not_a_sensitivity_run() -> None:
    with pytest.raises(SystemExit):
        main.parse_args(["--figures", "--sensitivity", "matern"])


# --- drawing, on synthetic data: one colour per strategy, one y-axis, units on every axis ---

@pytest.fixture
def drawn(monkeypatch) -> list[plt.Figure]:
    """Every figure a plot function saves, kept open for inspection."""
    kept: list[plt.Figure] = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, path, **options: kept.append(figure))
    yield kept
    for figure in kept:
        plt.close(figure)


def band(level: float, n: int = 100, method: str = "bootstrap") -> Band:
    estimate = np.full(n, level)
    return Band(estimate, estimate - 0.1, estimate + 0.1, "trials", method)


def strategy_colours(figure: plt.Figure) -> dict[str, str]:
    lines = [line for axis in figure.axes for line in axis.get_lines() if line.get_label() in STRATEGIES]
    return {line.get_label(): line.get_color() for line in lines}


def assert_report_axes(figure: plt.Figure, panels: int) -> None:
    assert len(figure.axes) == panels, "one y-axis per panel: no twin axes"
    for axis in figure.axes:
        assert "(" in axis.get_xlabel() and axis.get_xlabel().endswith(")"), f"unit missing: {axis.get_xlabel()!r}"
    assert "(" in figure.axes[0].get_ylabel(), f"unit missing: {figure.axes[0].get_ylabel()!r}"


def test_fig1_draws_four_strategies_in_their_colours_and_both_targets(drawn) -> None:
    report_plots.plot_report_best_so_far({s: band(50 + k) for k, s in enumerate(STRATEGIES)}, Path("f.png"))
    figure = drawn[0]
    assert strategy_colours(figure) == plots.STRATEGY_COLOURS
    levels = {round(line.get_ydata()[0], 2) for line in figure.axes[0].get_lines() if line.get_label() == "_target"}
    assert levels == {61.88, 58.8}
    assert_report_axes(figure, 1)
    assert "°C" in figure.axes[0].get_ylabel()


def test_fig2_has_one_panel_per_target(drawn) -> None:
    bands = {target: {s: band(0.5, method="Wilson") for s in STRATEGIES} for target in ("paper", "soft")}
    report_plots.plot_report_fraction_reached(bands, Path("f.png"))
    figure = drawn[0]
    assert strategy_colours(figure) == plots.STRATEGY_COLOURS
    assert_report_axes(figure, 2)


def fig3_rows() -> pd.DataFrame:
    return pd.DataFrame([{"split": split, "metric": metric, "mean": 0.8, "mean_lo": 0.7, "mean_hi": 0.9,
                          "mean_interval": "range over blocks" if split == "block_holdout" else "t-interval over seeds"}
                         for split in report_plots.FIG3_SPLIT_LABELS for metric in report_plots.REPORT_METRICS])


def test_fig3_split_labels_are_the_names_the_report_uses() -> None:
    assert report_plots.FIG3_SPLIT_LABELS == {"buffered_grouped_cv": "buffered grouped", "block_holdout": "block-holdout",
                                       "random_kfold": "random (leaky)"}


def test_fig3_is_a_two_by_two_grid_drawn_at_the_report_column_width(drawn) -> None:
    report_plots.plot_report_model_quality(fig3_rows(), Path("f.png"))
    figure = drawn[0]
    assert figure.get_size_inches()[0] == pytest.approx(3.3), "drawn at the width it is printed, so 8 pt stays 8 pt"
    assert len(figure.axes) == 4, "one y-axis per panel: no twin axes"
    columns = sorted({round(axis.get_position().x0, 3) for axis in figure.axes})
    rows = sorted({round(axis.get_position().y0, 3) for axis in figure.axes})
    assert len(columns) == 2 and len(rows) == 2, "four panels in two rows of two"
    for axis in figure.axes:
        assert "(" in axis.get_xlabel() and axis.get_xlabel().endswith(")"), f"unit missing: {axis.get_xlabel()!r}"
        shown = [tick.get_text() for tick in axis.get_yticklabels() if tick.get_visible()]
        if round(axis.get_position().x0, 3) == columns[0]:
            assert shown == list(report_plots.FIG3_SPLIT_LABELS.values()), "split names on the left column"
        else:
            assert shown == [], "the right column shares the left column's split names"
    assert "°C" in figure.axes[3].get_xlabel(), "MAE is in degrees"


def test_fig3_draws_random_10_fold_hollow_as_the_leaky_baseline(drawn) -> None:
    report_plots.plot_report_model_quality(fig3_rows(), Path("f.png"))
    for axis in drawn[0].axes:
        faces = [line.get_markerfacecolor() for line in axis.get_lines() if line.get_label() == "_split"]
        assert faces[2] == "white" and "white" not in faces[:2], "only random 10-fold is hollow"


def test_fig4_draws_the_three_model_strategies_binned(drawn) -> None:
    report_plots.plot_report_noise_bound({s: band(0.3, n=10) for s in STRATEGIES[1:]}, Path("f.png"), bin_width=10)
    figure = drawn[0]
    assert strategy_colours(figure) == {s: plots.STRATEGY_COLOURS[s] for s in STRATEGIES[1:]}
    assert_report_axes(figure, 1)


def test_fig5_draws_ucb_in_its_colour_and_random_as_reference(drawn) -> None:
    points = pd.DataFrame({"config": ["n_init_1", "matern"], "ucb_mean": [56.0, 61.0], "ucb_lo": [55.5, 60.5],
                           "ucb_hi": [56.5, 61.5], "ucb_interval": "bootstrap over trials",
                           "random_mean": [58.7, 58.7]})
    report_plots.plot_report_sensitivity(points, Path("f.png"), baseline=58.71)
    figure = drawn[0]
    assert strategy_colours(figure) == {s: plots.STRATEGY_COLOURS[s] for s in ("random", "ucb")}
    baseline = [line for line in figure.axes[0].get_lines() if line.get_label() == "_baseline"]
    assert len(baseline) == 1 and baseline[0].get_xdata()[0] == 58.71, "configurations are rows, AUC runs along x"
    assert baseline[0].get_color() == plots.STRATEGY_COLOURS["random"]
    assert_report_axes(figure, 1)


def test_fig6_draws_the_identity_line_and_names_r(drawn) -> None:
    measured = np.linspace(40, 64, 20)
    report_plots.plot_report_predicted_vs_measured(measured, measured + 1, Path("f.png"), r_seed=0.79,
                                            r_mean=0.80, r_interval=Interval(0.79, 0.81, "seeds", "t-interval"))
    figure = drawn[0]
    assert_report_axes(figure, 1)
    assert any(line.get_label() == "identity" for line in figure.axes[0].get_lines())
    text = " ".join(t.get_text() for t in figure.texts)  # below the plot, clear of the points
    assert "r = 0.79" in text and "0.80" in text and "t-interval over seeds" in text


# --- every figure at the width it is placed at, its text at nominal size ---

@pytest.fixture
def laid_out(monkeypatch, tmp_path: Path) -> list[plt.Figure]:
    """Every figure a plot function saves, laid out by the real save_figure and kept open."""
    kept: list[plt.Figure] = []
    close = plt.close  # the real one: the patched close only keeps the figure
    monkeypatch.setattr(plots.plt, "close", lambda figure=None: kept.append(figure))
    yield kept
    for figure in kept:
        close(figure)


def rising(start: float, stop: float, n: int = 100, method: str = "bootstrap") -> Band:
    estimate = np.linspace(start, stop, n)
    return Band(estimate, estimate - 0.4, estimate + 0.4, "trials", method)


def draw_realistic(number: int, path: Path) -> None:
    """Each figure on synthetic data shaped like the main study's."""
    levels = dict(zip(STRATEGIES, (58.9, 56.0, 61.9, 61.9)))
    if number == 1:
        report_plots.plot_report_best_so_far({s: rising(52.0, top) for s, top in levels.items()}, path)
    elif number == 2:
        ends = {"paper": (0.46, 0.68, 1.0, 1.0), "soft": (0.89, 0.76, 1.0, 1.0)}
        report_plots.plot_report_fraction_reached({t: {s: rising(0.0, e, method="Wilson") for s, e in zip(STRATEGIES, end)}
                                            for t, end in ends.items()}, path)
    elif number == 3:
        report_plots.plot_report_model_quality(fig3_rows(), path)
    elif number == 4:
        report_plots.plot_report_noise_bound({s: rising(0.2, 0.6, n=10) for s in STRATEGIES[1:]}, path, bin_width=10)
    elif number == 5:
        names = list(report_plots.CONFIG_NAMES)
        points = pd.DataFrame({"config": names, "ucb_mean": np.linspace(56.0, 60.0, len(names)),
                               "ucb_lo": np.linspace(55.5, 59.5, len(names)), "ucb_hi": np.linspace(56.5, 60.5, len(names)),
                               "ucb_interval": "bootstrap over trials", "random_mean": 58.7})
        report_plots.plot_report_sensitivity(points, path, baseline=58.71)
    else:
        measured = np.linspace(39.2, 64.4, 187)
        report_plots.plot_report_predicted_vs_measured(measured, measured + np.sin(measured) * 3, path, r_seed=0.79,
                                                r_mean=0.80, r_interval=Interval(0.79, 0.80, "seeds", "t-interval"))


def test_the_placed_widths_are_the_word_drafts() -> None:
    assert report_plots.REPORT_WIDTHS == {1: 4.5, 2: 4.5, 3: 3.3, 4: 4.5, 5: 4.5, 6: 3.0}
    assert set(report_plots.REPORT_WIDTHS) == set(figures.FIGURES)


@pytest.mark.parametrize("number", sorted(figures.FIGURES))
def test_each_figure_is_drawn_at_its_placed_width_with_its_text_whole(laid_out, tmp_path: Path, number: int) -> None:
    draw_realistic(number, tmp_path / "f.png")
    figure = laid_out[0]
    assert figure.get_size_inches()[0] == pytest.approx(report_plots.REPORT_WIDTHS[number]), "drawn at the placed width"
    layout = measure(figure)
    assert layout.smallest_pt >= 8, f"Fig {number}: text at {layout.smallest_pt} pt prints under 8 pt"
    assert layout.overlaps == [], f"Fig {number}: overlapping text {layout.overlaps}"
    assert layout.clipped == [], f"Fig {number}: text past the edge {layout.clipped}"


def test_the_layout_check_sees_overlap_and_clipping() -> None:
    figure, axis = plt.subplots(figsize=(2, 2))
    axis.set_xticks([])
    axis.set_yticks([])  # no layout step here, so default tick labels would sit past the edge too
    axis.text(0.5, 0.5, "first label", fontsize=8)
    axis.text(0.5, 0.5, "second label", fontsize=8)
    axis.text(1.6, 0.5, "past the right edge", fontsize=7)
    layout = measure(figure)
    plt.close(figure)
    assert layout.smallest_pt == 7
    assert ("'first label'", "'second label'") in layout.overlaps
    assert layout.clipped == ["'past the right edge'"]
