"""The six report figures (src/figures.py), each drawn at the width it is placed at (spec 2.7, 3.3, 3.6).

Drawn at REPORT_WIDTHS with fonts at their matplotlib sizes, so text prints at
its nominal point size, never under 8 pt; tests/text_layout.py checks that no
text overlaps another or runs past the figure's edge. Saved at REPORT_DPI.
Colours and drawing helpers come from src/plots.py, through the module, so a
test that patches plots.save_figure sees every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window; this module may be imported before src/plots.py

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src import plots  # noqa: E402
from src.dataset import TARGET_PAPER, TARGET_SOFT  # noqa: E402
from src.intervals import Band, Interval  # noqa: E402
from src.plots import GRID, MUTED, STRATEGY_COLOURS, TEXT  # noqa: E402

FIG3_SPLIT_LABELS = {"buffered_grouped_cv": "buffered grouped", "block_holdout": "block-holdout",
                     "random_kfold": "random (leaky)"}  # the names docs/REPORT.md uses
FIG3_METRIC_AXIS = {"balanced_accuracy": "balanced\naccuracy\n(0-1)", "auroc": "AUROC\n(0-1)",
                    "pearson_r": "Pearson r\n(-1 to 1)", "mae": "MAE of\npredicted\nT50 (°C)"}  # unit in brackets, wrapped to fit 3.3 in
REPORT_DPI = 300
REPORT_WIDTHS = {1: 4.5, 2: 4.5, 3: 3.3, 4: 4.5, 5: 4.5, 6: 3.0}  # inches each figure is placed at (Word draft)
REPORT_METRICS = ("balanced_accuracy", "auroc", "pearson_r", "mae")
EXPERIMENTS_AXIS = "number of experiments (initial draw included)"
CONFIG_NAMES = {"n_init_1": "N_init 1", "n_init_3": "N_init 3", "n_init_5": "N_init 5", "n_init_10": "N_init 10",
                "n_init_15": "N_init 15", "compact24": "compact24", "matern": "Matérn"}


def _target_lines(axis: plt.Axes) -> None:
    """Both targets as dashed lines, named in the legend: at 4.5 in a label on the line runs into the curves."""
    for target in (TARGET_PAPER, TARGET_SOFT):
        axis.axhline(target, color=MUTED, linewidth=1, linestyle="--", label="_target")
    axis.plot([], [], color=MUTED, linewidth=1, linestyle="--",
              label=f"targets: paper {TARGET_PAPER:.2f} °C,\nsoft {TARGET_SOFT:.2f} °C")


def plot_report_best_so_far(bands: dict[str, Band], path: Path) -> None:
    """Fig 1: the primary outcome, four strategies on one axis, both targets (spec 2.7)."""
    figure, axis = plt.subplots(figsize=(REPORT_WIDTHS[1], 4.0))
    ends = plots.draw_bands(axis, bands)
    _target_lines(axis)
    plots.style_axis(axis, EXPERIMENTS_AXIS, "best active T50 so far (°C)",
           f"Best active T50 so far\nmean; band = {plots.band_label(bands)}")
    axis.set_xlim(1, 100)
    plots.label_line_ends(axis, ends, in_points=True)
    axis.legend(frameon=False, loc="lower right")
    plots.save_figure(figure, path, dpi=REPORT_DPI)


def plot_report_fraction_reached(bands_by_target: dict[str, dict[str, Band]], path: Path) -> None:
    """Fig 2: fraction of trials that have reached each target, one panel per target, stacked (spec 2.7)."""
    figure, axes = plt.subplots(len(bands_by_target), 1, figsize=(REPORT_WIDTHS[2], 6.4))
    values = {"paper": TARGET_PAPER, "soft": TARGET_SOFT}
    for axis, (target, bands) in zip(axes, bands_by_target.items()):
        ends = plots.draw_bands(axis, bands)
        plots.style_axis(axis, "experiments (count)", "fraction of trials\nthat reached it (0-1)",
               f"{target} target, T50 >= {values[target]:.2f} °C")
        axis.set_xlim(1, 100)
        axis.set_ylim(0, 1.06)
        plots.label_line_ends(axis, ends, in_points=True)
    handles, labels = axes[0].get_legend_handles_labels()  # above the panels: the curves fill every corner
    figure.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0.15, 0.925), ncol=2, fontsize=8)
    figure.suptitle(f"Trials that have reached each target, initial draw included;\nband = {plots.band_label(bands)}",
                    color=MUTED, fontsize=9, x=0.03, ha="left", y=0.985)
    figure.subplots_adjust(left=0.17, right=0.8, bottom=0.08, top=0.81, hspace=0.55)
    plots.save_figure(figure, path, dpi=REPORT_DPI, tight=False)


def plot_report_model_quality(summary: pd.DataFrame, path: Path) -> None:
    """Fig 3: GP model quality under the three splits, 2 x 2, one panel per metric (spec 3.3, 4).

    Drawn at REPORT_WIDTHS[3], the width it is printed at, so its text keeps
    its point size. Splits carry the report's own short names, on the left
    column only; which interval each split shows (t-interval over seeds, range
    over blocks) is in the caption. Random 10-fold is the leaky baseline:
    hollow and grey.
    """
    splits = list(FIG3_SPLIT_LABELS)
    figure, grid = plt.subplots(2, 2, figsize=(REPORT_WIDTHS[3], 5.4), sharey=True)
    for axis, metric in zip(grid.flat, REPORT_METRICS):
        rows = summary[summary["metric"] == metric].set_index("split").reindex(splits)
        for y, split in enumerate(splits):
            row = rows.loc[split]
            leaky = split == "random_kfold"
            axis.hlines(y, row["mean_lo"], row["mean_hi"], color=MUTED if leaky else TEXT, linewidth=2)
            axis.plot(row["mean"], y, "o", markersize=8, color=MUTED if leaky else TEXT,
                      markerfacecolor="white" if leaky else TEXT, label="_split")
            axis.annotate(f"{row['mean']:.3f}", (row["mean"], y), xytext=(0, 7), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, color=MUTED if leaky else TEXT)
        axis.set_yticks(range(len(splits)), list(FIG3_SPLIT_LABELS.values()), fontsize=8)
        axis.set_ylim(len(splits) - 0.4, -0.75)
        plots.style_axis(axis, FIG3_METRIC_AXIS[metric], "", "")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        axis.margins(x=0.4)
    for axis in grid[:, 1]:
        axis.tick_params(labelleft=False)
    figure.suptitle("GP model quality, pooled out of fold\nmean and split-to-split variation,\nnot a CI on accuracy",
                    color=TEXT, fontsize=plt.rcParams["axes.titlesize"], x=0.02, ha="left")
    figure.subplots_adjust(left=0.35, right=0.93, top=0.83, bottom=0.165, wspace=0.15, hspace=0.95)
    plots.save_figure(figure, path, dpi=REPORT_DPI, tight=False)  # tight_layout let the MAE label run off the right edge


def plot_report_noise_bound(bands: dict[str, Band], path: Path, *, bin_width: int) -> None:
    """Fig 4: at-bound fraction of regressor fits, binned in bin_width experiments (spec 2.3, RQ3)."""
    figure, axis = plt.subplots(figsize=(REPORT_WIDTHS[4], 4.4))
    n_bins = len(next(iter(bands.values())).estimate)
    edges = bin_width * np.arange(n_bins + 1) + 0.5  # a bin spans experiments e + 1 to e + bin_width
    ends = []
    for name, band in bands.items():
        centres = bin_width * np.arange(len(band.estimate)) + (bin_width + 1) / 2
        colour = STRATEGY_COLOURS[name]
        axis.fill_between(centres, band.lo, band.hi, color=colour, alpha=0.18, linewidth=0)
        axis.plot(centres, band.estimate, "o-", color=colour, linewidth=2, markersize=6, label=name)
        ends.append((edges[-1] + 1.5, float(band.estimate[-1]), name))
    axis.set_xticks(edges, minor=True)
    axis.set_xticks(edges[::2], [f"{int(e - 0.5)}" for e in edges[::2]])
    axis.set_xlim(edges[0], edges[-1])
    plots.style_axis(axis, f"number of experiments, binned in tens\n({bin_width} per bin, point at the bin's centre)",
           "fraction of regressor fits\nat the noise lower bound (0-1)", "")
    axis.grid(False, axis="x", which="major")
    axis.grid(True, axis="x", which="minor", color=GRID, linewidth=0.8)
    axis.set_ylim(bottom=0)
    plots.label_line_ends(axis, ends, in_points=True)
    figure.suptitle(f"GP regressor fits with noise_level at its\nlower bound, pooled per bin\n"
                    f"band = {plots.band_label(bands)}", color=TEXT, fontsize=plt.rcParams["axes.titlesize"],
                    x=0.02, ha="left", y=0.985)
    figure.legend(*axis.get_legend_handles_labels(), frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.84),
                  ncol=3)  # above the plot: the ucb curve and its band cross every corner
    figure.subplots_adjust(left=0.2, right=0.78, top=0.73, bottom=0.17)
    plots.save_figure(figure, path, dpi=REPORT_DPI, tight=False)


def plot_report_sensitivity(points: pd.DataFrame, path: Path, *, baseline: float) -> None:
    """Fig 5: UCB mean AUC per sensitivity configuration against random, one row each (spec 3.6).

    Rows, as in Fig 3, so every configuration keeps its full name on one line
    at the placed width. Each configuration's own random is a hollow marker;
    the dashed line is random in the main study on the same seeds.
    """
    figure, axis = plt.subplots(figsize=(REPORT_WIDTHS[5], 4.2))
    y = np.arange(len(points))
    colour = STRATEGY_COLOURS["ucb"]
    axis.hlines(y, points["ucb_lo"], points["ucb_hi"], color=colour, linewidth=2)
    axis.plot(points["ucb_mean"], y, "o", color=colour, markersize=8, label="ucb")
    axis.plot(points["random_mean"], y, "o", color=STRATEGY_COLOURS["random"], markerfacecolor="white",
              markersize=7, label="random")
    axis.axvline(baseline, color=STRATEGY_COLOURS["random"], linewidth=1, linestyle="--", label="_baseline")
    axis.text(0.98, 0.97, f"dashed: random,\nmain study, same\nseeds: {baseline:.2f} °C", transform=axis.transAxes,
              ha="right", va="top", fontsize=8, color=MUTED)  # top right, clear of the points
    names = list(points["config"])
    if "compact24" in names and names.index("compact24") > 0:
        axis.axhline(names.index("compact24") - 0.5, color=GRID, linewidth=1)
    axis.set_yticks(y, [CONFIG_NAMES.get(name, name) for name in names])
    axis.set_ylim(len(points) - 0.5, -0.5)
    intervals = sorted(set(points["ucb_interval"]))
    assert len(intervals) == 1, f"one figure, one interval type; got {intervals}"
    plots.style_axis(axis, "mean area under the best-so-far curve (°C)", "sensitivity configuration\n(200 trials each)", "")
    figure.suptitle(f"UCB against random across the\nsensitivity configurations\nucb: mean, 95% {intervals[0]};\n"
                    "hollow: that configuration's random", color=TEXT, fontsize=plt.rcParams["axes.titlesize"],
                    x=0.02, ha="left")  # from the figure's edge: the row names leave the axis too narrow for it
    axis.legend(frameon=False, loc="lower left")
    plots.save_figure(figure, path, dpi=REPORT_DPI)


def plot_report_predicted_vs_measured(
    measured: np.ndarray, predicted: np.ndarray, path: Path, *, r_seed: float, r_mean: float, r_interval: Interval,
) -> None:
    """Fig 6: predicted against measured T50, one fold assignment, pooled out of fold (spec 3.3)."""
    figure, axis = plt.subplots(figsize=(REPORT_WIDTHS[6], 4.6))
    low = float(np.floor(min(np.min(measured), np.min(predicted)))) - 1
    high = float(np.ceil(max(np.max(measured), np.max(predicted)))) + 1
    axis.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--", label="identity")
    axis.plot(measured, predicted, "o", color=TEXT, alpha=0.55, markersize=4, markeredgewidth=0,
              label="_sequence")
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    figure.text(0.04, 0.02, f"Pearson r = {r_seed:.2f}, this fold assignment, n = {len(measured)}\n"
                f"mean over seeds: r = {r_mean:.2f} [{r_interval.lo:.2f}, {r_interval.hi:.2f}]\n"
                f"(95% {r_interval.label})\ndashed: identity, predicted = measured",
                va="bottom", fontsize=8, color=TEXT)  # below the plot: at 3 in a corner box would cover points
    plots.style_axis(axis, "measured T50 (°C)", "predicted T50 (°C)",
           "GP regressor,\nbuffered grouped 10-fold\nactive sequences only,\npooled out of fold")
    figure.subplots_adjust(left=0.22, right=0.95, top=0.76, bottom=0.3)
    plots.save_figure(figure, path, dpi=REPORT_DPI, tight=False)
