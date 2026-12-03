"""Matplotlib figures for the report (spec 2.7, 3.5). Drawing only, no statistics.

Every figure has one y-axis. Each strategy keeps one colour in every figure,
assigned in a fixed order (validated categorical palette, slots 1-4), and is
named by a legend and by a direct label at the line's end.

The plot_report_* functions draw the six report figures (src/figures.py) at
REPORT_DPI. The figures a run writes beside its CSVs keep their 150 dpi, so a
rerun of a study still writes byte-identical files.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.dataset import TARGET_PAPER, TARGET_SOFT  # noqa: E402
from src.intervals import Band, Interval  # noqa: E402

STRATEGY_COLOURS = {"random": "#2a78d6", "ucb": "#eb6834", "ucb_positive": "#1baf7a", "expected_ucb": "#eda100"}
MODEL_COLOURS = {"gp": "#2a78d6", "baseline": "#eb6834"}
SPLIT_NAMES = {"buffered_grouped_cv": "buffered grouped 10-fold", "block_holdout": "block-holdout",
               "random_kfold": "random 10-fold, LEAKY BASELINE"}
FIG3_SPLIT_LABELS = {"buffered_grouped_cv": "buffered grouped", "block_holdout": "block-holdout",
                     "random_kfold": "random (leaky)"}  # the names docs/REPORT.md uses
FIG3_METRIC_AXIS = {"balanced_accuracy": "balanced\naccuracy\n(0-1)", "auroc": "AUROC\n(0-1)",
                    "pearson_r": "Pearson r\n(-1 to 1)", "mae": "MAE of\npredicted\nT50 (°C)"}  # METRIC_AXIS, wrapped
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REPORT_DPI = 300
REPORT_WIDTHS = {1: 4.5, 2: 4.5, 3: 3.3, 4: 4.5, 5: 4.5, 6: 3.0}  # inches each figure is placed at (Word draft)
REPORT_METRICS = ("balanced_accuracy", "auroc", "pearson_r", "mae")
METRIC_AXIS = {"balanced_accuracy": "balanced accuracy (0-1)", "auroc": "AUROC (0-1)",
               "pearson_r": "Pearson r (-1 to 1)", "mae": "MAE of predicted T50 (°C)"}
EXPERIMENTS_AXIS = "number of experiments (initial draw included)"
CONFIG_NAMES = {"n_init_1": "N_init 1", "n_init_3": "N_init 3", "n_init_5": "N_init 5", "n_init_10": "N_init 10",
                "n_init_15": "N_init 15", "compact24": "compact24", "matern": "Matérn"}


def _style(axis: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_xlabel(xlabel, color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.set_title(title, color=TEXT, loc="left")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=MUTED)


def _label_ends(axis: plt.Axes, ends: list[tuple[float, float, str]], *, in_points: bool = False) -> None:
    """Name each line at its last point, spreading labels so they never overlap.

    Run figures space labels by 4.5% of the y range, as they always have, so a
    rerun stays byte-identical. Report figures (in_points) space them 1.5
    lines of 8 pt apart, which holds however short the panel is.
    """
    low, high = axis.get_ylim()
    gap = 0.045 * (high - low)
    if in_points:
        panel_inches = axis.get_position().height * axis.get_figure().get_size_inches()[1]
        gap = (high - low) * (1.5 * 8 / 72) / panel_inches
    ends = sorted(ends, key=lambda end: end[1])
    placed: list[float] = []
    for _, y, _ in ends:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    if in_points:  # then push the stack back down so the top label stays inside the axis, clear of the title
        placed[-1] = min(placed[-1], high - gap / 2)
        for i in range(len(placed) - 2, -1, -1):
            placed[i] = min(placed[i], placed[i + 1] - gap)
    for (x, y, text), y_label in zip(ends, placed):
        axis.annotate(text, (x, y), xytext=(x, y_label), textcoords="data", va="center",
                      fontsize=8, color=TEXT, annotation_clip=False,
                      bbox=dict(boxstyle="square,pad=0", fc="none", ec="none"))


def _last_point(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    present = np.flatnonzero(~np.isnan(y))
    return (float(x[present[-1]]), float(y[present[-1]])) if len(present) else None


def _save(figure: plt.Figure, path: Path, dpi: int = 150, tight: bool = True) -> None:
    if tight:
        figure.tight_layout()
    figure.savefig(Path(path), dpi=dpi)
    plt.close(figure)


def _draw_bands(axis: plt.Axes, bands: dict[str, Band]) -> list[tuple[float, float, str]]:
    """Line and band per strategy; nan points are gaps. Returns the line ends to label."""
    ends = []
    for name, band in bands.items():
        x = np.arange(1, len(band.estimate) + 1)
        last = _last_point(x, band.estimate)
        if last is None:
            continue  # nothing to draw (Random fits no model), so no legend entry
        colour = STRATEGY_COLOURS.get(name, MUTED)
        axis.fill_between(x, band.lo, band.hi, color=colour, alpha=0.18, linewidth=0)
        axis.plot(x, band.estimate, color=colour, linewidth=2, label=name)
        ends.append((last[0] + 1.5, last[1], name))
    return ends


def _band_label(bands: dict[str, Band]) -> str:
    """The unit printed beside the bands, taken from the bands themselves."""
    labels = sorted({band.label for band in bands.values()})
    assert len(labels) == 1, f"one figure, one interval type; got {labels}"
    return f"95% {labels[0]}"


def plot_primary_curves(
    primary: dict[str, Band], reference: dict[str, Band], contributing: dict[str, np.ndarray], path: Path,
    *, label: str,
) -> None:
    """Primary panel, reference-style secondary panel and its contributing n (spec 2.7)."""
    figure, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(8.5, 11), sharex=True, gridspec_kw={"height_ratios": [5, 4, 2]})
    panels = ((top, primary, "PRIMARY: all trials, 39.2 C before a trial's first active"),
              (middle, reference, "SECONDARY, reference style: only trials that have found an active"))
    for axis, bands, title in panels:
        ends = _draw_bands(axis, bands)
        for target, text in ((TARGET_PAPER, "paper target 61.88 C"), (TARGET_SOFT, "soft target 58.80 C")):
            axis.axhline(target, color=MUTED, linewidth=1, linestyle="--")
            axis.annotate(text, (1, target), xytext=(2, 3), textcoords="offset points", fontsize=8, color=MUTED)
        _style(axis, "", "best active T50 so far (C)", f"{title}\nmean, band = {_band_label(bands)}")
        _label_ends(axis, ends)
        axis.legend(frameon=False, loc="lower right")
    for name, n in contributing.items():
        bottom.plot(np.arange(1, len(n) + 1), n, color=STRATEGY_COLOURS.get(name, MUTED), linewidth=2, label=name)
    _style(bottom, "experiments (initial draw included)", "contributing n",
           "Trials behind each point of the secondary panel")
    bottom.set_ylim(bottom=0)
    bottom.legend(frameon=False, loc="lower right", fontsize=8)
    figure.suptitle(label, color=MUTED, fontsize=9)
    _save(figure, path)


def plot_by_round(bands: dict[str, Band], path: Path, *, ylabel: str, title: str, label: str) -> None:
    """One line and band per strategy over rounds; nan rounds (no fit) are left as gaps."""
    figure, axis = plt.subplots(figsize=(8, 4.8))
    ends = _draw_bands(axis, bands)
    _style(axis, "experiment (round + 1)", ylabel, f"{title}\nband = {_band_label(bands)}")
    _label_ends(axis, ends)
    if ends:
        axis.legend(frameon=False)
    figure.suptitle(label, color=MUTED, fontsize=9)
    _save(figure, path)


def plot_model_quality(summary: pd.DataFrame, path: Path) -> None:
    """Mean and interval per split, one panel per metric (small multiples)."""
    metrics = list(dict.fromkeys(summary["metric"]))
    splits = list(dict.fromkeys(summary["split"]))
    units = dict(zip(summary["split"], summary["mean_interval"]))
    figure, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.5), sharey=True)
    for axis, metric in zip(np.atleast_1d(axes), metrics):
        for offset, (model, colour) in zip((-0.12, 0.12), MODEL_COLOURS.items()):
            rows = summary[(summary["metric"] == metric) & (summary["model"] == model)].set_index("split")
            rows = rows.reindex(splits)
            y = np.arange(len(splits)) + offset
            axis.errorbar(rows["mean"], y, xerr=[rows["mean"] - rows["mean_lo"], rows["mean_hi"] - rows["mean"]],
                          fmt="o", markersize=6, color=colour, linewidth=2, capsize=0, label=model)
        axis.set_yticks(np.arange(len(splits)), [f"{SPLIT_NAMES[s]}\n({units[s]})" for s in splits])
        _style(axis, metric, "", metric)
    np.atleast_1d(axes)[0].legend(frameon=False)
    figure.suptitle("Pooled out-of-fold metrics; bars = split-to-split variation, not a CI on accuracy",
                    color=MUTED, fontsize=9)
    _save(figure, path)


# --- the six report figures (src/figures.py) ---------------------------------------

def _target_lines(axis: plt.Axes) -> None:
    """Both targets as dashed lines, named in the legend: at 4.5 in a label on the line runs into the curves."""
    for target in (TARGET_PAPER, TARGET_SOFT):
        axis.axhline(target, color=MUTED, linewidth=1, linestyle="--", label="_target")
    axis.plot([], [], color=MUTED, linewidth=1, linestyle="--",
              label=f"targets: paper {TARGET_PAPER:.2f} °C,\nsoft {TARGET_SOFT:.2f} °C")


def plot_report_best_so_far(bands: dict[str, Band], path: Path) -> None:
    """Fig 1: the primary outcome, four strategies on one axis, both targets (spec 2.7)."""
    figure, axis = plt.subplots(figsize=(REPORT_WIDTHS[1], 4.0))
    ends = _draw_bands(axis, bands)
    _target_lines(axis)
    _style(axis, EXPERIMENTS_AXIS, "best active T50 so far (°C)",
           f"Best active T50 so far\nmean; band = {_band_label(bands)}")
    axis.set_xlim(1, 100)
    _label_ends(axis, ends, in_points=True)
    axis.legend(frameon=False, loc="lower right")
    _save(figure, path, dpi=REPORT_DPI)


def plot_report_fraction_reached(bands_by_target: dict[str, dict[str, Band]], path: Path) -> None:
    """Fig 2: fraction of trials that have reached each target, one panel per target, stacked (spec 2.7)."""
    figure, axes = plt.subplots(len(bands_by_target), 1, figsize=(REPORT_WIDTHS[2], 6.4))
    values = {"paper": TARGET_PAPER, "soft": TARGET_SOFT}
    for axis, (target, bands) in zip(axes, bands_by_target.items()):
        ends = _draw_bands(axis, bands)
        _style(axis, "experiments (count)", "fraction of trials\nthat reached it (0-1)",
               f"{target} target, T50 >= {values[target]:.2f} °C")
        axis.set_xlim(1, 100)
        axis.set_ylim(0, 1.06)
        _label_ends(axis, ends, in_points=True)
    handles, labels = axes[0].get_legend_handles_labels()  # above the panels: the curves fill every corner
    figure.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0.15, 0.925), ncol=2, fontsize=8)
    figure.suptitle(f"Trials that have reached each target, initial draw included;\nband = {_band_label(bands)}",
                    color=MUTED, fontsize=9, x=0.03, ha="left", y=0.985)
    figure.subplots_adjust(left=0.17, right=0.8, bottom=0.08, top=0.81, hspace=0.55)
    _save(figure, path, dpi=REPORT_DPI, tight=False)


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
        _style(axis, FIG3_METRIC_AXIS[metric], "", "")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        axis.margins(x=0.4)
    for axis in grid[:, 1]:
        axis.tick_params(labelleft=False)
    figure.suptitle("GP model quality, pooled out of fold\nmean and split-to-split variation,\nnot a CI on accuracy",
                    color=TEXT, fontsize=plt.rcParams["axes.titlesize"], x=0.02, ha="left")
    figure.subplots_adjust(left=0.35, right=0.93, top=0.83, bottom=0.165, wspace=0.15, hspace=0.95)
    _save(figure, path, dpi=REPORT_DPI, tight=False)  # tight_layout let the MAE label run off the right edge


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
    _style(axis, f"number of experiments, binned in tens\n({bin_width} per bin, point at the bin's centre)",
           "fraction of regressor fits\nat the noise lower bound (0-1)", "")
    axis.grid(False, axis="x", which="major")
    axis.grid(True, axis="x", which="minor", color=GRID, linewidth=0.8)
    axis.set_ylim(bottom=0)
    _label_ends(axis, ends, in_points=True)
    figure.suptitle(f"GP regressor fits with noise_level at its\nlower bound, pooled per bin\n"
                    f"band = {_band_label(bands)}", color=TEXT, fontsize=plt.rcParams["axes.titlesize"],
                    x=0.02, ha="left", y=0.985)
    figure.legend(*axis.get_legend_handles_labels(), frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.84),
                  ncol=3)  # above the plot: the ucb curve and its band cross every corner
    figure.subplots_adjust(left=0.2, right=0.78, top=0.73, bottom=0.17)
    _save(figure, path, dpi=REPORT_DPI, tight=False)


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
    _style(axis, "mean area under the best-so-far curve (°C)", "sensitivity configuration\n(200 trials each)", "")
    figure.suptitle(f"UCB against random across the\nsensitivity configurations\nucb: mean, 95% {intervals[0]};\n"
                    "hollow: that configuration's random", color=TEXT, fontsize=plt.rcParams["axes.titlesize"],
                    x=0.02, ha="left")  # from the figure's edge: the row names leave the axis too narrow for it
    axis.legend(frameon=False, loc="lower left")
    _save(figure, path, dpi=REPORT_DPI)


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
    _style(axis, "measured T50 (°C)", "predicted T50 (°C)",
           "GP regressor,\nbuffered grouped 10-fold\nactive sequences only,\npooled out of fold")
    figure.subplots_adjust(left=0.22, right=0.95, top=0.76, bottom=0.3)
    _save(figure, path, dpi=REPORT_DPI, tight=False)
