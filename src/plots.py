"""Matplotlib figures a run writes beside its CSVs, and the drawing helpers (spec 2.7, 3.5).

Drawing only, no statistics. Every figure has one y-axis. Each strategy keeps
one colour in every figure, assigned in a fixed order (validated categorical
palette, slots 1-4), and is named by a legend and by a direct label at the
line's end.

Run figures are saved at 150 dpi, so a rerun of a study writes byte-identical
files. The six report figures are in src/report_plots.py and use the colours
and helpers defined here.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.dataset import TARGET_PAPER, TARGET_SOFT  # noqa: E402
from src.intervals import Band  # noqa: E402

STRATEGY_COLOURS = {"random": "#2a78d6", "ucb": "#eb6834", "ucb_positive": "#1baf7a", "expected_ucb": "#eda100"}
MODEL_COLOURS = {"gp": "#2a78d6", "baseline": "#eb6834"}
SPLIT_NAMES = {"buffered_grouped_cv": "buffered grouped 10-fold", "block_holdout": "block-holdout",
               "random_kfold": "random 10-fold, LEAKY BASELINE"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
def style_axis(axis: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_xlabel(xlabel, color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.set_title(title, color=TEXT, loc="left")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=MUTED)


def label_line_ends(axis: plt.Axes, ends: list[tuple[float, float, str]], *, in_points: bool = False) -> None:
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


def save_figure(figure: plt.Figure, path: Path, dpi: int = 150, tight: bool = True) -> None:
    if tight:
        figure.tight_layout()
    figure.savefig(Path(path), dpi=dpi)
    plt.close(figure)


def draw_bands(axis: plt.Axes, bands: dict[str, Band]) -> list[tuple[float, float, str]]:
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


def band_label(bands: dict[str, Band]) -> str:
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
        ends = draw_bands(axis, bands)
        for target, text in ((TARGET_PAPER, "paper target 61.88 C"), (TARGET_SOFT, "soft target 58.80 C")):
            axis.axhline(target, color=MUTED, linewidth=1, linestyle="--")
            axis.annotate(text, (1, target), xytext=(2, 3), textcoords="offset points", fontsize=8, color=MUTED)
        style_axis(axis, "", "best active T50 so far (C)", f"{title}\nmean, band = {band_label(bands)}")
        label_line_ends(axis, ends)
        axis.legend(frameon=False, loc="lower right")
    for name, n in contributing.items():
        bottom.plot(np.arange(1, len(n) + 1), n, color=STRATEGY_COLOURS.get(name, MUTED), linewidth=2, label=name)
    style_axis(bottom, "experiments (initial draw included)", "contributing n",
           "Trials behind each point of the secondary panel")
    bottom.set_ylim(bottom=0)
    bottom.legend(frameon=False, loc="lower right", fontsize=8)
    figure.suptitle(label, color=MUTED, fontsize=9)
    save_figure(figure, path)


def plot_by_round(bands: dict[str, Band], path: Path, *, ylabel: str, title: str, label: str) -> None:
    """One line and band per strategy over rounds; nan rounds (no fit) are left as gaps."""
    figure, axis = plt.subplots(figsize=(8, 4.8))
    ends = draw_bands(axis, bands)
    style_axis(axis, "experiment (round + 1)", ylabel, f"{title}\nband = {band_label(bands)}")
    label_line_ends(axis, ends)
    if ends:
        axis.legend(frameon=False)
    figure.suptitle(label, color=MUTED, fontsize=9)
    save_figure(figure, path)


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
        style_axis(axis, metric, "", metric)
    np.atleast_1d(axes)[0].legend(frameon=False)
    figure.suptitle("Pooled out-of-fold metrics; bars = split-to-split variation, not a CI on accuracy",
                    color=MUTED, fontsize=9)
    save_figure(figure, path)
