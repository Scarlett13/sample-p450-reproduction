"""Matplotlib figures for the report (spec 2.7, 3.5). Drawing only, no statistics.

Every figure has one y-axis. Each strategy keeps one colour in every figure,
assigned in a fixed order (validated categorical palette, slots 1-4), and is
named by a legend and by a direct label at the line's end.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.dataset import TARGET_PAPER, TARGET_SOFT  # noqa: E402

STRATEGY_COLOURS = {"random": "#2a78d6", "ucb": "#eb6834", "ucb_positive": "#1baf7a", "expected_ucb": "#eda100"}
MODEL_COLOURS = {"gp": "#2a78d6", "baseline": "#eb6834"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(axis: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_xlabel(xlabel, color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.set_title(title, color=TEXT, loc="left")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=MUTED)


def _label_ends(axis: plt.Axes, ends: list[tuple[float, float, str]]) -> None:
    """Name each line at its last point, spreading labels so they never overlap."""
    low, high = axis.get_ylim()
    gap = 0.045 * (high - low)
    placed: list[float] = []
    for x, y, text in sorted(ends, key=lambda end: end[1]):
        y_label = max(y, placed[-1] + gap) if placed else y
        placed.append(y_label)
        axis.annotate(text, (x, y), xytext=(x, y_label), textcoords="data", va="center",
                      fontsize=8, color=TEXT, annotation_clip=False,
                      bbox=dict(boxstyle="square,pad=0", fc="none", ec="none"))


def _last_point(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    present = np.flatnonzero(~np.isnan(y))
    return (float(x[present[-1]]), float(y[present[-1]])) if len(present) else None


def _save(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(Path(path), dpi=150)
    plt.close(figure)


def plot_primary_curves(curves: dict, path: Path) -> None:
    """Mean best active T50 so far, with its bootstrap 95% band, per strategy."""
    figure, axis = plt.subplots(figsize=(8, 5))
    ends: list[tuple[float, float, str]] = []
    for name, band in curves.items():
        x = np.arange(1, len(band.mean) + 1)
        colour = STRATEGY_COLOURS.get(name, MUTED)
        axis.fill_between(x, band.low, band.high, color=colour, alpha=0.18, linewidth=0)
        axis.plot(x, band.mean, color=colour, linewidth=2, label=name)
        ends.append((x[-1] + 1.5, float(band.mean[-1]), name))
    for target, text in ((TARGET_PAPER, "paper target 61.88 C"), (TARGET_SOFT, "soft target 58.80 C")):
        axis.axhline(target, color=MUTED, linewidth=1, linestyle="--")
        axis.annotate(text, (1, target), xytext=(2, 3), textcoords="offset points", fontsize=8, color=MUTED)
    _style(axis, "experiments (initial draw included)", "best active T50 so far (C)",
           "Best T50 found vs experiments - mean and bootstrap 95% band over trials")
    _label_ends(axis, ends)
    axis.legend(frameon=False, loc="lower right")
    _save(figure, path)


def plot_by_round(series: dict[str, np.ndarray], path: Path, *, ylabel: str, title: str) -> None:
    """One line per strategy over rounds; nan rounds (no fit) are left as gaps."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    ends = []
    for name, values in series.items():
        values = np.asarray(values, dtype=np.float64)
        x = np.arange(1, len(values) + 1)
        last = _last_point(x, values)
        if last is None:
            continue  # no fit in any round (Random): nothing to draw, so no legend entry
        axis.plot(x, values, color=STRATEGY_COLOURS.get(name, MUTED), linewidth=2, label=name)
        ends.append((last[0] + 1.5, last[1], name))
    _style(axis, "experiment (round + 1)", ylabel, title)
    _label_ends(axis, ends)
    axis.legend(frameon=False)
    _save(figure, path)


def plot_model_quality(summary: pd.DataFrame, path: Path) -> None:
    """Mean and interval per split, one panel per metric (small multiples)."""
    metrics = list(dict.fromkeys(summary["metric"]))
    splits = list(dict.fromkeys(summary["split"]))
    figure, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.5), sharey=True)
    for axis, metric in zip(np.atleast_1d(axes), metrics):
        for offset, (model, colour) in zip((-0.12, 0.12), MODEL_COLOURS.items()):
            rows = summary[(summary["metric"] == metric) & (summary["model"] == model)].set_index("split")
            rows = rows.reindex(splits)
            y = np.arange(len(splits)) + offset
            axis.errorbar(rows["mean"], y, xerr=[rows["mean"] - rows["low"], rows["high"] - rows["mean"]],
                          fmt="o", markersize=6, color=colour, linewidth=2, capsize=0, label=model)
        axis.set_yticks(np.arange(len(splits)), splits)
        _style(axis, metric, "", metric)
    np.atleast_1d(axes)[0].legend(frameon=False)
    figure.suptitle("Pooled out-of-fold metrics; bars = split-to-split variation, not a CI on accuracy",
                    color=MUTED, fontsize=9)
    _save(figure, path)
