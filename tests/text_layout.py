"""Measure the text of a laid-out matplotlib figure: size, overlap, clipping.

A helper for tests/test_figures.py. Every report figure is drawn at the width
it is printed at, so a font size in points is the printed size. The checks
look only at text that is drawn: visible, non-empty, and for tick labels,
inside the axis's view limits.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.text import Text

TOLERANCE_PX = 1.0  # anti-aliasing slack at the edge of a bounding box


@dataclass(frozen=True)
class Layout:
    smallest_pt: float
    overlaps: list[tuple[str, str]]
    clipped: list[str]


def _tick_labels(axis: plt.Axes) -> list[Text]:
    labels = []
    for scale in (axis.xaxis, axis.yaxis):
        low, high = sorted(scale.get_view_interval())
        slack = 1e-9 * max(1.0, abs(high - low))
        for tick, location in zip(scale.get_major_ticks(), scale.get_majorticklocs()):
            if low - slack <= location <= high + slack:
                labels.append(tick.label1)
    return labels


def drawn_texts(figure: plt.Figure) -> list[Text]:
    """Every text artist the figure draws."""
    texts = list(figure.texts) + [figure._suptitle]  # figure.texts may already hold the suptitle
    for legend in figure.legends:
        texts += list(legend.get_texts())
    for axis in figure.axes:
        texts += [axis.title, axis._left_title, axis._right_title, axis.xaxis.label, axis.yaxis.label]
        texts += list(axis.texts) + _tick_labels(axis)
        if axis.get_legend() is not None:
            texts += list(axis.get_legend().get_texts())
    unique = {id(text): text for text in texts if text is not None}
    return [text for text in unique.values() if text.get_visible() and text.get_text().strip()]


def measure(figure: plt.Figure) -> Layout:
    """Smallest font, pairs of texts that overlap, texts that run past the figure's edge."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = drawn_texts(figure)
    boxes = [text.get_window_extent(renderer) for text in texts]
    edge = figure.bbox
    clipped = [repr(text.get_text()) for text, box in zip(texts, boxes)
               if box.x0 < edge.x0 - TOLERANCE_PX or box.y0 < edge.y0 - TOLERANCE_PX
               or box.x1 > edge.x1 + TOLERANCE_PX or box.y1 > edge.y1 + TOLERANCE_PX]
    overlaps = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = boxes[i], boxes[j]
            width = min(a.x1, b.x1) - max(a.x0, b.x0)
            height = min(a.y1, b.y1) - max(a.y0, b.y0)
            if width > TOLERANCE_PX and height > TOLERANCE_PX:
                overlaps.append((repr(texts[i].get_text()), repr(texts[j].get_text())))
    return Layout(min(text.get_fontsize() for text in texts), overlaps, clipped)
