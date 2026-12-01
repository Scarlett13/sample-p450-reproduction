"""Every interval in the project, each carrying its own unit and method (spec 2.3, 2.7, 4).

An interval whose unit is not stated is not reportable (spec 2.3), so unit and
method are fields of the returned object, not text the caller adds. Interval
and Band refuse to be built without a known unit and method, and Interval
formats itself and names its own CSV columns, so no caller can drop the label.

- bootstrap: percentile, B = 10,000, seeded (spec 2.7). It resamples whole
  rows, and a row is a trial, so dependence within a trial is kept (spec 2.3).
  One numpy index matrix per call, never a Python loop over resamples. For
  sums and means it is turned into a (B, rows) matrix of counts, so all
  resamples come from one matrix product.
- Wilson: for fractions (spec 4). t-interval: mean over CV seeds. Welch: the
  difference of two means over unrelated seeds. range: min-max over the 8
  blocks, which are the whole population, so it is not a CI (spec 2.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
from scipy import stats

N_RESAMPLES = 10_000
CI_LEVEL = 0.95
UNITS = ("trials", "sequences", "seeds", "blocks")
METHODS = ("bootstrap", "Wilson", "t-interval", "Welch t-interval", "range")


def _check_label(unit: str, method: str) -> None:
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")


@dataclass(frozen=True)
class Interval:
    """One interval. unit and method have no default, so the label cannot be dropped."""

    lo: float
    hi: float
    unit: str
    method: str

    def __post_init__(self) -> None:
        _check_label(self.unit, self.method)

    @property
    def label(self) -> str:
        return f"{self.method} over {self.unit}"

    def __str__(self) -> str:
        what = f"{self.label}, not a CI" if self.method == "range" else f"95% {self.label}"
        return f"[{self.lo:.4g}, {self.hi:.4g}] ({what})"

    def columns(self, prefix: str) -> dict[str, float | str]:
        """CSV columns: both ends and the label, always together."""
        return {f"{prefix}_lo": self.lo, f"{prefix}_hi": self.hi, f"{prefix}_interval": self.label}


@dataclass(frozen=True)
class Band:
    """A curve with an interval at every point, sharing one unit and method."""

    estimate: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    unit: str
    method: str

    def __post_init__(self) -> None:
        _check_label(self.unit, self.method)

    @property
    def label(self) -> str:
        return f"{self.method} over {self.unit}"

    def at(self, index: int) -> Interval:
        return Interval(float(self.lo[index]), float(self.hi[index]), self.unit, self.method)


@dataclass(frozen=True)
class Estimate:
    """One reported number with its interval. n counts what it was computed from."""

    quantity: str
    value: float
    interval: Interval
    n: int


def flat_row(record) -> dict:
    """A result dataclass as one CSV row. Each Interval field becomes lo, hi and label columns.

    A field named x_interval gives x_lo, x_hi and x_interval. A missing
    interval (None) is spelled out, never left looking like a bare number.
    """
    row: dict = {}
    for item in fields(record):
        value = getattr(record, item.name)
        if item.name == "interval" or item.name.endswith("_interval"):
            prefix = item.name.removesuffix("_interval") if item.name != "interval" else "value"
            row.update(value.columns(prefix) if value is not None else
                       {f"{prefix}_lo": float("nan"), f"{prefix}_hi": float("nan"), f"{prefix}_interval": "none"})
        else:
            row[item.name] = value
    return row


# --- bootstrap -----------------------------------------------------------------

def bootstrap_indices(n: int, *, seed: int, n_resamples: int = N_RESAMPLES) -> np.ndarray:
    """(n_resamples, n) matrix of row indices drawn with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def _counts(n: int, seed: int, n_resamples: int) -> np.ndarray:
    """(n_resamples, n): how often each row appears in each resample."""
    counts = np.zeros((n_resamples, n))
    resample = np.arange(n_resamples)[:, None]
    np.add.at(counts, (resample, bootstrap_indices(n, seed=seed, n_resamples=n_resamples)), 1.0)
    return counts


def _percentiles(resampled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The percentile interval along axis 0, ignoring resamples with no data (nan)."""
    tail = 100 * (1 - CI_LEVEL) / 2
    low = np.full(resampled.shape[1], np.nan)
    high = low.copy()
    for column in np.flatnonzero(~np.isnan(resampled).all(axis=0)):
        values = resampled[:, column]
        low[column], high[column] = np.percentile(values[~np.isnan(values)], [tail, 100 - tail])
    return low, high


def bootstrap_ratio_band(
    numerator: np.ndarray, denominator: np.ndarray, *, seed: int, unit: str, n_resamples: int = N_RESAMPLES,
) -> Band:
    """Per column, sum(numerator) / sum(denominator) over rows; whole rows are resampled."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    counts = _counts(len(numerator), seed, n_resamples)
    with np.errstate(invalid="ignore"):  # 0 / 0: nothing counted there, reported as nan
        estimate = numerator.sum(axis=0) / denominator.sum(axis=0)
        low, high = _percentiles((counts @ numerator) / (counts @ denominator))
    return Band(estimate, low, high, unit, "bootstrap")


def bootstrap_mean_band(values: np.ndarray, *, seed: int, unit: str, n_resamples: int = N_RESAMPLES) -> Band:
    """Mean over rows of values (rows x points)."""
    values = np.asarray(values, dtype=np.float64)
    return bootstrap_ratio_band(values, np.ones_like(values), seed=seed, unit=unit, n_resamples=n_resamples)


def bootstrap_mean(values: Sequence[float], *, seed: int, unit: str, n_resamples: int = N_RESAMPLES) -> Interval:
    """Interval of the mean of a 1-D array."""
    column = np.asarray(values, dtype=np.float64)[:, None]
    return bootstrap_mean_band(column, seed=seed, unit=unit, n_resamples=n_resamples).at(0)


def bootstrap_median(values: Sequence[float], *, seed: int, unit: str, n_resamples: int = N_RESAMPLES) -> Interval:
    """Interval of the median of a 1-D array."""
    values = np.asarray(values, dtype=np.float64)
    resampled = np.median(values[bootstrap_indices(len(values), seed=seed, n_resamples=n_resamples)], axis=1)
    low, high = _percentiles(resampled[:, None])
    return Interval(float(low[0]), float(high[0]), unit, "bootstrap")


def _entry_at(counts: np.ndarray, row_of: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Per resample, the sorted entry holding the position-th weight (0-based).

    Two-level search: cumulative weight at the end of each block of entries
    finds the block, and only that block's entries are then accumulated.
    """
    n_entries = len(row_of)
    size = int(np.ceil(np.sqrt(n_entries)))
    n_blocks = int(np.ceil(n_entries / size))
    per_block = np.zeros((counts.shape[1], n_blocks))
    np.add.at(per_block, (row_of, np.arange(n_entries) // size), 1.0)
    block_end = np.cumsum(counts @ per_block, axis=1)
    block = np.argmax(block_end > position[:, None], axis=1)
    resample = np.arange(len(counts))
    before = np.where(block > 0, block_end[resample, block - 1], 0.0)
    entries = np.minimum(block[:, None] * size + np.arange(size), n_entries - 1)
    inside = before[:, None] + np.cumsum(counts[resample[:, None], row_of[entries]], axis=1)
    return entries[resample, np.argmax(inside > position[:, None], axis=1)]


def _pooled_medians(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Per resample, the median of all non-nan entries of values, rows weighted by counts."""
    rows, columns = np.nonzero(~np.isnan(values))
    if len(rows) == 0:
        return np.full(len(counts), np.nan)
    order = np.argsort(values[rows, columns], kind="stable")
    ordered, row_of = values[rows, columns][order], rows[order]
    total = counts @ np.bincount(rows, minlength=len(values))
    lower = ordered[_entry_at(counts, row_of, (total - 1) // 2)]
    upper = ordered[_entry_at(counts, row_of, total // 2)]
    return np.where(total > 0, (lower + upper) / 2, np.nan)


def bootstrap_pooled_median(
    values: np.ndarray, *, seed: int, unit: str, n_resamples: int = N_RESAMPLES,
) -> Interval:
    """Interval of the median of all non-nan entries of values; whole rows are resampled.

    The entries are sorted once. A resample gives each entry its row's count as
    a weight, and the weighted median is the mean of its two middle entries.
    """
    values = np.asarray(values, dtype=np.float64)
    low, high = _percentiles(_pooled_medians(values, _counts(len(values), seed, n_resamples))[:, None])
    return Interval(float(low[0]), float(high[0]), unit, "bootstrap")


def bootstrap_median_band(values: np.ndarray, *, seed: int, unit: str, n_resamples: int = N_RESAMPLES) -> Band:
    """Median over rows per column, nan entries ignored; whole rows are resampled."""
    values = np.asarray(values, dtype=np.float64)
    counts = _counts(len(values), seed, n_resamples)
    estimate = np.full(values.shape[1], np.nan)
    low, high = estimate.copy(), estimate.copy()
    for column in np.flatnonzero(~np.isnan(values).all(axis=0)):
        present = values[:, column][~np.isnan(values[:, column])]
        estimate[column] = np.median(present)
        (low[column],), (high[column],) = _percentiles(_pooled_medians(values[:, [column]], counts)[:, None])
    return Band(estimate, low, high, unit, "bootstrap")


# --- closed forms --------------------------------------------------------------

def wilson_interval(successes: int, n: int, *, unit: str) -> Interval:
    """Wilson score interval of a fraction; nan when n is 0."""
    if n == 0:
        return Interval(float("nan"), float("nan"), unit, "Wilson")
    ci = stats.binomtest(int(successes), int(n)).proportion_ci(CI_LEVEL, method="wilson")
    return Interval(float(ci.low), float(ci.high), unit, "Wilson")


def t_interval(values: Sequence[float], *, unit: str) -> Interval:
    """t-interval of the mean."""
    data = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf((1 + CI_LEVEL) / 2, len(data) - 1) * data.std(ddof=1) / np.sqrt(len(data))
    return Interval(float(data.mean() - half), float(data.mean() + half), unit, "t-interval")


def welch_interval(a: Sequence[float], b: Sequence[float], *, unit: str) -> Interval:
    """Welch t-interval of mean(a) - mean(b), the two samples independent."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() == 0 and b.std() == 0:
        difference = float(a.mean() - b.mean())
        return Interval(difference, difference, unit, "Welch t-interval")
    ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval(CI_LEVEL)
    return Interval(float(ci.low), float(ci.high), unit, "Welch t-interval")


def range_interval(values: Sequence[float], *, unit: str) -> Interval:
    """Min-max range. Not a confidence interval."""
    data = np.asarray(values, dtype=np.float64)
    return Interval(float(data.min()), float(data.max()), unit, "range")
