"""Trajectory statistics: curves, targets and paired tests (spec 2.5, 2.7, 4).

- Primary outcome: best active T50 so far vs number of experiments, the mean
  over trials. Before a trial's first active it counts as T50_FLOOR = 39.2 C,
  the lowest measured T50, so every trial contributes at every experiment.
  The reference-style curve averages only trials that have found an active,
  with the contributing n per experiment, and is secondary.
- Targets: experiments are counted from 1, the initial draw included. The
  fraction of trials that reached a target keeps every trial in its
  denominator; the median is among those that reached it, always with
  n_reached, and gets no interval when n_reached < 20.
- Paired comparison, all six pairs, paired by seed. Primary statistic: the
  area under the best-so-far curve (its mean over the budget). Secondary:
  final best T50. Both use Wilcoxon signed-rank with differences below 1e-9 C
  snapped to zero, zero_method="pratt", and the drop-zeros p as a sensitivity
  check, flagged where the two disagree. Secondary: whether a target was
  reached, by exact McNemar (binomial on the discordant pairs); experiments to
  a target is censored, so it gets no rank test.
- Holm corrects within one statistic's six pairs, never across statistics.
Every interval comes from src/intervals.py and carries its own unit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import binomtest, wilcoxon

from src.dataset import T50_MIN, TARGET_PAPER, TARGET_SOFT
from src.intervals import (
    N_RESAMPLES,
    Band,
    Interval,
    bootstrap_mean,
    bootstrap_mean_band,
    bootstrap_median,
    bootstrap_ratio_band,
    wilson_interval,
)
from src.simulate import Trajectory

ALPHA = 0.05  # spec 2.7
T50_FLOOR = T50_MIN  # best-so-far before the first active (spec 2.7)
TARGETS = {"paper": TARGET_PAPER, "soft": TARGET_SOFT}
ZERO_TOLERANCE = 1e-9  # |difference| below this is a tie (spec 2.7)
MIN_REACHED_FOR_INTERVAL = 20  # spec 4
TOO_FEW = f"too few to summarise (n_reached < {MIN_REACHED_FOR_INTERVAL})"

ByStrategy = dict[str, Sequence[Trajectory]]


def _sorted_by_seed(trajectories: Sequence[Trajectory]) -> list[Trajectory]:
    return sorted(trajectories, key=lambda t: t.seed)


# --- curves -------------------------------------------------------------------

def best_so_far_filled(trajectory: Trajectory) -> np.ndarray:
    """Best active T50 after each experiment; T50_FLOOR before the first active."""
    return np.where(np.isnan(trajectory.best_t50), T50_FLOOR, trajectory.best_t50)


def primary_curve(trajectories: Sequence[Trajectory], *, seed: int, n_resamples: int = N_RESAMPLES) -> Band:
    """Spec 2.7 primary outcome for one strategy: mean best-so-far over all trials.

    Pass the same seed for every strategy: trials are paired by seed, so the
    strategies then share one resampling of trials.
    """
    curves = np.vstack([best_so_far_filled(t) for t in _sorted_by_seed(trajectories)])
    return bootstrap_mean_band(curves, seed=seed, unit="trials", n_resamples=n_resamples)


def reference_curve(
    trajectories: Sequence[Trajectory], *, seed: int, n_resamples: int = N_RESAMPLES,
) -> tuple[Band, np.ndarray]:
    """Reference-style secondary curve (spec 2.7): mean over trials that have found an active.

    Returns the curve and the number of contributing trials per experiment.
    """
    curves = np.vstack([t.best_t50 for t in _sorted_by_seed(trajectories)])
    found = ~np.isnan(curves)
    band = bootstrap_ratio_band(np.where(found, curves, 0.0), found, seed=seed, unit="trials",
                                n_resamples=n_resamples)
    return band, found.sum(axis=0)


# --- targets ------------------------------------------------------------------

@dataclass(frozen=True)
class TargetSummary:
    statistic: str
    role: str
    target: float
    n_trials: int
    n_reached: int
    fraction_reached: float
    fraction_interval: Interval
    median_experiments: float  # among trials that reached it; nan if none did
    median_interval: Interval | None  # None when n_reached < 20
    median_note: str


def experiments_to_target(trajectory: Trajectory, target: float) -> int | None:
    """Experiments (from 1, initial draw included) until a T50 >= target; None if never."""
    reached = np.flatnonzero(trajectory.active & (np.nan_to_num(trajectory.t50, nan=-np.inf) >= target))
    return int(reached[0]) + 1 if len(reached) else None


def target_summary(
    trajectories: Sequence[Trajectory], target: float, *, seed: int, n_resamples: int = N_RESAMPLES,
) -> TargetSummary:
    """Fraction of trials reaching target (Wilson), and the median experiments among them."""
    counts = [experiments_to_target(t, target) for t in _sorted_by_seed(trajectories)]
    reached = [c for c in counts if c is not None]
    enough = len(reached) >= MIN_REACHED_FOR_INTERVAL
    return TargetSummary(
        statistic=f"experiments to reach {target:.2f} C", role="secondary", target=target,
        n_trials=len(counts), n_reached=len(reached), fraction_reached=len(reached) / len(counts),
        fraction_interval=wilson_interval(len(reached), len(counts), unit="trials"),
        median_experiments=float(np.median(reached)) if reached else float("nan"),
        median_interval=bootstrap_median(reached, seed=seed, unit="trials", n_resamples=n_resamples)
        if enough else None,
        median_note="" if enough else TOO_FEW,
    )


def fraction_reached_by_experiment(best_t50: np.ndarray, target: float) -> Band:
    """Per experiment, the fraction of trials whose best active T50 so far is >= target (Wilson, spec 2.7, 4).

    best_t50 is (trials x experiments) and nan before a trial's first active,
    which counts as not reached. At the last experiment this is the
    fraction_reached of target_summary: a trial reaches the target the first
    time it measures a T50 >= target, and the best so far never falls.
    """
    best = np.asarray(best_t50, dtype=np.float64)
    reached = np.nan_to_num(best, nan=-np.inf) >= target
    n_trials = reached.shape[0]
    intervals = [wilson_interval(int(column.sum()), n_trials, unit="trials") for column in reached.T]
    return Band(reached.mean(axis=0), np.array([i.lo for i in intervals]), np.array([i.hi for i in intervals]),
                "trials", "Wilson")


# --- per-trial statistics -------------------------------------------------------

def area_under_curve(trajectory: Trajectory) -> float:
    """The primary statistic: mean best-so-far over the budget (spec 2.7)."""
    return float(best_so_far_filled(trajectory).mean())


def final_best_t50(trajectory: Trajectory) -> float:
    """Secondary statistic: best active T50 at the end of the budget."""
    return float(best_so_far_filled(trajectory)[-1])


@dataclass(frozen=True)
class Statistic:
    name: str
    role: str
    per_trial: Callable[[Trajectory], float]


AUC = Statistic("area under the best-so-far curve (C)", "primary", area_under_curve)
FINAL_BEST = Statistic("final best T50 (C)", "secondary", final_best_t50)


@dataclass(frozen=True)
class StrategyMean:
    strategy: str
    statistic: str
    role: str
    n_trials: int
    mean: float
    mean_interval: Interval


def strategy_means(
    by_strategy: ByStrategy, statistic: Statistic, *, seed: int, n_resamples: int = N_RESAMPLES,
) -> list[StrategyMean]:
    """The statistic's mean over trials, per strategy."""
    rows = []
    for name, trajectories in by_strategy.items():
        values = np.array([statistic.per_trial(t) for t in _sorted_by_seed(trajectories)])
        rows.append(StrategyMean(name, statistic.name, statistic.role, len(values), float(values.mean()),
                                 bootstrap_mean(values, seed=seed, unit="trials", n_resamples=n_resamples)))
    return rows


# --- paired comparison ----------------------------------------------------------

@dataclass(frozen=True)
class PairedResult:
    statistic: str
    role: str
    strategy_a: str
    strategy_b: str
    n_pairs: int
    n_zero: int  # seeds where a and b scored the same, within ZERO_TOLERANCE
    median_difference: float  # median of (a - b) over seeds
    median_difference_interval: Interval
    p_pratt: float
    p_pratt_holm: float
    p_drop_zeros: float  # sensitivity check only
    p_drop_zeros_holm: float
    tests_disagree: bool  # significant at ALPHA (Holm) under one rule but not the other


@dataclass(frozen=True)
class McNemarResult:
    statistic: str
    role: str
    target: float
    strategy_a: str
    strategy_b: str
    n_pairs: int
    n_only_a: int  # discordant: a reached the target, b did not
    n_only_b: int  # discordant: b reached it, a did not
    difference_in_fraction: float  # fraction reached, a - b
    difference_interval: Interval
    p_exact: float
    p_exact_holm: float


def _paired(a: Sequence[Trajectory], b: Sequence[Trajectory]) -> tuple[list[Trajectory], list[Trajectory]]:
    """a and b sorted so that row i is the same seed in both."""
    a, b = _sorted_by_seed(a), _sorted_by_seed(b)
    if [t.seed for t in a] != [t.seed for t in b] or len({t.seed for t in a}) != len(a):
        raise ValueError("strategies must cover the same seeds, each once, to be paired")
    if {(t.budget, t.n_init) for t in a} != {(t.budget, t.n_init) for t in b}:
        raise ValueError("paired trials must share budget and n_init (spec 2.6 test 6)")
    return a, b


def snap_zeros(differences: np.ndarray) -> np.ndarray:
    """Differences with |d| < ZERO_TOLERANCE become exactly zero (spec 2.7)."""
    return np.where(np.abs(differences) < ZERO_TOLERANCE, 0.0, differences)


def _wilcoxon_p(differences: np.ndarray, zero_method: str) -> float:
    if not differences.any():
        return 1.0  # every pair ties: p = 1, reported with its zero count (spec 2.7)
    return float(wilcoxon(differences, zero_method=zero_method).pvalue)


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    stepped = np.maximum.accumulate((m - np.arange(m)) * p_values[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


def paired_comparisons(
    by_strategy: ByStrategy, statistic: Statistic = AUC, *, seed: int, n_resamples: int = N_RESAMPLES,
) -> list[PairedResult]:
    """Wilcoxon signed-rank on every strategy pair, one Holm family (spec 2.7)."""
    rows = []
    for name_a, name_b in combinations(by_strategy, 2):
        a, b = _paired(by_strategy[name_a], by_strategy[name_b])
        differences = snap_zeros(np.array([statistic.per_trial(x) - statistic.per_trial(y) for x, y in zip(a, b)]))
        rows.append(dict(
            statistic=statistic.name, role=statistic.role, strategy_a=name_a, strategy_b=name_b,
            n_pairs=len(a), n_zero=int(np.sum(differences == 0)), median_difference=float(np.median(differences)),
            median_difference_interval=bootstrap_median(differences, seed=seed, unit="trials",
                                                        n_resamples=n_resamples),
            p_pratt=_wilcoxon_p(differences, "pratt"), p_drop_zeros=_wilcoxon_p(differences, "wilcox")))
    pratt_holm = holm(np.array([r["p_pratt"] for r in rows]))
    drop_holm = holm(np.array([r["p_drop_zeros"] for r in rows]))
    return [
        PairedResult(**r, p_pratt_holm=float(ph), p_drop_zeros_holm=float(dh),
                     tests_disagree=bool((ph < ALPHA) != (dh < ALPHA)))
        for r, ph, dh in zip(rows, pratt_holm, drop_holm)
    ]


def mcnemar_comparisons(
    by_strategy: ByStrategy, target: float, *, seed: int, n_resamples: int = N_RESAMPLES,
) -> list[McNemarResult]:
    """Exact McNemar on every strategy pair: did this seed reach the target? One Holm family."""
    rows = []
    for name_a, name_b in combinations(by_strategy, 2):
        a, b = _paired(by_strategy[name_a], by_strategy[name_b])
        reached_a = np.array([experiments_to_target(t, target) is not None for t in a], dtype=np.float64)
        reached_b = np.array([experiments_to_target(t, target) is not None for t in b], dtype=np.float64)
        only_a, only_b = int(np.sum(reached_a > reached_b)), int(np.sum(reached_b > reached_a))
        discordant = only_a + only_b
        rows.append(dict(
            statistic=f"reached {target:.2f} C within the budget", role="secondary", target=target,
            strategy_a=name_a, strategy_b=name_b, n_pairs=len(a), n_only_a=only_a, n_only_b=only_b,
            difference_in_fraction=float((reached_a - reached_b).mean()),
            difference_interval=bootstrap_mean(reached_a - reached_b, seed=seed, unit="trials",
                                               n_resamples=n_resamples),
            p_exact=float(binomtest(only_a, discordant, 0.5).pvalue) if discordant else 1.0))
    adjusted = holm(np.array([r["p_exact"] for r in rows]))
    return [McNemarResult(**r, p_exact_holm=float(p)) for r, p in zip(rows, adjusted)]
