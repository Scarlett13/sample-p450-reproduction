"""Outcomes and paired tests over simulated trajectories (spec 2.5, 2.7).

Fixed choices (spec 2.7, and decided with the user where the spec is silent):
- Primary outcome: best active T50 so far vs number of experiments, as the
  mean over trials with a percentile bootstrap 95% band, B = 10,000. Before a
  trial's first active, its best-so-far counts as T50_FLOOR = 39.2 C, the
  lowest measured T50, so every trial contributes at every experiment.
- Secondary outcome: experiments needed to reach each fixed target (>=).
  Counted from 1, the initial draw included (the budget counts every
  measurement, spec 2.5). Reported as the fraction of trials that reached it
  and the median among those that did; a trial that never reached it stays
  in the fraction's denominator and is left out of the median.
- Paired comparison: per seed, the area under the best-so-far curve (its
  mean over the budget, floor as above). Wilcoxon signed-rank on all six
  strategy pairs, paired by seed, zero_method="pratt"; Holm-adjusted p next
  to the raw p. Zeros mean two strategies behaved identically on that seed,
  which is evidence for the null, so Pratt keeps them; the drop-zeros p
  (zero_method="wilcox") is reported only as a sensitivity check, with a
  flag where the two disagree at ALPHA. Effect size: the median paired
  difference with its percentile bootstrap 95% CI over seeds.
Bootstrap resampling uses one numpy index matrix per call, never a Python
loop over resamples, and every seed is passed in.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.stats import wilcoxon

from src.dataset import T50_MIN, TARGET_PAPER, TARGET_SOFT
from src.models import Fallback
from src.simulate import Trajectory

N_RESAMPLES = 10_000
CI_LEVEL = 0.95
ALPHA = 0.05  # only for flagging where Pratt and drop-zeros disagree
T50_FLOOR = T50_MIN  # best-so-far before the first active (decided with the user)
TARGETS = {"paper": TARGET_PAPER, "soft": TARGET_SOFT}


class Band(NamedTuple):
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray


# --- bootstrap ----------------------------------------------------------------

def bootstrap_indices(n: int, *, seed: int, n_resamples: int = N_RESAMPLES) -> np.ndarray:
    """(n_resamples, n) matrix of row indices drawn with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def _percentiles(resampled: np.ndarray, level: float = CI_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    tail = 100 * (1 - level) / 2
    return np.percentile(resampled, tail, axis=0), np.percentile(resampled, 100 - tail, axis=0)


def bootstrap_mean_band(values: np.ndarray, *, seed: int, n_resamples: int = N_RESAMPLES) -> Band:
    """Mean over rows of values (trials x points), with a percentile band.

    The index matrix is turned into per-resample row counts, so all resampled
    means come from one matrix product instead of a (B, n, points) gather.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    idx = bootstrap_indices(n, seed=seed, n_resamples=n_resamples)
    counts = np.zeros((n_resamples, n))
    np.add.at(counts, (np.arange(n_resamples)[:, None], idx), 1.0)
    low, high = _percentiles(counts @ values / n)
    return Band(values.mean(axis=0), low, high)


def bootstrap_median_ci(values: np.ndarray, *, seed: int, n_resamples: int = N_RESAMPLES) -> tuple[float, float]:
    """Percentile bootstrap CI of the median of a 1-D array."""
    values = np.asarray(values, dtype=np.float64)
    resampled = np.median(values[bootstrap_indices(len(values), seed=seed, n_resamples=n_resamples)], axis=1)
    low, high = _percentiles(resampled)
    return float(low), float(high)


# --- primary outcome ----------------------------------------------------------

def best_so_far_filled(trajectory: Trajectory) -> np.ndarray:
    """Best active T50 after each experiment; T50_FLOOR before the first active."""
    return np.where(np.isnan(trajectory.best_t50), T50_FLOOR, trajectory.best_t50)


def primary_curve(trajectories: Sequence[Trajectory], *, seed: int, n_resamples: int = N_RESAMPLES) -> Band:
    """Spec 2.7 primary outcome for one strategy: mean best-so-far and its band.

    Pass the same seed for every strategy: trials are paired by seed, so the
    strategies then share one resampling of trials.
    """
    curves = np.vstack([best_so_far_filled(t) for t in _sorted_by_seed(trajectories)])
    return bootstrap_mean_band(curves, seed=seed, n_resamples=n_resamples)


# --- secondary outcome --------------------------------------------------------

@dataclass(frozen=True)
class TargetSummary:
    target: float
    n_trials: int
    n_reached: int
    fraction_reached: float
    median_experiments: float  # among trials that reached it; nan if none did


def experiments_to_target(trajectory: Trajectory, target: float) -> int | None:
    """Experiments (from 1, initial draw included) until a T50 >= target; None if never."""
    reached = np.flatnonzero(trajectory.active & (np.nan_to_num(trajectory.t50, nan=-np.inf) >= target))
    return int(reached[0]) + 1 if len(reached) else None


def target_summary(trajectories: Sequence[Trajectory], target: float) -> TargetSummary:
    """Fraction of trials reaching target, and the median experiments among them."""
    counts = [experiments_to_target(t, target) for t in trajectories]
    reached = [c for c in counts if c is not None]
    return TargetSummary(
        target=target, n_trials=len(counts), n_reached=len(reached),
        fraction_reached=len(reached) / len(counts),
        median_experiments=float(np.median(reached)) if reached else float("nan"),
    )


# --- paired comparison --------------------------------------------------------

@dataclass(frozen=True)
class PairedResult:
    strategy_a: str
    strategy_b: str
    n_pairs: int
    n_zero: int  # seeds where a and b scored exactly the same
    median_difference: float  # median of (a - b) over seeds
    ci_low: float
    ci_high: float
    p_pratt: float
    p_pratt_holm: float
    p_drop_zeros: float  # sensitivity check only
    p_drop_zeros_holm: float
    tests_disagree: bool  # significant at ALPHA (Holm) under one rule but not the other


def area_under_curve(trajectory: Trajectory) -> float:
    """Per-trial statistic for the paired test: mean best-so-far over the budget."""
    return float(best_so_far_filled(trajectory).mean())


def _sorted_by_seed(trajectories: Sequence[Trajectory]) -> list[Trajectory]:
    return sorted(trajectories, key=lambda t: t.seed)


def _paired_scores(a: Sequence[Trajectory], b: Sequence[Trajectory]) -> tuple[np.ndarray, np.ndarray]:
    """AUC of a and of b, row i being the same seed in both."""
    a, b = _sorted_by_seed(a), _sorted_by_seed(b)
    if [t.seed for t in a] != [t.seed for t in b] or len({t.seed for t in a}) != len(a):
        raise ValueError("strategies must cover the same seeds, each once, to be paired")
    if {(t.budget, t.n_init) for t in a} != {(t.budget, t.n_init) for t in b}:
        raise ValueError("paired trials must share budget and n_init (spec 2.6 test 6)")
    return np.array([area_under_curve(t) for t in a]), np.array([area_under_curve(t) for t in b])


def _wilcoxon_p(x: np.ndarray, y: np.ndarray, zero_method: str) -> float:
    if np.all(x == y):
        return 1.0  # no non-zero difference: scipy also returns 1.0, with a RuntimeWarning
    return float(wilcoxon(x, y, zero_method=zero_method).pvalue)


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
    by_strategy: dict[str, Sequence[Trajectory]], *, seed: int,
    n_resamples: int = N_RESAMPLES, alpha: float = ALPHA,
) -> list[PairedResult]:
    """Wilcoxon signed-rank on every strategy pair, paired by seed (spec 2.7)."""
    rows = []
    for name_a, name_b in combinations(by_strategy, 2):
        x, y = _paired_scores(by_strategy[name_a], by_strategy[name_b])
        difference = x - y
        ci_low, ci_high = bootstrap_median_ci(difference, seed=seed, n_resamples=n_resamples)
        rows.append(dict(strategy_a=name_a, strategy_b=name_b, n_pairs=len(x),
                         n_zero=int(np.sum(difference == 0)), median_difference=float(np.median(difference)),
                         ci_low=ci_low, ci_high=ci_high,
                         p_pratt=_wilcoxon_p(x, y, "pratt"), p_drop_zeros=_wilcoxon_p(x, y, "wilcox")))
    pratt_holm = holm(np.array([r["p_pratt"] for r in rows]))
    drop_holm = holm(np.array([r["p_drop_zeros"] for r in rows]))
    return [
        PairedResult(**r, p_pratt_holm=float(ph), p_drop_zeros_holm=float(dh),
                     tests_disagree=bool((ph < alpha) != (dh < alpha)))
        for r, ph, dh in zip(rows, pratt_holm, drop_holm)
    ]


# --- fallback statistics (spec 2.5) ---------------------------------------------

def fallback_summary(trajectories: Sequence[Trajectory]) -> dict[str, float]:
    """How often each fallback fired, and rounds before the first active."""
    first = [t.rounds_to_first_active() for t in trajectories]
    found = [f for f in first if f is not None]
    summary: dict[str, float] = {
        "n_trials": len(trajectories),
        "rounds_to_first_active_mean": float(np.mean(found)) if found else float("nan"),
        "rounds_to_first_active_median": float(np.median(found)) if found else float("nan"),
        "rounds_to_first_active_max": max(found) if found else float("nan"),
        "n_trials_never_active": len(first) - len(found),
    }
    for kind in Fallback:
        per_trial = np.array([t.fallback_counts()[kind] for t in trajectories])
        summary[f"{kind.name}_rounds_per_trial"] = float(per_trial.mean())
        summary[f"{kind.name}_fraction_of_trials"] = float(np.mean(per_trial > 0))
    return summary
