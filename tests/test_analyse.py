"""Tests for src/analyse.py: outcomes and paired tests over trajectories (spec 2.7).

Trajectories here are built by hand, so every expected value is worked out
in a comment before its assertion.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src import analyse
from src.analyse import (
    N_RESAMPLES,
    T50_FLOOR,
    area_under_curve,
    best_so_far_filled,
    bootstrap_indices,
    bootstrap_mean_band,
    experiments_to_target,
    fallback_summary,
    holm,
    paired_comparisons,
    primary_curve,
    target_summary,
)
from src.dataset import T50_MIN, TARGET_PAPER, TARGET_SOFT
from src.models import Fallback
from src.simulate import Trajectory

NAN = float("nan")


def make_trajectory(t50: list[float], *, seed: int = 0, strategy: str = "s",
                    fallback: list[Fallback | None] | None = None, n_init: int = 1) -> Trajectory:
    """A hand-made trajectory; nan in t50 means that round's pick was inactive."""
    t50 = np.array(t50, dtype=float)
    budget = len(t50)
    active = ~np.isnan(t50)
    return Trajectory(
        strategy=strategy, seed=seed, budget=budget, n_init=n_init,
        chosen=np.arange(budget) + 100 * seed, active=active, t50=t50,
        best_t50=np.fmax.accumulate(t50), is_initial=np.arange(budget) < n_init,
        fallback=tuple(fallback) if fallback else (None,) * budget,
        fits=(), median_sigma=np.full(budget, NAN),
    )


# --- fixed constants ----------------------------------------------------------

def test_targets_and_floor_are_the_fixed_constants() -> None:
    assert analyse.TARGETS == {"paper": TARGET_PAPER, "soft": TARGET_SOFT}
    assert TARGET_PAPER == 61.88 and TARGET_SOFT == 58.80
    assert T50_FLOOR == T50_MIN == 39.2
    assert N_RESAMPLES == 10_000


# --- bootstrap ----------------------------------------------------------------

def test_bootstrap_band_is_reproducible_from_a_seed() -> None:
    values = np.random.default_rng(5).normal(50, 3, size=(40, 6))
    first = bootstrap_mean_band(values, seed=17)
    second = bootstrap_mean_band(values, seed=17)
    other = bootstrap_mean_band(values, seed=18)
    for a, b in zip(first, second):
        assert np.array_equal(a, b)
    assert not np.array_equal(first.low, other.low)


def test_bootstrap_indices_shape_and_range() -> None:
    idx = bootstrap_indices(7, seed=1, n_resamples=50)
    assert idx.shape == (50, 7)
    assert idx.min() >= 0 and idx.max() <= 6


def test_band_equals_direct_resampling_with_the_same_index_matrix() -> None:
    """The fast counts-matrix route gives the same resampled means as indexing."""
    values = np.random.default_rng(6).normal(size=(25, 4))
    band = bootstrap_mean_band(values, seed=3, n_resamples=500)
    idx = bootstrap_indices(25, seed=3, n_resamples=500)
    direct = values[idx].mean(axis=1)  # (500, 4)
    assert np.allclose(band.low, np.percentile(direct, 2.5, axis=0))
    assert np.allclose(band.high, np.percentile(direct, 97.5, axis=0))
    assert np.allclose(band.mean, values.mean(axis=0))


def test_band_brackets_the_mean() -> None:
    values = np.random.default_rng(7).normal(size=(30, 5))
    band = bootstrap_mean_band(values, seed=0, n_resamples=1000)
    assert np.all(band.low <= band.mean) and np.all(band.mean <= band.high)


# --- primary outcome ----------------------------------------------------------

def test_best_so_far_counts_not_yet_found_as_t50_floor() -> None:
    # picks: inactive, 45, inactive, 50 -> best so far: floor, 45, 45, 50
    trajectory = make_trajectory([NAN, 45.0, NAN, 50.0])
    assert np.array_equal(best_so_far_filled(trajectory), [39.2, 45.0, 45.0, 50.0])


def test_primary_curve_averages_over_all_trials() -> None:
    # trial A best: 39.2, 45, 45; trial B best: 50, 50, 60 -> mean 44.6, 47.5, 52.5
    trajectories = [make_trajectory([NAN, 45.0, NAN], seed=0), make_trajectory([50.0, NAN, 60.0], seed=1)]
    band = primary_curve(trajectories, seed=0)
    assert np.allclose(band.mean, [44.6, 47.5, 52.5])


# --- secondary outcome: experiments to target ----------------------------------

def test_experiments_to_target_counts_every_measurement() -> None:
    # 58.8 first reached at the 3rd measurement (the initial draw is the 1st)
    assert experiments_to_target(make_trajectory([NAN, 55.0, 58.8, 62.0]), TARGET_SOFT) == 3
    # >= : exactly 61.88 counts
    assert experiments_to_target(make_trajectory([61.88]), TARGET_PAPER) == 1
    assert experiments_to_target(make_trajectory([NAN, 61.87]), TARGET_PAPER) is None


def test_non_reaching_trial_is_in_the_fraction_and_not_in_the_median() -> None:
    trajectories = [
        make_trajectory([NAN, 59.0, NAN, NAN], seed=0),  # reaches 58.8 at experiment 2
        make_trajectory([NAN, NAN, NAN, 60.0], seed=1),  # reaches it at experiment 4
        make_trajectory([50.0, NAN, 55.0, NAN], seed=2),  # never reaches it
    ]
    summary = target_summary(trajectories, TARGET_SOFT)
    # counted in the fraction: 2 of 3 trials, not 2 of 2
    assert summary.n_trials == 3
    assert summary.n_reached == 2
    assert summary.fraction_reached == pytest.approx(2 / 3)
    # excluded from the median: median of (2, 4) = 3, not median of (2, 4, budget)
    assert summary.median_experiments == 3.0


def test_no_trial_reaching_gives_nan_median_not_an_error() -> None:
    summary = target_summary([make_trajectory([50.0, NAN])], TARGET_PAPER)
    assert summary.fraction_reached == 0.0
    assert np.isnan(summary.median_experiments)


# --- paired comparison ----------------------------------------------------------

def test_area_under_curve_is_mean_best_so_far_with_floor() -> None:
    # best so far: 39.2, 45, 45, 50 -> mean 44.8
    assert area_under_curve(make_trajectory([NAN, 45.0, NAN, 50.0])) == pytest.approx(44.8)


def test_holm_by_hand() -> None:
    # sorted p: 0.01, 0.02, 0.04 -> times 3, 2, 1 -> 0.03, 0.04, 0.04 (monotone)
    assert np.allclose(holm(np.array([0.04, 0.01, 0.02])), [0.04, 0.03, 0.04])
    # capped at 1
    assert np.allclose(holm(np.array([0.6, 0.5])), [1.0, 1.0])


def _three_strategies() -> dict[str, list[Trajectory]]:
    """AUC encodes the seed, so the pairing can be checked: a = s, b = s+1, c = a."""
    def flat(level: float, seed: int, strategy: str) -> Trajectory:
        return make_trajectory([level] * 4, seed=seed, strategy=strategy)

    seeds = [0, 1, 2, 3, 4, 5]
    by_strategy = {
        "a": [flat(40.0 + s, s, "a") for s in seeds],
        "b": [flat(41.0 + s, s, "b") for s in reversed(seeds)],  # deliberately out of order
        "c": [flat(40.0 + s, s, "c") for s in seeds],
    }
    return by_strategy


def test_wilcoxon_receives_pairs_matched_by_seed(monkeypatch) -> None:
    calls = []

    def spy(x, y, zero_method):
        calls.append((np.asarray(x), np.asarray(y), zero_method))
        return SimpleNamespace(pvalue=0.5)

    monkeypatch.setattr(analyse, "wilcoxon", spy)
    paired_comparisons(_three_strategies(), seed=0, n_resamples=100)
    a_vs_b = [(x, y) for x, y, _ in calls if np.allclose(y - x, 1.0)]
    # a vs b once with Pratt and once with drop-zeros; x is a, y is b, row i is the same seed
    assert len(a_vs_b) == 2
    for x, y in a_vs_b:
        assert np.allclose(x, 40.0 + np.arange(6))
        assert np.allclose(y, 41.0 + np.arange(6))
    assert sorted({method for _, _, method in calls}) == ["pratt", "wilcox"]


def test_paired_result_fields_by_hand() -> None:
    results = {(r.strategy_a, r.strategy_b): r for r in paired_comparisons(_three_strategies(), seed=0)}
    assert list(results) == [("a", "b"), ("a", "c"), ("b", "c")]
    a_b = results[("a", "b")]
    # every difference a - b is exactly -1
    assert a_b.n_pairs == 6 and a_b.n_zero == 0
    assert a_b.median_difference == -1.0 and a_b.ci_low == -1.0 and a_b.ci_high == -1.0
    a_c = results[("a", "c")]
    # identical on every seed: six zeros, p = 1 under both rules, nothing to disagree on
    assert a_c.n_zero == 6 and a_c.median_difference == 0.0
    assert a_c.p_pratt == 1.0 and a_c.p_drop_zeros == 1.0 and not a_c.tests_disagree


def test_holm_adjusts_each_family_and_disagreement_is_flagged(monkeypatch) -> None:
    def fake(x, y, zero_method):
        # drop-zeros finds every pair "significant", Pratt finds none
        return SimpleNamespace(pvalue=0.001 if zero_method == "wilcox" else 0.3)

    monkeypatch.setattr(analyse, "wilcoxon", fake)
    for result in paired_comparisons(_three_strategies(), seed=0, n_resamples=100):
        if result.n_zero == result.n_pairs:
            continue  # all-zero pairs never reach scipy
        # three tests per family: Holm multiplies the smallest p by 3
        assert result.p_drop_zeros_holm == pytest.approx(0.003)
        assert result.p_pratt_holm == pytest.approx(0.9)
        assert result.tests_disagree


def test_unpaired_seed_sets_are_rejected() -> None:
    by_strategy = _three_strategies()
    by_strategy["b"] = by_strategy["b"][1:]
    with pytest.raises(ValueError, match="seed"):
        paired_comparisons(by_strategy, seed=0)


# --- fallback statistics --------------------------------------------------------

def test_fallback_summary_by_hand() -> None:
    no, empty = Fallback.NO_ACTIVE_YET, Fallback.EMPTY_POSITIVE_SET
    trajectories = [
        # 0-based first active at index 2; NO_ACTIVE_YET in rounds 1 and 2 (round 0 is the draw)
        make_trajectory([NAN, NAN, 50.0, 51.0], seed=0, fallback=[None, no, no, empty]),
        make_trajectory([50.0, 51.0, 52.0, 53.0], seed=1),
    ]
    summary = fallback_summary(trajectories)
    assert summary["n_trials"] == 2
    assert summary["rounds_to_first_active_mean"] == 1.0  # (2 + 0) / 2
    assert summary["rounds_to_first_active_median"] == 1.0
    assert summary["rounds_to_first_active_max"] == 2
    assert summary["n_trials_never_active"] == 0
    assert summary["NO_ACTIVE_YET_rounds_per_trial"] == 1.0  # 2 rounds over 2 trials
    assert summary["NO_ACTIVE_YET_fraction_of_trials"] == 0.5
    assert summary["EMPTY_POSITIVE_SET_rounds_per_trial"] == 0.5
    assert summary["ALL_ACTIVE_rounds_per_trial"] == 0.0


def test_four_strategies_give_exactly_the_six_pairs() -> None:
    """Spec 2.7: all 6 pairs are tested, none skipped and none repeated."""
    by_strategy = {name: [make_trajectory([40.0 + s + k] * 4, seed=s, strategy=name) for s in range(6)]
                   for k, name in enumerate(["random", "ucb", "ucb_positive", "expected_ucb"])}
    pairs = [(r.strategy_a, r.strategy_b) for r in paired_comparisons(by_strategy, seed=0, n_resamples=100)]
    assert pairs == [
        ("random", "ucb"), ("random", "ucb_positive"), ("random", "expected_ucb"),
        ("ucb", "ucb_positive"), ("ucb", "expected_ucb"), ("ucb_positive", "expected_ucb"),
    ]
