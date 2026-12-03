"""Tests for src/analyse.py: outcomes and paired tests over trajectories (spec 2.7).

Trajectories here are built by hand, so every expected value is worked out
in a comment before its assertion.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src import analyse
from src.analyse import (
    AUC,
    FINAL_BEST,
    T50_FLOOR,
    TOO_FEW,
    area_under_curve,
    best_so_far_filled,
    experiments_to_target,
    final_best_t50,
    holm,
    mcnemar_comparisons,
    paired_comparisons,
    primary_curve,
    reference_curve,
    snap_zeros,
    strategy_means,
    target_summary,
)
from src.dataset import T50_MIN, TARGET_PAPER, TARGET_SOFT
from src.intervals import wilson_interval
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
    assert analyse.ALPHA == 0.05


# --- primary outcome ----------------------------------------------------------

def test_best_so_far_counts_not_yet_found_as_t50_floor() -> None:
    # picks: inactive, 45, inactive, 50 -> best so far: floor, 45, 45, 50
    trajectory = make_trajectory([NAN, 45.0, NAN, 50.0])
    assert np.array_equal(best_so_far_filled(trajectory), [39.2, 45.0, 45.0, 50.0])


def test_primary_curve_averages_over_all_trials() -> None:
    # trial A best: 39.2, 45, 45; trial B best: 50, 50, 60 -> mean 44.6, 47.5, 52.5
    trajectories = [make_trajectory([NAN, 45.0, NAN], seed=0), make_trajectory([50.0, NAN, 60.0], seed=1)]
    band = primary_curve(trajectories, seed=0)
    assert np.allclose(band.estimate, [44.6, 47.5, 52.5])
    assert band.label == "bootstrap over trials"


def test_primary_curve_is_reproducible_from_its_seed() -> None:
    trajectories = [make_trajectory([40.0 + s, 45.0 + s % 3], seed=s) for s in range(12)]
    first, second, other = (primary_curve(trajectories, seed=s, n_resamples=200) for s in (17, 17, 18))
    assert np.array_equal(first.lo, second.lo) and np.array_equal(first.hi, second.hi)
    assert not np.array_equal(first.lo, other.lo)


def test_reference_curve_averages_only_trials_that_found_an_active() -> None:
    # trial A: -, 45, 45; trial B: 50, 50, 60; trial C: -, -, - (never)
    trajectories = [make_trajectory([NAN, 45.0, NAN], seed=0), make_trajectory([50.0, NAN, 60.0], seed=1),
                    make_trajectory([NAN, NAN, NAN], seed=2)]
    band, n = reference_curve(trajectories, seed=0)
    assert n.tolist() == [1, 2, 2]  # contributing trials per experiment
    assert np.allclose(band.estimate, [50.0, 47.5, 52.5])  # never the 39.2 floor
    assert band.label == "bootstrap over trials"


def test_reference_curve_is_nan_before_any_trial_found_an_active() -> None:
    band, n = reference_curve([make_trajectory([NAN, 45.0])], seed=0, n_resamples=20)
    assert n.tolist() == [0, 1] and np.isnan(band.estimate[0]) and band.estimate[1] == 45.0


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
    summary = target_summary(trajectories, TARGET_SOFT, seed=0)
    # counted in the fraction: 2 of 3 trials, not 2 of 2
    assert summary.n_trials == 3
    assert summary.n_reached == 2
    assert summary.fraction_reached == pytest.approx(2 / 3)
    # excluded from the median: median of (2, 4) = 3, not median of (2, 4, budget)
    assert summary.median_experiments == 3.0
    assert summary.role == "secondary" and "58.80" in summary.statistic
    assert summary.fraction_interval.label == "Wilson over trials"


@pytest.mark.parametrize(("n_reached", "has_interval"), [(19, False), (20, True)])
def test_median_has_an_interval_only_from_twenty_reachers(n_reached: int, has_interval: bool) -> None:
    trajectories = [make_trajectory([NAN] * (s % 5) + [60.0] + [NAN] * 5, seed=s) for s in range(n_reached)]
    trajectories += [make_trajectory([50.0] * 6, seed=100 + s) for s in range(7)]  # never reach it
    summary = target_summary(trajectories, TARGET_SOFT, seed=0)
    assert summary.n_reached == n_reached and summary.n_trials == n_reached + 7
    assert not np.isnan(summary.median_experiments), "the median itself is always reported"
    if has_interval:
        assert summary.median_interval.label == "bootstrap over trials" and summary.median_note == ""
    else:
        assert summary.median_interval is None and summary.median_note == TOO_FEW
        assert "n_reached < 20" in TOO_FEW


def test_no_trial_reaching_gives_nan_median_not_an_error() -> None:
    summary = target_summary([make_trajectory([50.0, NAN])], TARGET_PAPER, seed=0)
    assert summary.fraction_reached == 0.0
    assert np.isnan(summary.median_experiments)


# --- paired comparison ----------------------------------------------------------

def test_area_under_curve_is_mean_best_so_far_with_floor() -> None:
    # best so far: 39.2, 45, 45, 50 -> mean 44.8
    assert area_under_curve(make_trajectory([NAN, 45.0, NAN, 50.0])) == pytest.approx(44.8)


def test_auc_is_the_only_primary_statistic() -> None:
    assert AUC.role == "primary" and AUC.per_trial is area_under_curve
    assert FINAL_BEST.role == "secondary" and FINAL_BEST.per_trial is final_best_t50


def test_final_best_is_the_last_best_so_far_with_floor() -> None:
    assert final_best_t50(make_trajectory([NAN, 45.0, 50.0, NAN])) == 50.0
    assert final_best_t50(make_trajectory([NAN, NAN])) == 39.2


def test_strategy_means_by_hand() -> None:
    by_strategy = {"a": [make_trajectory([40.0, 50.0], seed=0), make_trajectory([NAN, 60.0], seed=1)]}
    (auc,) = strategy_means(by_strategy, AUC, seed=0)
    (final,) = strategy_means(by_strategy, FINAL_BEST, seed=0)
    assert auc.mean == pytest.approx((45.0 + 49.6) / 2) and auc.role == "primary" and auc.n_trials == 2
    assert final.mean == 55.0 and final.role == "secondary"
    assert auc.mean_interval.label == "bootstrap over trials"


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


def test_wilcoxon_receives_differences_matched_by_seed(monkeypatch) -> None:
    calls = []

    def spy(differences, zero_method):
        calls.append((np.asarray(differences), zero_method))
        return SimpleNamespace(pvalue=0.5)

    monkeypatch.setattr(analyse, "wilcoxon", spy)
    by_strategy = _three_strategies()
    # seed-dependent gaps: b - a = s, so a wrong pairing would change the sequence
    by_strategy["b"] = [make_trajectory([40.0 + 2 * s] * 4, seed=s) for s in reversed(range(6))]
    paired_comparisons(by_strategy, seed=0, n_resamples=100)
    # a vs b once with Pratt and once with drop-zeros; a - b, row i is seed i
    a_vs_b = [d for d, _ in calls[:2]]
    for differences in a_vs_b:
        assert np.allclose(differences, -np.arange(6.0))
    assert [method for _, method in calls[:2]] == ["pratt", "wilcox"]


def test_primary_p_is_pratt_and_the_other_is_drop_zeros(monkeypatch) -> None:
    monkeypatch.setattr(analyse, "wilcoxon", lambda d, zero_method: SimpleNamespace(
        pvalue=0.2 if zero_method == "pratt" else 0.1))
    result = paired_comparisons(_three_strategies(), seed=0, n_resamples=50)[0]
    assert (result.p_pratt, result.p_drop_zeros) == (0.2, 0.1)


def test_paired_result_fields_by_hand() -> None:
    results = {(r.strategy_a, r.strategy_b): r for r in paired_comparisons(_three_strategies(), seed=0)}
    assert list(results) == [("a", "b"), ("a", "c"), ("b", "c")]
    a_b = results[("a", "b")]
    # every difference a - b is exactly -1
    assert a_b.n_pairs == 6 and a_b.n_zero == 0
    interval = a_b.median_difference_interval
    assert a_b.median_difference == -1.0 and interval.lo == -1.0 and interval.hi == -1.0
    assert interval.label == "bootstrap over trials"
    assert a_b.statistic == AUC.name and a_b.role == "primary"
    a_c = results[("a", "c")]
    # identical on every seed: six zeros, p = 1 under both rules, nothing to disagree on
    assert a_c.n_zero == 6 and a_c.median_difference == 0.0
    assert a_c.p_pratt == 1.0 and a_c.p_drop_zeros == 1.0 and not a_c.tests_disagree


def test_holm_adjusts_each_family_and_disagreement_is_flagged(monkeypatch) -> None:
    def fake(differences, zero_method):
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


# --- zero tolerance (spec 2.7) ----------------------------------------------------

def test_zero_tolerance_snaps_below_1e_9_only() -> None:
    assert analyse.ZERO_TOLERANCE == 1e-9
    snapped = snap_zeros(np.array([9.9e-10, -9.9e-10, 1.1e-9, -1.1e-9, 0.1]))
    assert snapped.tolist() == [0.0, 0.0, 1.1e-9, -1.1e-9, 0.1]


def test_equal_aucs_that_differ_in_the_last_bits_count_as_ties() -> None:
    """The same values summed in another order: equal AUC, different float."""
    one, two = [40.1, 40.2, 40.3], [40.0, 40.3, 40.3]  # both best-so-far curves sum to 120.6
    a, b = make_trajectory(one, seed=0), make_trajectory(two, seed=0)
    assert area_under_curve(a) != area_under_curve(b), "the example must differ in the last bits"
    (result,) = paired_comparisons({"a": [a], "b": [b]}, seed=0, n_resamples=20)
    assert result.n_zero == 1 and result.median_difference == 0.0 and result.p_pratt == 1.0


# --- secondary statistics -----------------------------------------------------------

def test_final_best_is_its_own_labelled_secondary_family() -> None:
    by_strategy = _three_strategies()
    results = paired_comparisons(by_strategy, FINAL_BEST, seed=0, n_resamples=100)
    assert {r.statistic for r in results} == {FINAL_BEST.name} and {r.role for r in results} == {"secondary"}
    tie = next(r for r in results if (r.strategy_a, r.strategy_b) == ("a", "c"))
    assert tie.n_zero == tie.n_pairs == 6 and tie.p_pratt == 1.0  # ties on every seed: p = 1


def _reach(pattern: str, strategy: str) -> list[Trajectory]:
    """One trial per character: 'x' reaches 58.8, '.' does not."""
    return [make_trajectory([60.0 if c == "x" else 50.0], seed=s, strategy=strategy) for s, c in enumerate(pattern)]


def test_mcnemar_by_hand() -> None:
    by_strategy = {"a": _reach("xxxxxx..", "a"), "b": _reach("x.....x.", "b")}
    (result,) = mcnemar_comparisons(by_strategy, TARGET_SOFT, seed=0)
    # a only: seeds 1-5 (5 discordant); b only: seed 6 (1 discordant)
    assert (result.n_only_a, result.n_only_b, result.n_pairs) == (5, 1, 8)
    # two-sided exact binomial, 5 of 6 at 1/2: 2 * (6 + 1) / 64
    assert result.p_exact == pytest.approx(14 / 64)
    assert result.difference_in_fraction == pytest.approx(6 / 8 - 2 / 8)
    assert result.difference_interval.label == "bootstrap over trials"
    assert result.role == "secondary" and "58.80" in result.statistic


def test_mcnemar_without_discordant_pairs_is_p_one() -> None:
    by_strategy = {"a": _reach("xx.", "a"), "b": _reach("xx.", "b")}
    (result,) = mcnemar_comparisons(by_strategy, TARGET_SOFT, seed=0)
    assert result.p_exact == 1.0 and (result.n_only_a, result.n_only_b) == (0, 0)
    assert result.difference_in_fraction == 0.0


def test_mcnemar_pairs_by_seed_not_by_order() -> None:
    by_strategy = {"a": _reach("xx..", "a"), "b": list(reversed(_reach("xx..", "b")))}
    (result,) = mcnemar_comparisons(by_strategy, TARGET_SOFT, seed=0)
    assert (result.n_only_a, result.n_only_b) == (0, 0)


def test_mcnemar_holm_family_is_the_six_pairs_of_one_target() -> None:
    patterns = {"p": "x" * 10, "q": "." * 10, "r": "." * 10, "s": "." * 10}
    results = mcnemar_comparisons({k: _reach(v, k) for k, v in patterns.items()}, TARGET_SOFT, seed=0)
    assert len(results) == 6
    smallest = min(r.p_exact for r in results)
    assert smallest == pytest.approx(2 / 1024)
    first = next(r for r in results if r.p_exact == smallest)
    assert first.p_exact_holm == pytest.approx(6 * smallest)  # six tests, not twelve or three


def test_unpaired_seed_sets_are_rejected() -> None:
    by_strategy = _three_strategies()
    by_strategy["b"] = by_strategy["b"][1:]
    with pytest.raises(ValueError, match="seed"):
        paired_comparisons(by_strategy, seed=0)


def test_four_strategies_give_exactly_the_six_pairs() -> None:
    """Spec 2.7: all 6 pairs are tested, none skipped and none repeated."""
    by_strategy = {name: [make_trajectory([40.0 + s + k] * 4, seed=s, strategy=name) for s in range(6)]
                   for k, name in enumerate(["random", "ucb", "ucb_positive", "expected_ucb"])}
    pairs = [(r.strategy_a, r.strategy_b) for r in paired_comparisons(by_strategy, seed=0, n_resamples=100)]
    assert pairs == [
        ("random", "ucb"), ("random", "ucb_positive"), ("random", "expected_ucb"),
        ("ucb", "ucb_positive"), ("ucb", "expected_ucb"), ("ucb_positive", "expected_ucb"),
    ]


# --- Fig 2: fraction of trials that have reached a target, per experiment ---

def test_fraction_reached_counts_a_trial_from_the_experiment_it_reaches_the_target() -> None:
    nan = np.nan
    best = np.array([[nan, 50.0, 60.0, 62.0],   # reaches 61.88 at experiment 4
                     [nan, nan, nan, nan],       # never finds an active: never reaches
                     [62.0, 62.0, 62.0, 62.0]])  # reaches at experiment 1
    band = analyse.fraction_reached_by_experiment(best, TARGET_PAPER)
    assert np.allclose(band.estimate, [1 / 3, 1 / 3, 1 / 3, 2 / 3])
    assert band.label == "Wilson over trials"
    expected = wilson_interval(2, 3, unit="trials")
    assert (band.lo[3], band.hi[3]) == (expected.lo, expected.hi)


def test_fraction_reached_compares_with_greater_or_equal() -> None:
    band = analyse.fraction_reached_by_experiment(np.array([[TARGET_SOFT], [TARGET_SOFT - 1e-9]]), TARGET_SOFT)
    assert band.estimate[0] == 0.5
