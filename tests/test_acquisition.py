"""Tests for src/acquisition.py, written from the spec 2.4 table.

Every expected index below was worked out by hand from the spec rules, with
the arithmetic in a comment, before the assertion:

    Random        x* ~ Uniform(C)
    UCB           u(x) = mu(x) + 2 sigma(x);  x* = argmax over C of u
    UCB-positive  C' = {x in C : p(x) >= 0.5}; if C' empty then C' = C;
                  x* = argmax over C' of u
    Expected UCB  u_min = min over C of u;  x* = argmax over C of (u - u_min) * p
"""

import numpy as np
import pytest
from scipy.stats import chisquare

from src.acquisition import (
    BETA,
    STRATEGIES,
    select_expected_ucb,
    select_random,
    select_ucb,
    select_ucb_positive,
)
from src.models import Fallback, FallbackLog

# Shared 5-candidate example.
#   index:    0     1     2     3     4
#   mu:      50    52    48    51    49
#   sigma:    1   0.5     3   1.2     2
#   u=mu+2s: 52    53    54  53.4    53
#   p:      0.9   0.6   0.3   0.5   0.8
MU = np.array([50.0, 52.0, 48.0, 51.0, 49.0])
SIGMA = np.array([1.0, 0.5, 3.0, 1.2, 2.0])
P = np.array([0.9, 0.6, 0.3, 0.5, 0.8])


def _select(strategy, mu, sigma, p, seed: int = 0, log: FallbackLog | None = None) -> int:
    rng = np.random.default_rng(seed)
    return strategy(mu, sigma, p, rng, log=log if log is not None else FallbackLog(), round_number=0)


# --- hand-built 5-candidate examples ----------------------------------------

def test_beta_is_two() -> None:
    assert BETA == 2.0


def test_ucb_five_candidates() -> None:
    # u = [52, 53, 54, 53.4, 53]; the maximum 54 is at index 2.
    # (argmax of mu alone would be index 1, so sigma matters.)
    assert _select(select_ucb, MU, SIGMA, P) == 2


def test_ucb_uses_beta_two_not_one_point_nine_six() -> None:
    # index 0: mu 50,   sigma 0 -> u = 50   (same for any beta)
    # index 1: mu 40.1, sigma 5 -> beta 2: 40.1 + 10 = 50.1 -> wins
    #                              beta 1.96: 40.1 + 9.8 = 49.9 -> would lose
    # Expected index 1.
    mu = np.array([50.0, 40.1])
    sigma = np.array([0.0, 5.0])
    assert _select(select_ucb, mu, sigma, np.array([0.5, 0.5])) == 1


def test_ucb_positive_five_candidates() -> None:
    # C' = {p >= 0.5} = {0, 1, 3, 4}; index 2 (p 0.3) is filtered out.
    # u over C' = [52, 53, 53.4, 53] -> maximum 53.4 at index 3.
    # Index 3 has p exactly 0.5, so this also checks the filter is >=, not >.
    assert _select(select_ucb_positive, MU, SIGMA, P) == 3


def test_expected_ucb_five_candidates() -> None:
    # u_min over C = 52 (index 0).
    # u - u_min = [0, 1, 2, 1.4, 1]
    # times p   = [0, 0.6, 0.6, 0.7, 0.8] -> maximum 0.8 at index 4.
    assert _select(select_expected_ucb, MU, SIGMA, P) == 4


def test_random_five_candidates_returns_valid_index() -> None:
    # Uniform over C: any of 0..4.
    assert _select(select_random, MU, SIGMA, P) in range(5)


# --- UCB-positive fallback --------------------------------------------------

def test_ucb_positive_empty_filter_falls_back_and_logs() -> None:
    # Every p < 0.5, so C' is empty and C' = C (the full set).
    # u over C = [52, 53, 54, 53.4, 53] -> index 2, the same as plain UCB.
    p_all_low = np.array([0.1, 0.2, 0.3, 0.4, 0.49])
    log = FallbackLog()
    rng = np.random.default_rng(0)
    chosen = select_ucb_positive(MU, SIGMA, p_all_low, rng, log=log, round_number=12)
    assert chosen == 2
    assert [(e.round_number, e.fallback) for e in log.events] == [(12, Fallback.EMPTY_POSITIVE_SET)]


def test_ucb_positive_does_not_log_when_filter_keeps_someone() -> None:
    log = FallbackLog()
    _select(select_ucb_positive, MU, SIGMA, P, log=log)
    assert log.events == []


@pytest.mark.parametrize("strategy", [select_random, select_ucb, select_expected_ucb])
def test_other_strategies_never_log(strategy) -> None:
    log = FallbackLog()
    _select(strategy, MU, SIGMA, np.array([0.1, 0.2, 0.3, 0.4, 0.49]), log=log)
    assert log.events == []


# --- expected UCB: the shift --------------------------------------------------

def test_expected_ucb_shift_changes_ranking_as_spec_says() -> None:
    # index 0 (A): mu 50, sigma 5   -> u 60,  p 0.5
    # index 1 (B): mu 51, sigma 0.5 -> u 52,  p 0.9
    # index 2 (C): mu 40, sigma 5   -> u 50,  p 0.1
    # Spec: shift by u_min over C = 50:
    #   A (60-50)*0.5 = 5,  B (52-50)*0.9 = 1.8,  C 0  -> index 0.
    # Without a shift (u*p): A 30, B 46.8 -> would pick index 1.
    # Shifting by min predicted mean (40) instead: A 20*0.5 = 10, B 12*0.9 = 10.8
    #   -> would also pick index 1. Only the spec's rule picks index 0.
    # (The minimum over the training set cannot enter: the function is given
    # candidates only.)
    mu = np.array([50.0, 51.0, 40.0])
    sigma = np.array([5.0, 0.5, 5.0])
    p = np.array([0.5, 0.9, 0.1])
    assert _select(select_expected_ucb, mu, sigma, p) == 0


def test_expected_ucb_and_ucb_positive_disagree() -> None:
    # index 0: mu 40, sigma 0  -> u 40, p 0.9
    # index 1: mu 50, sigma 0  -> u 50, p 0.9
    # index 2: mu 50, sigma 10 -> u 70, p 0.45
    # UCB-positive hard-filters: C' = {0, 1}; u = [40, 50] -> index 1.
    # Expected UCB soft-weights: u_min = 40; (u - 40) * p = [0, 9, 13.5] -> index 2.
    mu = np.array([40.0, 50.0, 50.0])
    sigma = np.array([0.0, 0.0, 10.0])
    p = np.array([0.9, 0.9, 0.45])
    assert _select(select_ucb_positive, mu, sigma, p) == 1
    assert _select(select_expected_ucb, mu, sigma, p) == 2


# --- ties ---------------------------------------------------------------------

# index 0 and 1 tie exactly: u = 50 + 2*1 = 52 for both; index 2 has u = 40.
# For every model-based strategy the choice must be 0 or 1, decided by the rng.
TIE_MU = np.array([50.0, 50.0, 40.0])
TIE_SIGMA = np.array([1.0, 1.0, 0.0])
TIE_P = np.array([0.8, 0.8, 0.8])


@pytest.mark.parametrize("strategy", [select_ucb, select_ucb_positive, select_expected_ucb])
def test_exact_tie_is_broken_by_rng(strategy) -> None:
    choices = {_select(strategy, TIE_MU, TIE_SIGMA, TIE_P, seed=seed) for seed in range(20)}
    # Different rngs give both tied candidates, never the non-tied index 2.
    assert choices == {0, 1}


@pytest.mark.parametrize("strategy", [select_ucb, select_ucb_positive, select_expected_ucb])
def test_exact_tie_same_rng_same_choice(strategy) -> None:
    for seed in range(20):
        first = _select(strategy, TIE_MU, TIE_SIGMA, TIE_P, seed=seed)
        second = _select(strategy, TIE_MU, TIE_SIGMA, TIE_P, seed=seed)
        assert first == second


# --- random -------------------------------------------------------------------

def test_random_is_uniform() -> None:
    # 10,000 draws over 5 candidates: about 2,000 each. Chi-square against
    # uniform with a fixed seed, so the test is deterministic.
    rng = np.random.default_rng(2026)
    log = FallbackLog()
    draws = [select_random(MU, SIGMA, P, rng, log=log, round_number=0) for _ in range(10_000)]
    counts = np.bincount(draws, minlength=5)
    assert np.all(counts > 0)
    assert chisquare(counts).pvalue > 0.001


def test_random_is_reproducible_from_fixed_rng() -> None:
    def draw_sequence(seed: int) -> list[int]:
        rng = np.random.default_rng(seed)
        return [select_random(MU, SIGMA, P, rng, log=FallbackLog(), round_number=0) for _ in range(100)]

    assert draw_sequence(5) == draw_sequence(5)


# --- determinism, registry, input checks ---------------------------------------

@pytest.mark.parametrize("strategy", [select_random, select_ucb, select_ucb_positive, select_expected_ucb])
def test_deterministic_given_inputs_and_rng(strategy) -> None:
    for seed in range(5):
        results = {_select(strategy, MU, SIGMA, P, seed=seed) for _ in range(3)}
        assert len(results) == 1


def test_registry_names_the_four_strategies() -> None:
    assert STRATEGIES == {
        "random": select_random,
        "ucb": select_ucb,
        "ucb_positive": select_ucb_positive,
        "expected_ucb": select_expected_ucb,
    }


@pytest.mark.parametrize("strategy", [select_random, select_ucb, select_ucb_positive, select_expected_ucb])
def test_mismatched_lengths_raise(strategy) -> None:
    with pytest.raises(ValueError):
        _select(strategy, MU, SIGMA[:4], P)
