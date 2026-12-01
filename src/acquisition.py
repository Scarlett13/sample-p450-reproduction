"""The four selection strategies, exactly as spec section 2.4 defines them.

Each strategy is a function of the candidate arrays only:
    mu, sigma  posterior mean and standard deviation from the GP regressor
    p          P(active) from the GP classifier
    rng        a numpy Generator, passed in (never a global seed)
and returns an index into those arrays. No model, no dataset, no files.

Every strategy also takes log and round_number as required keyword
arguments, so simulate.py can call all four the same way. Only UCB-positive
writes to the log (fallback EMPTY_POSITIVE_SET, spec 2.3).

Rules (spec 2.4), with C the candidate set:
    Random        x* ~ Uniform(C)
    UCB           u = mu + beta * sigma, beta = 2 (not 1.96);  x* = argmax_C u
    UCB-positive  C' = {x in C : p >= 0.5}; if C' is empty, C' = C;
                  x* = argmax_C' u. A hard filter.
    Expected UCB  u_min = min over C of u (the UCB score, over the
                  candidates); x* = argmax_C (u - u_min) * p. A soft weight.
                  The shift makes scores non-negative, so multiplying by p
                  cannot flip their order.

Ties: when several candidates share the maximum score, the rng chooses among
them, so the outcome depends on the seed, not on row order. Every call draws
exactly once from rng, tie or not, so the rng advances the same way whatever
the scores are.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.models import Fallback, FallbackLog

BETA = 2.0  # ref: trial_types.py L101 (u + 2*d)
POSITIVE_THRESHOLD = 0.5  # ref: trial_types.py L237


def _check_inputs(mu: np.ndarray, sigma: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if mu.ndim != 1 or len(mu) == 0:
        raise ValueError(f"mu must be a non-empty 1-D array, got shape {mu.shape}")
    if sigma.shape != mu.shape or p.shape != mu.shape:
        raise ValueError(f"mu, sigma and p must have the same shape, got {mu.shape}, {sigma.shape}, {p.shape}")
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and np.isfinite(p).all()):
        raise ValueError("mu, sigma and p must be finite")
    if (sigma < 0).any():
        raise ValueError("sigma must be non-negative")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p must lie in [0, 1]")
    return mu, sigma, p


def _ucb_scores(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return mu + BETA * sigma


def _choose_best(scores: np.ndarray, rng: np.random.Generator) -> int:
    """Index of the maximum score; exact ties are broken by rng, not by order."""
    best = np.flatnonzero(scores == scores.max())
    return int(rng.choice(best))


def uniform_choice(n_candidates: int, rng: np.random.Generator) -> int:
    """x* ~ Uniform(C) over n_candidates (spec 2.4 Random; fallback 1 in 2.3)."""
    if n_candidates < 1:
        raise ValueError("there must be at least one candidate")
    return int(rng.integers(n_candidates))


def select_random(
    mu: np.ndarray, sigma: np.ndarray, p: np.ndarray, rng: np.random.Generator,
    *, log: FallbackLog, round_number: int,
) -> int:
    """Random (spec 2.4): uniform over the candidates. Ignores mu, sigma, p."""
    mu, sigma, p = _check_inputs(mu, sigma, p)
    return uniform_choice(len(mu), rng)


def select_ucb(
    mu: np.ndarray, sigma: np.ndarray, p: np.ndarray, rng: np.random.Generator,
    *, log: FallbackLog, round_number: int,
) -> int:
    """UCB (spec 2.4): argmax over C of mu + 2 sigma. Ignores p."""
    mu, sigma, p = _check_inputs(mu, sigma, p)
    return _choose_best(_ucb_scores(mu, sigma), rng)


def select_ucb_positive(
    mu: np.ndarray, sigma: np.ndarray, p: np.ndarray, rng: np.random.Generator,
    *, log: FallbackLog, round_number: int,
) -> int:
    """UCB-positive (spec 2.4): argmax of mu + 2 sigma over {p >= 0.5}.

    If no candidate has p >= 0.5, the full candidate set is used instead and
    EMPTY_POSITIVE_SET is recorded in log for round_number (spec 2.3).
    """
    mu, sigma, p = _check_inputs(mu, sigma, p)
    pool = np.flatnonzero(p >= POSITIVE_THRESHOLD)
    if len(pool) == 0:
        log.record(round_number, Fallback.EMPTY_POSITIVE_SET)
        pool = np.arange(len(mu))
    scores = _ucb_scores(mu, sigma)[pool]
    return int(pool[_choose_best(scores, rng)])


def select_expected_ucb(
    mu: np.ndarray, sigma: np.ndarray, p: np.ndarray, rng: np.random.Generator,
    *, log: FallbackLog, round_number: int,
) -> int:
    """Expected UCB (spec 2.4): argmax over C of (u - min over C of u) * p."""
    mu, sigma, p = _check_inputs(mu, sigma, p)
    ucb = _ucb_scores(mu, sigma)
    shifted = ucb - ucb.min()  # the UCB score, minimum over the candidates
    return _choose_best(shifted * p, rng)


Strategy = Callable[..., int]

STRATEGIES: dict[str, Strategy] = {
    "random": select_random,
    "ucb": select_ucb,
    "ucb_positive": select_ucb_positive,
    "expected_ucb": select_expected_ucb,
}
