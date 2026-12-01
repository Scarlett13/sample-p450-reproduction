"""The active-learning loop (spec 2.5): select, then reveal, one row per round.

Hidden measurements are walled off structurally, not by convention:
- run_trial hands study_set.active and study_set.t50 straight to
  HiddenMeasurements and passes nothing else from study_set onward.
- HiddenMeasurements keeps its copies inside a closure. Its only public
  method is reveal(index); it has no attribute holding the arrays and no
  __dict__, so `hidden.t50` or `hidden._t50` raises AttributeError. Python has
  no true privacy: reaching them would take deliberate introspection of the
  closure, not a careless edit. Leakage test 1 checks behaviour regardless.
- _choose_next, the selection path, receives only the features, the revealed
  set and the rng. It never receives the HiddenMeasurements object.
Only the two functions with "hidden" in their names touch hidden values, and
reveal is called only after a choice is made (CLAUDE.md).

Cold start (spec 2.5): the initial set is N_INIT rows drawn uniformly at
random, with no label information. While no active row is revealed, the model
strategies select uniformly at random (fallback NO_ACTIVE_YET; ref:
trial_types.py L96-97). Budget counts every measurement, initial ones included
(decided with the user). The seed is split into two streams, one for the
initial draw and one for selection, so every strategy gets the same initial
set for a given seed (spec 2.6 test 6).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from src.acquisition import STRATEGIES, uniform_choice
from src.dataset import StudySet
from src.diagnostics import FitLog, FitRecord
from src.models import DOT_PRODUCT, Fallback, FallbackLog, fit_round

N_INIT = 1  # main study (spec 2.5); the sweep in spec 3.6 uses 1, 3, 5, 10, 15
STRATEGIES_USING_P = ("ucb_positive", "expected_ucb")


class Measurement(NamedTuple):
    active: bool
    t50: float  # nan when inactive


class HiddenMeasurements:
    """The unpaid-for measurements. Only reveal(index) gets one out."""

    __slots__ = ("_reveal_one",)

    def __init__(self, active: np.ndarray, t50: np.ndarray) -> None:
        hidden_active = np.array(active, dtype=bool, copy=True)
        hidden_t50 = np.array(t50, dtype=np.float64, copy=True)
        already_revealed: set[int] = set()

        def reveal_one(index: int) -> Measurement:
            if not 0 <= index < len(hidden_active):
                raise IndexError(f"no candidate {index}")
            if index in already_revealed:
                raise ValueError(f"candidate {index} was already revealed")
            already_revealed.add(index)
            return Measurement(bool(hidden_active[index]), float(hidden_t50[index]))

        object.__setattr__(self, "_reveal_one", reveal_one)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("HiddenMeasurements is read-only")

    def reveal(self, index: int) -> Measurement:
        """Pay for and return one measurement. Call only after choosing index."""
        return self._reveal_one(int(index))


class RevealedSet:
    """What the loop has paid for so far: the only data selection may use."""

    def __init__(self, n_candidates: int) -> None:
        self.n_candidates = n_candidates
        self._indices: list[int] = []
        self._active: list[bool] = []
        self._t50: list[float] = []

    def add(self, index: int, measurement: Measurement) -> None:
        self._indices.append(index)
        self._active.append(measurement.active)
        self._t50.append(measurement.t50)

    def indices(self) -> np.ndarray:
        return np.array(self._indices, dtype=np.int64)

    def active(self) -> np.ndarray:
        return np.array(self._active, dtype=bool)

    def t50(self) -> np.ndarray:
        return np.array(self._t50, dtype=np.float64)

    def unrevealed(self) -> np.ndarray:
        """Candidate set C, in index (name) order."""
        return np.setdiff1d(np.arange(self.n_candidates), self.indices())


@dataclass(frozen=True)
class Trajectory:
    """One trial, one entry per round (spec 2.5, 2.7)."""

    strategy: str
    seed: int
    budget: int
    n_init: int
    chosen: np.ndarray  # index chosen each round
    active: np.ndarray  # whether it was active
    t50: np.ndarray  # its T50, nan when inactive
    best_t50: np.ndarray  # best active T50 so far, nan before the first active
    is_initial: np.ndarray  # True for the random initial draw
    fallback: tuple[Fallback | None, ...]  # the fallback that fired, if any
    fits: tuple[FitRecord, ...]  # every GP fit, with its fitted kernel values
    median_sigma: np.ndarray  # median predictive sigma over candidates; nan if no regressor
    kernel: str = DOT_PRODUCT

    def rounds_to_first_active(self) -> int | None:
        """Rounds before the first active row was found; None if never."""
        found = np.flatnonzero(self.active)
        return int(found[0]) if len(found) else None

    def fallback_counts(self) -> dict[Fallback, int]:
        return {kind: sum(1 for f in self.fallback if f is kind) for kind in Fallback}

    def fingerprint(self) -> str:
        """SHA-256 over every recorded value, for bit-identity checks."""
        digest = hashlib.sha256()
        for array in (self.chosen, self.active, self.t50, self.best_t50, self.is_initial, self.median_sigma):
            digest.update(np.ascontiguousarray(array).tobytes())
        digest.update(",".join(f.name if f else "-" for f in self.fallback).encode("utf-8"))
        digest.update(repr(self.fits).encode("utf-8"))
        digest.update(self.kernel.encode("utf-8"))
        return digest.hexdigest()


def _choose_next(
    features: np.ndarray, revealed: RevealedSet, strategy: str,
    rng: np.random.Generator, round_number: int, log: FallbackLog, fit_log: FitLog, kernel: str,
) -> int:
    """Choose the next index from revealed data only (spec 2.4, 2.5); record GP fits in fit_log."""
    candidates = revealed.unrevealed()
    n = len(candidates)
    if strategy == "random":
        return int(candidates[STRATEGIES["random"](np.zeros(n), np.zeros(n), np.ones(n), rng,
                                                    log=log, round_number=round_number)])
    uses_p = strategy in STRATEGIES_USING_P
    revealed_indices = revealed.indices()
    models = fit_round(features[revealed_indices], revealed.active(), revealed.t50(),
                       round_number, log, with_classifier=uses_p, kernel=kernel)
    fit_log.record_round(round_number, models, len(revealed_indices), int(revealed.active().sum()))
    if models.regressor is None:  # NO_ACTIVE_YET: select uniformly at random
        return int(candidates[uniform_choice(n, rng)])
    mu, sigma = models.regressor.predict(features[candidates], return_std=True)
    fit_log.record_sigma(round_number, sigma)
    p = models.classifier.predict_proba(features[candidates])[:, 1] if uses_p else np.ones(n)
    return int(candidates[STRATEGIES[strategy](mu, sigma, p, rng, log=log, round_number=round_number)])


def _run_with_hidden_measurements(
    hidden: HiddenMeasurements, features: np.ndarray, strategy: str, budget: int, seed: int, n_init: int, kernel: str,
) -> Trajectory:
    """The loop: choose from revealed data, then reveal the choice."""
    initial_stream, selection_stream = np.random.SeedSequence(seed).spawn(2)
    initial = np.random.default_rng(initial_stream).choice(len(features), size=n_init, replace=False)
    rng = np.random.default_rng(selection_stream)
    revealed = RevealedSet(len(features))
    log, fit_log = FallbackLog(), FitLog()
    for round_number in range(budget):
        if round_number < n_init:
            index = int(initial[round_number])
        else:
            index = _choose_next(features, revealed, strategy, rng, round_number, log, fit_log, kernel)
        revealed.add(index, hidden.reveal(index))

    fallbacks: list[Fallback | None] = [None] * budget
    for event in log.events:
        assert fallbacks[event.round_number] is None, f"two fallbacks in round {event.round_number}"
        fallbacks[event.round_number] = event.fallback
    active, t50 = revealed.active(), revealed.t50()
    best_t50 = np.fmax.accumulate(np.where(active, t50, np.nan))
    return Trajectory(strategy, seed, budget, n_init, revealed.indices(), active, t50, best_t50,
                      np.arange(budget) < n_init, tuple(fallbacks), tuple(fit_log.records),
                      fit_log.median_sigma_array(budget), kernel)


def run_trial(
    study_set: StudySet, features: np.ndarray, strategy: str, budget: int, seed: int,
    *, n_init: int = N_INIT, kernel: str = DOT_PRODUCT,
) -> Trajectory:
    """Run one active-learning trial of `budget` measurements (spec 2.5, 2.7).

    study_set's hidden arrays go straight into HiddenMeasurements; nothing
    else from study_set reaches the loop.
    """
    n_candidates = len(study_set.names)
    if features.shape[0] != n_candidates:
        raise ValueError(f"features have {features.shape[0]} rows, study set has {n_candidates}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {sorted(STRATEGIES)}")
    if not 1 <= budget <= n_candidates:
        raise ValueError(f"budget must be 1..{n_candidates}, got {budget}")
    if not 1 <= n_init <= budget:
        raise ValueError(f"n_init must be 1..budget, got {n_init}")
    hidden = HiddenMeasurements(study_set.active, study_set.t50)
    return _run_with_hidden_measurements(hidden, features, strategy, budget, seed, n_init, kernel)
