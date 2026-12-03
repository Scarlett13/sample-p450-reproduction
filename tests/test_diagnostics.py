"""Tests for src/diagnostics.py: instrumentation of every GP fit in the loop."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from sklearn.exceptions import ConvergenceWarning

from src import models
from src.dataset import load_study_set
from src.diagnostics import (
    binned_fraction,
    BOUND_TOLERANCE,
    NOISE_LOWER_BOUND_MESSAGE,
    FitLog,
    FitRecord,
    fallback_per_trial,
    fallback_summary,
    fit_record,
    median_sigma_by_round,
    near_bound,
    noise_lower_bound_by_round,
    noise_lower_bound_fraction,
    overall_median_sigma,
    summary_line,
)
from src.features import encode
from src.intervals import bootstrap_ratio_band
from src.models import (
    AllActiveClassifier, Fallback, RoundModels, convergence_warnings, fit_classifier, fit_regressor,
    fitted_kernel_params,
)
from src.simulate import run_trial

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def study():
    return load_study_set(DATA_DIR)


@pytest.fixture(scope="module")
def features(study):
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


def _record(round_number: int, model: str, at_lower: bool, n_warnings: int = 0) -> FitRecord:
    return FitRecord(round_number, model, n_revealed=round_number + 1, n_fitted=1,
                     sigma_0=1.0, length_scale=float("nan"), noise_level=1e-5 if at_lower else 5.0,
                     noise_at_lower_bound=at_lower, noise_at_upper_bound=False,
                     convergence_warnings=n_warnings, warned_noise_lower_bound=n_warnings > 0)


# --- the bound check ----------------------------------------------------------

def test_tolerance_is_one_percent() -> None:
    assert BOUND_TOLERANCE == 0.01


@pytest.mark.parametrize(("value", "expected"), [
    (1e-5, True),          # on the bound
    (1.0099e-5, True),     # 0.99% above it
    (1.02e-5, False),      # 2% above it
    (0.5, False),
])
def test_near_lower_bound(value: float, expected: bool) -> None:
    assert near_bound(value, 1e-5) is expected


def test_near_upper_bound() -> None:
    assert near_bound(99_500.0, 1e5) is True
    assert near_bound(98_000.0, 1e5) is False


# --- one record per fit -------------------------------------------------------

def test_fit_record_flags_a_collapsed_noise_term(study, features) -> None:
    """Measured, not assumed: on the first 5 actives in name order the fitted
    noise_level is 1e-05, its lower bound (on the first 1 it is ~6.9)."""
    rows = np.flatnonzero(study.active)[:5]
    regressor = fit_regressor(features[rows], study.t50[rows])
    record = fit_record(regressor, model_name="regressor", round_number=9, n_revealed=12, n_fitted=5)
    assert record.noise_at_lower_bound and not record.noise_at_upper_bound
    assert record.noise_level == pytest.approx(1e-5, rel=BOUND_TOLERANCE)
    assert (record.round_number, record.model, record.n_revealed, record.n_fitted) == (9, "regressor", 12, 5)


def test_fit_record_matches_fitted_kernel(study, features) -> None:
    rows = np.flatnonzero(study.active)[:40]
    regressor = fit_regressor(features[rows], study.t50[rows])
    record = fit_record(regressor, model_name="regressor", round_number=0, n_revealed=40, n_fitted=40)
    assert record.sigma_0 == fitted_kernel_params(regressor)["sigma_0"]
    assert record.noise_level == fitted_kernel_params(regressor)["noise_level"]
    assert not record.noise_at_lower_bound  # 40 actives: noise_level is several degrees C


def test_fit_log_skips_models_that_were_not_fitted(study, features) -> None:
    rows = np.flatnonzero(study.active)[:3]
    regressor = fit_regressor(features[rows], study.t50[rows])
    log = FitLog()
    log.record_round(7, RoundModels(AllActiveClassifier(), regressor), n_revealed=3, n_active=3)
    log.record_round(8, RoundModels(None, None), n_revealed=4, n_active=0)
    assert [(r.round_number, r.model) for r in log.records] == [(7, "regressor")]


def test_fit_log_records_classifier_on_all_revealed(study, features) -> None:
    rows = np.concatenate([np.flatnonzero(study.active)[:5], np.flatnonzero(~study.active)[:5]])
    classifier = fit_classifier(features[rows], study.active[rows])
    regressor = fit_regressor(features[rows[:5]], study.t50[rows[:5]])
    log = FitLog()
    log.record_round(2, RoundModels(classifier, regressor), n_revealed=10, n_active=5)
    assert [(r.model, r.n_revealed, r.n_fitted) for r in log.records] == [
        ("classifier", 10, 10), ("regressor", 10, 5)]


# --- what the loop records ----------------------------------------------------

@pytest.mark.parametrize(("strategy", "models_per_round"), [
    ("ucb", {"regressor"}), ("ucb_positive", {"classifier", "regressor"}),
    ("expected_ucb", {"classifier", "regressor"}),
])
def test_trajectory_records_every_fit(study, features, strategy: str, models_per_round: set[str]) -> None:
    trajectory = run_trial(study, features, strategy, budget=15, seed=0)
    model_rounds = [r for r in range(15) if not trajectory.is_initial[r]
                    and trajectory.fallback[r] is not Fallback.NO_ACTIVE_YET]
    for r in model_rounds:
        fitted = {rec.model for rec in trajectory.fits if rec.round_number == r}
        if trajectory.fallback[r] is Fallback.ALL_ACTIVE:
            assert fitted == {"regressor"}, "an AllActiveClassifier is not a GP fit"
        else:
            assert fitted == models_per_round
    assert {rec.round_number for rec in trajectory.fits} == set(model_rounds)
    # median sigma exists exactly in the rounds where a regressor was fitted
    assert np.array_equal(~np.isnan(trajectory.median_sigma), np.isin(np.arange(15), model_rounds))


def test_random_strategy_records_no_fits(study, features) -> None:
    trajectory = run_trial(study, features, "random", budget=10, seed=0)
    assert trajectory.fits == ()
    assert np.isnan(trajectory.median_sigma).all()


# --- ConvergenceWarnings are caught per fit, in the library ----------------------

def test_a_fit_keeps_its_convergence_warnings_and_lets_none_escape(study, features) -> None:
    """First 5 actives: noise_level lands on 1e-05 and scikit-learn warns."""
    rows = np.flatnonzero(study.active)[:5]
    filters_before = list(warnings.filters)
    with warnings.catch_warnings(record=True) as escaped:
        warnings.simplefilter("always")
        regressor = fit_regressor(features[rows], study.t50[rows])
    assert [w for w in escaped if issubclass(w.category, ConvergenceWarning)] == []
    assert any(NOISE_LOWER_BOUND_MESSAGE in m for m in convergence_warnings(regressor))
    assert list(warnings.filters) == filters_before, "no global warnings filter may be left behind"
    record = fit_record(regressor, model_name="regressor", round_number=9, n_revealed=12, n_fitted=5)
    assert record.convergence_warnings >= 1 and record.warned_noise_lower_bound


def test_other_warnings_pass_through_the_fit() -> None:
    class Noisy:
        def fit(self, features, targets):
            warnings.warn("not a convergence problem", UserWarning)
            warnings.warn("optimiser stopped early", ConvergenceWarning)
            return self

    with warnings.catch_warnings(record=True) as escaped:
        warnings.simplefilter("always")
        model = models._fit_recording_warnings(Noisy(), np.zeros((2, 1)), np.zeros(2))
    assert [str(w.message) for w in escaped] == ["not a convergence problem"]
    assert convergence_warnings(model) == ("optimiser stopped early",)


def test_trial_warnings_are_logged_per_fit_and_none_escape(study, features, convergence_counter) -> None:
    with convergence_counter.counting("probe: ucb seed 0") as escaped:
        trajectory = run_trial(study, features, "ucb", budget=15, seed=0)
    assert escaped == [], "the library must catch every GP-fit ConvergenceWarning"
    warned = [r for r in trajectory.fits if r.warned_noise_lower_bound]
    assert len(warned) > 0, "this trial is known to hit the noise lower bound"
    # scikit-learn warns within ~1e-4 in log space; our 1% flag is wider, so
    # every warned fit is flagged, and a flagged fit need not have warned.
    assert all(r.noise_at_lower_bound for r in warned)


# --- per-strategy summaries ---------------------------------------------------

class _FakeTrajectory:
    def __init__(self, fits, median_sigma, budget=4):
        self.fits = tuple(fits)
        self.median_sigma = np.asarray(median_sigma, dtype=float)
        self.budget = budget


def test_lower_bound_fraction_and_by_round() -> None:
    trajectories = [
        _FakeTrajectory([_record(1, "regressor", True), _record(2, "regressor", False),
                         _record(2, "classifier", True)], [np.nan, 1.0, 2.0, 3.0]),
        _FakeTrajectory([_record(1, "regressor", True), _record(3, "regressor", True)],
                        [np.nan, 0.0, np.nan, 5.0]),
    ]
    # regressor fits: True, False, True, True -> 3 of 4
    regressor = noise_lower_bound_fraction(trajectories, "regressor", seed=0, n_resamples=200)
    classifier = noise_lower_bound_fraction(trajectories, "classifier", seed=0, n_resamples=200)
    assert (regressor.value, regressor.n) == (0.75, 4) and (classifier.value, classifier.n) == (1.0, 1)
    # the trial is the unit: trial 1 alone gives 1/2, trial 2 alone gives 2/2
    assert (regressor.interval.lo, regressor.interval.hi) == (0.5, 1.0)
    band, n_fits = noise_lower_bound_by_round(trajectories, "regressor", seed=0, n_resamples=200)
    assert np.array_equal(n_fits, [0, 2, 1, 1])
    assert np.isnan(band.estimate[0])
    assert np.array_equal(band.estimate[1:], [1.0, 0.0, 1.0])

    sigma, n_trials = median_sigma_by_round(trajectories, seed=0, n_resamples=200)
    assert np.array_equal(n_trials, [0, 2, 1, 2])
    assert np.isnan(sigma.estimate[0])
    assert np.array_equal(sigma.estimate[1:], [0.5, 2.0, 4.0])


def test_every_per_fit_interval_is_a_bootstrap_over_trials() -> None:
    """Spec 2.3: fits inside a trial are not independent, so never Wilson on fits."""
    trajectories = [_FakeTrajectory([_record(1, "regressor", s % 2 == 0)], [np.nan, 1.0 + s, 2.0, 3.0])
                    for s in range(5)]
    kwargs = {"seed": 0, "n_resamples": 50}
    assert noise_lower_bound_fraction(trajectories, "regressor", **kwargs).interval.label == "bootstrap over trials"
    assert noise_lower_bound_by_round(trajectories, "regressor", **kwargs)[0].label == "bootstrap over trials"
    assert median_sigma_by_round(trajectories, **kwargs)[0].label == "bootstrap over trials"
    assert overall_median_sigma(trajectories, **kwargs).interval.label == "bootstrap over trials"


def test_summaries_reject_unknown_model_name() -> None:
    with pytest.raises(ValueError, match="model"):
        noise_lower_bound_fraction([_FakeTrajectory([], [np.nan] * 4)], "ridge", seed=0)


def test_overall_median_sigma_ignores_rounds_without_a_regressor() -> None:
    trajectories = [_FakeTrajectory([], [np.nan, 1.0, 3.0, np.nan]), _FakeTrajectory([], [np.nan, 2.0, np.nan, 9.0])]
    # present values 1, 3, 2, 9 -> median 2.5
    sigma = overall_median_sigma(trajectories, seed=0, n_resamples=100)
    assert (sigma.value, sigma.n) == (2.5, 4)


def test_summary_line_by_hand() -> None:
    trajectories = [
        _FakeTrajectory([_record(1, "regressor", True, n_warnings=1), _record(2, "regressor", False),
                         _record(2, "classifier", False)], [np.nan, 1.0, 2.0, 3.0]),
        _FakeTrajectory([_record(1, "regressor", True, n_warnings=2), _record(3, "regressor", True)],
                        [np.nan, 0.5, np.nan, 5.0]),
    ]
    # 5 GP fits: 4 regressor (3 at the bound = 0.75), 1 classifier (0); 3 warnings caught;
    # sigma values 1, 2, 3, 0.5, 5 -> median 2. Every interval prints its unit.
    share = noise_lower_bound_fraction(trajectories, "regressor", seed=0, n_resamples=200)
    sigma = overall_median_sigma(trajectories, seed=0, n_resamples=200)
    line = summary_line("ucb", trajectories, seed=0, n_resamples=200)
    assert line == (
        "ucb: 5 GP fits (4 regressor, 1 classifier); noise_level at its lower bound in "
        f"3 (0.75 {share.interval}) regressor and 0 (0 [0, 0] (95% bootstrap over trials)) classifier fits; "
        f"3 ConvergenceWarnings caught; median predictive sigma 2.00 C {sigma.interval}"
    )
    assert line.count("bootstrap over trials") == 3


def test_summary_line_for_a_strategy_without_models() -> None:
    trajectories = [_FakeTrajectory([], [np.nan] * 4)]
    assert summary_line("random", trajectories, seed=0) == "random: 0 GP fits (this strategy fits no model)"


# --- fallback statistics (spec 2.5) ----------------------------------------------

class _FallbackTrajectory:
    def __init__(self, first, counts, seed):
        self.strategy, self.seed, self._first, self._counts = "ucb", seed, first, counts

    def rounds_to_first_active(self):
        return self._first

    def fallback_counts(self):
        return {kind: self._counts.get(kind, 0) for kind in Fallback}


def _fallback_trials() -> list:
    no, empty = Fallback.NO_ACTIVE_YET, Fallback.EMPTY_POSITIVE_SET
    return [_FallbackTrajectory(2, {no: 2, empty: 1}, 0), _FallbackTrajectory(0, {}, 1),
            _FallbackTrajectory(None, {no: 3}, 2), _FallbackTrajectory(4, {}, 3)]


def test_fallback_summary_by_hand() -> None:
    rows = {e.quantity: e for e in fallback_summary(_fallback_trials(), seed=0, n_resamples=100)}
    never = rows["fraction of trials that never found an active"]
    assert (never.value, never.n, never.interval.label) == (0.25, 4, "Wilson over trials")
    mean = rows["rounds before the first active, mean over trials that found one"]
    assert (mean.value, mean.n, mean.interval.label) == (2.0, 3, "bootstrap over trials")  # (2 + 0 + 4) / 3
    assert rows["rounds before the first active, median over trials that found one"].value == 2.0
    assert rows["NO_ACTIVE_YET: mean rounds per trial"].value == 1.25  # (2 + 0 + 3 + 0) / 4
    fired = rows["NO_ACTIVE_YET: fraction of trials in which it ever fired"]
    assert (fired.value, fired.interval.label) == (0.5, "Wilson over trials")
    assert rows["EMPTY_POSITIVE_SET: fraction of trials in which it ever fired"].value == 0.25
    assert rows["ALL_ACTIVE: mean rounds per trial"].value == 0.0


def test_fallback_summary_when_no_trial_found_an_active() -> None:
    rows = [e.quantity for e in fallback_summary([_FallbackTrajectory(None, {}, 0)], seed=0, n_resamples=20)]
    assert not any(q.startswith("rounds before") for q in rows)


def test_fallbacks_are_also_recorded_per_trial() -> None:
    """Spec 2.5: recorded and reported per trial."""
    rows = fallback_per_trial(_fallback_trials())
    assert [r["seed"] for r in rows] == [0, 1, 2, 3]
    assert [r["rounds_before_first_active"] for r in rows] == [2, 0, None, 4]
    assert [r["NO_ACTIVE_YET_rounds"] for r in rows] == [2, 0, 3, 0]
    assert rows[0]["EMPTY_POSITIVE_SET_rounds"] == 1


# --- Fig 4: the at-bound fraction binned in tens of experiments ---

def test_binned_fraction_pools_hits_and_fits_within_each_bin() -> None:
    hits = np.array([[1, 0, 0, 0, 1, 1], [0, 0, 1, 0, 0, 0]], dtype=float)
    fits = np.array([[1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=float)
    band = binned_fraction(hits, fits, width=3, seed=0)
    assert np.allclose(band.estimate, [2 / 5, 2 / 6])  # bin 1: hits 1+0+0+0+0, fits 3+2; bin 2: 2 of 6
    assert band.label == "bootstrap over trials"
    whole_rows = bootstrap_ratio_band(np.array([[1, 2], [1, 0]]), np.array([[3, 3], [2, 3]]), seed=0, unit="trials")
    assert np.array_equal(band.lo, whole_rows.lo) and np.array_equal(band.hi, whole_rows.hi), "whole trials resampled"


def test_binned_fraction_needs_whole_bins() -> None:
    with pytest.raises(ValueError, match="whole bins"):
        binned_fraction(np.zeros((2, 7)), np.ones((2, 7)), width=3, seed=0)
