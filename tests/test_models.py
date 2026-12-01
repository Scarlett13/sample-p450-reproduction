"""Tests for src/models.py: model fitting and the spec 2.3 fallbacks."""

import logging
from pathlib import Path

import numpy as np
import pytest

from src import models
from src.dataset import load_study_set
from src.features import encode
from src.models import (
    AllActiveClassifier,
    Fallback,
    FallbackLog,
    NoActiveError,
    fit_classifier,
    fit_logistic_baseline,
    fit_regressor,
    fit_ridge_baseline,
    fit_round,
    fitted_kernel_params,
    make_kernel,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    study = load_study_set(DATA_DIR)
    features = encode(study.blocks, study.polymorphic_positions, study.alignment)
    return features, study.active, study.t50


def _rows(active: np.ndarray, n_active: int, n_inactive: int) -> np.ndarray:
    """Pick a fixed, seeded mix of active and inactive row indices."""
    rng = np.random.default_rng(seed=11)
    chosen_active = rng.choice(np.flatnonzero(active), n_active, replace=False)
    chosen_inactive = rng.choice(np.flatnonzero(~active), n_inactive, replace=False)
    return np.concatenate([chosen_active, chosen_inactive])


def _fallbacks_for(data, n_active: int, n_inactive: int) -> list[Fallback]:
    features, active, t50 = data
    rows = _rows(active, n_active, n_inactive)
    log = FallbackLog()
    fit_round(features[rows], active[rows], t50[rows], round_number=0, log=log)
    return [event.fallback for event in log.events]


# --- fallback 1: no active measured yet -------------------------------------

@pytest.mark.parametrize("n_inactive", [0, 1, 5])
def test_no_active_yet_fires_without_any_active(data, n_inactive: int) -> None:
    assert _fallbacks_for(data, n_active=0, n_inactive=n_inactive) == [Fallback.NO_ACTIVE_YET]


@pytest.mark.parametrize(("n_active", "n_inactive"), [(1, 0), (1, 5), (5, 5), (5, 0)])
def test_no_active_yet_does_not_fire_with_an_active(data, n_active: int, n_inactive: int) -> None:
    assert Fallback.NO_ACTIVE_YET not in _fallbacks_for(data, n_active, n_inactive)


def test_no_active_yet_leaves_both_models_unfitted(data) -> None:
    features, active, t50 = data
    rows = _rows(active, 0, 5)
    models = fit_round(features[rows], active[rows], t50[rows], round_number=3, log=FallbackLog())
    assert models.regressor is None
    assert models.classifier is None


def test_fit_regressor_without_data_raises_named_error(data) -> None:
    features, _, _ = data
    with pytest.raises(NoActiveError):
        fit_regressor(features[:0], np.array([]))


# --- fallback 2: all revealed sequences are active --------------------------

@pytest.mark.parametrize("n_active", [1, 5])
def test_all_active_fires_when_every_revealed_is_active(data, n_active: int) -> None:
    assert _fallbacks_for(data, n_active=n_active, n_inactive=0) == [Fallback.ALL_ACTIVE]


@pytest.mark.parametrize(("n_active", "n_inactive"), [(0, 5), (1, 1), (5, 5)])
def test_all_active_does_not_fire_otherwise(data, n_active: int, n_inactive: int) -> None:
    assert Fallback.ALL_ACTIVE not in _fallbacks_for(data, n_active, n_inactive)


def test_single_class_fit_does_not_raise_and_gives_p_one(data) -> None:
    features, active, _ = data
    rows = _rows(active, 5, 0)
    classifier = fit_classifier(features[rows], active[rows])
    assert isinstance(classifier, AllActiveClassifier)
    probabilities = classifier.predict_proba(features)
    assert probabilities.shape == (len(features), 2)
    assert np.all(probabilities[:, 1] == 1.0)


def test_all_inactive_classifier_fit_raises_clear_error(data) -> None:
    features, active, _ = data
    rows = _rows(active, 0, 5)
    with pytest.raises(NoActiveError, match="NO_ACTIVE_YET"):
        fit_classifier(features[rows], active[rows])


# --- fallback 3 and the log -------------------------------------------------

@pytest.mark.parametrize(("n_active", "n_inactive"), [(0, 5), (5, 0), (5, 5)])
def test_models_never_fire_the_acquisition_fallback(data, n_active: int, n_inactive: int) -> None:
    assert Fallback.EMPTY_POSITIVE_SET not in _fallbacks_for(data, n_active, n_inactive)


def test_without_classifier_all_active_is_not_logged(data) -> None:
    features, active, t50 = data
    rows = _rows(active, 5, 0)
    log = FallbackLog()
    models_fitted = fit_round(features[rows], active[rows], t50[rows], round_number=0, log=log, with_classifier=False)
    assert models_fitted.classifier is None
    assert models_fitted.regressor is not None
    assert log.events == []


def test_mixed_classes_fire_no_fallback(data) -> None:
    assert _fallbacks_for(data, n_active=5, n_inactive=5) == []


def test_log_records_round_number_and_kind(data) -> None:
    features, active, t50 = data
    log = FallbackLog()
    for round_number, (n_active, n_inactive) in enumerate([(0, 3), (2, 0), (3, 3)]):
        rows = _rows(active, n_active, n_inactive)
        fit_round(features[rows], active[rows], t50[rows], round_number=round_number, log=log)
    log.record(round_number=7, fallback=Fallback.EMPTY_POSITIVE_SET)  # as acquisition.py will

    assert [(e.round_number, e.fallback) for e in log.events] == [
        (0, Fallback.NO_ACTIVE_YET),
        (1, Fallback.ALL_ACTIVE),
        (7, Fallback.EMPTY_POSITIVE_SET),
    ]
    assert log.count(Fallback.NO_ACTIVE_YET) == 1
    assert log.count(Fallback.ALL_ACTIVE) == 1


# --- the fitted models ------------------------------------------------------

def test_kernel_starts_from_spec_values() -> None:
    params = make_kernel().get_params()
    assert params["k1__sigma_0"] == 1.0
    assert params["k2__noise_level"] == 1.0


def test_regressor_returns_mean_and_std_of_right_shape(data) -> None:
    features, active, t50 = data
    rows = _rows(active, 20, 0)
    regressor = fit_regressor(features[rows], t50[rows])
    mean, std = regressor.predict(features, return_std=True)
    assert mean.shape == (len(features),)
    assert std.shape == (len(features),)
    assert np.all(std > 0)


def test_regressor_rejects_missing_t50(data) -> None:
    features, active, t50 = data
    rows = _rows(active, 3, 1)
    with pytest.raises(ValueError, match="T50"):
        fit_regressor(features[rows], t50[rows])


def test_classifier_probabilities_in_unit_interval(data) -> None:
    features, active, _ = data
    rows = _rows(active, 15, 25)
    probabilities = fit_classifier(features[rows], active[rows]).predict_proba(features)
    assert probabilities.shape == (len(features), 2)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_fitted_kernel_params_are_logged_and_readable(data, caplog: pytest.LogCaptureFixture) -> None:
    """Spec 2.3: the fitted sigma_0 and noise_level are logged on every fit."""
    features, active, t50 = data
    rows = _rows(active, 20, 20)
    with caplog.at_level(logging.DEBUG, logger=models.__name__):
        regressor = fit_regressor(features[rows][active[rows]], t50[rows][active[rows]])
        classifier = fit_classifier(features[rows], active[rows])
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("GP regressor fitted on 20 rows: sigma_0=") for m in messages)
    assert any(m.startswith("GP classifier fitted on 40 rows: sigma_0=") for m in messages)
    for model in (regressor, classifier):
        params = fitted_kernel_params(model)
        assert set(params) == {"sigma_0", "length_scale", "noise_level"}
        assert params["sigma_0"] > 0 and params["noise_level"] > 0
        assert np.isnan(params["length_scale"])  # the DotProduct kernel has none


def test_same_data_gives_identical_fit(data) -> None:
    """No random restarts: refitting the same rows is bit-identical."""
    features, active, t50 = data
    rows = _rows(active, 20, 0)
    first = fit_regressor(features[rows], t50[rows]).predict(features, return_std=True)
    second = fit_regressor(features[rows], t50[rows]).predict(features, return_std=True)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


# --- baselines ---------------------------------------------------------------

def test_logistic_baseline_probabilities(data) -> None:
    features, active, _ = data
    rows = _rows(active, 15, 25)
    probabilities = fit_logistic_baseline(features[rows], active[rows]).predict_proba(features)
    assert probabilities.shape == (len(features), 2)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_logistic_baseline_single_class_does_not_raise(data) -> None:
    features, active, _ = data
    rows = _rows(active, 5, 0)
    assert isinstance(fit_logistic_baseline(features[rows], active[rows]), AllActiveClassifier)


def test_ridge_baseline_predicts_and_has_no_std(data) -> None:
    features, active, t50 = data
    rows = _rows(active, 20, 0)
    ridge = fit_ridge_baseline(features[rows], t50[rows])
    assert ridge.predict(features).shape == (len(features),)
    with pytest.raises(NotImplementedError):
        ridge.predict(features, return_std=True)
