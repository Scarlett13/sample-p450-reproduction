"""Fit the GP classifier, the GP regressor and the two baselines (spec 2.2, 2.3).

This module fits models and nothing else: no metrics, no pooling, no folds.

Kernel (spec 2.3): DotProduct(sigma_0=1) + WhiteKernel(noise_level=1), from the
authors' sim.py. As in the reference (ref: tools.py L394, L421), scikit-learn
re-estimates the two kernel parameters by marginal likelihood on every fit,
always starting from (1, 1) (decided with the user). Nothing is searched over:
no grid, no cross-validated selection, no random restarts
(n_restarts_optimizer=0), so no random number generator is involved and
refitting the same rows gives a bit-identical model. The fitted sigma_0 and
noise_level are logged (DEBUG) on every GP fit and can be read back with
fitted_kernel_params for reporting (spec 2.3).

The three fallbacks of spec 2.3 are named in Fallback:
- NO_ACTIVE_YET: no active sequence revealed, so the regressor cannot be
  fitted. fit_round returns no models; the loop selects at random.
- ALL_ACTIVE: every revealed sequence is active. GaussianProcessClassifier
  cannot fit one class, so AllActiveClassifier gives p = 1.0 everywhere
  (ref: tools.py L400-401).
- EMPTY_POSITIVE_SET: UCB-positive kept no candidate. Named here so that one
  log holds all three, but fired by acquisition.py, not by this module.
An all-inactive classifier fit raises NoActiveError instead of inventing a
probability (decided with the user); in the loop NO_ACTIVE_YET fires first.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, Kernel, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge

logger = logging.getLogger(__name__)

KERNEL_SIGMA_0 = 1.0
KERNEL_NOISE_LEVEL = 1.0


class Fallback(Enum):
    NO_ACTIVE_YET = "no active measured yet: regressor cannot be fitted, select at random"
    ALL_ACTIVE = "all revealed sequences are active: classifier returns p = 1"
    EMPTY_POSITIVE_SET = "UCB-positive kept no candidate: use the full candidate set"


@dataclass(frozen=True)
class FallbackEvent:
    round_number: int
    fallback: Fallback


@dataclass
class FallbackLog:
    """Every fallback that fired, in order, with its round (spec 2.3, 2.5)."""

    events: list[FallbackEvent] = field(default_factory=list)

    def record(self, round_number: int, fallback: Fallback) -> None:
        self.events.append(FallbackEvent(round_number, fallback))

    def count(self, fallback: Fallback) -> int:
        return sum(1 for event in self.events if event.fallback is fallback)


class NoActiveError(ValueError):
    """A model that needs at least one active sequence was given none."""


class AllActiveClassifier:
    """Fallback ALL_ACTIVE: P(active) = 1.0 for every candidate (spec 2.3)."""

    classes_ = np.array([0, 1])

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        n_rows = np.asarray(features).shape[0]
        return np.column_stack([np.zeros(n_rows), np.ones(n_rows)])


class RidgeBaseline:
    """Baseline B (spec 2.2). Ridge has no predictive standard deviation."""

    def __init__(self, model: Ridge) -> None:
        self._model = model

    def predict(self, features: np.ndarray, return_std: bool = False) -> np.ndarray:
        if return_std:
            raise NotImplementedError("Ridge has no predictive standard deviation")
        return self._model.predict(features)


@dataclass(frozen=True)
class RoundModels:
    """Models fitted on one round's revealed data. None under NO_ACTIVE_YET."""

    classifier: GaussianProcessClassifier | AllActiveClassifier | None
    regressor: GaussianProcessRegressor | None


def make_kernel() -> Kernel:
    """A fresh DotProduct(1) + WhiteKernel(1) kernel (spec 2.3)."""
    return DotProduct(sigma_0=KERNEL_SIGMA_0) + WhiteKernel(noise_level=KERNEL_NOISE_LEVEL)


def fitted_kernel_params(model: GaussianProcessClassifier | GaussianProcessRegressor) -> dict[str, float]:
    """The sigma_0 and noise_level the optimiser settled on (spec 2.3)."""
    params = model.kernel_.get_params()
    return {"sigma_0": float(params["k1__sigma_0"]), "noise_level": float(params["k2__noise_level"])}


def _log_fit(name: str, model, n_rows: int) -> None:
    params = fitted_kernel_params(model)
    logger.debug(
        "%s fitted on %d rows: sigma_0=%.4g noise_level=%.4g",
        name, n_rows, params["sigma_0"], params["noise_level"],
    )


def _binary_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("classifier labels must be 0/1 or boolean")
    return labels.astype(int)


def _fit_binary(model, features: np.ndarray, labels: np.ndarray):
    """Fit model on 0/1 labels, applying the ALL_ACTIVE fallback."""
    labels = _binary_labels(labels)
    if not labels.any():
        raise NoActiveError(
            "every label is inactive; this is fallback NO_ACTIVE_YET, not a classifier fit"
        )
    if labels.all():
        return AllActiveClassifier()
    return model.fit(features, labels)


def fit_classifier(features: np.ndarray, labels: np.ndarray) -> GaussianProcessClassifier | AllActiveClassifier:
    """Model A (spec 2.2): GP classifier of P(active) on revealed sequences."""
    model = _fit_binary(GaussianProcessClassifier(kernel=make_kernel()), features, labels)
    if isinstance(model, GaussianProcessClassifier):
        _log_fit("GP classifier", model, len(labels))
    return model


def fit_logistic_baseline(features: np.ndarray, labels: np.ndarray) -> LogisticRegression | AllActiveClassifier:
    """Baseline A (spec 2.2): L2 logistic regression, scikit-learn defaults."""
    return _fit_binary(LogisticRegression(), features, labels)


def _check_t50(features: np.ndarray, t50: np.ndarray) -> np.ndarray:
    t50 = np.asarray(t50, dtype=np.float64)
    if len(t50) == 0:
        raise NoActiveError("no active sequence: fallback NO_ACTIVE_YET, the regressor cannot be fitted")
    if np.isnan(t50).any():
        raise ValueError("T50 is missing for some rows; fit the regressor on active sequences only")
    if len(t50) != np.asarray(features).shape[0]:
        raise ValueError("features and T50 have different numbers of rows")
    return t50


def fit_regressor(features: np.ndarray, t50: np.ndarray) -> GaussianProcessRegressor:
    """Model B (spec 2.2): GP regressor of T50 on revealed active sequences."""
    t50 = _check_t50(features, t50)
    model = GaussianProcessRegressor(kernel=make_kernel()).fit(features, t50)
    _log_fit("GP regressor", model, len(t50))
    return model


def fit_ridge_baseline(features: np.ndarray, t50: np.ndarray) -> RidgeBaseline:
    """Baseline B (spec 2.2): ridge regression, scikit-learn defaults."""
    t50 = _check_t50(features, t50)
    return RidgeBaseline(Ridge().fit(features, t50))


def fit_round(
    revealed_features: np.ndarray,
    revealed_active: np.ndarray,
    revealed_t50: np.ndarray,
    round_number: int,
    log: FallbackLog,
) -> RoundModels:
    """Fit both GP models on one round's revealed data and log fallbacks.

    Takes only revealed rows. Records NO_ACTIVE_YET or ALL_ACTIVE in log with
    round_number when it fires (spec 2.3, 2.5).
    """
    revealed_active = _binary_labels(revealed_active).astype(bool)
    if not revealed_active.any():
        log.record(round_number, Fallback.NO_ACTIVE_YET)
        return RoundModels(classifier=None, regressor=None)

    classifier = fit_classifier(revealed_features, revealed_active)
    if isinstance(classifier, AllActiveClassifier):
        log.record(round_number, Fallback.ALL_ACTIVE)
    regressor = fit_regressor(revealed_features[revealed_active], np.asarray(revealed_t50)[revealed_active])
    return RoundModels(classifier=classifier, regressor=regressor)
