"""Fit the GP classifier, the GP regressor and the two baselines (spec 2.2, 2.3).

This module fits models and nothing else: no metrics, no pooling, no folds.

Kernel (spec 2.3): DotProduct(sigma_0=1) + WhiteKernel(noise_level=1), from
sim.py. These are starting values. On every fit scikit-learn's default
optimiser fits sigma_0 and noise_level by maximising the log marginal
likelihood of the training data passed in, as the reference does (ref:
tools.py L394, L421). That is part of fitting the model, not tuning: it sees
only that training data, never a test fold and never a hidden measurement.
"Hyperparameters fixed a priori" (spec 2.6) means we never search over
settings and never select them by held-out performance: no grid search, no
cross-validated selection. There are no random restarts, so refitting the
same rows is bit-identical. Fitted values are logged (DEBUG) on every GP fit
and readable with fitted_kernel_params (spec 2.3). The ConvergenceWarnings a
fit raises (noise_level on its bound) are caught around that one fit and kept
on the model (convergence_warnings): counted and reported, never filtered
globally, and the bounds are never widened.

The Matern kernel (spec 3.6) is for one sensitivity run only. It has unit
variance and a zero-mean prior, while T50 is near 50 C, so its regressor uses
normalize_y: without it the mean handling would differ from the main kernel's,
whose 259 constant columns act as an intercept. Its fitted noise_level is
therefore in units of the normalised T50, not C^2.

Spec 2.3's fallbacks are named in Fallback:
- NO_ACTIVE_YET: no active revealed, so no regressor; the loop picks at random.
- ALL_ACTIVE: one class only, so AllActiveClassifier gives p = 1.0
  (ref: tools.py L400-401).
- EMPTY_POSITIVE_SET: UCB-positive kept no candidate. Named here so one log
  holds all three, but fired by acquisition.py.
An all-inactive classifier fit raises NoActiveError (see _fit_binary).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, Kernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge

logger = logging.getLogger(__name__)

# Starting values for the optimiser (spec 2.3), not frozen values.
KERNEL_SIGMA_0 = 1.0
KERNEL_NOISE_LEVEL = 1.0
MATERN_LENGTH_SCALE, MATERN_BOUNDS, MATERN_NU = 1.0, (1e-3, 1e3), 2.5  # spec 3.6, isotropic
DOT_PRODUCT, MATERN = "dot_product", "matern"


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


def make_kernel(kernel: str = DOT_PRODUCT) -> Kernel:
    """A fresh kernel with the optimiser's starting values (spec 2.3; Matern: spec 3.6)."""
    noise = WhiteKernel(noise_level=KERNEL_NOISE_LEVEL)
    if kernel == DOT_PRODUCT:
        return DotProduct(sigma_0=KERNEL_SIGMA_0) + noise
    if kernel == MATERN:
        return Matern(length_scale=MATERN_LENGTH_SCALE, length_scale_bounds=MATERN_BOUNDS, nu=MATERN_NU) + noise
    raise ValueError(f"unknown kernel {kernel!r}; expected {DOT_PRODUCT!r} or {MATERN!r}")


def fitted_kernel_params(model: GaussianProcessClassifier | GaussianProcessRegressor) -> dict[str, float]:
    """The values the optimiser settled on (spec 2.3); nan for a parameter the kernel does not have."""
    params = model.kernel_.get_params()
    return {"sigma_0": float(params.get("k1__sigma_0", np.nan)),
            "length_scale": float(params.get("k1__length_scale", np.nan)),
            "noise_level": float(params["k2__noise_level"])}


def _log_fit(name: str, model, n_rows: int) -> None:
    params = fitted_kernel_params(model)
    logger.debug(
        "%s fitted on %d rows: sigma_0=%.4g length_scale=%.4g noise_level=%.4g",
        name, n_rows, params["sigma_0"], params["length_scale"], params["noise_level"],
    )


def _fit_recording_warnings(model, features: np.ndarray, targets: np.ndarray):
    """Fit model; keep this fit's ConvergenceWarnings on it, re-emit any other warning."""
    with warnings.catch_warnings(record=True) as caught:  # scoped to this one fit
        warnings.simplefilter("always")
        model.fit(features, targets)
    kept = []
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            kept.append(str(warning.message))
        else:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    model.convergence_warnings_ = tuple(kept)
    return model


def convergence_warnings(model) -> tuple[str, ...]:
    """The ConvergenceWarning messages raised while fitting model; none if it cannot raise any."""
    return getattr(model, "convergence_warnings_", ())


def _binary_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("classifier labels must be 0/1 or boolean")
    return labels.astype(int)


def _fit_binary(model, features: np.ndarray, labels: np.ndarray):
    """Fit model on 0/1 labels, applying the ALL_ACTIVE fallback."""
    labels = _binary_labels(labels)
    if not labels.any():
        # Unreachable in the simulation loop: fit_round records NO_ACTIVE_YET
        # and returns before any classifier is fitted (fallback 1 fires
        # first). This raise exists to catch a bug, not to handle a real case.
        raise NoActiveError(
            "every label is inactive; this is fallback NO_ACTIVE_YET, not a classifier fit"
        )
    if labels.all():
        return AllActiveClassifier()
    return _fit_recording_warnings(model, features, labels)


def fit_classifier(
    features: np.ndarray, labels: np.ndarray, *, kernel: str = DOT_PRODUCT,
) -> GaussianProcessClassifier | AllActiveClassifier:
    """Model A (spec 2.2): GP classifier of P(active) on revealed sequences."""
    model = _fit_binary(GaussianProcessClassifier(kernel=make_kernel(kernel)), features, labels)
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


def fit_regressor(features: np.ndarray, t50: np.ndarray, *, kernel: str = DOT_PRODUCT) -> GaussianProcessRegressor:
    """Model B (spec 2.2): GP regressor of T50 on revealed active sequences."""
    t50 = _check_t50(features, t50)
    model = GaussianProcessRegressor(kernel=make_kernel(kernel), normalize_y=(kernel == MATERN))
    model = _fit_recording_warnings(model, features, t50)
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
    *,
    with_classifier: bool = True,
    kernel: str = DOT_PRODUCT,
) -> RoundModels:
    """Fit the GP models on one round's revealed data and log fallbacks.

    Takes only revealed rows. Records NO_ACTIVE_YET or ALL_ACTIVE in log with
    round_number when it fires (spec 2.3, 2.5). with_classifier=False (plain
    UCB, which ignores p) skips the classifier, so ALL_ACTIVE is never logged
    for a model the strategy does not use.
    """
    revealed_active = _binary_labels(revealed_active).astype(bool)
    if not revealed_active.any():
        log.record(round_number, Fallback.NO_ACTIVE_YET)
        return RoundModels(classifier=None, regressor=None)

    classifier = fit_classifier(revealed_features, revealed_active, kernel=kernel) if with_classifier else None
    if isinstance(classifier, AllActiveClassifier):
        log.record(round_number, Fallback.ALL_ACTIVE)
    regressor = fit_regressor(revealed_features[revealed_active], np.asarray(revealed_t50)[revealed_active],
                              kernel=kernel)
    return RoundModels(classifier=classifier, regressor=regressor)
