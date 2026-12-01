"""Instrumentation of every GP fit in the active-learning loop (spec 2.3).

Spec 2.3 asks for the fitted sigma_0 and noise_level on every fit. Early in a
trial the WhiteKernel noise_level often lands on its lower bound (1e-05) and
scikit-learn raises a ConvergenceWarning. We do not change the kernel, the
bounds or the optimiser to avoid that - the reference behaves the same way,
and matching it is the point. Instead each fit is recorded here and reported.

Why it matters: a collapsed noise term drives the predictive sigma toward
zero, and UCB with sigma ~ 0 is greedy selection on mu. So we also record the
median predictive sigma over the candidates in each round.

A value counts as "at a bound" when it lies within BOUND_TOLERANCE (1%) of it,
relative to the bound. scikit-learn's own warning uses a much tighter test
(np.isclose in log space), so every warned fit is flagged here, not vice versa.

Nothing here sees a hidden measurement: records come from models fitted on
revealed rows and from predictions over candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

from src.models import RoundModels, convergence_warnings, fitted_kernel_params

BOUND_TOLERANCE = 0.01  # "within 1% of either bound" (fixed with the user)
MODEL_NAMES = ("classifier", "regressor")
# scikit-learn's wording (sklearn/gaussian_process/kernels.py, _check_bounds_params)
NOISE_LOWER_BOUND_MESSAGE = "parameter k2__noise_level is close to the specified lower bound"


@dataclass(frozen=True)
class FitRecord:
    """One GP fit: its round, its size and the fitted kernel values."""

    round_number: int
    model: str  # "classifier" or "regressor"
    n_revealed: int  # revealed rows at this fit
    n_fitted: int  # rows the model was fitted on (actives only, for the regressor)
    sigma_0: float
    noise_level: float
    noise_at_lower_bound: bool
    noise_at_upper_bound: bool
    convergence_warnings: int  # ConvergenceWarnings caught during this fit
    warned_noise_lower_bound: bool  # scikit-learn warned that noise_level hit its lower bound


def near_bound(value: float, bound: float, tolerance: float = BOUND_TOLERANCE) -> bool:
    """True when value is within tolerance of bound, relative to the bound."""
    return bool(abs(value - bound) <= tolerance * bound)


def fit_record(
    model: GaussianProcessClassifier | GaussianProcessRegressor,
    *, model_name: str, round_number: int, n_revealed: int, n_fitted: int,
) -> FitRecord:
    """Read one fitted GP's kernel values and check them against its own bounds."""
    params = fitted_kernel_params(model)
    lower, upper = model.kernel_.k2.noise_level_bounds
    caught = convergence_warnings(model)
    return FitRecord(
        round_number=round_number, model=model_name, n_revealed=n_revealed, n_fitted=n_fitted,
        sigma_0=params["sigma_0"], noise_level=params["noise_level"],
        noise_at_lower_bound=near_bound(params["noise_level"], lower),
        noise_at_upper_bound=near_bound(params["noise_level"], upper),
        convergence_warnings=len(caught),
        warned_noise_lower_bound=any(NOISE_LOWER_BOUND_MESSAGE in message for message in caught),
    )


@dataclass
class FitLog:
    """Every GP fit of one trial, and the median predictive sigma per round."""

    records: list[FitRecord] = field(default_factory=list)
    median_sigma: dict[int, float] = field(default_factory=dict)

    def record_round(self, round_number: int, round_models: RoundModels, n_revealed: int, n_active: int) -> None:
        """Record the GP models fitted this round; fallback stand-ins are skipped."""
        if isinstance(round_models.classifier, GaussianProcessClassifier):
            self.records.append(fit_record(round_models.classifier, model_name="classifier",
                                           round_number=round_number, n_revealed=n_revealed, n_fitted=n_revealed))
        if isinstance(round_models.regressor, GaussianProcessRegressor):
            self.records.append(fit_record(round_models.regressor, model_name="regressor",
                                           round_number=round_number, n_revealed=n_revealed, n_fitted=n_active))

    def record_sigma(self, round_number: int, sigma: np.ndarray) -> None:
        self.median_sigma[round_number] = float(np.median(sigma))

    def median_sigma_array(self, budget: int) -> np.ndarray:
        """Median sigma per round; nan where no regressor was fitted."""
        values = np.full(budget, np.nan)
        for round_number, value in self.median_sigma.items():
            values[round_number] = value
        return values


# --- per-strategy summaries (one strategy's trajectories at a time) -------------

def _check_model(model: str) -> None:
    if model not in MODEL_NAMES:
        raise ValueError(f"model must be one of {MODEL_NAMES}, got {model!r}")


def noise_lower_bound_fraction(trajectories, model: str) -> float:
    """Fraction of this model's fits, over all trials, with noise_level at its lower bound."""
    _check_model(model)
    flags = [r.noise_at_lower_bound for t in trajectories for r in t.fits if r.model == model]
    return float(np.mean(flags)) if flags else float("nan")


def noise_lower_bound_by_round(trajectories, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Per round: fraction of fits at the lower bound, and the number of fits."""
    _check_model(model)
    budget = trajectories[0].budget
    hits = np.zeros(budget)
    fits = np.zeros(budget, dtype=np.int64)
    for trajectory in trajectories:
        for record in trajectory.fits:
            if record.model == model:
                fits[record.round_number] += 1
                hits[record.round_number] += record.noise_at_lower_bound
    fraction = np.full(budget, np.nan)
    fraction[fits > 0] = hits[fits > 0] / fits[fits > 0]
    return fraction, fits


def median_sigma_by_round(trajectories) -> tuple[np.ndarray, np.ndarray]:
    """Per round: median over trials of each trial's median candidate sigma, and n trials."""
    stacked = np.vstack([t.median_sigma for t in trajectories])
    present = ~np.isnan(stacked)
    n_trials = present.sum(axis=0)
    median = np.full(stacked.shape[1], np.nan)
    for round_number in np.flatnonzero(n_trials):
        median[round_number] = np.median(stacked[present[:, round_number], round_number])
    return median, n_trials


def overall_median_sigma(trajectories) -> float:
    """Median of every round's median candidate sigma, over rounds with a regressor."""
    values = np.concatenate([t.median_sigma[~np.isnan(t.median_sigma)] for t in trajectories])
    return float(np.median(values)) if len(values) else float("nan")


def summary_line(strategy: str, trajectories) -> str:
    """One end-of-run line per strategy: fits, bound hits, warnings caught, sigma."""
    records = [r for t in trajectories for r in t.fits]
    if not records:
        return f"{strategy}: 0 GP fits (this strategy fits no model)"
    parts = []
    counts = {}
    for model in ("regressor", "classifier"):
        fits = [r for r in records if r.model == model]
        hits = sum(r.noise_at_lower_bound for r in fits)
        counts[model] = len(fits)
        share = f"{100 * hits / len(fits):.1f}%" if fits else "n/a"
        parts.append(f"{hits} ({share}) {model}")
    caught = sum(r.convergence_warnings for r in records)
    return (f"{strategy}: {len(records)} GP fits ({counts['regressor']} regressor, {counts['classifier']} classifier); "
            f"noise_level at its lower bound in {parts[0]} and {parts[1]} fits; "
            f"{caught} ConvergenceWarnings caught; median predictive sigma {overall_median_sigma(trajectories):.2f} C")
