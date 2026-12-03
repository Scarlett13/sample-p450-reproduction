"""Per-fit GP records, noise-bound and fallback statistics (spec 2.3, 2.5).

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

Fits within one trial are not independent, so every per-fit or per-round
statistic gets a bootstrap over whole trials; a fraction of trials gets a
Wilson interval (spec 2.3). The intervals carry their own unit.

Nothing here sees a hidden measurement: records come from models fitted on
revealed rows and from predictions over candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

from src.intervals import (
    N_RESAMPLES,
    Band,
    Estimate,
    bootstrap_mean,
    bootstrap_median,
    bootstrap_median_band,
    bootstrap_pooled_median,
    bootstrap_ratio_band,
    wilson_interval,
)
from src.models import Fallback, RoundModels, convergence_warnings, fitted_kernel_params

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
    sigma_0: float  # nan under the Matern kernel
    length_scale: float  # nan under the DotProduct kernel
    noise_level: float  # normalised-T50 units under the Matern regressor (normalize_y)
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
        sigma_0=params["sigma_0"], length_scale=params["length_scale"], noise_level=params["noise_level"],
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


def _hits_and_fits(trajectories, model: str) -> tuple[np.ndarray, np.ndarray]:
    """(trials x rounds) counts: fits with noise_level at its lower bound, and all fits."""
    _check_model(model)
    shape = (len(trajectories), trajectories[0].budget)
    hits, fits = np.zeros(shape), np.zeros(shape)
    for row, trajectory in enumerate(trajectories):
        for record in trajectory.fits:
            if record.model == model:
                fits[row, record.round_number] += 1
                hits[row, record.round_number] += record.noise_at_lower_bound
    return hits, fits


def noise_lower_bound_fraction(trajectories, model: str, *, seed: int, n_resamples: int = N_RESAMPLES) -> Estimate:
    """Fraction of this model's fits, over all trials, with noise_level at its lower bound."""
    hits, fits = _hits_and_fits(trajectories, model)
    band = bootstrap_ratio_band(hits.sum(axis=1, keepdims=True), fits.sum(axis=1, keepdims=True),
                                seed=seed, unit="trials", n_resamples=n_resamples)
    return Estimate(f"fraction of {model} fits with noise_level at its lower bound",
                    float(band.estimate[0]), band.at(0), int(fits.sum()))


def noise_lower_bound_by_round(
    trajectories, model: str, *, seed: int, n_resamples: int = N_RESAMPLES,
) -> tuple[Band, np.ndarray]:
    """Per round: fraction of fits at the lower bound, and the number of fits."""
    hits, fits = _hits_and_fits(trajectories, model)
    band = bootstrap_ratio_band(hits, fits, seed=seed, unit="trials", n_resamples=n_resamples)
    return band, fits.sum(axis=0).astype(np.int64)


def binned_fraction(
    hits: np.ndarray, fits: np.ndarray, *, width: int, seed: int, n_resamples: int = N_RESAMPLES,
) -> Band:
    """At-bound fraction per bin of width rounds: hits and fits are summed within each trial's bin first.

    hits and fits are (trials x rounds). Whole trials are resampled, never
    fits, because the fits of one trial are not independent (spec 2.3, 4).
    """
    hits, fits = np.asarray(hits, dtype=np.float64), np.asarray(fits, dtype=np.float64)
    n_trials, n_rounds = hits.shape
    if n_rounds % width:
        raise ValueError(f"{n_rounds} rounds do not split into whole bins of {width}")
    per_bin = (n_trials, n_rounds // width, width)
    return bootstrap_ratio_band(hits.reshape(per_bin).sum(axis=2), fits.reshape(per_bin).sum(axis=2),
                                seed=seed, unit="trials", n_resamples=n_resamples)


def median_sigma_by_round(trajectories, *, seed: int, n_resamples: int = N_RESAMPLES) -> tuple[Band, np.ndarray]:
    """Per round: median over trials of each trial's median candidate sigma, and n trials."""
    stacked = np.vstack([t.median_sigma for t in trajectories])
    band = bootstrap_median_band(stacked, seed=seed, unit="trials", n_resamples=n_resamples)
    return band, (~np.isnan(stacked)).sum(axis=0)


def overall_median_sigma(trajectories, *, seed: int, n_resamples: int = N_RESAMPLES) -> Estimate:
    """Median of every round's median candidate sigma, over rounds with a regressor."""
    stacked = np.vstack([t.median_sigma for t in trajectories])
    present = stacked[~np.isnan(stacked)]
    return Estimate("median predictive sigma over candidates (C)",
                    float(np.median(present)) if len(present) else float("nan"),
                    bootstrap_pooled_median(stacked, seed=seed, unit="trials", n_resamples=n_resamples),
                    len(present))


def summary_line(strategy: str, trajectories, *, seed: int, n_resamples: int = N_RESAMPLES) -> str:
    """One end-of-run line per strategy: fits, bound hits, warnings caught, sigma."""
    records = [r for t in trajectories for r in t.fits]
    if not records:
        return f"{strategy}: 0 GP fits (this strategy fits no model)"
    parts, counts = [], {}
    for model in ("regressor", "classifier"):
        fits = [r for r in records if r.model == model]
        counts[model] = len(fits)
        if fits:
            share = noise_lower_bound_fraction(trajectories, model, seed=seed, n_resamples=n_resamples)
            hits = sum(r.noise_at_lower_bound for r in fits)
            parts.append(f"{hits} ({share.value:.4g} {share.interval}) {model}")
        else:
            parts.append(f"0 (n/a) {model}")
    caught = sum(r.convergence_warnings for r in records)
    sigma = overall_median_sigma(trajectories, seed=seed, n_resamples=n_resamples)
    return (f"{strategy}: {len(records)} GP fits ({counts['regressor']} regressor, {counts['classifier']} classifier); "
            f"noise_level at its lower bound in {parts[0]} and {parts[1]} fits; "
            f"{caught} ConvergenceWarnings caught; median predictive sigma {sigma.value:.2f} C {sigma.interval}")


# --- fallback statistics (spec 2.5) ----------------------------------------------

def fallback_per_trial(trajectories) -> list[dict]:
    """Per trial: rounds before the first active, and rounds each fallback was active."""
    rows = []
    for trajectory in trajectories:
        counts = trajectory.fallback_counts()
        rows.append({"strategy": trajectory.strategy, "seed": trajectory.seed,
                     "rounds_before_first_active": trajectory.rounds_to_first_active(),
                     **{f"{kind.name}_rounds": counts[kind] for kind in Fallback}})
    return rows


def fallback_summary(trajectories, *, seed: int, n_resamples: int = N_RESAMPLES) -> list[Estimate]:
    """Rounds before the first active, and how often each fallback fired (spec 2.5)."""
    n = len(trajectories)
    first = [t.rounds_to_first_active() for t in trajectories]
    found = np.array([f for f in first if f is not None], dtype=np.float64)
    never = n - len(found)
    out = [Estimate("fraction of trials that never found an active", never / n,
                    wilson_interval(never, n, unit="trials"), n)]
    if len(found):
        out += [
            Estimate("rounds before the first active, mean over trials that found one", float(found.mean()),
                     bootstrap_mean(found, seed=seed, unit="trials", n_resamples=n_resamples), len(found)),
            Estimate("rounds before the first active, median over trials that found one", float(np.median(found)),
                     bootstrap_median(found, seed=seed, unit="trials", n_resamples=n_resamples), len(found)),
        ]
    for kind in Fallback:
        per_trial = np.array([t.fallback_counts()[kind] for t in trajectories], dtype=np.float64)
        fired = int(np.sum(per_trial > 0))
        out += [
            Estimate(f"{kind.name}: mean rounds per trial", float(per_trial.mean()),
                     bootstrap_mean(per_trial, seed=seed, unit="trials", n_resamples=n_resamples), n),
            Estimate(f"{kind.name}: fraction of trials in which it ever fired", fired / n,
                     wilson_interval(fired, n, unit="trials"), n),
        ]
    return out
