"""Tests for src/intervals.py: every interval carries its own unit and method."""

import dataclasses

import numpy as np
import pytest
from scipy import stats

from src import intervals
from src.intervals import (
    N_RESAMPLES,
    Band,
    Estimate,
    Interval,
    bootstrap_indices,
    bootstrap_mean,
    bootstrap_mean_band,
    bootstrap_median,
    bootstrap_median_band,
    bootstrap_pooled_median,
    bootstrap_ratio_band,
    flat_row,
    range_interval,
    t_interval,
    welch_interval,
    wilson_interval,
)


# --- the label is part of the result ------------------------------------------

def test_interval_formats_itself_with_unit_and_method() -> None:
    assert str(Interval(1.25, 2.5, "trials", "bootstrap")) == "[1.25, 2.5] (95% bootstrap over trials)"
    assert Interval(0, 1, "trials", "Wilson").label == "Wilson over trials"
    assert Interval(0, 1, "sequences", "Wilson").label == "Wilson over sequences"
    assert str(Interval(1, 2, "blocks", "range")) == "[1, 2] (range over blocks, not a CI)"


def test_interval_cannot_be_built_without_a_valid_unit_and_method() -> None:
    with pytest.raises(TypeError):
        Interval(0.0, 1.0)
    for unit, method in (("", "bootstrap"), ("fits", "Wilson"), ("trials", ""), ("trials", "guess")):
        with pytest.raises(ValueError, match="unit|method"):
            Interval(0.0, 1.0, unit, method)


def test_interval_is_frozen_and_its_columns_include_the_label() -> None:
    interval = Interval(0.1, 0.2, "trials", "Wilson")
    with pytest.raises(dataclasses.FrozenInstanceError):
        interval.unit = "sequences"
    assert interval.columns("fraction") == {
        "fraction_lo": 0.1, "fraction_hi": 0.2, "fraction_interval": "Wilson over trials"}


def test_band_points_are_labelled_intervals() -> None:
    band = Band(np.array([1.0, 2.0]), np.array([0.5, 1.5]), np.array([1.5, 2.5]), "trials", "bootstrap")
    assert band.at(1) == Interval(1.5, 2.5, "trials", "bootstrap")
    with pytest.raises(TypeError):
        Band(np.zeros(1), np.zeros(1), np.zeros(1))
    with pytest.raises(ValueError):
        Band(np.zeros(1), np.zeros(1), np.zeros(1), "fits", "bootstrap")


@pytest.mark.parametrize(("result", "label"), [
    (bootstrap_mean([1.0, 2.0, 4.0], seed=0, unit="trials"), "bootstrap over trials"),
    (bootstrap_median([1.0, 2.0, 4.0], seed=0, unit="trials"), "bootstrap over trials"),
    (bootstrap_pooled_median(np.array([[1.0, 2.0], [3.0, 4.0]]), seed=0, unit="trials"), "bootstrap over trials"),
    (wilson_interval(3, 10, unit="trials"), "Wilson over trials"),
    (wilson_interval(3, 10, unit="sequences"), "Wilson over sequences"),
    (t_interval([1.0, 2.0, 3.0], unit="seeds"), "t-interval over seeds"),
    (welch_interval([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], unit="seeds"), "Welch t-interval over seeds"),
    (range_interval([1.0, 2.0], unit="blocks"), "range over blocks"),
])
def test_every_constructor_returns_a_labelled_interval(result: Interval, label: str) -> None:
    assert isinstance(result, Interval) and result.label == label


# --- settings -------------------------------------------------------------------

def test_bootstrap_settings_are_the_spec_ones() -> None:
    assert N_RESAMPLES == 10_000 and intervals.CI_LEVEL == 0.95


def test_bootstrap_indices_shape_range_and_seed() -> None:
    idx = bootstrap_indices(7, seed=1, n_resamples=50)
    assert idx.shape == (50, 7) and idx.min() >= 0 and idx.max() <= 6
    assert np.array_equal(idx, bootstrap_indices(7, seed=1, n_resamples=50))
    assert not np.array_equal(idx, bootstrap_indices(7, seed=2, n_resamples=50))


# --- bootstrap over rows ----------------------------------------------------------

def test_mean_band_equals_direct_resampling_and_is_reproducible() -> None:
    values = np.random.default_rng(6).normal(size=(25, 4))
    band = bootstrap_mean_band(values, seed=3, unit="trials", n_resamples=500)
    direct = values[bootstrap_indices(25, seed=3, n_resamples=500)].mean(axis=1)
    assert np.allclose(band.lo, np.percentile(direct, 2.5, axis=0))
    assert np.allclose(band.hi, np.percentile(direct, 97.5, axis=0))
    assert np.allclose(band.estimate, values.mean(axis=0))
    again = bootstrap_mean_band(values, seed=3, unit="trials", n_resamples=500)
    other = bootstrap_mean_band(values, seed=4, unit="trials", n_resamples=500)
    assert np.array_equal(band.lo, again.lo) and not np.array_equal(band.lo, other.lo)
    assert np.all(band.lo <= band.estimate) and np.all(band.estimate <= band.hi)


def test_ratio_band_resamples_whole_rows() -> None:
    """Fraction of fits at the bound = sum of hits / sum of fits over resampled trials."""
    rng = np.random.default_rng(8)
    fits = rng.integers(0, 4, size=(30, 5)).astype(float)
    hits = np.minimum(fits, rng.integers(0, 4, size=(30, 5)))
    band = bootstrap_ratio_band(hits, fits, seed=2, unit="trials", n_resamples=400)
    idx = bootstrap_indices(30, seed=2, n_resamples=400)
    direct = hits[idx].sum(axis=1) / fits[idx].sum(axis=1)
    assert np.allclose(band.estimate, hits.sum(axis=0) / fits.sum(axis=0))
    assert np.allclose(band.lo, np.percentile(direct, 2.5, axis=0))
    assert np.allclose(band.hi, np.percentile(direct, 97.5, axis=0))


def test_ratio_band_is_nan_where_nothing_was_counted() -> None:
    band = bootstrap_ratio_band(np.zeros((3, 2)), np.array([[1.0, 0.0]] * 3), seed=0, unit="trials", n_resamples=50)
    assert band.estimate[0] == 0.0 and np.isnan(band.estimate[1]) and np.isnan(band.lo[1])


def test_trial_bootstrap_is_wider_than_resampling_fits_when_trials_are_dependent_inside() -> None:
    """Why the unit matters: 20 all-or-nothing trials are not 1,000 independent fits."""
    hits = np.array([[50.0]] * 10 + [[0.0]] * 10)
    fits = np.full((20, 1), 50.0)
    band = bootstrap_ratio_band(hits, fits, seed=0, unit="trials", n_resamples=2000)
    naive = wilson_interval(500, 1000, unit="trials")
    assert band.hi[0] - band.lo[0] > 3 * (naive.hi - naive.lo)


def test_median_matches_direct_resampling() -> None:
    values = np.random.default_rng(9).normal(size=12)
    result = bootstrap_median(values, seed=5, unit="trials", n_resamples=300)
    direct = np.median(values[bootstrap_indices(12, seed=5, n_resamples=300)], axis=1)
    assert (result.lo, result.hi) == pytest.approx((np.percentile(direct, 2.5), np.percentile(direct, 97.5)))


@pytest.mark.parametrize(("n_rows", "n_columns", "n_missing", "decimals"), [
    (9, 6, 4, 8), (1, 1, 0, 8), (2, 1, 1, 8), (30, 1, 0, 8), (17, 23, 100, 8), (12, 9, 20, 0), (40, 40, 1500, 1),
])
def test_pooled_median_equals_direct_resampling(n_rows, n_columns, n_missing, decimals) -> None:
    """Missing entries, ties (rounding to 0 decimals) and tiny inputs included."""
    rng = np.random.default_rng(10)
    values = rng.normal(size=(n_rows, n_columns)).round(decimals)
    values.ravel()[rng.choice(values.size, size=n_missing, replace=False)] = np.nan
    result = bootstrap_pooled_median(values, seed=5, unit="trials", n_resamples=300)
    resampled = values[bootstrap_indices(n_rows, seed=5, n_resamples=300)].reshape(300, -1)
    direct = np.array([np.median(row[~np.isnan(row)]) for row in resampled if (~np.isnan(row)).any()])
    assert (result.lo, result.hi) == pytest.approx((np.percentile(direct, 2.5), np.percentile(direct, 97.5)))


def test_pooled_median_of_nothing_is_nan() -> None:
    result = bootstrap_pooled_median(np.full((3, 2), np.nan), seed=0, unit="trials", n_resamples=20)
    assert np.isnan(result.lo) and np.isnan(result.hi)


# --- closed-form intervals ----------------------------------------------------------

def test_wilson_matches_scipy_and_handles_the_edges() -> None:
    for successes, n in ((0, 20), (3, 20), (20, 20), (187, 518)):
        expected = stats.binomtest(successes, n).proportion_ci(0.95, method="wilson")
        result = wilson_interval(successes, n, unit="trials")
        assert (result.lo, result.hi) == pytest.approx((expected.low, expected.high))
    empty = wilson_interval(0, 0, unit="sequences")
    assert np.isnan(empty.lo) and np.isnan(empty.hi)


def test_wilson_by_hand() -> None:
    # 5 of 10, z = 1.959964: centre 0.5, half-width z * sqrt(0.025 + z^2/400) / (1 + z^2/10)
    z = stats.norm.ppf(0.975)
    half = z * np.sqrt(0.25 / 10 + z**2 / 400) / (1 + z**2 / 10)
    result = wilson_interval(5, 10, unit="trials")
    assert (result.lo, result.hi) == pytest.approx((0.5 - half, 0.5 + half))


def test_t_interval_by_hand() -> None:
    half = stats.t.ppf(0.975, 2) / np.sqrt(3)  # values 1, 2, 3: mean 2, sd 1
    result = t_interval([1.0, 2.0, 3.0], unit="seeds")
    assert (result.lo, result.hi) == pytest.approx((2 - half, 2 + half))


def test_welch_interval_matches_scipy() -> None:
    a, b = np.array([1.0, 2.0, 4.0, 5.0]), np.array([0.5, 0.6, 0.9])
    expected = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    result = welch_interval(a, b, unit="seeds")
    assert (result.lo, result.hi) == pytest.approx((expected.low, expected.high))


def test_welch_interval_of_two_constant_samples_is_the_difference() -> None:
    result = welch_interval([2.0, 2.0], [1.5, 1.5], unit="seeds")
    assert (result.lo, result.hi) == (0.5, 0.5)


def test_range_is_min_and_max() -> None:
    result = range_interval([0.7, 0.2, 0.9], unit="blocks")
    assert (result.lo, result.hi) == (0.2, 0.9)


# --- medians per column, and CSV rows ------------------------------------------------

def test_median_band_matches_the_single_column_bootstrap() -> None:
    values = np.random.default_rng(3).normal(size=(15, 3))
    values[:, 1] = np.nan
    values[2:5, 2] = np.nan
    band = bootstrap_median_band(values, seed=4, unit="trials", n_resamples=200)
    for column in (0, 2):
        single = bootstrap_pooled_median(values[:, [column]], seed=4, unit="trials", n_resamples=200)
        assert band.at(column) == single
        assert band.estimate[column] == np.nanmedian(values[:, column])
    assert np.isnan(band.estimate[1]) and np.isnan(band.lo[1]) and band.label == "bootstrap over trials"


def test_flat_row_never_separates_a_value_from_its_label() -> None:
    row = flat_row(Estimate("fraction of fits", 0.3, Interval(0.1, 0.5, "trials", "bootstrap"), 12))
    assert row == {"quantity": "fraction of fits", "value": 0.3, "value_lo": 0.1, "value_hi": 0.5,
                   "value_interval": "bootstrap over trials", "n": 12}


def test_flat_row_spells_out_a_missing_interval() -> None:
    @dataclasses.dataclass(frozen=True)
    class Row:
        median: float
        median_interval: Interval | None

    row = flat_row(Row(3.0, None))
    assert row["median_interval"] == "none" and np.isnan(row["median_lo"]) and np.isnan(row["median_hi"])
