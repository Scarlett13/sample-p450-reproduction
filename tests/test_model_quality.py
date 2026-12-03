"""Tests for src/model_quality.py: pooled out-of-fold metrics (spec 2.1, 4)."""

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src import model_quality
from src import splits
from src.dataset import load_study_set
from src.features import encode
from src.model_quality import (
    CV_SEEDS,
    GAP_METRICS,
    INTERVAL_NOTE,
    LEAKY_GAP,
    MetricRow,
    MetricTable,
    classification_metrics,
    evaluate_block_holdout,
    evaluate_cv,
    leaky_gap,
    pooled_metrics,
    pooled_predictions,
    rate_intervals,
    regression_metrics,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def study():
    return load_study_set(DATA_DIR)


@pytest.fixture(scope="module")
def features(study):
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


# --- metrics on a tiny hand-worked example -------------------------------------

ACTIVE = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
P_ACTIVE = np.array([0.9, 0.6, 0.4, 0.7, 0.2, 0.1])
T50_TRUE = np.array([50.0, 55.0, 60.0, np.nan, np.nan, np.nan])
T50_PRED = np.array([52.0, 58.0, 57.0, 40.0, 41.0, 42.0])


def test_classification_metrics_by_hand() -> None:
    # p >= 0.5 -> predicted [1, 1, 0, 1, 0, 0]: TP 2, FN 1, FP 1, TN 2
    m = classification_metrics(ACTIVE, P_ACTIVE)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    # positive scores 0.9, 0.6, 0.4 vs negative 0.7, 0.2, 0.1: 3 + 2 + 2 of 9 pairs ordered right
    assert m["auroc"] == pytest.approx(7 / 9)


def test_regression_metrics_by_hand() -> None:
    # errors on the actives: +2, +3, -3
    m = regression_metrics(T50_TRUE[:3], T50_PRED[:3])
    assert m["mae"] == pytest.approx(8 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(22 / 3))
    # deviations: true (-5, 0, 5), predicted (-11/3, 7/3, 4/3): sum of products 25
    assert m["pearson_r"] == pytest.approx(25 / np.sqrt(50 * (121 + 49 + 16) / 9))
    # ranks true (1, 2, 3), predicted (1, 3, 2): rho = 1 - 6 * 2 / (3 * 8) = 0.5
    assert m["spearman_rho"] == pytest.approx(0.5)


def test_pooled_metrics_use_actives_only_for_regression() -> None:
    m = pooled_metrics(ACTIVE, T50_TRUE, P_ACTIVE, T50_PRED)
    assert m["n_rows"] == 6 and m["n_active"] == 3
    assert m["mae"] == pytest.approx(8 / 3)  # the 40-42 predictions for inactives never count
    assert m["auroc"] == pytest.approx(7 / 9)


# --- pooling --------------------------------------------------------------------

class _FakeClassifier:
    def __init__(self, n_train: int) -> None:
        self.n_train = n_train

    def predict_proba(self, features):
        p = np.full(len(features), self.n_train / 10)
        return np.column_stack([1 - p, p])


class _FakeRegressor:
    def predict(self, features):
        return 100.0 + features[:, 0]


def _fake_models(seen_train_rows: list) -> tuple:
    def fit_c(features, labels):
        seen_train_rows.append(features[:, 0].astype(int).tolist())
        return _FakeClassifier(len(labels))

    def fit_r(features, t50):
        return _FakeRegressor()

    return fit_c, fit_r


def test_each_row_is_predicted_by_the_fold_that_held_it_out(monkeypatch) -> None:
    seen: list = []
    monkeypatch.setitem(model_quality.MODELS, "fake", _fake_models(seen))
    features = np.arange(6, dtype=float)[:, None]  # feature 0 = row index
    folds = [(np.array([2, 3, 4, 5]), np.array([0, 1])), (np.array([0, 1, 4]), np.array([2, 3, 5]))]
    p_active, t50_pred = pooled_predictions(features, ACTIVE, T50_TRUE, folds, "fake")
    # rows 0, 1 come from fold 1 (4 train rows -> 0.4); rows 2, 3, 5 from fold 2 (3 -> 0.3)
    assert np.allclose(p_active, [0.4, 0.4, 0.3, 0.3, np.nan, 0.3], equal_nan=True)
    assert np.allclose(t50_pred, [100, 101, 102, 103, np.nan, 105], equal_nan=True)
    assert seen == [[2, 3, 4, 5], [0, 1, 4]], "a fold never trains on its own test rows"


def test_a_row_predicted_twice_raises() -> None:
    folds = [(np.array([2, 3]), np.array([0, 1])), (np.array([2, 3]), np.array([1]))]
    with pytest.raises(ValueError, match="more than once"):
        pooled_predictions(np.zeros((4, 1)), ACTIVE[:4], T50_TRUE[:4], folds, "baseline")


# --- tables never mix splits ----------------------------------------------------

def _row(split: str, replicate: str, value: float) -> MetricRow:
    return MetricRow(split=split, model="gp", replicate=replicate, metrics={"auroc": value})


def test_a_metric_table_rejects_rows_from_two_splits() -> None:
    with pytest.raises(ValueError, match="split"):
        MetricTable("buffered_grouped_cv", (_row("buffered_grouped_cv", "seed 0", 0.7),
                                            _row("random_kfold", "seed 0", 0.9)))


def test_a_metric_table_rejects_an_unknown_split() -> None:
    with pytest.raises(ValueError, match="split"):
        MetricTable("random", (_row("random", "seed 0", 0.7),))


def test_seed_summary_is_a_t_interval_labelled_as_split_variation() -> None:
    table = MetricTable("buffered_grouped_cv", tuple(_row("buffered_grouped_cv", f"seed {s}", v)
                                                     for s, v in enumerate([1.0, 2.0, 3.0])))
    (summary,) = table.summary()
    # mean 2, sd 1, n 3: half-width t(0.975, 2) / sqrt(3)
    half = stats.t.ppf(0.975, 2) / np.sqrt(3)
    assert summary["mean"] == 2.0
    assert summary["mean_lo"] == pytest.approx(2 - half) and summary["mean_hi"] == pytest.approx(2 + half)
    assert summary["mean_interval"] == "t-interval over seeds"
    assert summary["note"] == INTERVAL_NOTE
    assert "NOT sampling variation of the 518" in INTERVAL_NOTE


def test_block_summary_is_a_range_with_all_values() -> None:
    values = [0.5, 0.9, 0.7, 0.6, 0.8, 0.55, 0.65, 0.75]
    table = MetricTable("block_holdout", tuple(_row("block_holdout", f"block {b}", v)
                                               for b, v in enumerate(values)))
    (summary,) = table.summary()
    assert summary["mean_interval"] == "range over blocks"
    assert (summary["mean_lo"], summary["mean_hi"]) == (0.5, 0.9)
    assert summary["values"] == values


def test_every_table_has_one_labelled_split() -> None:
    assert "LEAKY BASELINE" in model_quality.SPLIT_LABELS["random_kfold"]
    assert set(model_quality.SPLIT_LABELS) == {"buffered_grouped_cv", "block_holdout", "random_kfold"}
    assert CV_SEEDS == tuple(range(10))


# --- the real splits, baseline models (fast) ---------------------------------------

def test_cv_tables_pool_all_518_rows_per_seed(study, features) -> None:
    for split in ("buffered_grouped_cv", "random_kfold"):
        table = evaluate_cv(features, study, split, seeds=(0, 1), models=("baseline",))
        assert table.split == split
        assert [row.replicate for row in table.rows] == ["seed 0", "seed 1"]
        assert all(row.metrics["n_rows"] == 518 and row.metrics["n_active"] == 187 for row in table.rows)


def test_block_holdout_pools_per_block_and_lists_skips(study, features) -> None:
    table, skipped = evaluate_block_holdout(features, study, models=("baseline",))
    assert table.split == "block_holdout"
    assert skipped == ["block 3 parent 2: 2 test rows, fewer than 20"]
    n_rows = {row.replicate: row.metrics["n_rows"] for row in table.rows}
    # every block's three parent holdouts partition the 518; block 3 loses parent 2's 2 rows
    assert n_rows == {f"block {b}": (516 if b == 3 else 518) for b in range(8)}


@pytest.mark.parametrize(("n_actives_left", "excluded"), [(4, True), (5, False)])
def test_holdout_under_five_actives_is_excluded_listed_and_logged(
        study, features, caplog, n_actives_left: int, excluded: bool) -> None:
    """Spec 2.1: a holdout with fewer than 5 actives is excluded, never silently."""
    held = np.flatnonzero(study.blocks[:, 0] == 1)  # block 0 / parent 1: 65 rows
    active = np.array(study.active)
    active[held] = False
    active[held[:n_actives_left]] = True
    t50 = np.where(active, np.where(np.isnan(study.t50), 50.0, study.t50), np.nan)
    few = dataclasses.replace(study, active=active, t50=t50)
    with caplog.at_level(logging.WARNING):
        table, skipped = evaluate_block_holdout(features, few, models=("baseline",))
    message = f"block 0 parent 1: {n_actives_left} actives, fewer than 5"
    assert (message in skipped) is excluded
    assert any(message in record.getMessage() for record in caplog.records) is excluded
    n_rows = {row.replicate: row.metrics["n_rows"] for row in table.rows}
    assert n_rows["block 0"] == (518 - len(held) if excluded else 518)


# --- Wilson per replicate row, never merged with the split-to-split interval (spec 4) ---

def test_rate_intervals_come_from_the_rows_own_counts() -> None:
    m = classification_metrics(ACTIVE, P_ACTIVE)  # TP 2, FN 1, FP 1, TN 2
    rates = rate_intervals(m)
    for name, successes, n in (("accuracy", 4, 6), ("precision", 2, 3), ("recall", 2, 3)):
        expected = stats.binomtest(successes, n).proportion_ci(0.95, method="wilson")
        assert (rates[name].lo, rates[name].hi) == pytest.approx((expected.low, expected.high)), name
        assert rates[name].label == "Wilson over sequences"


def test_wilson_is_on_replicate_rows_and_t_on_the_summary_only(study, features) -> None:
    table = evaluate_cv(features, study, "buffered_grouped_cv", seeds=(0, 1), models=("baseline",))
    for row in table.replicate_rows():
        assert row["accuracy_interval"] == "Wilson over sequences"
        assert "sequence sampling" in row["wilson_note"]
        assert "balanced_accuracy_interval" not in row and "auroc_interval" not in row
    for row in table.summary():
        assert row["mean_interval"] == "t-interval over seeds" and "split-to-split" in row["note"]
        assert not any("Wilson" in str(value) for value in row.values())


# --- the leaky gap is a named result (spec 2.1) --------------------------------------

def _gap_table(split: str, values: list[float]) -> MetricTable:
    return MetricTable(split, tuple(MetricRow(split, "gp", f"seed {s}", {m: v for m in GAP_METRICS})
                                    for s, v in enumerate(values)))


def test_leaky_gap_by_hand() -> None:
    leaky, grouped = [0.90, 0.92, 0.94], [0.80, 0.81, 0.85]
    rows = leaky_gap(_gap_table("random_kfold", leaky), _gap_table("buffered_grouped_cv", grouped))
    assert [r["metric"] for r in rows] == list(GAP_METRICS)
    assert GAP_METRICS == ("balanced_accuracy", "auroc", "mae", "rmse", "pearson_r", "spearman_rho")
    expected = stats.ttest_ind(leaky, grouped, equal_var=False).confidence_interval(0.95)
    for row in rows:
        assert row["result"] == LEAKY_GAP
        assert row["gap"] == pytest.approx(0.92 - 0.82)  # random minus grouped
        assert (row["gap_lo"], row["gap_hi"]) == pytest.approx((expected.low, expected.high))
        assert row["gap_interval"] == "Welch t-interval over seeds"


def test_leaky_gap_rejects_swapped_or_wrong_tables() -> None:
    random_table, grouped = _gap_table("random_kfold", [0.9, 0.8]), _gap_table("buffered_grouped_cv", [0.8, 0.7])
    for pair in ((grouped, random_table), (random_table, random_table),
                 (random_table, _gap_table("block_holdout", [0.8, 0.7]))):
        with pytest.raises(ValueError, match="leaky_gap"):
            leaky_gap(*pair)


# --- every model-quality fit is recorded, logged at INFO and its warnings counted (spec 2.3) ---

def test_every_fit_is_recorded_and_logged_at_info(study, features, caplog) -> None:
    folds = [(f.train_idx, f.test_idx) for f in splits.buffered_grouped_cv(study.blocks, seed=0)][:2]
    fits: list[dict] = []
    with caplog.at_level(logging.INFO, logger=model_quality.__name__):
        for model in ("gp", "baseline"):
            pooled_predictions(features, study.active, study.t50, folds, model, split="buffered_grouped_cv",
                               replicate="seed 0", fits=fits)
    assert [(f["model_set"], f["fold"], f["model"]) for f in fits] == [
        (s, k, m) for s in ("gp", "baseline") for k in (0, 1) for m in ("classifier", "regressor")]
    for fit in fits:
        assert np.isnan(fit["sigma_0"]) == (fit["model_set"] == "baseline")
        assert fit["n_train"] == len(folds[fit["fold"]][0])
    lines = [r for r in caplog.records if r.getMessage().startswith("model-quality fit")]
    assert len(lines) == 8 and {r.levelno for r in lines} == {logging.INFO}


def test_convergence_warnings_of_every_model_are_counted(monkeypatch) -> None:
    class Warned(_FakeRegressor):
        convergence_warnings_ = ("stopped early", "noise at bound")

    class WarnedClassifier(_FakeClassifier):
        convergence_warnings_ = ("stopped early",)

    monkeypatch.setitem(model_quality.MODELS, "fake", (lambda f, y: WarnedClassifier(len(y)), lambda f, t: Warned()))
    fits: list[dict] = []
    pooled_predictions(np.zeros((6, 1)), ACTIVE, T50_TRUE, [(np.arange(4), np.array([4, 5]))], "fake", fits=fits)
    assert [f["convergence_warnings"] for f in fits] == [1, 2]


def test_evaluations_carry_all_their_fits(study, features) -> None:
    table = evaluate_cv(features, study, "random_kfold", seeds=(0,), models=("baseline",))
    assert len(table.fits) == 20  # 10 folds, classifier and regressor
    block_table, _ = evaluate_block_holdout(features, study, models=("baseline",))
    assert len(block_table.fits) == 2 * 23  # 23 usable holdouts


# --- block-holdout uses the one shared loop (spec 2.1) ---------------------------------

def test_block_holdout_goes_through_iter_block_holdouts(study, features, monkeypatch) -> None:
    calls = []
    real = splits.iter_block_holdouts

    def spy(blocks, min_test=20):
        calls.append(min_test)
        return real(blocks, min_test=min_test)

    monkeypatch.setattr(model_quality, "iter_block_holdouts", spy)
    evaluate_block_holdout(features, study, models=("baseline",))
    assert calls == [20]


def test_small_holdout_skip_is_logged(study, features, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        evaluate_block_holdout(features, study, models=("baseline",))
    assert any("block 3 parent 2" in r.getMessage() and "2 test rows" in r.getMessage() for r in caplog.records)


# --- Fig 6: predicted against measured T50, one fold assignment, pooled out of fold ---

def test_out_of_fold_t50_is_the_regressor_half_of_the_stored_seed_metrics(study, features) -> None:
    """The figure's predictions are the ones behind the model-quality table, not a refit that differs."""
    rows, measured, predicted = model_quality.out_of_fold_t50(features, study, seed=0, model="gp")
    assert len(rows) == 187 and np.array_equal(rows, np.flatnonzero(study.active))
    assert np.array_equal(measured, study.t50[study.active])
    assert not np.isnan(predicted).any()
    table = evaluate_cv(features, study, "buffered_grouped_cv", seeds=(0,), models=("gp",))
    stored = table.rows[0].metrics
    assert regression_metrics(measured, predicted) == {key: stored[key] for key in ("mae", "rmse", "pearson_r",
                                                                                     "spearman_rho")}
