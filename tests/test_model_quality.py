"""Tests for src/model_quality.py: pooled out-of-fold metrics (spec 2.1, 4)."""

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src import model_quality
from src.dataset import load_study_set
from src.features import encode
from src.model_quality import (
    CV_SEEDS,
    INTERVAL_NOTE,
    MetricRow,
    MetricTable,
    classification_metrics,
    evaluate_block_holdout,
    evaluate_cv,
    pooled_metrics,
    pooled_predictions,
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
    assert summary["low"] == pytest.approx(2 - half) and summary["high"] == pytest.approx(2 + half)
    assert summary["interval"] == "t-interval over seeds"
    assert summary["note"] == INTERVAL_NOTE
    assert "NOT sampling variation of the 518" in INTERVAL_NOTE


def test_block_summary_is_a_range_with_all_values() -> None:
    values = [0.5, 0.9, 0.7, 0.6, 0.8, 0.55, 0.65, 0.75]
    table = MetricTable("block_holdout", tuple(_row("block_holdout", f"block {b}", v)
                                               for b, v in enumerate(values)))
    (summary,) = table.summary()
    assert summary["interval"] == "min-max over the 8 blocks (not a CI)"
    assert (summary["low"], summary["high"]) == (0.5, 0.9)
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
