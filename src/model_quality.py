"""Model-quality study on pooled out-of-fold predictions (spec 2.1a, 3.3, 4).

Every metric is computed once over pooled predictions, never averaged over
folds: each row is predicted by the model of the fold that held it out.
Three splits, each in its own table, never mixed:
- buffered grouped 10-fold: all 518 rows pooled, per seed 0..9.
- block-holdout: per block, its three parent holdouts partition the rows, so
  each row is predicted once (block 3 has 516: parent 2 is excluded). One
  pooled value per block. Holdouts under 20 test rows or 5 actives are
  skipped and listed (spec 2.1).
- plain random 10-fold, the LEAKY BASELINE, per seed 0..9: a contrast only.
Intervals (spec 2.1, 4), two kinds that are never merged into one number:
- split-to-split, on the summary row: a t-interval of the mean over the 10
  seeds, or the min-max range over the 8 blocks (the whole population, so not
  a CI) with all 8 values (INTERVAL_NOTE).
- sequence sampling, on each per-seed or per-block row: a Wilson interval of
  accuracy, precision and recall from that row's own counts. Balanced accuracy
  and AUROC are not simple fractions, so they get none.
The leaky gap (spec 2.1) is a result of its own: random 10-fold minus buffered
grouped 10-fold, with a Welch interval, because the two splits' seeds are
unrelated. Every fit is recorded and logged at INFO, warnings included.
Models: the GP pair and the baselines (spec 2.2). The classifier is trained
on every training row, the regressor on its active rows, and regression
metrics use active test rows only (spec 4).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from src.acquisition import POSITIVE_THRESHOLD
from src.dataset import StudySet
from src.diagnostics import fit_record
from src.intervals import Interval, range_interval, t_interval, welch_interval, wilson_interval
from src.models import (
    convergence_warnings,
    fit_classifier,
    fit_logistic_baseline,
    fit_regressor,
    fit_ridge_baseline,
)
from src.splits import buffered_grouped_cv, iter_block_holdouts, random_kfold

logger = logging.getLogger(__name__)

CV_SEEDS = tuple(range(10))
MIN_HOLDOUT_TEST = 20
MIN_HOLDOUT_ACTIVES = 5
MODELS = {"gp": (fit_classifier, fit_regressor), "baseline": (fit_logistic_baseline, fit_ridge_baseline)}
SPLIT_LABELS = {
    "buffered_grouped_cv": "buffered grouped 10-fold",
    "block_holdout": "block-holdout (23 usable holdouts, pooled per block)",
    "random_kfold": "plain random 10-fold - LEAKY BASELINE, a contrast only, never a result",
}
INTERVAL_NOTE = ("split-to-split variation only, NOT sampling variation of the 518 sequences; "
                 "this is not a confidence interval on the model's accuracy")
WILSON_NOTE = "sequence sampling within this one replicate, NOT split-to-split variation"
GAP_METRICS = ("balanced_accuracy", "auroc", "mae", "rmse", "pearson_r", "spearman_rho")  # headline, spec 4
LEAKY_GAP = "leaky gap: plain random 10-fold minus buffered grouped 10-fold"


def rate_intervals(metrics: dict[str, float]) -> dict[str, Interval]:
    """Wilson intervals of the classification rates, from one row's own counts (spec 4)."""
    tp, tn, fp, fn = (int(metrics[k]) for k in ("tp", "tn", "fp", "fn"))
    return {
        "accuracy": wilson_interval(tp + tn, tp + tn + fp + fn, unit="sequences"),
        "precision": wilson_interval(tp, tp + fp, unit="sequences"),
        "recall": wilson_interval(tp, tp + fn, unit="sequences"),
    }


def classification_metrics(active: np.ndarray, p_active: np.ndarray) -> dict[str, float]:
    """Spec 4, model A. Predicted active when p >= 0.5, the UCB-positive threshold."""
    active = np.asarray(active, dtype=bool)
    predicted = np.asarray(p_active) >= POSITIVE_THRESHOLD
    tn, fp, fn, tp = confusion_matrix(active, predicted, labels=[False, True]).ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(active, predicted)),
        "auroc": float(roc_auc_score(active, p_active)),
        "accuracy": float((tp + tn) / len(active)),
        "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "recall": float(tp / (tp + fn)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def regression_metrics(t50_true: np.ndarray, t50_pred: np.ndarray) -> dict[str, float]:
    """Spec 4, model B, on active rows only."""
    error = np.asarray(t50_pred) - np.asarray(t50_true)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "pearson_r": float(stats.pearsonr(t50_true, t50_pred).statistic),
        "spearman_rho": float(stats.spearmanr(t50_true, t50_pred).statistic),
    }


def pooled_metrics(active: np.ndarray, t50: np.ndarray, p_active: np.ndarray, t50_pred: np.ndarray) -> dict[str, float]:
    """Every metric once over the pooled rows passed in."""
    active = np.asarray(active, dtype=bool)
    metrics = {"n_rows": len(active), "n_active": int(active.sum())}
    metrics.update(classification_metrics(active, p_active))
    metrics.update(regression_metrics(np.asarray(t50)[active], np.asarray(t50_pred)[active]))
    return metrics


def pooled_predictions(
    features: np.ndarray, active: np.ndarray, t50: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]], model: str, *,
    split: str = "", replicate: str = "", fits: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """P(active) and predicted T50 per row, from the fold that held it out; nan if none did.

    Every fit is appended to fits and logged at INFO (spec 2.3).
    """
    fits = [] if fits is None else fits
    tested = np.concatenate([test for _, test in folds])
    if len(np.unique(tested)) != len(tested):
        raise ValueError("a row is held out more than once; pooling needs each row predicted once")
    fit_c, fit_r = MODELS[model]
    active = np.asarray(active, dtype=bool)
    p_active = np.full(len(active), np.nan)
    t50_pred = np.full(len(active), np.nan)
    for number, (train, test) in enumerate(folds):
        train_active = train[active[train]]
        classifier = fit_c(features[train], active[train])
        regressor = fit_r(features[train_active], t50[train_active])
        p_active[test] = classifier.predict_proba(features[test])[:, 1]
        t50_pred[test] = regressor.predict(features[test])
        for name, fitted, n_fitted in (("classifier", classifier, len(train)),
                                       ("regressor", regressor, len(train_active))):
            fits.append({"split": split, "replicate": replicate, "fold": number, "model_set": model,
                         **_fit_row(fitted, name, len(train), n_fitted)})
            logger.info("model-quality fit: %s", fits[-1])
    return p_active, t50_pred


def _fit_row(fitted, name: str, n_train: int, n_fitted: int) -> dict:
    """One fit's record. Only a GP has kernel values; warnings are counted for every model."""
    row = {"model": name, "n_train": n_train, "n_fitted": n_fitted, "sigma_0": np.nan, "noise_level": np.nan,
           "noise_at_lower_bound": False, "noise_at_upper_bound": False,
           "convergence_warnings": len(convergence_warnings(fitted))}
    if isinstance(fitted, (GaussianProcessClassifier, GaussianProcessRegressor)):
        record = fit_record(fitted, model_name=name, round_number=0, n_revealed=n_train, n_fitted=n_fitted)
        row.update({key: getattr(record, key) for key in row if key not in ("model", "n_train")})
    return row


@dataclass(frozen=True)
class MetricRow:
    split: str
    model: str
    replicate: str  # "seed 3" or "block 5"
    metrics: dict[str, float]


@dataclass(frozen=True)
class MetricTable:
    """Rows of exactly one split; constructing a mixed table raises."""

    split: str
    rows: tuple[MetricRow, ...]
    fits: tuple[dict, ...] = ()

    def __post_init__(self) -> None:
        if self.split not in SPLIT_LABELS:
            raise ValueError(f"unknown split {self.split!r}; expected one of {sorted(SPLIT_LABELS)}")
        mixed = {row.split for row in self.rows} - {self.split}
        if mixed:
            raise ValueError(f"a {self.split} table cannot hold rows of split {sorted(mixed)}")

    @property
    def label(self) -> str:
        return SPLIT_LABELS[self.split]

    def replicate_rows(self) -> list[dict]:
        """One row per seed or block, each rate with its own Wilson interval (spec 4)."""
        out = []
        for row in self.rows:
            flat = {"split": row.split, "model": row.model, "replicate": row.replicate, **row.metrics}
            if "tp" in row.metrics:
                for name, interval in rate_intervals(row.metrics).items():
                    flat.update(interval.columns(name))
                flat["wilson_note"] = WILSON_NOTE
            out.append(flat)
        return out

    def summary(self) -> list[dict]:
        """Per model and metric: mean and split-to-split interval, with what it measures."""
        out = []
        for model in dict.fromkeys(row.model for row in self.rows):
            rows = [row for row in self.rows if row.model == model]
            for metric in rows[0].metrics:
                values = [row.metrics[metric] for row in rows]
                interval = (range_interval(values, unit="blocks") if self.split == "block_holdout"
                            else t_interval(values, unit="seeds"))
                out.append({"split": self.split, "split_label": self.label, "model": model, "metric": metric,
                            "mean": float(np.mean(values)), **interval.columns("mean"), "values": values,
                            "note": INTERVAL_NOTE})
        return out


def leaky_gap(random_table: MetricTable, grouped_table: MetricTable) -> list[dict]:
    """The named leaky gap per model and headline metric (spec 2.1): random minus grouped.

    Positive for AUROC, balanced accuracy and correlations, or negative for
    MAE and RMSE, means the leaky split looks better than it should.
    """
    if (random_table.split, grouped_table.split) != ("random_kfold", "buffered_grouped_cv"):
        raise ValueError("leaky_gap needs the random_kfold table and the buffered_grouped_cv table, in that order")
    out = []
    for model in dict.fromkeys(row.model for row in random_table.rows):
        for metric in GAP_METRICS:
            leaky, grouped = ([row.metrics[metric] for row in table.rows if row.model == model]
                              for table in (random_table, grouped_table))
            gap = float(np.mean(leaky) - np.mean(grouped))
            out.append({"result": LEAKY_GAP, "model": model, "metric": metric,
                        "random_mean": float(np.mean(leaky)), "grouped_mean": float(np.mean(grouped)),
                        "gap": gap, **welch_interval(leaky, grouped, unit="seeds").columns("gap"),
                        "note": INTERVAL_NOTE})
    return out


def evaluate_cv(
    features: np.ndarray, study: StudySet, split: str, *,
    seeds: Sequence[int] = CV_SEEDS, models: Sequence[str] = tuple(MODELS),
) -> MetricTable:
    """Buffered grouped or random 10-fold: one pooled row per model and seed."""
    rows, fits = [], []
    for seed in seeds:
        if split == "buffered_grouped_cv":
            folds = [(f.train_idx, f.test_idx) for f in buffered_grouped_cv(study.blocks, seed=seed)]
        elif split == "random_kfold":
            folds = random_kfold(study.blocks, seed=seed)
        else:
            raise ValueError(f"evaluate_cv handles the two 10-fold splits, not {split!r}")
        for model in models:
            p_active, t50_pred = pooled_predictions(features, study.active, study.t50, folds, model,
                                                    split=split, replicate=f"seed {seed}", fits=fits)
            rows.append(MetricRow(split, model, f"seed {seed}",
                                  pooled_metrics(study.active, study.t50, p_active, t50_pred)))
    return MetricTable(split, tuple(rows), tuple(fits))


def out_of_fold_t50(
    features: np.ndarray, study: StudySet, *, seed: int, model: str = "gp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, measured and predicted T50 of the active sequences, from one buffered grouped 10-fold assignment.

    The same folds and fits as that seed's row of evaluate_cv, so its
    regression metrics are the stored ones (spec 2.1a, 3.3). Only active rows
    have a measured T50, so only they are returned.
    """
    folds = [(f.train_idx, f.test_idx) for f in buffered_grouped_cv(study.blocks, seed=seed)]
    _, t50_pred = pooled_predictions(features, study.active, study.t50, folds, model,
                                     split="buffered_grouped_cv", replicate=f"seed {seed}")
    rows = np.flatnonzero(study.active)
    return rows, study.t50[rows], t50_pred[rows]


def _usable_holdouts(study: StudySet) -> tuple[dict[int, list], list[str]]:
    """Holdouts with at least 20 test rows and 5 actives, per block; and why the others were skipped.

    iter_block_holdouts applies and logs the test-size limit. It never sees a
    label, so the active-count limit is applied, and logged, here.
    """
    usable: dict[int, list] = {block: [] for block in range(study.blocks.shape[1])}
    offered, skipped = set(), []
    for block, parent, train, test in iter_block_holdouts(study.blocks, min_test=MIN_HOLDOUT_TEST):
        offered.add((block, parent))
        n_active = int(study.active[test].sum())
        if n_active < MIN_HOLDOUT_ACTIVES:
            skipped.append(f"block {block} parent {parent}: {n_active} actives, fewer than {MIN_HOLDOUT_ACTIVES}")
            logger.warning("skipping %s", skipped[-1])
        else:
            usable[block].append((train, test))
    for block in usable:
        for parent in (1, 2, 3):
            if (block, parent) not in offered:
                n_test = int((study.blocks[:, block] == parent).sum())
                skipped.append(f"block {block} parent {parent}: {n_test} test rows, fewer than {MIN_HOLDOUT_TEST}")
    return usable, sorted(skipped)


def evaluate_block_holdout(
    features: np.ndarray, study: StudySet, *, models: Sequence[str] = tuple(MODELS),
) -> tuple[MetricTable, list[str]]:
    """Block-holdout pooled per block; returns the table and the skipped holdouts."""
    usable, skipped = _usable_holdouts(study)
    rows, fits = [], []
    for block, folds in usable.items():
        tested = np.concatenate([test for _, test in folds])
        for model in models:
            p_active, t50_pred = pooled_predictions(features, study.active, study.t50, folds, model,
                                                    split="block_holdout", replicate=f"block {block}", fits=fits)
            rows.append(MetricRow("block_holdout", model, f"block {block}", pooled_metrics(
                study.active[tested], study.t50[tested], p_active[tested], t50_pred[tested])))
    return MetricTable("block_holdout", tuple(rows), tuple(fits)), skipped
