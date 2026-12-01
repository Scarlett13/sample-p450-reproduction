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
Intervals (decided with the user): over the 10 seeds, a t-interval of the
mean, since the seeds sample possible fold assignments; over the 8 blocks,
the min-max range and all 8 values, since the blocks are the whole
population of conditions, not a sample. Either way the interval shows
split-to-split variation only (INTERVAL_NOTE).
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from src.acquisition import POSITIVE_THRESHOLD
from src.dataset import StudySet
from src.models import fit_classifier, fit_logistic_baseline, fit_regressor, fit_ridge_baseline
from src.splits import block_holdout, buffered_grouped_cv, random_kfold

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
    folds: Sequence[tuple[np.ndarray, np.ndarray]], model: str,
) -> tuple[np.ndarray, np.ndarray]:
    """P(active) and predicted T50 per row, from the fold that held it out; nan if none did."""
    tested = np.concatenate([test for _, test in folds])
    if len(np.unique(tested)) != len(tested):
        raise ValueError("a row is held out more than once; pooling needs each row predicted once")
    fit_c, fit_r = MODELS[model]
    active = np.asarray(active, dtype=bool)
    p_active = np.full(len(active), np.nan)
    t50_pred = np.full(len(active), np.nan)
    for train, test in folds:
        p_active[test] = fit_c(features[train], active[train]).predict_proba(features[test])[:, 1]
        train_active = train[active[train]]
        t50_pred[test] = fit_r(features[train_active], t50[train_active]).predict(features[test])
    return p_active, t50_pred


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

    def __post_init__(self) -> None:
        if self.split not in SPLIT_LABELS:
            raise ValueError(f"unknown split {self.split!r}; expected one of {sorted(SPLIT_LABELS)}")
        mixed = {row.split for row in self.rows} - {self.split}
        if mixed:
            raise ValueError(f"a {self.split} table cannot hold rows of split {sorted(mixed)}")

    @property
    def label(self) -> str:
        return SPLIT_LABELS[self.split]

    def summary(self) -> list[dict]:
        """Per model and metric: mean and interval, with what the interval measures."""
        out = []
        for model in dict.fromkeys(row.model for row in self.rows):
            rows = [row for row in self.rows if row.model == model]
            for metric in rows[0].metrics:
                values = [row.metrics[metric] for row in rows]
                out.append({"split": self.split, "split_label": self.label, "model": model,
                            "metric": metric, **_interval(self.split, values), "note": INTERVAL_NOTE})
        return out


def _interval(split: str, values: list[float]) -> dict:
    data = np.asarray(values, dtype=np.float64)
    if split == "block_holdout":
        return {"mean": float(data.mean()), "low": float(data.min()), "high": float(data.max()),
                "interval": "min-max over the 8 blocks (not a CI)", "values": list(values)}
    half = stats.t.ppf(0.975, len(data) - 1) * data.std(ddof=1) / np.sqrt(len(data))
    return {"mean": float(data.mean()), "low": float(data.mean() - half), "high": float(data.mean() + half),
            "interval": "t-interval over seeds", "values": list(values)}


def evaluate_cv(
    features: np.ndarray, study: StudySet, split: str, *,
    seeds: Sequence[int] = CV_SEEDS, models: Sequence[str] = tuple(MODELS),
) -> MetricTable:
    """Buffered grouped or random 10-fold: one pooled row per model and seed."""
    rows = []
    for seed in seeds:
        if split == "buffered_grouped_cv":
            folds = [(f.train_idx, f.test_idx) for f in buffered_grouped_cv(study.blocks, seed=seed)]
        elif split == "random_kfold":
            folds = random_kfold(study.blocks, seed=seed)
        else:
            raise ValueError(f"evaluate_cv handles the two 10-fold splits, not {split!r}")
        for model in models:
            p_active, t50_pred = pooled_predictions(features, study.active, study.t50, folds, model)
            rows.append(MetricRow(split, model, f"seed {seed}",
                                  pooled_metrics(study.active, study.t50, p_active, t50_pred)))
    return MetricTable(split, tuple(rows))


def evaluate_block_holdout(
    features: np.ndarray, study: StudySet, *, models: Sequence[str] = tuple(MODELS),
) -> tuple[MetricTable, list[str]]:
    """Block-holdout pooled per block; returns the table and the skipped holdouts."""
    rows, skipped = [], []
    for block in range(study.blocks.shape[1]):
        folds = []
        for parent in (1, 2, 3):
            train, test = block_holdout(study.blocks, block, parent)
            n_active = int(study.active[test].sum())
            if len(test) < MIN_HOLDOUT_TEST:
                skipped.append(f"block {block} parent {parent}: {len(test)} test rows, fewer than {MIN_HOLDOUT_TEST}")
            elif n_active < MIN_HOLDOUT_ACTIVES:
                skipped.append(f"block {block} parent {parent}: {n_active} actives, fewer than {MIN_HOLDOUT_ACTIVES}")
                logger.warning("skipping %s", skipped[-1])
            else:
                folds.append((train, test))
        tested = np.concatenate([test for _, test in folds])
        for model in models:
            p_active, t50_pred = pooled_predictions(features, study.active, study.t50, folds, model)
            rows.append(MetricRow("block_holdout", model, f"block {block}", pooled_metrics(
                study.active[tested], study.t50[tested], p_active[tested], t50_pred[tested])))
    return MetricTable("block_holdout", tuple(rows)), skipped
