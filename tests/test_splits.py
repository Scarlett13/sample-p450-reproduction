"""Tests for src/splits.py, including spec test 2.6.3 (test_cv_groups_disjoint)."""

import inspect
import logging
from pathlib import Path

import numpy as np
import pytest

from src import splits
from src.dataset import load_study_set
from src.splits import (
    block_holdout,
    buffered_grouped_cv,
    complete_linkage_groups,
    iter_block_holdouts,
    random_kfold,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
N_ROWS = 518


@pytest.fixture(scope="module")
def blocks() -> np.ndarray:
    return load_study_set(DATA_DIR).blocks


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Block-Hamming distance between every row of a and every row of b."""
    return (a[:, None, :] != b[None, :, :]).sum(axis=2)


@pytest.fixture(scope="module")
def folds(blocks: np.ndarray) -> list:
    return buffered_grouped_cv(blocks, seed=0)


def test_cluster_count_and_max_size(blocks: np.ndarray) -> None:
    groups = complete_linkage_groups(blocks)
    sizes = np.bincount(groups)
    sizes = sizes[sizes > 0]
    assert 185 <= len(sizes) <= 215
    assert sizes.max() <= 5


def test_clusters_have_diameter_at_most_two(blocks: np.ndarray) -> None:
    groups = complete_linkage_groups(blocks)
    for group in np.unique(groups):
        members = blocks[groups == group]
        assert _distances(members, members).max() <= 2


def test_default_is_ten_folds(folds: list) -> None:
    assert len(folds) == 10


def test_buffered_folds_keep_distance_two(blocks: np.ndarray, folds: list) -> None:
    for train_idx, test_idx, _ in folds:
        assert _distances(blocks[train_idx], blocks[test_idx]).min() >= 2


def test_cv_groups_disjoint(blocks: np.ndarray, folds: list) -> None:
    """Spec test 2.6.3: no group on both sides, and distance >= 2."""
    groups = complete_linkage_groups(blocks)
    for train_idx, test_idx, _ in folds:
        assert not set(groups[train_idx]) & set(groups[test_idx])
        assert _distances(blocks[train_idx], blocks[test_idx]).min() >= 2


def test_test_folds_cover_all_rows_once(folds: list) -> None:
    all_test = np.concatenate([test_idx for _, test_idx, _ in folds])
    assert len(all_test) == N_ROWS
    assert set(all_test.tolist()) == set(range(N_ROWS))


def test_train_and_test_disjoint(folds: list) -> None:
    for train_idx, test_idx, _ in folds:
        assert not set(train_idx.tolist()) & set(test_idx.tolist())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_buffered_out_counts_in_expected_range(blocks: np.ndarray, seed: int) -> None:
    for train_idx, test_idx, n_buffered_out in buffered_grouped_cv(blocks, seed=seed):
        train_before = N_ROWS - len(test_idx)
        assert n_buffered_out == train_before - len(train_idx)
        assert 0.05 <= n_buffered_out / train_before <= 0.30


def test_same_seed_gives_identical_folds(blocks: np.ndarray) -> None:
    first = buffered_grouped_cv(blocks, seed=7)
    second = buffered_grouped_cv(blocks, seed=7)
    for (tr1, te1, n1), (tr2, te2, n2) in zip(first, second, strict=True):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(te1, te2)
        assert n1 == n2


def test_different_seed_gives_different_folds(blocks: np.ndarray) -> None:
    first = buffered_grouped_cv(blocks, seed=7)
    second = buffered_grouped_cv(blocks, seed=8)
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(first, second))


def test_seed_is_required() -> None:
    for function in (buffered_grouped_cv, random_kfold):
        seed = inspect.signature(function).parameters["seed"]
        assert seed.default is inspect.Parameter.empty
        assert seed.kind is inspect.Parameter.KEYWORD_ONLY


def _check_holdout(blocks: np.ndarray, held_block: int, held_parent: int, train_idx, test_idx) -> None:
    assert not set(train_idx.tolist()) & set(test_idx.tolist())
    assert set(train_idx.tolist()) | set(test_idx.tolist()) == set(range(len(blocks)))
    assert np.all(blocks[test_idx, held_block] == held_parent)
    assert not np.any(blocks[train_idx, held_block] == held_parent)
    full = _distances(blocks[train_idx], blocks[test_idx])
    others = np.delete(blocks, held_block, axis=1)
    without_held = _distances(others[train_idx], others[test_idx])
    # A distance-1 pair must agree on every block except held_block.
    assert np.all(without_held[full == 1] == 0)


def test_all_24_holdouts_differ_only_at_held_block(blocks: np.ndarray) -> None:
    holdouts = list(iter_block_holdouts(blocks, min_test=0))
    assert len(holdouts) == 24
    for held_block, held_parent, train_idx, test_idx in holdouts:
        _check_holdout(blocks, held_block, held_parent, train_idx, test_idx)


def test_block_holdout_direct_call(blocks: np.ndarray) -> None:
    train_idx, test_idx = block_holdout(blocks, held_block=0, held_parent=1)
    assert len(test_idx) == 65
    _check_holdout(blocks, 0, 1, train_idx, test_idx)


def test_small_holdout_is_skipped_and_logged(blocks: np.ndarray, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=splits.__name__):
        holdouts = list(iter_block_holdouts(blocks))
    combos = {(held_block, held_parent) for held_block, held_parent, _, _ in holdouts}
    assert len(combos) == 23
    assert (3, 2) not in combos
    skip_messages = [r.getMessage() for r in caplog.records if "skip" in r.getMessage().lower()]
    assert len(skip_messages) == 1
    assert "block 3" in skip_messages[0] and "parent 2" in skip_messages[0]
    assert "2 test rows" in skip_messages[0]


def test_random_kfold_is_labelled_leaky_and_covers_rows(blocks: np.ndarray) -> None:
    assert "leaky" in random_kfold.__doc__.lower()
    folds = random_kfold(blocks, seed=0)
    all_test = np.concatenate([test_idx for _, test_idx in folds])
    assert sorted(all_test.tolist()) == list(range(N_ROWS))


def test_no_function_takes_labels() -> None:
    """Smell test only; splits are built from blocks alone (spec 2.1)."""
    public = (complete_linkage_groups, buffered_grouped_cv, block_holdout, iter_block_holdouts, random_kfold)
    for function in public:
        for name in inspect.signature(function).parameters:
            lowered = name.lower()
            assert "y" not in lowered.split("_"), f"{function.__name__}({name})"
            assert not any(word in lowered for word in ("label", "active", "t50")), f"{function.__name__}({name})"


# --- the buffer tripwire (spec 2.1): logged for every fold, raises outside 5-30% ---

def test_tripwire_range_is_five_to_thirty_percent() -> None:
    assert splits.BUFFERED_SHARE_RANGE == (0.05, 0.30)


@pytest.mark.parametrize("n_folds", [2, 100])
def test_tripwire_raises_outside_the_range(blocks: np.ndarray, n_folds: int) -> None:
    """Real folds that breach it: 2 folds buffer out too much, 100 folds too little."""
    with pytest.raises(ValueError, match=r"buffered-out share expected 5%-30%"):
        buffered_grouped_cv(blocks, n_folds=n_folds, seed=0)


def test_buffered_share_is_logged_for_every_fold(blocks: np.ndarray, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=splits.__name__):
        folds = buffered_grouped_cv(blocks, seed=0)
    lines = [r.getMessage() for r in caplog.records if "buffered out" in r.getMessage()]
    assert len(lines) == 10
    for number, (line, (train_idx, test_idx, n_out)) in enumerate(zip(lines, folds, strict=True)):
        share = 100 * n_out / (N_ROWS - len(test_idx))
        assert line == (f"fold {number}: {len(test_idx)} test, {len(train_idx)} train kept, "
                        f"{n_out} buffered out ({share:.1f}% of train)")


# --- cluster-count band (spec 2.1) ------------------------------------------------

def test_cluster_band_and_count_in_our_row_order(blocks: np.ndarray) -> None:
    assert splits.CLUSTER_COUNT_RANGE == (185, 215)
    assert len(np.unique(complete_linkage_groups(blocks))) == 198
