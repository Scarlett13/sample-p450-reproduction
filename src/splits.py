"""Train/test splits for the model-quality study (spec section 2.1a).

Everything here works on the (n, 8) block matrix alone, values 1..3. No label
is ever read. The distance between two chimeras is the number of blocks at
which their parents differ (block-Hamming distance).

Grouped CV clusters the rows with complete linkage cut at distance <= 2, so
every cluster has diameter <= 2. Do NOT use single linkage: at distance <= 1
it yields one component of 428 rows, at <= 2 a single component of all 518.
Both are unusable.

Complete linkage on this data has many tied distances, so the cluster count
depends on row order: over 1,000 random row orders it runs from 188 to 212.
With the name-sorted rows of StudySet it is 198. The often-quoted 196 comes
from the reference's row order, which sorts actives by T50 and so depends on
labels. We therefore hard-assert only the largest cluster size (<= 5), check
the count against [185, 215] to catch a library change, and log the exact value.

Clustering alone does not give a train-test distance >= 2 (spec 2.1 asks for
it): two rows in different clusters can still differ at a single block. So
after GroupKFold every train row within distance 1 of any test row is
dropped from that fold's train side ("buffering"). Test rows are never dropped.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import GroupKFold, KFold

logger = logging.getLogger(__name__)

CLUSTER_CUT = 2
MAX_CLUSTER_SIZE = 5
CLUSTER_COUNT_RANGE = (185, 215)
MIN_TRAIN_TEST_DISTANCE = 2
BUFFERED_SHARE_RANGE = (0.05, 0.30)  # for 10 folds the observed share is 6.6-16.8%


class CVFold(NamedTuple):
    train_idx: np.ndarray
    test_idx: np.ndarray
    n_buffered_out: int


def _require(condition: bool, message: str) -> None:
    """Raise AssertionError explicitly, so the check survives python -O."""
    if not condition:
        raise AssertionError(message)


def _pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Block-Hamming distance between every row of a and every row of b."""
    return (a[:, None, :] != b[None, :, :]).sum(axis=2)


def _check_blocks(blocks: np.ndarray) -> np.ndarray:
    blocks = np.asarray(blocks)
    _require(blocks.ndim == 2, f"blocks: expected a 2-D matrix, got shape {blocks.shape}")
    _require(np.isin(blocks, (1, 2, 3)).all(), "blocks: expected values in {1, 2, 3}")
    return blocks


def complete_linkage_groups(blocks: np.ndarray) -> np.ndarray:
    """Cluster rows by complete linkage cut at distance <= 2 (spec 2.1a).

    Returns one integer group label per row. Raises if any cluster has more
    than 5 rows or the cluster count falls outside [185, 215].
    """
    blocks = _check_blocks(blocks)
    distances = _pairwise_distances(blocks, blocks).astype(np.float64)
    tree = linkage(squareform(distances, checks=False), method="complete")
    groups = fcluster(tree, t=CLUSTER_CUT, criterion="distance")

    sizes = np.bincount(groups)[1:]
    n_clusters = int((sizes > 0).sum())
    logger.info("complete linkage <= %d: %d clusters, largest %d", CLUSTER_CUT, n_clusters, sizes.max())
    _require(sizes.max() <= MAX_CLUSTER_SIZE, (
        f"largest cluster: expected <= {MAX_CLUSTER_SIZE}, got {sizes.max()}"
    ))
    low, high = CLUSTER_COUNT_RANGE
    _require(low <= n_clusters <= high, f"cluster count: expected {low}-{high}, got {n_clusters}")
    return groups


def buffered_grouped_cv(blocks: np.ndarray, n_folds: int = 10, *, seed: int) -> list[CVFold]:
    """Grouped K-fold CV with a distance buffer (spec 2.1a, test 2.6.3).

    Whole clusters go to one fold (GroupKFold, shuffled by seed). Then every
    train row within distance 1 of any test row is dropped from train. For
    each fold this asserts disjoint groups and a train-test distance >= 2, and
    raises if the dropped share of the train side is outside 5-30%.
    Over all folds it asserts the test folds cover every row exactly once.
    """
    blocks = _check_blocks(blocks)
    groups = complete_linkage_groups(blocks)
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(blocks, groups=groups)):
        _require(not set(groups[train_idx]) & set(groups[test_idx]), f"fold {fold}: a group is on both sides")
        too_close = _pairwise_distances(blocks[train_idx], blocks[test_idx]).min(axis=1) < MIN_TRAIN_TEST_DISTANCE
        kept_idx = train_idx[~too_close]
        n_buffered_out = int(too_close.sum())

        share = n_buffered_out / len(train_idx)
        logger.info(
            "fold %d: %d test, %d train kept, %d buffered out (%.1f%% of train)",
            fold, len(test_idx), len(kept_idx), n_buffered_out, 100 * share,
        )
        low, high = BUFFERED_SHARE_RANGE
        if not low <= share <= high:
            raise ValueError(f"fold {fold}: buffered-out share expected {low:.0%}-{high:.0%}, got {share:.1%}")
        min_distance = _pairwise_distances(blocks[kept_idx], blocks[test_idx]).min()
        _require(min_distance >= MIN_TRAIN_TEST_DISTANCE, (
            f"fold {fold}: train-test distance expected >= {MIN_TRAIN_TEST_DISTANCE}, got {min_distance}"
        ))
        folds.append(CVFold(kept_idx, test_idx, n_buffered_out))

    all_test = np.sort(np.concatenate([fold.test_idx for fold in folds]))
    _require(np.array_equal(all_test, np.arange(len(blocks))), "test folds must cover every row exactly once")
    return folds


def block_holdout(blocks: np.ndarray, held_block: int, held_parent: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out every chimera with held_parent at held_block (spec 2.1a).

    test = rows with blocks[:, held_block] == held_parent; train = the rest.

    There is deliberately no train-test distance >= 2 check here. Every train
    row differs from every test row at held_block, by construction, so a pair
    at distance 1 differs only at held_block. Such a train row supplies the
    background the prediction is made against, not the answer: the model has
    never seen held_parent at held_block. This asserts exactly that property,
    plus disjointness, full coverage, and that no train row carries
    held_parent at held_block.
    """
    blocks = _check_blocks(blocks)
    _require(0 <= held_block < blocks.shape[1], f"held_block: expected 0-{blocks.shape[1] - 1}, got {held_block}")
    _require(held_parent in (1, 2, 3), f"held_parent: expected 1, 2 or 3, got {held_parent}")

    is_test = blocks[:, held_block] == held_parent
    test_idx = np.flatnonzero(is_test)
    train_idx = np.flatnonzero(~is_test)
    _require(len(test_idx) > 0, f"block {held_block} parent {held_parent}: no test rows")
    _require(len(train_idx) + len(test_idx) == len(blocks), "train and test must cover every row")
    _require(not np.any(blocks[train_idx, held_block] == held_parent), "a train row carries the held parent")

    full = _pairwise_distances(blocks[train_idx], blocks[test_idx])
    others = np.delete(blocks, held_block, axis=1)
    without_held = _pairwise_distances(others[train_idx], others[test_idx])
    _require(np.all(without_held[full == 1] == 0), (
        f"block {held_block} parent {held_parent}: a distance-1 pair differs outside the held block"
    ))
    return train_idx, test_idx


def iter_block_holdouts(
    blocks: np.ndarray, min_test: int = 20
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (held_block, held_parent, train_idx, test_idx) for all 24 holdouts.

    Combinations with fewer than min_test test rows are skipped, and every
    skip is logged with its reason (block 3 / parent 2 has only 2 rows).
    """
    blocks = _check_blocks(blocks)
    for held_block in range(blocks.shape[1]):
        for held_parent in (1, 2, 3):
            n_test = int((blocks[:, held_block] == held_parent).sum())
            if n_test < min_test:
                logger.warning(
                    "skipping block %d parent %d: %d test rows, fewer than min_test=%d",
                    held_block, held_parent, n_test, min_test,
                )
                continue
            train_idx, test_idx = block_holdout(blocks, held_block, held_parent)
            yield held_block, held_parent, train_idx, test_idx


def random_kfold(blocks: np.ndarray, n_folds: int = 10, *, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plain shuffled KFold: the LEAKY BASELINE.

    Near-identical chimeras land on both sides, so its scores are inflated.
    It is only ever drawn as a labelled reference line next to the grouped
    and block-holdout results, and is never used as a result on its own
    (spec 2.1: "never a random split").
    """
    blocks = _check_blocks(blocks)
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(blocks))
