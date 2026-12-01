"""One-hot encoding of chimeras over (block, alignment position, amino acid).

Spec section 2.2. The encoding is built from block assignments and the parental
alignment only. encode() takes no label argument, so it is leak-free by
construction (spec test 2.6.2).

- Every one of the 466 alignment positions is encoded (spec 2.2), as the
  reference does (ref: load_data.py L84-89). Each of the 259 constant positions
  gives one column that is 1 for every chimera; the 207 polymorphic positions
  give 487. Width 746. Under the DotProduct kernel the constant columns add a
  fixed +259 to every inner product, which acts as the model's intercept.
- Within a position, columns follow first appearance among parents 1, 2, 3
  (decided with the user; the spec does not fix the order).
  The reference iterates set(AAs), whose order changes between Python
  processes; a fixed order keeps the matrix bit-identical across processes
  (spec test 2.6.5). The kernel values are the same under either order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.dataset import N_BLOCKS, N_ONE_HOT_FEATURES, N_PARENTS, DataIntegrityError

AlignmentRow = tuple[int, int, Sequence[str]]


def _feature_columns(alignment: Sequence[AlignmentRow]) -> list[tuple[int, list[int]]]:
    """Return one (block, parents carrying the residue) pair per feature column.

    ref: load_data.py L84-89.
    """
    columns = []
    for _, block, residues in alignment:
        for residue in dict.fromkeys(residues):  # first-appearance order
            parents = [index + 1 for index, r in enumerate(residues) if r == residue]
            columns.append((block, parents))
    return columns


def _check_polymorphic_positions(polymorphic_positions: Sequence[int], alignment: Sequence[AlignmentRow]) -> None:
    """Refuse a polymorphic_positions list that does not match the alignment."""
    from_alignment = [position for position, _, residues in alignment if len(set(residues)) > 1]
    if sorted(polymorphic_positions) != from_alignment:
        raise DataIntegrityError(
            f"polymorphic positions do not match the alignment: expected "
            f"{len(from_alignment)} positions, got {len(polymorphic_positions)}"
        )


def encode(
    blocks: np.ndarray,
    polymorphic_positions: Sequence[int],
    alignment: Sequence[AlignmentRow],
) -> np.ndarray:
    """Return the (n, 746) one-hot feature matrix for n chimeras (spec 2.2).

    blocks: (n, 8) int array, the parent 1..3 chosen at each block.
    polymorphic_positions: checked against the alignment; every position is
        encoded either way (see module docstring).
    alignment: (position, block, residues of parents 1..3) per position.

    A column is 1 when the chimera's parent at that column's block carries
    that column's residue (ref: load_data.py L94-98).
    """
    blocks = np.asarray(blocks)
    if blocks.ndim != 2 or blocks.shape[1] != N_BLOCKS:
        raise DataIntegrityError(f"blocks: expected shape (n, {N_BLOCKS}), got {blocks.shape}")
    if not np.isin(blocks, np.arange(1, N_PARENTS + 1)).all():
        raise DataIntegrityError(f"blocks: expected values 1..{N_PARENTS}")
    _check_polymorphic_positions(polymorphic_positions, alignment)

    columns = _feature_columns(alignment)
    features = np.zeros((blocks.shape[0], len(columns)), dtype=np.float64)
    for column, (block, parents) in enumerate(columns):
        features[:, column] = np.isin(blocks[:, block], parents)

    expected_shape = (blocks.shape[0], N_ONE_HOT_FEATURES)
    if features.shape != expected_shape:
        raise DataIntegrityError(f"feature matrix: expected shape {expected_shape}, got {features.shape}")
    return features


def encode_compact(blocks: np.ndarray) -> np.ndarray:
    """The (n, 24) compact encoding, 8 blocks x 3 parents (spec 2.2; a sensitivity run only).

    Column 3 * block + (parent - 1) is 1 when the chimera takes that parent at
    that block. Every block weighs the same, unlike the 746-dim encoding, which
    weights a block by how many alignment positions it contains.
    """
    blocks = np.asarray(blocks)
    if blocks.ndim != 2 or blocks.shape[1] != N_BLOCKS:
        raise DataIntegrityError(f"blocks: expected shape (n, {N_BLOCKS}), got {blocks.shape}")
    if not np.isin(blocks, np.arange(1, N_PARENTS + 1)).all():
        raise DataIntegrityError(f"blocks: expected values 1..{N_PARENTS}")
    parents = np.arange(1, N_PARENTS + 1)
    return (blocks[:, :, None] == parents).reshape(len(blocks), N_BLOCKS * N_PARENTS).astype(np.float64)
