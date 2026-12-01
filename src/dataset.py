"""Load the 518-sequence study set and verify it against the known counts.

Spec section 1 (what the dataset is), section 3 step 1 ("Load and verify") and
section 5.1 (the data-integrity gate). The pipeline must refuse to run when the
rebuilt set does not match, so every verified number from CLAUDE.md is checked
here, in production code, by raising DataIntegrityError.

The rows are rebuilt the way the reference does it (ref: load_data.py L133-134):
actives are the sequences with a measured T50, inactives are the sequences
labelled 0 in the function file. Unlike the reference (load_data.py L142-144),
rows are sorted by name, so that row order carries no label information.

The two targets (spec 2.7) are fixed constants, compared with >=, and are never
recomputed at runtime, so a numpy version change cannot move them silently.
TARGET_PAPER = 61.88 is min + 0.9 * (max - min) of the measured T50s.
TARGET_SOFT = 58.80 is the 95th percentile of the measured T50s rounded up to
the nearest observed value. np.percentile with its default (linear) method
gives 58.71; both thresholds select the identical 10 sequences, because no
measured T50 falls between 58.71 and 58.80.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

THERMO_FILE = "P450reduced_thermostability.data"
FUNCTION_FILE = "P450reduced_function.data"
ALIGNMENT_FILE = "P450reduced_block_alignment.aln"

# Verified numbers, copied from CLAUDE.md. Do not edit to make a check pass.
N_SEQUENCES = 518
N_ACTIVE = 187
N_INACTIVE = 331
ACTIVE_PERCENT = 36
T50_MIN = 39.2
T50_MAX = 64.4
T50_MEAN = 50.3
T50_MEDIAN = 50.3  # spec section 1
N_ALIGNMENT_POSITIONS = 466
N_POLYMORPHIC = 207
N_ONE_HOT_FEATURES = 746
N_CONSTANT_FEATURES = 259  # spec section 1: 259 constant + 487 polymorphic
N_POLYMORPHIC_FEATURES = 487
N_BLOCKS = 8
N_PARENTS = 3
COMBINATORIAL_SPACE = 6561
TARGET_PAPER = 61.88  # min + 0.9 * (max - min)
TARGET_SOFT = 58.80  # 95th percentile rounded up to an observed value
N_MEET_TARGET_PAPER = 3
N_MEET_TARGET_SOFT = 10


class DataIntegrityError(AssertionError):
    """Raised when the data does not match the verified numbers (spec 5.1).

    A subclass of AssertionError, but raised explicitly, so it still fires
    when Python runs with -O and plain assert statements are removed.
    """


@dataclass(frozen=True)
class StudySet:
    """The 518 sequences of the study set, sorted by name (spec section 1).

    names:   8-character block assignment per sequence, e.g. "13222212"
    blocks:  (518, 8) int array, parent 1..3 chosen at each block
    active:  (518,) bool array, True when a T50 was measured
    t50:     (518,) float array, np.nan where active is False
    polymorphic_positions: sorted alignment positions where the parents differ
    n_alignment_positions: number of positions in the block alignment
    alignment: (position, block, residues of parents 1..3) per position
    The arrays are read-only.
    """

    names: list[str]
    blocks: np.ndarray
    active: np.ndarray
    t50: np.ndarray
    polymorphic_positions: list[int]
    n_alignment_positions: int
    alignment: tuple[tuple[int, int, tuple[str, ...]], ...]


def _check(actual: object, expected: object, what: str) -> None:
    if actual != expected:
        raise DataIntegrityError(f"{what}: expected {expected}, got {actual}")


def _check_close(actual: float, expected: float, tolerance: float, what: str) -> None:
    if abs(actual - expected) > tolerance:
        raise DataIntegrityError(f"{what}: expected {expected}, got {actual}")


def _open_required(data_dir: Path, file_name: str) -> list[str]:
    path = data_dir / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Required data file {file_name} not found in {data_dir}")
    with path.open("r", encoding="utf-8") as handle:
        return handle.read().splitlines()


def _read_data_rows(data_dir: Path, file_name: str) -> list[list[str]]:
    """Return the comma-separated rows after '>data', comments removed.

    ref: load_data.py L27-44 (read_data).
    """
    rows: list[list[str]] = []
    in_data = False
    for raw_line in _open_required(data_dir, file_name):
        line = raw_line.replace("\t", "").split("#")[0].strip()
        if not line:
            continue
        if line.startswith(">data"):
            in_data = True
        elif in_data:
            rows.append([field.strip() for field in line.split(",")])
    if not in_data:
        raise DataIntegrityError(f"{file_name}: no '>data' section found")
    return rows


def _read_alignment(data_dir: Path) -> tuple[list[str], list[tuple[int, int, list[str]]]]:
    """Return (parent names, rows of (position, block, parental residues)).

    ref: load_data.py L58-67 (read_alignment).
    """
    lines = [line.strip() for line in _open_required(data_dir, ALIGNMENT_FILE)]
    lines = [line for line in lines if line and not line.startswith("#")]
    seq_names_at = lines.index(">seq_names")
    alignment_at = lines.index(">alignment")
    # The first seq_names entry is the "blocks" column; the rest are parents.
    parent_names = lines[seq_names_at + 2 : alignment_at]
    rows = []
    for line in lines[alignment_at + 1 :]:
        fields = line.split()
        if len(fields) != 2 + len(parent_names):
            raise DataIntegrityError(f"{ALIGNMENT_FILE}: malformed row {line!r}")
        rows.append((int(fields[0]), int(fields[1]), fields[2:]))
    return parent_names, rows


def _check_alignment(parent_names: list[str], rows: list[tuple[int, int, list[str]]]) -> list[int]:
    """Verify the alignment counts and return the sorted polymorphic positions."""
    positions = [position for position, _, _ in rows]
    _check(positions, list(range(len(rows))), "alignment positions numbered 0..n-1")
    _check(len(rows), N_ALIGNMENT_POSITIONS, "alignment positions")
    _check(len(parent_names), N_PARENTS, "parents in alignment")
    block_ids = sorted({block for _, block, _ in rows})
    _check(block_ids, list(range(N_BLOCKS)), "block ids in alignment")
    _check(N_PARENTS**N_BLOCKS, COMBINATORIAL_SPACE, "combinatorial space")

    polymorphic = sorted(position for position, _, residues in rows if len(set(residues)) > 1)
    _check(len(polymorphic), N_POLYMORPHIC, "polymorphic alignment positions")
    # 746 counts distinct parental residues at every position, including the
    # 259 non-polymorphic ones (ref: load_data.py L84-89).
    residue_count = sum(len(set(residues)) for _, _, residues in rows)
    _check(residue_count, N_ONE_HOT_FEATURES, "distinct (position, residue) pairs")
    constant = sum(1 for _, _, residues in rows if len(set(residues)) == 1)
    _check(constant, N_CONSTANT_FEATURES, "constant one-hot columns")
    _check(residue_count - constant, N_POLYMORPHIC_FEATURES, "polymorphic one-hot columns")
    return polymorphic


def _check_labels(t50: np.ndarray, active: np.ndarray) -> None:
    """Verify class counts, balance, the T50 range and both targets."""
    _check(len(t50), N_SEQUENCES, "sequences in study set")
    _check(int(active.sum()), N_ACTIVE, "active sequences")
    _check(int((~active).sum()), N_INACTIVE, "inactive sequences")
    _check(round(100 * active.mean()), ACTIVE_PERCENT, "active percent")

    measured = t50[active]
    _check(int(np.isnan(measured).sum()), 0, "active sequences without a T50")
    _check_close(float(measured.min()), T50_MIN, 0.05, "minimum T50")
    _check_close(float(measured.max()), T50_MAX, 0.05, "maximum T50")
    _check_close(float(measured.mean()), T50_MEAN, 0.05, "mean T50")
    _check_close(float(np.median(measured)), T50_MEDIAN, 0.05, "median T50")

    # The targets are the fixed constants; the formula only confirms the comment.
    formula = float(measured.min() + 0.9 * (measured.max() - measured.min()))
    _check_close(formula, TARGET_PAPER, 0.005, "TARGET_PAPER against min + 0.9 * range")
    _check(int((measured >= TARGET_PAPER).sum()), N_MEET_TARGET_PAPER, "sequences >= TARGET_PAPER")
    _check(int((measured >= TARGET_SOFT).sum()), N_MEET_TARGET_SOFT, "sequences >= TARGET_SOFT")


def load_study_set(data_dir: Path) -> StudySet:
    """Rebuild the 518-sequence study set from data_dir and verify it (spec 1, 5.1).

    Raises FileNotFoundError when a data file is missing and DataIntegrityError
    when any verified number from CLAUDE.md does not match.
    """
    data_dir = Path(data_dir)
    thermo_rows = _read_data_rows(data_dir, THERMO_FILE)
    function_rows = _read_data_rows(data_dir, FUNCTION_FILE)
    parent_names, alignment_rows = _read_alignment(data_dir)
    polymorphic = _check_alignment(parent_names, alignment_rows)

    # ref: load_data.py L133-134
    measured_t50 = {row[0]: float(row[1]) for row in thermo_rows}
    inactive_names = [row[0] for row in function_rows if row[1] == "0"]
    _check(len(measured_t50), len(thermo_rows), "unique names in thermostability file")
    _check(len(set(inactive_names)), len(inactive_names), "unique inactive names")
    overlap = sorted(set(measured_t50) & set(inactive_names))  # ref: load_data.py L135-141
    _check(overlap, [], "names both active and inactive")

    names = sorted(list(measured_t50) + inactive_names)
    valid_digits = {str(parent) for parent in range(1, N_PARENTS + 1)}
    for name in names:
        if len(name) != N_BLOCKS or not set(name) <= valid_digits:
            raise DataIntegrityError(f"malformed sequence name {name!r}")

    blocks = np.array([[int(digit) for digit in name] for name in names], dtype=np.int64)
    active = np.array([name in measured_t50 for name in names], dtype=bool)
    t50 = np.array([measured_t50.get(name, np.nan) for name in names], dtype=np.float64)
    _check_labels(t50, active)

    for array in (blocks, active, t50):
        array.flags.writeable = False
    alignment = tuple((position, block, tuple(residues)) for position, block, residues in alignment_rows)
    return StudySet(names, blocks, active, t50, polymorphic, len(alignment_rows), alignment)
