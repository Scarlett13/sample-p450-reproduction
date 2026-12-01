"""Tests for src/dataset.py: the data-integrity gate of spec section 5.1.

The expected numbers are the "Verified numbers" in CLAUDE.md. They are written
out here on purpose rather than imported from dataset.py, so that a wrong
constant in the loader cannot make its own test pass.
"""

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from src import dataset
from src.dataset import (
    ALIGNMENT_FILE,
    FUNCTION_FILE,
    TARGET_PAPER,
    TARGET_SOFT,
    THERMO_FILE,
    DataIntegrityError,
    StudySet,
    load_study_set,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ALL_FILES = [THERMO_FILE, FUNCTION_FILE, ALIGNMENT_FILE]


@pytest.fixture(scope="module")
def study() -> StudySet:
    return load_study_set(DATA_DIR)


def test_counts(study: StudySet) -> None:
    assert len(study.names) == 518
    assert study.blocks.shape == (518, 8)
    assert study.active.shape == (518,)
    assert study.t50.shape == (518,)
    assert int(study.active.sum()) == 187
    assert int((~study.active).sum()) == 331


def test_dtypes(study: StudySet) -> None:
    assert study.active.dtype == np.bool_
    assert np.issubdtype(study.blocks.dtype, np.integer)
    assert np.issubdtype(study.t50.dtype, np.floating)


def test_class_balance(study: StudySet) -> None:
    active_percent = 100 * study.active.mean()
    assert round(active_percent) == 36
    assert round(100 - active_percent) == 64


def test_t50_range(study: StudySet) -> None:
    measured = study.t50[study.active]
    assert math.isclose(measured.min(), 39.2, abs_tol=0.05)
    assert math.isclose(measured.max(), 64.4, abs_tol=0.05)
    assert math.isclose(measured.mean(), 50.3, abs_tol=0.05)


def test_target_constants_are_fixed() -> None:
    assert TARGET_PAPER == 61.88
    assert TARGET_SOFT == 58.80


def test_targets(study: StudySet) -> None:
    measured = study.t50[study.active]
    assert int((measured >= 61.88).sum()) == 3
    assert int((measured >= 58.80).sum()) == 10


def test_paper_target_matches_its_formula(study: StudySet) -> None:
    measured = study.t50[study.active]
    formula = measured.min() + 0.9 * (measured.max() - measured.min())
    assert math.isclose(formula, TARGET_PAPER, abs_tol=0.005)


def test_soft_target_is_rounded_up_95th_percentile(study: StudySet) -> None:
    """Guards the docstring claim: linear percentile 58.71, same 10 sequences."""
    measured = study.t50[study.active]
    linear = float(np.percentile(measured, 95))
    assert math.isclose(linear, 58.71, abs_tol=0.005)
    assert float(measured[measured >= linear].min()) == TARGET_SOFT
    between = (measured > linear) & (measured < TARGET_SOFT)
    assert not between.any(), "a measured T50 lies between 58.71 and 58.80"
    assert np.array_equal(measured >= linear, measured >= TARGET_SOFT)


def test_alignment_counts(study: StudySet) -> None:
    assert study.n_alignment_positions == 466
    assert len(study.polymorphic_positions) == 207


def test_polymorphic_positions_sorted_unique_in_range(study: StudySet) -> None:
    positions = study.polymorphic_positions
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)
    assert all(0 <= p < study.n_alignment_positions for p in positions)


def test_block_values_in_parent_set(study: StudySet) -> None:
    assert set(np.unique(study.blocks).tolist()) <= {1, 2, 3}


def test_blocks_match_names(study: StudySet) -> None:
    for row, name in zip(study.blocks, study.names):
        assert "".join(str(v) for v in row) == name


def test_names_unique_and_eight_characters(study: StudySet) -> None:
    assert len(set(study.names)) == len(study.names)
    assert all(len(name) == 8 for name in study.names)


def test_rows_sorted_by_name(study: StudySet) -> None:
    """Row order must carry no label information (decided by the user)."""
    assert study.names == sorted(study.names)


def test_t50_nan_exactly_where_inactive(study: StudySet) -> None:
    assert np.array_equal(np.isnan(study.t50), ~study.active)


def test_combinatorial_space(study: StudySet) -> None:
    n_parents = 3
    n_blocks = study.blocks.shape[1]
    assert n_parents**n_blocks == 6561


def test_arrays_are_read_only(study: StudySet) -> None:
    with pytest.raises(ValueError):
        study.t50[0] = 0.0
    with pytest.raises(ValueError):
        study.active[0] = True
    with pytest.raises(ValueError):
        study.blocks[0, 0] = 1


@pytest.mark.parametrize("missing", ALL_FILES)
def test_missing_file_raises_clear_error(tmp_path: Path, missing: str) -> None:
    for name in ALL_FILES:
        if name != missing:
            shutil.copyfile(DATA_DIR / name, tmp_path / name)
    with pytest.raises(FileNotFoundError, match=missing):
        load_study_set(tmp_path)


def test_integrity_gate_rejects_wrong_count(tmp_path: Path) -> None:
    """Drop one inactive row from a copy; the loader must refuse it."""
    shutil.copyfile(DATA_DIR / THERMO_FILE, tmp_path / THERMO_FILE)
    shutil.copyfile(DATA_DIR / ALIGNMENT_FILE, tmp_path / ALIGNMENT_FILE)
    lines = (DATA_DIR / FUNCTION_FILE).read_text(encoding="utf-8").splitlines()
    first_inactive = next(i for i, line in enumerate(lines) if line.replace(" ", "").endswith(",0"))
    del lines[first_inactive]
    (tmp_path / FUNCTION_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(DataIntegrityError, match=r"expected 518, got 517"):
        load_study_set(tmp_path)


# --- the loader itself refuses a data set with the wrong target counts (spec 2.7) ---

def _labels_with_one_t50_changed(study: StudySet, rank: int, new_value: float) -> np.ndarray:
    """A T50 copy with the rank-th highest value changed (0 = the highest)."""
    t50 = np.array(study.t50)
    order = np.argsort(np.where(np.isnan(t50), -np.inf, t50))[::-1]
    t50[order[rank]] = new_value
    return t50


def test_loader_refuses_a_wrong_paper_target_count(study: StudySet) -> None:
    """One of the 3 drops below 61.88 but stays above 58.80: only the paper check can fail."""
    t50 = _labels_with_one_t50_changed(study, rank=2, new_value=61.0)
    with pytest.raises(DataIntegrityError, match=r"TARGET_PAPER: expected 3, got 2"):
        dataset._check_labels(t50, study.active)


def test_loader_refuses_a_wrong_soft_target_count(study: StudySet) -> None:
    """One of the 10 drops below 58.80; the 3 above 61.88 are untouched."""
    t50 = _labels_with_one_t50_changed(study, rank=9, new_value=58.0)
    with pytest.raises(DataIntegrityError, match=r"TARGET_SOFT: expected 10, got 9"):
        dataset._check_labels(t50, study.active)


def test_loader_accepts_the_real_labels(study: StudySet) -> None:
    dataset._check_labels(study.t50, study.active)


def test_loader_refuses_a_wrong_median(study: StudySet) -> None:
    """Values moved symmetrically about the mean: only the median check can fail."""
    t50 = np.array(study.t50)
    middle = np.flatnonzero(study.active & (t50 > 49.0) & (t50 < 51.0))
    low, high = np.flatnonzero(study.active & (t50 > 40.0) & (t50 < 45.0)), middle
    n = min(len(low), len(high))
    t50[high[:n]] -= 1.5
    t50[low[:n]] += 1.5
    with pytest.raises(DataIntegrityError, match="median T50"):
        dataset._check_labels(t50, study.active)


def _alignment(study: StudySet) -> list:
    return [(position, block, list(residues)) for position, block, residues in study.alignment]


def test_loader_accepts_the_real_alignment(study: StudySet) -> None:
    assert dataset._check_alignment(["a", "b", "c"], _alignment(study)) == study.polymorphic_positions


@pytest.mark.parametrize(("name", "message"), [
    ("N_CONSTANT_FEATURES", "constant one-hot columns"), ("N_POLYMORPHIC_FEATURES", "polymorphic one-hot columns")])
def test_loader_asserts_the_259_487_split(study: StudySet, monkeypatch, name: str, message: str) -> None:
    """The two counts follow from the others, so the assertion is checked by moving its expected value."""
    assert (dataset.N_CONSTANT_FEATURES, dataset.N_POLYMORPHIC_FEATURES) == (259, 487)
    monkeypatch.setattr(dataset, name, getattr(dataset, name) + 1)
    with pytest.raises(DataIntegrityError, match=message):
        dataset._check_alignment(["a", "b", "c"], _alignment(study))
