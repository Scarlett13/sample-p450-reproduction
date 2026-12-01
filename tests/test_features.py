"""Tests for src/features.py, including spec test 2.6.2 (label independence)."""

import dataclasses
import hashlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.dataset import DataIntegrityError, StudySet, load_study_set
from src.features import encode

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FORBIDDEN_SUBSTRINGS = ("label", "active", "t50")


@pytest.fixture(scope="module")
def study() -> StudySet:
    return load_study_set(DATA_DIR)


@pytest.fixture(scope="module")
def features(study: StudySet) -> np.ndarray:
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


def test_shape_and_values(features: np.ndarray) -> None:
    assert features.shape == (518, 746)
    assert set(np.unique(features).tolist()) == {0.0, 1.0}


def test_one_active_column_per_alignment_position(features: np.ndarray) -> None:
    """Each chimera takes exactly one residue at each of the 466 positions."""
    assert np.all(features.sum(axis=1) == 466)


def test_column_split_polymorphic_and_constant(study: StudySet, features: np.ndarray) -> None:
    """746 = 487 columns at the 207 polymorphic positions + 259 all-ones columns."""
    n_constant = study.n_alignment_positions - len(study.polymorphic_positions)
    assert n_constant == 259
    all_ones = np.all(features == 1.0, axis=0)
    assert int(all_ones.sum()) == 259


def _reference_style_encoding(study: StudySet) -> np.ndarray:
    """Independent re-statement of chimeras_to_onehot, driven by the names.

    ref: load_data.py L83-99. The reference iterates set(AAs), whose order
    changes between processes; this uses first appearance among the parents,
    the order chosen for features.py.
    """
    columns = []
    for _, block, residues in study.alignment:
        for residue in dict.fromkeys(residues):
            parents = [i + 1 for i, r in enumerate(residues) if r == residue]
            columns.append((block, parents))
    rows = []
    for name in study.names:
        rows.append([1.0 if int(name[block]) in parents else 0.0 for block, parents in columns])
    return np.array(rows)


def test_matches_reference_encoding(study: StudySet, features: np.ndarray) -> None:
    assert np.array_equal(features, _reference_style_encoding(study))


def _assert_signature_has_no_label_parameter(function) -> None:
    """Spec 2.6.2, first half: encode must not accept any label argument."""
    # What this test is: a smell test on parameter names, an early warning.
    # What it is not: a guarantee. A function could take a parameter called
    # 'alignment' and still be handed labels, and this check would pass.
    # The real guarantees are the other half of 2.6.2 (below: features from
    # the real dataset and from a label-shuffled copy are bit-identical) and
    # leakage test 1, test_selection_invariant_to_hidden_labels, in
    # tests/test_simulate.py. If those two pass, this check is only an early
    # warning. 'y' is matched as a whole word after splitting on '_', so that
    # 'polymorphic_positions' is not flagged; no parameter is renamed to
    # satisfy this test.
    for name in inspect.signature(function).parameters:
        lowered = name.lower()
        assert "y" not in lowered.split("_"), f"parameter {name!r} looks like a label"
        for forbidden in FORBIDDEN_SUBSTRINGS:
            assert forbidden not in lowered, f"parameter {name!r} looks like a label"


def test_features_are_label_independent(study: StudySet, features: np.ndarray) -> None:
    """Spec 2.6.2: no label argument, and shuffled labels give a bit-identical matrix."""
    _assert_signature_has_no_label_parameter(encode)
    rng = np.random.default_rng(seed=20261127)
    order = rng.permutation(len(study.names))
    shuffled = dataclasses.replace(study, active=study.active[order], t50=study.t50[order])
    assert not np.array_equal(shuffled.active, study.active), "shuffle did not change labels"

    shuffled_features = encode(shuffled.blocks, shuffled.polymorphic_positions, shuffled.alignment)
    assert np.array_equal(features, shuffled_features)


def test_column_order_identical_across_processes(features: np.ndarray) -> None:
    """Different string-hash seeds must not reorder columns (needed by spec 2.6.5)."""
    code = (
        "import hashlib, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from src.dataset import load_study_set\n"
        "from src.features import encode\n"
        "s = load_study_set(Path(sys.argv[2]))\n"
        "x = encode(s.blocks, s.polymorphic_positions, s.alignment)\n"
        "print(hashlib.sha256(x.tobytes()).hexdigest())\n"
    )
    expected = hashlib.sha256(features.tobytes()).hexdigest()
    for hash_seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        result = subprocess.run(
            [sys.executable, "-c", code, str(ROOT), str(DATA_DIR)],
            capture_output=True, text=True, encoding="utf-8", env=env, check=True,
        )
        assert result.stdout.strip() == expected, f"columns differ with PYTHONHASHSEED={hash_seed}"


def test_rejects_mismatched_polymorphic_positions(study: StudySet) -> None:
    wrong = study.polymorphic_positions[1:]
    with pytest.raises(DataIntegrityError, match="polymorphic positions"):
        encode(study.blocks, wrong, study.alignment)


def test_rejects_wrong_block_count(study: StudySet) -> None:
    with pytest.raises(DataIntegrityError, match="blocks"):
        encode(study.blocks[:, :7], study.polymorphic_positions, study.alignment)
