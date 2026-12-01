"""Tests for src/simulate.py, including the leakage tests of spec 2.6.

Spec 2.6 lists six tests. Five are here; test 2
(test_features_are_label_independent) lives in tests/test_features.py, next
to the function it checks. All six are engineering gates (spec 5.1).
"""

import dataclasses
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

from src import simulate
from src.dataset import StudySet, load_study_set
from src.features import encode
from src.models import Fallback
from src.simulate import N_INIT, HiddenMeasurements, Trajectory, run_trial
from src.splits import buffered_grouped_cv, complete_linkage_groups

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STRATEGY_NAMES = ["random", "ucb", "ucb_positive", "expected_ucb"]
MODEL_STRATEGIES = ["ucb", "ucb_positive", "expected_ucb"]

TRIAL_SEED = 3  # the seed of every trial in the invariance test, both runs
PERMUTATION_SEED = 99  # a separate stream, used only to shuffle hidden values
BUDGET = 20


@pytest.fixture(scope="module")
def study() -> StudySet:
    return load_study_set(DATA_DIR)


@pytest.fixture(scope="module")
def features(study: StudySet) -> np.ndarray:
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


def _permute_unselected(study: StudySet, selected: np.ndarray) -> StudySet:
    """Shuffle (active, T50) pairs among every row not in selected.

    Pairs move together, so each row still has a T50 exactly when active.
    """
    rng = np.random.default_rng(PERMUTATION_SEED)
    unselected = np.setdiff1d(np.arange(len(study.names)), selected)
    shuffled = rng.permutation(unselected)
    active = study.active.copy()
    t50 = study.t50.copy()
    active[unselected] = study.active[shuffled]
    t50[unselected] = study.t50[shuffled]
    assert not np.array_equal(active, study.active), "the permutation changed no label"
    return dataclasses.replace(study, active=active, t50=t50)


def _invariance_violations(study: StudySet, features: np.ndarray, strategy: str) -> list[int]:
    """Rounds whose choice changed when unselected hidden values were permuted."""
    full = run_trial(study, features, strategy, budget=BUDGET, seed=TRIAL_SEED)
    first_active = full.rounds_to_first_active()
    assert first_active is not None and first_active + 1 < BUDGET, "no model-driven round inside the budget"
    first_model_round = first_active + 1
    violations = []
    for round_number in sorted({first_model_round, BUDGET // 2, BUDGET - 1}):
        # Unselected = everything not chosen before this round, including the
        # row this round will choose: the choice is made before any reveal.
        permuted = _permute_unselected(study, full.chosen[:round_number])
        # SAME seed as the first run, on purpose. The two runs must differ in
        # nothing but the hidden values of unselected rows. With a different
        # seed, the initial draw, tie-breaks and random fallbacks would change
        # too: a changed choice could then not be pinned on leakage, and the
        # test would not be measuring what it claims to measure.
        rerun = run_trial(permuted, features, strategy, budget=round_number + 1, seed=TRIAL_SEED)
        if not np.array_equal(rerun.chosen, full.chosen[: round_number + 1]):
            violations.append(round_number)
    return violations


# --- spec 2.6 test 1 --------------------------------------------------------

@pytest.mark.parametrize("strategy", STRATEGY_NAMES)
def test_selection_invariant_to_hidden_labels(study, features, strategy: str) -> None:
    assert _invariance_violations(study, features, strategy) == []


def test_invariance_test_catches_a_leaking_selector(study, features, monkeypatch) -> None:
    """Negative control: a selector that reads hidden T50 must be caught."""
    current = {}

    def cheating_choose_next(features, revealed, strategy, rng, round_number, log, fit_log, kernel):
        candidates = revealed.unrevealed()
        hidden_t50 = np.nan_to_num(current["study"].t50[candidates], nan=-np.inf)
        return int(candidates[np.argmax(hidden_t50)])

    original_run_trial = simulate.run_trial

    def run_trial_remembering_study(study_set, *args, **kwargs):
        current["study"] = study_set
        return original_run_trial(study_set, *args, **kwargs)

    monkeypatch.setattr(simulate, "_choose_next", cheating_choose_next)
    monkeypatch.setattr(sys.modules[__name__], "run_trial", run_trial_remembering_study)
    assert _invariance_violations(study, features, "ucb") != []


# --- spec 2.6 test 3 --------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_cv_groups_disjoint(study: StudySet, seed: int) -> None:
    groups = complete_linkage_groups(study.blocks)
    for train_idx, test_idx, _ in buffered_grouped_cv(study.blocks, seed=seed):
        assert not set(groups[train_idx]) & set(groups[test_idx])
        distances = (study.blocks[train_idx][:, None, :] != study.blocks[test_idx][None, :, :]).sum(axis=2)
        assert distances.min() >= 2


# --- spec 2.6 test 4 --------------------------------------------------------

@pytest.mark.parametrize("strategy", MODEL_STRATEGIES)
def test_models_fit_only_on_revealed(study, features, strategy: str, monkeypatch) -> None:
    row_to_index = {row.tobytes(): index for index, row in enumerate(features)}
    calls = []
    original_gpr_fit = GaussianProcessRegressor.fit
    original_gpc_fit = GaussianProcessClassifier.fit

    def spy_gpr_fit(self, X, y):
        calls.append(("regressor", sorted(row_to_index[row.tobytes()] for row in np.asarray(X))))
        return original_gpr_fit(self, X, y)

    def spy_gpc_fit(self, X, y):
        calls.append(("classifier", sorted(row_to_index[row.tobytes()] for row in np.asarray(X))))
        return original_gpc_fit(self, X, y)

    monkeypatch.setattr(GaussianProcessRegressor, "fit", spy_gpr_fit)
    monkeypatch.setattr(GaussianProcessClassifier, "fit", spy_gpc_fit)
    trajectory = run_trial(study, features, strategy, budget=BUDGET, seed=TRIAL_SEED)

    assert calls, "no model was fitted"
    # Every training index was revealed before the fit.
    expected = []
    for round_number in range(trajectory.n_init, trajectory.budget):
        revealed = trajectory.chosen[:round_number]
        if trajectory.fallback[round_number] is Fallback.NO_ACTIVE_YET:
            continue
        uses_classifier = strategy != "ucb"
        if uses_classifier and trajectory.fallback[round_number] is not Fallback.ALL_ACTIVE:
            expected.append(("classifier", sorted(revealed.tolist())))
        expected.append(("regressor", sorted(revealed[trajectory.active[:round_number]].tolist())))
    for model, indices in calls:
        assert set(indices) <= set(trajectory.chosen.tolist()), f"{model} trained on an unrevealed row"
    # Stronger: each fit used exactly the rows revealed before its round.
    assert calls == expected


# --- spec 2.6 test 5 --------------------------------------------------------

SUBPROCESS_CODE = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from src.dataset import load_study_set
from src.features import encode
from src.simulate import run_trial
study = load_study_set(Path(sys.argv[2]))
features = encode(study.blocks, study.polymorphic_positions, study.alignment)
for strategy in sys.argv[5:]:
    trajectory = run_trial(study, features, strategy, budget=int(sys.argv[3]), seed=int(sys.argv[4]))
    print(trajectory.fingerprint())
"""


def test_reproducible(study, features) -> None:
    in_process = []
    for strategy in STRATEGY_NAMES:
        first = run_trial(study, features, strategy, budget=BUDGET, seed=TRIAL_SEED)
        second = run_trial(study, features, strategy, budget=BUDGET, seed=TRIAL_SEED)
        assert np.array_equal(first.chosen, second.chosen)
        assert np.array_equal(first.t50, second.t50, equal_nan=True)
        assert first.fallback == second.fallback
        assert first.fingerprint() == second.fingerprint()
        in_process.append(first.fingerprint())

    env = dict(os.environ, PYTHONHASHSEED="12345")
    result = subprocess.run(
        [sys.executable, "-c", SUBPROCESS_CODE, str(ROOT), str(DATA_DIR), str(BUDGET), str(TRIAL_SEED),
         *STRATEGY_NAMES],
        capture_output=True, text=True, encoding="utf-8", env=env, check=True,
    )
    assert result.stdout.split() == in_process


# --- spec 2.6 test 6 --------------------------------------------------------

@pytest.mark.parametrize("n_init", [N_INIT, 5])
def test_equal_initial_conditions(study, features, n_init: int) -> None:
    trajectories = [
        run_trial(study, features, strategy, budget=BUDGET, seed=TRIAL_SEED, n_init=n_init)
        for strategy in STRATEGY_NAMES
    ]
    initial_sets = [t.chosen[:n_init].tolist() for t in trajectories]
    assert all(s == initial_sets[0] for s in initial_sets)
    assert all(t.budget == BUDGET and len(t.chosen) == BUDGET for t in trajectories)
    assert all(np.array_equal(t.is_initial, np.arange(BUDGET) < n_init) for t in trajectories)


# --- the hidden-measurement wall ---------------------------------------------

def test_hidden_measurements_expose_only_reveal(study) -> None:
    hidden = HiddenMeasurements(study.active, study.t50)
    public = {name for name in dir(hidden) if not name.startswith("_")}
    assert public == {"reveal"}
    for name in ("active", "t50", "_active", "_t50", "__dict__"):
        with pytest.raises(AttributeError):
            getattr(hidden, name)
    with pytest.raises(AttributeError):
        hidden.t50 = np.zeros(3)


def test_reveal_returns_measurement_once_per_index(study) -> None:
    hidden = HiddenMeasurements(study.active, study.t50)
    active_index = int(np.flatnonzero(study.active)[0])
    measurement = hidden.reveal(active_index)
    assert measurement.active is True
    assert measurement.t50 == study.t50[active_index]
    with pytest.raises(ValueError):
        hidden.reveal(active_index)
    with pytest.raises(IndexError):
        hidden.reveal(len(study.names))


def test_selection_path_signature_has_no_hidden_input() -> None:
    """Smell test: the selection function cannot be handed hidden values."""
    for name in inspect.signature(simulate._choose_next).parameters:
        assert not any(word in name.lower() for word in ("hidden", "study", "t50", "label", "oracle"))


# --- trajectory contents and cold start ----------------------------------------

@pytest.mark.parametrize("strategy", STRATEGY_NAMES)
def test_trajectory_records_each_round(study, features, strategy: str) -> None:
    trajectory = run_trial(study, features, strategy, budget=BUDGET, seed=TRIAL_SEED)
    assert isinstance(trajectory, Trajectory)
    assert len(set(trajectory.chosen.tolist())) == BUDGET
    assert np.array_equal(trajectory.active, study.active[trajectory.chosen])
    assert np.array_equal(trajectory.t50, study.t50[trajectory.chosen], equal_nan=True)
    running_best = np.nan
    for round_number in range(BUDGET):
        if trajectory.active[round_number]:
            running_best = np.fmax(running_best, trajectory.t50[round_number])
        assert np.array_equal(trajectory.best_t50[round_number], running_best, equal_nan=True)
    assert len(trajectory.fallback) == BUDGET


@pytest.mark.parametrize("strategy", MODEL_STRATEGIES)
def test_cold_start_is_random_until_first_active(study, features, strategy: str) -> None:
    # Find a seed whose initial draw is inactive, so the cold start is visible.
    for seed in range(50):
        trajectory = run_trial(study, features, strategy, budget=BUDGET, seed=seed)
        first = trajectory.rounds_to_first_active()
        if first is not None and 2 <= first < BUDGET - 1:
            break
    else:
        pytest.fail("no seed with an inactive start among 0..49")
    first_active = trajectory.rounds_to_first_active()
    for round_number in range(trajectory.n_init, first_active + 1):
        assert trajectory.fallback[round_number] is Fallback.NO_ACTIVE_YET
    assert Fallback.NO_ACTIVE_YET not in trajectory.fallback[first_active + 1:]
    assert trajectory.fallback_counts()[Fallback.NO_ACTIVE_YET] == first_active + 1 - trajectory.n_init


def test_random_strategy_never_logs_a_fallback(study, features) -> None:
    trajectory = run_trial(study, features, "random", budget=BUDGET, seed=TRIAL_SEED)
    assert all(fallback is None for fallback in trajectory.fallback)


def test_initial_rounds_have_no_fallback(study, features) -> None:
    trajectory = run_trial(study, features, "expected_ucb", budget=BUDGET, seed=TRIAL_SEED, n_init=5)
    assert all(fallback is None for fallback in trajectory.fallback[:5])


@pytest.mark.parametrize(
    ("budget", "n_init", "strategy"),
    [(0, 1, "ucb"), (519, 1, "ucb"), (5, 6, "ucb"), (5, 0, "ucb"), (5, 1, "thompson")],
)
def test_invalid_arguments_raise(study, features, budget: int, n_init: int, strategy: str) -> None:
    with pytest.raises(ValueError):
        run_trial(study, features, strategy, budget=budget, seed=0, n_init=n_init)


def test_seed_is_required() -> None:
    assert inspect.signature(run_trial).parameters["seed"].default is inspect.Parameter.empty
