"""Tests for src/sensitivity.py and the code its runs need (spec 2.2, 2.3, 3.6)."""

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.gaussian_process import GaussianProcessClassifier

from src import analyse
from src import main
from src import run
from src import sensitivity
from src.dataset import load_study_set
from src.features import encode, encode_compact
from src.models import DOT_PRODUCT, MATERN, fit_classifier, fit_regressor, fitted_kernel_params, make_kernel
from src.sensitivity import (
    CONFIGS,
    POWER_NOTE,
    REDUCED,
    Comparison,
    compare,
    comparison_text,
    features_for,
    restrict_to_seeds,
    run_label,
)
from src.simulate import run_trial
from tests.test_analyse import make_trajectory

ROOT = Path(__file__).resolve().parent.parent
STRATEGIES = ["random", "ucb", "ucb_positive", "expected_ucb"]


@pytest.fixture(scope="module")
def study():
    return load_study_set(ROOT / "data")


@pytest.fixture(scope="module")
def features(study):
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


# --- the configurations (spec 3.6) ----------------------------------------------

def test_configurations_are_the_spec_ones() -> None:
    assert list(CONFIGS) == ["matern", "compact24", "n_init_1", "n_init_3", "n_init_5", "n_init_10", "n_init_15"]
    settings = {name: (c.kernel, c.encoding, c.n_init) for name, c in CONFIGS.items()}
    assert settings["matern"] == (MATERN, "one_hot_746", 1)
    assert settings["compact24"] == (DOT_PRODUCT, "compact_24", 1)
    for n in (1, 3, 5, 10, 15):
        assert settings[f"n_init_{n}"] == (DOT_PRODUCT, "one_hot_746", n)


def test_sensitivity_runs_are_200_trials_seeds_0_to_199_budget_100() -> None:
    assert sensitivity.SENSITIVITY_TRIALS == 200 and sensitivity.SENSITIVITY_SEED == 0
    assert sensitivity.SENSITIVITY_BUDGET == 100
    args = main.parse_args(["--sensitivity", "matern"])
    assert (args.trials, args.seed, args.budget, args.strategies) == (200, 0, 100, STRATEGIES)
    assert main.parse_args(["--sensitivity", "all"]).sensitivity == list(CONFIGS)


@pytest.mark.parametrize("extra", [["--strategies", "random", "ucb"], ["--seed", "1"], ["--n-init", "3"]])
def test_settings_fixed_by_the_spec_cannot_be_overridden(extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        main.parse_args(["--sensitivity", "matern", *extra])


def test_only_the_spec_settings_get_the_reduced_label() -> None:
    assert run_label(CONFIGS["matern"], 200, 100).startswith(REDUCED)
    assert "200 trials (seeds 0-199)" in REDUCED and "REDUCED-TRIAL" in REDUCED
    for trials, budget in ((3, 100), (200, 8)):
        assert run_label(CONFIGS["matern"], trials, budget).startswith("SMOKE RUN")


def test_analyse_does_not_know_that_sensitivity_runs_exist() -> None:
    assert "sensitivity" not in "\n".join(
        line for line in inspect.getsource(analyse).splitlines() if line.lstrip().startswith(("import", "from")))
    assert not any("sensitivity_" in name.lower() or name.lower() == "sensitivity" for name in vars(analyse))


# --- the Matern kernel -------------------------------------------------------------

def test_matern_kernel_is_isotropic_with_the_spec_bounds_and_a_white_kernel() -> None:
    params = make_kernel(MATERN).get_params()
    assert params["k1__length_scale"] == 1.0 and params["k1__length_scale_bounds"] == (1e-3, 1e3)
    assert params["k1__nu"] == 2.5
    assert params["k2__noise_level"] == 1.0
    assert make_kernel(MATERN).n_dims == 2, "one length scale, not 746, and no amplitude term"


def test_unknown_kernel_is_rejected() -> None:
    with pytest.raises(ValueError, match="kernel"):
        make_kernel("rbf")


def test_normalize_y_is_used_for_the_matern_regressor_only(study, features) -> None:
    rows = np.flatnonzero(study.active)[:10]
    assert fit_regressor(features[rows], study.t50[rows], kernel=MATERN).normalize_y is True
    assert fit_regressor(features[rows], study.t50[rows]).normalize_y is False


def test_matern_regressor_predicts_at_the_t50_level(study, features) -> None:
    """Without normalize_y this kernel predicts 0 C everywhere (spec 3.6)."""
    rows = np.flatnonzero(study.active)[:30]
    mu = fit_regressor(features[rows], study.t50[rows], kernel=MATERN).predict(features)
    assert 35 < mu.min() and mu.max() < 70


def test_matern_classifier_uses_the_matern_kernel(study, features) -> None:
    rows = np.arange(40)
    model = fit_classifier(features[rows], study.active[rows], kernel=MATERN)
    assert isinstance(model, GaussianProcessClassifier)
    params = fitted_kernel_params(model)
    assert np.isnan(params["sigma_0"]) and params["length_scale"] > 0 and params["noise_level"] > 0


def test_trial_records_its_kernel_and_the_fitted_length_scale(study, features) -> None:
    trajectory = run_trial(study, features, "ucb", budget=12, seed=0, kernel=MATERN)
    assert trajectory.kernel == MATERN and len(trajectory.fits) > 0
    assert all(np.isnan(r.sigma_0) and r.length_scale > 0 for r in trajectory.fits)
    plain = run_trial(study, features, "ucb", budget=12, seed=0)
    assert plain.kernel == DOT_PRODUCT and all(np.isnan(r.length_scale) and r.sigma_0 > 0 for r in plain.fits)
    assert np.array_equal(plain.chosen[:1], trajectory.chosen[:1]), "same seed, same initial draw"


# --- the compact encoding ------------------------------------------------------------

def test_compact_encoding_is_eight_blocks_by_three_parents(study) -> None:
    compact = encode_compact(study.blocks)
    assert compact.shape == (518, 24) and set(np.unique(compact)) == {0.0, 1.0}
    assert np.all(compact.sum(axis=1) == 8)
    # column 3 * block + (parent - 1)
    for row in (0, 17, 517):
        hot = np.flatnonzero(compact[row])
        assert hot.tolist() == [3 * block + parent - 1 for block, parent in enumerate(study.blocks[row])]


def test_compact_encoding_distinguishes_the_same_chimeras_as_the_full_one(study, features) -> None:
    compact = encode_compact(study.blocks)
    assert len(np.unique(compact, axis=0)) == len(np.unique(features, axis=0)) == 518


def test_compact_encoding_takes_only_blocks() -> None:
    assert list(inspect.signature(encode_compact).parameters) == ["blocks"]


def test_features_for_each_configuration(study) -> None:
    assert features_for(CONFIGS["compact24"], study).shape == (518, 24)
    for name in ("matern", "n_init_5"):
        assert features_for(CONFIGS[name], study).shape == (518, 746)


# --- the restricted-seed baseline -----------------------------------------------------

def _flat(levels: dict[str, float], n: int, *, n_init: int = 1, step: float = 0.0, budget: int = 4) -> dict:
    return {name: [make_trajectory([level + step * s] * budget, seed=s, strategy=name, n_init=n_init)
                   for s in range(n)] for name, level in levels.items()}


def test_restriction_keeps_exactly_the_wanted_seeds() -> None:
    restricted = restrict_to_seeds(_flat({"a": 40.0, "b": 41.0}, 10), range(4))
    assert {name: [t.seed for t in ts] for name, ts in restricted.items()} == {"a": [0, 1, 2, 3], "b": [0, 1, 2, 3]}


def test_a_missing_seed_raises_instead_of_shrinking_the_baseline() -> None:
    with pytest.raises(ValueError, match="needs each of the 5"):
        restrict_to_seeds(_flat({"a": 40.0}, 4), range(5))


def test_compare_uses_the_main_study_on_the_same_seeds_only() -> None:
    main_study = _flat({"a": 50.0, "b": 45.0}, 10)
    for trajectories in main_study.values():  # seeds 5-9 are wildly different and must not count
        for k in range(5, 10):
            trajectories[k] = make_trajectory([64.0] * 4, seed=k)
    result = compare(main_study, _flat({"a": 50.0, "b": 45.0}, 5), seed=0, n_resamples=50)
    assert [row.n_trials for row in result.ranking] == [5, 5]
    assert [row.main_mean_auc for row in result.ranking] == [50.0, 45.0]


def test_compare_rejects_different_strategies_or_budgets() -> None:
    with pytest.raises(ValueError, match="strategies"):
        compare(_flat({"a": 1.0, "b": 2.0}, 3), _flat({"a": 1.0}, 3), seed=0, n_resamples=20)
    with pytest.raises(ValueError, match="budget"):
        compare(_flat({"a": 1.0, "b": 2.0}, 3), _flat({"a": 1.0, "b": 2.0}, 3, budget=5), seed=0, n_resamples=20)


# --- did the ranking move? -------------------------------------------------------------

LEVELS = {"random": 45.0, "ucb": 44.0, "ucb_positive": 50.0, "expected_ucb": 49.6}


def test_ranking_by_mean_auc_is_side_by_side_with_intervals() -> None:
    other = {**LEVELS, "expected_ucb": 50.4}
    result = compare(_flat(LEVELS, 8), _flat(other, 8), seed=0, n_resamples=50)
    assert [(r.strategy, r.main_rank, r.sensitivity_rank) for r in result.ranking] == [
        ("random", 3, 3), ("ucb", 4, 4), ("ucb_positive", 1, 2), ("expected_ucb", 2, 1)]
    assert {r.main_mean_auc_interval.label for r in result.ranking} == {"bootstrap over trials"}
    assert len(result.pairs) == 6


def test_a_sign_change_moves_the_ranking() -> None:
    """+0.4 C becoming -0.4 C is a real reversal."""
    result = compare(_flat(LEVELS, 8), _flat({**LEVELS, "expected_ucb": 50.4}, 8), seed=0, n_resamples=50)
    changed = [(p.strategy_a, p.strategy_b) for p in result.pairs if p.sign_changed]
    assert changed == [("ucb_positive", "expected_ucb")] and result.ranking_moved


def _noisy(shift: float) -> dict:
    """Two strategies whose paired difference is shift plus seed-dependent noise."""
    noise = np.random.default_rng(1).normal(0, 1, size=40)
    return {"a": [make_trajectory([50.0 + shift + noise[s]] * 4, seed=s) for s in range(40)],
            "b": [make_trajectory([50.0] * 4, seed=s) for s in range(40)]}


def test_a_significance_change_alone_is_flagged_but_does_not_move_the_ranking() -> None:
    """The median keeps its sign while p crosses 0.05: a threshold artefact."""
    for strong, weak in ((1.0, s) for s in np.linspace(0.9, 0.0, 91)):
        result = compare(_noisy(strong), _noisy(weak), seed=0, n_resamples=50)
        (pair,) = result.pairs
        if pair.significance_changed and pair.sensitivity_median_difference > 0:
            break
    else:
        pytest.fail("the example must contain a same-sign significance change")
    assert pair.main_p_holm < 0.05 <= pair.sensitivity_p_holm
    assert not pair.sign_changed and not result.ranking_moved
    text = comparison_text(result, "label")
    assert "significance changed (not the criterion)" in text and "did not move" in text


def _median_difference_study(median: float) -> dict:
    """Two strategies whose paired difference is noise around exactly this median."""
    noise = np.random.default_rng(1).normal(0, 1, size=41)
    noise -= np.median(noise)
    return {"a": [make_trajectory([50.0 + median + noise[s]] * 4, seed=s) for s in range(41)],
            "b": [make_trajectory([50.0] * 4, seed=s) for s in range(41)]}


def test_a_sign_change_moves_the_ranking_even_when_neither_side_is_significant() -> None:
    result = compare(_median_difference_study(0.1), _median_difference_study(-0.1), seed=0, n_resamples=50)
    (pair,) = result.pairs
    assert pair.main_median_difference == pytest.approx(0.1)
    assert pair.sensitivity_median_difference == pytest.approx(-0.1)
    assert pair.main_p_holm > 0.05 and pair.sensitivity_p_holm > 0.05 and not pair.significance_changed
    assert pair.sign_changed and result.ranking_moved


def test_a_median_of_zero_in_one_study_is_flagged_and_is_not_a_reversal() -> None:
    same = {**LEVELS, "expected_ucb": LEVELS["ucb_positive"]}
    result = compare(_flat(LEVELS, 8), _flat(same, 8), seed=0, n_resamples=50)
    pair = next(p for p in result.pairs if (p.strategy_a, p.strategy_b) == ("ucb_positive", "expected_ucb"))
    assert pair.touches_zero and not pair.sign_changed and not result.ranking_moved


def test_identical_studies_do_not_move() -> None:
    result = compare(_flat(LEVELS, 8), _flat(LEVELS, 8), seed=0, n_resamples=50)
    assert not result.ranking_moved
    assert not any(p.sign_changed or p.significance_changed or p.touches_zero for p in result.pairs)


def test_text_states_the_label_the_criterion_the_power_note_and_every_unit() -> None:
    result = compare(_flat(LEVELS, 8), _flat(LEVELS, 8), seed=0, n_resamples=50)
    text = comparison_text(result, REDUCED)
    assert isinstance(result, Comparison) and text.startswith(REDUCED)
    assert POWER_NOTE in text and "same seeds" in POWER_NOTE
    assert "change of sign in a pair's median difference" in text
    assert text.count("bootstrap over trials") == 2 * 4 + 2 * 6  # every interval on both sides


# --- end to end ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def main_run(study, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("main_study")
    assert main.main(["--trials", "3", "--budget", "6", "--out", str(out), "--skip-model-quality", "--allow-dirty",
                      "--n-jobs", "1"]) == 0
    return out


def test_trajectories_survive_the_csv_round_trip_exactly(main_run, study, features) -> None:
    loaded = run.read_trajectories(main_run)
    assert list(loaded) == STRATEGIES
    for name, trajectories in loaded.items():
        for t in trajectories:
            fresh = run_trial(study, features, name, budget=6, seed=t.seed)
            assert np.array_equal(t.chosen, fresh.chosen) and np.array_equal(t.active, fresh.active)
            for column in run.FLOAT_COLUMNS:
                assert np.array_equal(getattr(t, column), getattr(fresh, column), equal_nan=True), column
            assert (t.n_init, t.budget, t.fallback) == (fresh.n_init, fresh.budget, fresh.fallback)


def test_n_init_1_is_exactly_the_main_study(main_run, study, tmp_path) -> None:
    """The main study's own value is in the sweep, so this run must reproduce it bit for bit."""
    result = run.run_sensitivity(study, CONFIGS["n_init_1"], main_run, tmp_path, trials=3, budget=6, n_jobs=1)
    assert not result.ranking_moved
    for row in result.ranking:
        assert row.main_mean_auc == row.sensitivity_mean_auc and row.main_rank == row.sensitivity_rank


def test_the_kernel_reaches_both_models_of_the_loop(study, features) -> None:
    trajectory = run_trial(study, features, "ucb_positive", budget=12, seed=0, kernel=MATERN)
    assert {r.model for r in trajectory.fits} == {"classifier", "regressor"}
    assert all(r.length_scale > 0 and np.isnan(r.sigma_0) for r in trajectory.fits)


@pytest.mark.parametrize("name", ["matern", "compact24", "n_init_3"])
def test_the_configuration_reaches_the_trials(main_run, study, tmp_path, name: str) -> None:
    """The folder says Matern, so the fits inside it must be Matern; same for the other settings."""
    run.run_sensitivity(study, CONFIGS[name], main_run, tmp_path, trials=3, budget=6, n_jobs=1)
    folder = tmp_path / "sensitivity" / name
    fits = pd.read_csv(folder / "fits.csv")
    assert len(fits) > 0
    assert fits["length_scale"].notna().all() == (name == "matern")
    assert fits["sigma_0"].isna().all() == (name == "matern")
    initial = pd.read_csv(folder / "trajectories.csv").groupby(["strategy", "seed"])["is_initial"].sum()
    assert set(initial) == {CONFIGS[name].n_init}
    if name == "compact24":
        one_hot = pd.read_csv(main_run / "fits.csv")
        assert not np.array_equal(fits["sigma_0"].to_numpy(), one_hot["sigma_0"].to_numpy()), "must not be the 746-dim run"


@pytest.mark.parametrize("name", ["matern", "compact24", "n_init_3"])
def test_sensitivity_run_writes_labelled_results(main_run, study, tmp_path, name: str) -> None:
    run.run_sensitivity(study, CONFIGS[name], main_run, tmp_path, trials=3, budget=6, n_jobs=1)
    folder = tmp_path / "sensitivity" / name
    label = run_label(CONFIGS[name], 3, 6)
    for path in folder.glob("*.csv"):
        assert set(pd.read_csv(path)["run_label"]) == {label}, path.name
    assert (folder / "comparison.txt").read_text(encoding="utf-8").startswith(label)
    assert len(pd.read_csv(folder / "pair_changes.csv")) == 6
    assert sorted(pd.read_csv(folder / "trajectories.csv")["seed"].unique()) == [0, 1, 2]
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    assert settings["status"] == "complete" and settings["provenance"] == run.provenance()
    assert settings["allow_dirty"] is False  # run_sensitivity alone never waives the check; main.py does that
    assert set(settings["wall_seconds"]) == {"simulation", "simulation_statistics", "comparison", "total"}


def test_official_run_refuses_a_main_run_that_is_not_the_main_study(main_run, study, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run, "run_simulation", lambda *a, **k: pytest.fail("must refuse before running anything"))
    with pytest.raises(ValueError, match="main study"):
        run.run_sensitivity(study, CONFIGS["matern"], main_run, tmp_path, trials=200, budget=100, n_jobs=1)
