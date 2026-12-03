"""Tests for tools/build_report.py, the script that fills docs/REPORT.md (spec 6).

The builder is a script, so it is run as one: in a second process, on a small
results folder written by the real pipeline. Only the size is small: 2 trials
per strategy at the real budget of 100, and a model-quality study cut to 2
seeds and 2 blocks so the fixture takes about a minute instead of six. Each
test copies that folder and changes one thing in the copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import figures
from src import report_plots
from src import run

REPO = Path(__file__).resolve().parent.parent
BUILDER = REPO / "tools" / "build_report.py"
RUN = "small"  # tests/conftest.py SMALL_RUN: the pristine fixture lives there
MODEL_STRATEGIES = ("ucb", "ucb_positive", "expected_ucb")


@pytest.fixture
def root(pristine: Path, tmp_path: Path) -> Path:
    copy = tmp_path / "root"
    shutil.copytree(pristine, copy)
    return copy


def build(root: Path, *extra: str) -> str:
    """Run the builder in its own process and return the report text."""
    out = root / "REPORT.md"
    completed = subprocess.run(
        [sys.executable, str(BUILDER), str(root), RUN, str(out), *extra],
        capture_output=True, text=True, encoding="utf-8", cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert completed.returncode == 0, completed.stderr
    return out.read_text(encoding="utf-8")


def edit_settings(path: Path, **changes) -> None:
    settings = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            settings.pop(key, None)
        elif key == "code_state":
            settings["provenance"]["code_state"] = value
        else:
            settings[key] = value
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def all_settings(root: Path) -> list[Path]:
    """settings.json of the main run, the N_init = 1 run and the report figures."""
    folder = root / "results" / RUN
    return [folder / "settings.json", folder / "sensitivity" / "n_init_1" / "settings.json",
            folder / "figures" / "settings.json"]


def test_every_mean_in_the_report_is_the_one_in_the_csv(root: Path) -> None:
    text = build(root)
    means = pd.read_csv(root / "results" / RUN / "strategy_means.csv")
    assert len(means) == 8, "two statistics for each of four strategies"
    for r in means.itertuples():
        assert f"| {r.statistic} | {r.role} | {r.strategy} | {r.mean:.2f} |" in text


def test_a_small_run_is_called_what_it_is(root: Path) -> None:
    text = build(root)
    assert run.SMOKE_RUN in text and "they are not results" in text
    assert "The simulation numbers below come from the 1,000-trial main study." not in text


def test_a_clean_run_carries_no_warning(root: Path) -> None:
    for path in all_settings(root):
        edit_settings(path, code_state="clean", allow_dirty=False)
    text = build(root)
    assert "UNTRACEABLE" not in text
    assert text.count("| traceable | clean |") == 3


def test_a_dirty_run_is_labelled_with_its_dirty_paths(root: Path) -> None:
    main_settings, sensitivity_settings, figures_settings = all_settings(root)
    edit_settings(main_settings, code_state="clean", allow_dirty=False)
    edit_settings(figures_settings, code_state="clean", allow_dirty=False)
    edit_settings(sensitivity_settings, code_state="dirty: src/models.py", allow_dirty=True)
    text = build(root)
    banner = text.splitlines()[2]
    assert banner.startswith("**WARNING: UNTRACEABLE RESULTS.**"), banner
    assert "sensitivity n_init_1" in banner and "main run" not in banner
    assert "| **WARNING: UNTRACEABLE RESULT** | dirty: src/models.py |" in text
    assert re.search(r"\| sensitivity n_init_1 \| \*\*WARNING: UNTRACEABLE RESULT\*\* \| dirty: src/models.py \| "
                     r"[0-9a-f]{40} \| True \|", text)


def test_a_run_that_recorded_no_commit_is_untraceable(root: Path) -> None:
    main_settings, sensitivity_settings, _ = all_settings(root)
    edit_settings(main_settings, provenance=None, allow_dirty=None)
    edit_settings(sensitivity_settings, code_state="clean", allow_dirty=False)
    text = build(root)
    assert text.splitlines()[2].startswith("**WARNING: UNTRACEABLE RESULTS.**")
    assert "untraceable: settings.json records no commit (the run predates provenance recording)" in text
    assert "| not available | not recorded |" in text


def set_specification(path: Path, sha256: str | None) -> None:
    """Record sha256 as the run's specification hash, or remove the record (a run from before it existed)."""
    settings = json.loads(path.read_text(encoding="utf-8"))
    if sha256 is None:
        settings["provenance"].pop("specification", None)
    else:
        settings["provenance"]["specification"] = {"path": "docs/specification.pdf", "sha256": sha256}
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def test_the_specification_each_result_implements_is_named_by_its_hash(root: Path) -> None:
    spec = root / "docs" / "specification.pdf"
    spec.parent.mkdir()
    spec.write_bytes(b"%PDF the spec that governed the run")
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()
    for path in all_settings(root):
        set_specification(path, digest)
    text = build(root)
    assert re.search(rf"\| sensitivity n_init_1 \| .* \| [0-9a-f]{{40}} \| True \| {digest[:12]} \|", text)
    assert (f"The specification with SHA-256 `{digest}` governed 3 of 3 results. It is the "
            "`docs/specification.pdf` in this checkout.") in text
    spec.write_bytes(b"%PDF a later spec")
    assert (f"The specification with SHA-256 `{digest}` governed 3 of 3 results. It is NOT the "
            "`docs/specification.pdf` in this checkout") in build(root)


def test_a_run_from_before_specification_recording_says_so(root: Path) -> None:
    main_settings, _, _ = all_settings(root)
    set_specification(main_settings, None)
    text = build(root)
    assert re.search(r"\| main run \(SMOKE RUN, not a result\) \| .* \| not recorded \|", text)
    assert "1 of 3 results recorded no specification hash (the run predates specification recording)." in text


def test_sensitivity_runs_not_yet_finished_are_listed(root: Path) -> None:
    text = build(root)
    assert "Not completed when this report was built: matern, compact24, n_init_3, n_init_5, n_init_10, n_init_15." in text


def test_n_init_1_reproducing_the_main_run_is_checked_not_assumed(root: Path) -> None:
    assert "reproduces the main study on the same seeds bit for bit" in build(root)
    path = root / "results" / RUN / "sensitivity" / "n_init_1" / "trajectories.csv"
    frame = pd.read_csv(path)
    frame.loc[frame.index[-1], "best_t50"] += 1e-9
    frame.to_csv(path, index=False)
    assert "**The N_init = 1 run does NOT reproduce the main study on the same seeds.**" in build(root)


def set_at_bound(root: Path, rule) -> None:
    """Overwrite the at-bound flag of every regressor fit with rule(strategy, late)."""
    path = root / "results" / RUN / "fits.csv"
    fits = pd.read_csv(path, low_memory=False)
    regressor = fits.model == "regressor"
    late = fits.round_number >= 10
    fits.loc[regressor, "noise_at_lower_bound"] = [rule(s, l) for s, l in zip(fits.strategy[regressor], late[regressor])]
    fits.to_csv(path, index=False)


def test_the_hypothesis_is_supported_when_every_strategy_falls(root: Path) -> None:
    set_at_bound(root, lambda strategy, late: not late)
    text = build(root)
    assert "## Hypothesis supported: the noise collapse is confined to early rounds" in text
    assert "The reversal between strategies is the finding" not in text
    assert "the fraction rises after experiment 10" not in text


def test_the_hypothesis_is_rejected_and_the_reversal_named_when_one_strategy_rises(root: Path) -> None:
    set_at_bound(root, lambda strategy, late: late if strategy == "ucb" else not late)
    text = build(root)
    assert "## Hypothesis rejected: the noise collapse is confined to early rounds" in text
    assert "**Rejected**: for ucb the fraction rises after experiment 10." in text
    assert "The reversal between strategies is the finding, not the level." in text


def test_the_hypothesis_is_not_established_when_the_intervals_overlap(root: Path) -> None:
    set_at_bound(root, lambda strategy, late: False)
    text = build(root)
    assert "## Hypothesis not established: the noise collapse is confined to early rounds" in text
    for strategy in MODEL_STRATEGIES:
        assert re.search(rf"\| {strategy} \| 0\.0000 \[0\.0000, 0\.0000\] \(bootstrap over trials\) \|.*\| no clear change \|",
                         text)


def test_wall_times_come_from_settings_and_missing_ones_say_so(root: Path) -> None:
    main_settings, _, _ = all_settings(root)
    assert re.search(r"\| main study \| 1 \| simulation [0-9.e-]+, simulation_statistics [0-9.e-]+, "
                     r"model_quality [0-9.e-]+, total [0-9.e-]+ \|", build(root))
    edit_settings(main_settings, wall_seconds=None)
    assert "| main study | 1 | not recorded |" in build(root)


# --- figures: one caption each, every number read from the figure CSVs ---

def captions(text: str) -> dict[int, str]:
    lines = [line for line in text.splitlines() if line.startswith("**Fig ")]
    return {int(line[6]): line for line in lines}


def test_each_figure_has_an_image_and_a_one_line_caption(root: Path) -> None:
    text = build(root)
    assert "## Figures" in text
    found = captions(text)
    assert sorted(found) == [1, 2, 3, 4, 5, 6]
    for number, name in figures.FIGURES.items():
        css_px = round(report_plots.REPORT_WIDTHS[number] * 96)  # shown at the width it is drawn, so text is nominal size
        assert f'<img src="results/{RUN}/figures/{name}.png" alt="Fig {number}" width="{css_px}">' in text, name


def test_captions_carry_the_numbers_of_the_figure_csvs(root: Path) -> None:
    found = captions(build(root))
    folder = root / "results" / RUN / "figures"
    reached = pd.read_csv(folder / "fig2_fraction_reached.csv")
    last = reached[reached.experiment == reached.experiment.max()]
    for row in last.itertuples():
        assert f"{row.strategy} {100 * row.fraction:.1f}%" in found[2]
    scatter = pd.read_csv(folder / "fig6_predicted_vs_measured.csv")
    assert f"Pearson r = {scatter.pearson_r[0]:.3f}" in found[6]
    assert ("This is the regressor panel only, 187 active sequences, so it is comparable to the right-hand "
            "portion of the paper's Figure 1b, not to the whole figure with its inactive strips.") in found[6]
    assert "leaky baseline" in found[3] and "range over 2 blocks" in found[3]


def test_the_fig3_caption_names_the_split_labels_drawn_in_the_figure(root: Path) -> None:
    found = captions(build(root))
    assert "one panel per metric" in found[3]
    assert "labelled buffered grouped, block-holdout and random (leaky)" in found[3]


def test_the_fig5_caption_explains_random_and_names_the_runs_not_drawn(root: Path) -> None:
    caption = captions(build(root))[5]
    assert "Under N_init = 1 random's picks are identical seed by seed to the main study's" in caption
    pending = "n_init_3, n_init_5, n_init_10, n_init_15, compact24, matern"
    assert f"Not finished when the figures were drawn: {pending}." in caption


def paired_random_ucb(root: Path) -> pd.Series:
    path = root / "results" / RUN / "sensitivity" / "n_init_1" / "paired_primary_auc.csv"
    paired = pd.read_csv(path)
    return paired[(paired.strategy_a == "random") & (paired.strategy_b == "ucb")].iloc[0]


def test_the_fig5_caption_gives_the_paired_differences_the_reversals_rest_on(root: Path) -> None:
    caption = captions(build(root))[5]
    assert ("The figure plots marginal means, while the reversals are established on paired differences, which are "
            "the correct and more powerful comparison when every strategy runs on the same seeds.") in caption
    row = paired_random_ucb(root)
    assert (f"N_init = 1 {row.median_difference:+.3f} [{row.median_difference_lo:+.3f}, "
            f"{row.median_difference_hi:+.3f}]") in caption
    assert "Overlapping marginal intervals are not evidence against a paired result." in caption


def test_a_paired_result_hidden_by_overlapping_marginal_intervals_is_named(root: Path) -> None:
    folder = root / "results" / RUN
    points = pd.read_csv(folder / "figures" / "fig5_sensitivity_ucb_auc.csv")
    points.loc[0, ["ucb_mean", "ucb_lo", "ucb_hi", "random_mean", "random_lo", "random_hi"]] = \
        [58.9, 58.4, 59.3, 58.6, 58.3, 58.9]
    points.to_csv(folder / "figures" / "fig5_sensitivity_ucb_auc.csv", index=False)
    path = folder / "sensitivity" / "n_init_1" / "paired_primary_auc.csv"
    paired = pd.read_csv(path)
    pair = (paired.strategy_a == "random") & (paired.strategy_b == "ucb")
    paired.loc[pair, ["median_difference", "median_difference_lo", "median_difference_hi"]] = [-0.639, -1.137, -0.134]
    paired.to_csv(path, index=False)
    caption = captions(build(root))[5]
    assert "N_init = 1 -0.639 [-1.137, -0.134]" in caption
    assert ("Under N_init = 1 the paired interval excludes zero although the marginal intervals overlap. "
            "Overlapping marginal intervals are not evidence against a paired result.") in caption


def test_figures_not_drawn_yet_are_reported_not_invented(root: Path) -> None:
    shutil.rmtree(root / "results" / RUN / "figures")
    text = build(root)
    assert "Not drawn yet. Draw them with `python -m src.main --figures --main-results results`." in text
    assert not captions(text)


# --- the reproducibility check: the same command run twice, compared file by file ---

SETTINGS_RECORDED_ONLY_NOW = ("provenance", "traceable", "allow_dirty", "status", "started_at", "finished_at",
                              "wall_seconds")


def earlier_copy(root: Path) -> Path:
    """A second copy of the run, standing in for the earlier run of the same command."""
    earlier = root / "results_untraceable"
    shutil.copytree(root / "results" / RUN, earlier)
    return earlier


def compared_files(folder: Path) -> int:
    return sum(1 for path in folder.rglob("*") if path.is_file() and path.name != "settings.json")


def test_there_is_no_reproducibility_section_without_an_earlier_run(root: Path) -> None:
    assert "## Reproducibility check" not in build(root)


def test_an_identical_rerun_is_reported_as_bit_for_bit(root: Path) -> None:
    earlier = earlier_copy(root)
    text = build(root, "--compare-with", str(earlier))
    n = compared_files(earlier)
    assert n > 30, "CSVs, figures and the comparison text of both runs"
    assert f"Bit-for-bit: **yes**. All {n} files that both runs wrote are identical byte for byte." in text
    assert "settings.json, apart from the provenance and timing" in text and "no difference" in text


def test_a_changed_value_is_named_with_its_file_column_and_size(root: Path) -> None:
    earlier = earlier_copy(root)
    path = earlier / "strategy_means.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[0, "mean"] = repr(float(frame.loc[0, "mean"]) + 2.5e-13)
    frame.to_csv(path, index=False)
    text = build(root, "--compare-with", str(earlier))
    assert f"Bit-for-bit: **no**. 1 of {compared_files(earlier)} files that both runs wrote differ." in text
    assert re.search(r"\| strategy_means\.csv \| mean \| 1 of 8 \| 2\.5e-13 \| [0-9.e-]+ \|", text)
    assert "strategy_means.csv | run_label" not in text, "only the changed column is listed"


def test_a_figure_that_differs_is_named(root: Path) -> None:
    earlier = earlier_copy(root)
    with open(earlier / "primary_curve.png", "ab") as handle:
        handle.write(b"\0")
    text = build(root, "--compare-with", str(earlier))
    assert "| primary_curve.png | (bytes) | not a table |" in text


def test_a_changed_row_count_is_reported_as_a_shape_difference(root: Path) -> None:
    earlier = earlier_copy(root)
    path = earlier / "sensitivity" / "n_init_1" / "targets.csv"
    pd.read_csv(path, dtype=str, keep_default_na=False).iloc[:-1].to_csv(path, index=False)
    text = build(root, "--compare-with", str(earlier))
    assert "| sensitivity/n_init_1/targets.csv | (shape) |" in text


def test_settings_that_differ_only_in_what_the_earlier_run_did_not_record_are_the_same(root: Path) -> None:
    earlier = earlier_copy(root)
    for path in (earlier / "settings.json", earlier / "sensitivity" / "n_init_1" / "settings.json"):
        edit_settings(path, **{key: None for key in SETTINGS_RECORDED_ONLY_NOW})
    text = build(root, "--compare-with", str(earlier))
    assert "Bit-for-bit: **yes**." in text
    assert "| earlier | not recorded | not recorded |" in text
    edit_settings(earlier / "settings.json", budget=99)
    assert "| settings.json | budget | 100 | 99 |" in build(root, "--compare-with", str(earlier))


def test_files_written_by_only_one_run_are_listed_not_compared(root: Path) -> None:
    earlier = earlier_copy(root)
    (earlier / "targets.csv").unlink()
    (earlier / "old_smoke").mkdir()
    for k in range(3):
        (earlier / "old_smoke" / f"f{k}.csv").write_text("a\n1\n", encoding="utf-8")
    text = build(root, "--compare-with", str(earlier))
    assert f"All {compared_files(earlier) - 3} files that both runs wrote are identical byte for byte." in text
    assert "Only in this run: targets.csv." in text
    assert "Only in the earlier folder: old_smoke/ (3 files)." in text
