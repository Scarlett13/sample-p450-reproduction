"""A guard that no ConvergenceWarning escapes the library, and one shared small results folder.

src/models.py catches the ConvergenceWarnings of every GP fit around that one
fit and keeps them on the fit's record, so none should reach the test run.
This counter catches any that still escape, logs them per test, and prints the
total in the terminal summary (expected: 0). Other warnings pass through.
"""

from __future__ import annotations

import functools
import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from src import main
from src import model_quality
from src import run
from src.diagnostics import NOISE_LOWER_BOUND_MESSAGE

logger = logging.getLogger("tests.convergence_warnings")


class ConvergenceWarningCounter:
    """Counts suppressed ConvergenceWarnings; keeps their messages."""

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.by_test: dict[str, int] = {}

    @contextmanager
    def counting(self, label: str) -> Iterator[list[str]]:
        """Suppress and count ConvergenceWarnings raised inside the block.

        Yields the list of messages caught in this block. Other warnings are
        re-emitted, so only ConvergenceWarning is kept out of the output.
        """
        caught_here: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield caught_here
        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                caught_here.append(str(warning.message))
            else:
                warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
        if caught_here:
            self.messages.extend(caught_here)
            self.by_test[label] = self.by_test.get(label, 0) + len(caught_here)
            logger.info("suppressed %d ConvergenceWarning(s) in %s (counted)", len(caught_here), label)

    @property
    def total(self) -> int:
        return len(self.messages)


COUNTER = ConvergenceWarningCounter()


@pytest.fixture(autouse=True)
def _count_convergence_warnings(request: pytest.FixtureRequest) -> Iterator[None]:
    with COUNTER.counting(request.node.nodeid):
        yield


@pytest.fixture
def convergence_counter() -> ConvergenceWarningCounter:
    return COUNTER


def pytest_terminal_summary(terminalreporter) -> None:
    lower = sum(NOISE_LOWER_BOUND_MESSAGE in m for m in COUNTER.messages)
    terminalreporter.write_sep("-", "ConvergenceWarnings that escaped the library (expected 0)")
    terminalreporter.write_line(
        f"{COUNTER.total} ConvergenceWarning(s) suppressed across {len(COUNTER.by_test)} test(s); "
        f"{lower} of them for noise_level at its lower bound"
    )


# --- one small results folder, written by the real pipeline, shared by the builder and figure tests ---

SMALL_RUN = "small"
MODEL_STRATEGIES = ("ucb", "ucb_positive", "expected_ucb")


@pytest.fixture(scope="session")
def pristine(tmp_path_factory) -> Path:
    """results/small: a main run, an N_init = 1 sensitivity run and the report figures.

    Only the size is small: 2 trials per strategy at the real budget of 100, and
    a model-quality study cut to 2 seeds and 2 blocks. The figures read it as
    they would read the main study; Fig 6 refits seed 0's buffered grouped folds.
    """
    root = tmp_path_factory.mktemp("pristine")
    out = root / "results" / SMALL_RUN
    all_holdouts = model_quality._usable_holdouts

    def two_blocks(study):
        usable, skipped = all_holdouts(study)
        return {block: folds for block, folds in usable.items() if block in (0, 1)}, skipped

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "evaluate_cv", functools.partial(model_quality.evaluate_cv, seeds=(0, 1)))
        patch.setattr(model_quality, "_usable_holdouts", two_blocks)
        common = ["--trials", "2", "--budget", "100", "--n-jobs", "1", "--allow-dirty"]
        assert main.main([*common, "--out", str(out)]) == 0
        assert main.main([*common, "--sensitivity", "n_init_1", "--main-results", str(out), "--out", str(out)]) == 0
    assert main.main(["--figures", "--main-results", str(out), "--allow-dirty"]) == 0
    fits = pd.read_csv(out / "fits.csv", low_memory=False).query("model == 'regressor'")
    for strategy in MODEL_STRATEGIES:
        rounds = fits[fits.strategy == strategy]["round_number"]
        assert (rounds < 10).any() and (rounds >= 10).any(), f"{strategy}: the fixture needs regressor fits in both windows"
    return root
