"""A guard that no ConvergenceWarning escapes the library.

src/models.py catches the ConvergenceWarnings of every GP fit around that one
fit and keeps them on the fit's record, so none should reach the test run.
This counter catches any that still escape, logs them per test, and prints the
total in the terminal summary (expected: 0). Other warnings pass through.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from sklearn.exceptions import ConvergenceWarning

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
