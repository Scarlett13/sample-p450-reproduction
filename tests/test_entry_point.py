"""The CLI entry point must import and build, so a broken entry point fails here,
not only when someone runs it."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_src_main_imports_and_its_parser_builds() -> None:
    entry = importlib.import_module("src.main")
    parser = entry.build_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    options = {option for action in parser._actions for option in action.option_strings}
    assert {"--strategies", "--trials", "--budget", "--n-init", "--seed", "--out"} <= options


def test_python_m_src_main_help_runs_from_the_repo_root() -> None:
    completed = subprocess.run([sys.executable, "-m", "src.main", "--help"], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8")
    assert completed.returncode == 0, completed.stderr
    assert "--strategies" in completed.stdout
