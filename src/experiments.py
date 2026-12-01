"""Experiment entry points.

Each ``run_experiment_N`` function loads the data for its experiment, runs the
walk-forward or static estimation, computes the comparison metrics, and writes
the aggregate summary tables and static figures into ``results/``. They are the
only functions the scripts in ``exp/`` call.
"""
from __future__ import annotations

from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _ensure_results_dir() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def run_experiment_1() -> None:
    """Walk-forward regime identification and macroeconomic evaluation."""
    from src.exp1 import run as _run

    _ensure_results_dir()
    _run()


def run_experiment_2() -> None:
    """Three-asset rules-based allocation backtests."""
    from src.exp2 import run as _run

    _ensure_results_dir()
    _run()


def run_experiment_3() -> None:
    """Seven-asset fixed regime portfolio estimation and backtests."""
    from src.exp3 import run as _run

    _ensure_results_dir()
    _run()


def run_experiment_4() -> None:
    """Monthly portfolio updates against the semi-supervised SHMM signal."""
    from src.exp4 import run as _run

    _ensure_results_dir()
    _run()
