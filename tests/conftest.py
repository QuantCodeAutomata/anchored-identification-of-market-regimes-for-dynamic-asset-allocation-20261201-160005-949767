"""Shared pytest fixtures and marker registration."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``market_data`` marker used by the real-data tests."""
    config.addinivalue_line(
        "markers",
        "market_data: test that hits the live QuantX / Massive / FRED APIs",
    )


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def synthetic_panel(rng: np.random.Generator) -> pd.DataFrame:
    """Twelve-indicator panel drawn from a four-component mixture with the
    regime sign templates of Appendix I. 420 monthly observations."""
    from src.config import INDICATOR_NAMES
    from src.regime import SIGN_TEMPLATE_MEAN
    n_months = 420
    n_ind = len(INDICATOR_NAMES)
    dates = pd.date_range("1991-01-31", periods=n_months, freq="ME")
    probs = np.array([0.15, 0.10, 0.65, 0.10])
    centers = SIGN_TEMPLATE_MEAN  # (K, d) regime centroids from Table I.6
    labels = rng.choice(4, size=n_months, p=probs)
    noise = rng.standard_normal((n_months, n_ind)) * 0.6
    data = centers[labels] + noise
    return pd.DataFrame(data, index=dates, columns=list(INDICATOR_NAMES))


@pytest.fixture(scope="session")
def synthetic_returns(rng: np.random.Generator) -> pd.DataFrame:
    """Monthly return panel for the seven-asset universe, 420 observations."""
    dates = pd.date_range("1991-01-31", periods=420, freq="ME")
    cols = ["SPXT", "LUATTRUU", "LF98TRUU", "BCOMTR", "DXY", "MXEF", "NEIXCTAT"]
    r = rng.normal(loc=0.006, scale=0.04, size=(len(dates), len(cols)))
    return pd.DataFrame(r, index=dates, columns=cols)


@pytest.fixture(scope="session")
def live_api_available() -> bool:
    return bool(os.environ.get("DATALOADER_API_KEY")) and bool(
        os.environ.get("MASSIVE_API_KEY")
    )
