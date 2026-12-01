"""Tests for the regime-identification core (``src.regime``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import REGIME_NAMES
from src.regime import AnchorSpec, fit_model, score_new_month


@pytest.mark.parametrize("family", [
    "mixture_gaussian", "mixture_student", "hmm_gaussian", "hmm_student",
])
def test_fit_model_runs_without_anchors(synthetic_panel: pd.DataFrame, family: str) -> None:
    """Every model family fits on the synthetic panel without anchors."""
    model = fit_model(synthetic_panel.values, family=family, method="constrained",
                       anchors=None, n_restarts=1)
    assert model.weights.shape == (4,)
    assert model.means.shape == (4, synthetic_panel.shape[1])
    assert np.all(model.weights >= 0)
    assert np.isclose(model.weights.sum(), 1.0, atol=1e-6)
    resp = model.responsibilities(synthetic_panel.values)
    assert resp.shape == (synthetic_panel.shape[0], 4)
    assert np.allclose(resp.sum(axis=1), 1.0, atol=1e-6)


def test_fit_model_oaci_preserves_four_regimes(synthetic_panel: pd.DataFrame) -> None:
    """OACI-EM should keep all four regimes active on synthetic data."""
    idx = synthetic_panel.index
    anchor_dates = {
        pd.Timestamp("2008-10-31"): (0, True),   # Crisis hard
        pd.Timestamp("2008-11-30"): (0, True),   # Crisis hard
        pd.Timestamp("2022-06-30"): (1, False),  # Inflation soft
    }
    rows, targets, hards = [], [], []
    for d, (k, hard) in anchor_dates.items():
        if d in idx:
            rows.append(int(idx.get_loc(d)))
            targets.append(int(k))
            hards.append(bool(hard))
    anchors = AnchorSpec(indices=rows, target_regime=targets, hard=hards)
    model = fit_model(synthetic_panel.values, family="mixture_gaussian", method="oaci",
                       anchors=anchors, n_restarts=1)
    # The four regime weights should all be strictly positive.
    assert np.all(model.weights > 0), f"missing regime: weights={model.weights}"


def test_score_new_month_returns_valid_probabilities(synthetic_panel: pd.DataFrame) -> None:
    """``score_new_month`` outputs a probability vector of length K."""
    model = fit_model(synthetic_panel.values[:-1], family="mixture_gaussian",
                       method="constrained", anchors=None, n_restarts=1)
    scores = score_new_month(model, synthetic_panel.values[:-1],
                              synthetic_panel.values[-1], tilt=False)
    assert scores.shape == (4,)
    assert np.all(scores >= 0)
    assert np.isclose(scores.sum(), 1.0, atol=1e-6)
    assert list(REGIME_NAMES) == ["Crisis", "Inflation", "Expansion", "Fragile"]
