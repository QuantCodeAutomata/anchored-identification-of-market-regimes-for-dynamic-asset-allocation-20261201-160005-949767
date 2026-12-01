"""Tests for ``src.portfolio`` (allocation rules, optimizer, backtest, stats)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MONTHS_PER_YEAR, REGIME_NAMES
from src.portfolio import (
    THREE_ASSET_RULES, backtest, rule_all_weather, rule_bond_floor,
    rule_cash_shelter, solve_regime_portfolio, score_weighted_asset_weights,
    summary_stats,
)


@pytest.fixture
def equal_scores() -> pd.DataFrame:
    dates = pd.date_range("1995-01-31", periods=36, freq="ME")
    return pd.DataFrame(0.25, index=dates, columns=list(REGIME_NAMES))


@pytest.fixture
def expansion_scores() -> pd.DataFrame:
    dates = pd.date_range("1995-01-31", periods=36, freq="ME")
    return pd.DataFrame(
        {n: (1.0 if n == "Expansion" else 0.0) for n in REGIME_NAMES},
        index=dates,
    )


def test_bond_floor_weights_sum_to_one(equal_scores: pd.DataFrame) -> None:
    w = rule_bond_floor(equal_scores)
    assert list(w.columns) == ["SPXT", "LUATTRUU", "BCOMTR"]
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-10)
    # With equal scores 70%*0.25 = 17.5% equities, 82.5% bonds.
    assert np.allclose(w["SPXT"], 0.70 * 0.25)
    assert np.allclose(w["BCOMTR"], 0.0)


def test_bond_floor_full_equity_in_expansion(expansion_scores: pd.DataFrame) -> None:
    w = rule_bond_floor(expansion_scores)
    assert np.allclose(w["SPXT"], 0.70)
    assert np.allclose(w["LUATTRUU"], 0.30)
    assert np.allclose(w["BCOMTR"], 0.0)


def test_all_weather_pure_regimes() -> None:
    dates = pd.date_range("1995-01-31", periods=4, freq="ME")
    scores = pd.DataFrame(np.eye(4), index=dates, columns=list(REGIME_NAMES))
    w = rule_all_weather(scores)
    # Row 0: Crisis -> bonds; row 1: Inflation -> commodities;
    # row 2: Expansion -> equities; row 3: Fragile -> bonds.
    assert np.allclose(w.iloc[0].values, [0.0, 1.0, 0.0])
    assert np.allclose(w.iloc[1].values, [0.0, 0.0, 1.0])
    assert np.allclose(w.iloc[2].values, [1.0, 0.0, 0.0])
    assert np.allclose(w.iloc[3].values, [0.0, 1.0, 0.0])


def test_cash_shelter_components_valid(equal_scores: pd.DataFrame) -> None:
    """Cash shelter only lists the three risky assets; the residual is cash
    and earns zero (Section 5.1). Weights must be non-negative and sum to at
    most 1."""
    w = rule_cash_shelter(equal_scores)
    assert (w >= -1e-12).all().all()
    assert (w.sum(axis=1) <= 1.0 + 1e-10).all()
    # With equal 0.25 scores, equity = 0.175, p_R = 0.50, cash = 0.825*0.5*0.9
    assert np.allclose(w["SPXT"], 0.175)


def test_backtest_matches_hand_computation() -> None:
    """With zero cost and a constant 100%-equity target, the net return equals
    the asset return each month (Equation K.1 of Appendix K)."""
    dates = pd.date_range("1995-01-31", periods=6, freq="ME")
    tw = pd.DataFrame({"SPXT": 1.0, "LUATTRUU": 0.0}, index=dates)
    rets = pd.DataFrame({"SPXT": [0.01, -0.02, 0.03, 0.0, 0.005, -0.01],
                         "LUATTRUU": [0.0] * 6}, index=dates)
    bt = backtest(tw, rets, cost_bps=0.0)
    assert np.allclose(bt["net"].values, rets["SPXT"].values)


def test_backtest_cost_reduces_return() -> None:
    """A 100% rebalance each month with 5 bps cost loses roughly
    2 * 5 bps = 10 bps per full flip."""
    dates = pd.date_range("1995-01-31", periods=3, freq="ME")
    tw = pd.DataFrame({"SPXT": [1.0, 0.0, 1.0], "LUATTRUU": [0.0, 1.0, 0.0]}, index=dates)
    rets = pd.DataFrame({"SPXT": [0.0, 0.0, 0.0], "LUATTRUU": [0.0, 0.0, 0.0]}, index=dates)
    bt = backtest(tw, rets, cost_bps=5.0)
    # No market move, so net return = s_t - 1, with one-sided (1.0) turnover
    # at the first month and larger two-sided turnover afterwards.
    assert bt["net"].iloc[0] < 0  # paying the first buy
    assert bt["net"].iloc[1] < bt["net"].iloc[0]  # heavier two-sided turnover


def test_summary_stats_annualises_sharpe() -> None:
    dates = pd.date_range("1995-01-31", periods=120, freq="ME")
    bt = pd.DataFrame(
        {"net": np.full(120, 0.01), "wealth": (1.01 ** np.arange(1, 121)),
         "drawdown": np.zeros(120)}, index=dates,
    )
    stats = summary_stats(bt)
    # 1% monthly compounds to about 12.68% CAGR.
    assert 0.12 < stats["cagr"] < 0.13
    # Zero variance -> extremely large Sharpe (division by ~1e-12 guard).
    assert stats["sharpe"] > 1e6
    assert stats["maxdd"] <= 0.0  # drawdown is non-positive


def test_score_weighted_asset_weights_is_linear() -> None:
    regimes = list(REGIME_NAMES)
    assets = ("SPXT", "LUATTRUU")
    # (K, d) matrix with identical rows so the mixture collapses to the row.
    W = np.tile(np.array([[0.4, 0.6]]), (len(regimes), 1))
    dates = pd.date_range("1995-01-31", periods=5, freq="ME")
    scores = pd.DataFrame(0.25, index=dates, columns=regimes)
    out = score_weighted_asset_weights(scores, W, assets)
    assert np.allclose(out["SPXT"], 0.4)
    assert np.allclose(out["LUATTRUU"], 0.6)


def test_solve_regime_portfolio_respects_cap() -> None:
    """The 40% cap of experiment 4 must bind when a single asset dominates."""
    mu = np.array([0.20, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    cov = np.eye(7) * 0.04
    w = solve_regime_portfolio(mu, cov, eta=0.0, cap=0.40, multistart=4, seed=0)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert w.max() <= 0.40 + 1e-6
    assert (w >= -1e-8).all()
