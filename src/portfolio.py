"""Portfolio construction and backtest utilities (Sections 5.1, 5.2, 5.3).

The score-weighted target weight for month ``t`` is

    w_t = sum_k g_tilde_t(k) * w_k

where ``g_tilde_t(k)`` is the smoothed regime score and ``w_k`` the
regime-specific portfolio (Section 5). Net return after transaction costs
follows Equation (K.1):

    s_t = 1 - c * T_t,   T_t = sum_j | s_t * a_{t,j} - d_{t,j} |
    r_t^{net} = s_t * (1 + a_t' * r_t) - 1

with ``c = 0.0005`` (5 bps per dollar traded). Cash earns zero interest and
the strategy starts in cash in January 1990.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from src.config import (
    GROWTH_SETTINGS,
    IDX_CRISIS,
    IDX_EXPANSION,
    IDX_FRAGILE,
    IDX_INFLATION,
    MONTHS_PER_YEAR,
    PORTFOLIO_MULTISTARTS,
    PORTFOLIO_SHRINKAGE_N,
    REGIME_NAMES,
    STATIC_PARTITION_END,
    TRANSACTION_COST_BPS,
    WEIGHT_CAP_PER_ASSET,
)

# ---------------------------------------------------------------------------
# Hand-allocated three-asset rules (Section 5.1).
# ---------------------------------------------------------------------------

def rule_bond_floor(g_tilde: pd.DataFrame) -> pd.DataFrame:
    """70% equities + 30% Treasuries in Expansion, 100% Treasuries otherwise."""
    eq = 0.70 * g_tilde["Expansion"]
    bd = 1.0 - eq
    out = pd.DataFrame({"SPXT": eq, "LUATTRUU": bd, "BCOMTR": 0.0}, index=g_tilde.index)
    return out


def rule_all_weather(g_tilde: pd.DataFrame) -> pd.DataFrame:
    """Equities in Expansion, Treasuries in Crisis+Fragile, commodities in Inflation."""
    eq = g_tilde["Expansion"]
    bd = g_tilde["Crisis"] + g_tilde["Fragile"]
    cm = g_tilde["Inflation"]
    out = pd.DataFrame({"SPXT": eq, "LUATTRUU": bd, "BCOMTR": cm}, index=g_tilde.index)
    return _normalize_weights(out)


def rule_risk_on_off(g_tilde: pd.DataFrame) -> pd.DataFrame:
    """Equities weighted by g_tilde(Expansion); cash otherwise."""
    eq = g_tilde["Expansion"]
    out = pd.DataFrame({"SPXT": eq, "LUATTRUU": 0.0, "BCOMTR": 0.0}, index=g_tilde.index)
    return out  # the rest sits in cash by construction (weights sum < 1)


def rule_safe_haven(g_tilde: pd.DataFrame) -> pd.DataFrame:
    """Equities in Expansion, Treasuries elsewhere."""
    eq = g_tilde["Expansion"]
    bd = 1.0 - eq
    out = pd.DataFrame({"SPXT": eq, "LUATTRUU": bd, "BCOMTR": 0.0}, index=g_tilde.index)
    return out


def rule_cash_shelter(g_tilde: pd.DataFrame) -> pd.DataFrame:
    """w_eq = 0.70 g_tilde(Expansion); w_cash = (1-w_eq) * p_R * (0.8 + 0.2 p_R);
    w_bonds = 1 - w_eq - w_cash, where p_R = g_tilde(Crisis) + g_tilde(Fragile)."""
    eq = 0.70 * g_tilde["Expansion"]
    p_R = g_tilde["Crisis"] + g_tilde["Fragile"]
    cash = (1.0 - eq) * p_R * (0.8 + 0.2 * p_R)
    bd = (1.0 - eq - cash).clip(lower=0.0)
    out = pd.DataFrame({"SPXT": eq, "LUATTRUU": bd, "BCOMTR": 0.0}, index=g_tilde.index)
    return out


THREE_ASSET_RULES = {
    "bond_floor": rule_bond_floor,
    "all_weather": rule_all_weather,
    "risk_on_off": rule_risk_on_off,
    "safe_haven": rule_safe_haven,
    "cash_shelter": rule_cash_shelter,
}


def _normalize_weights(w: pd.DataFrame) -> pd.DataFrame:
    """Ensure each row sums to at most 1 (cash fills the remainder)."""
    out = w.copy()
    total = out.sum(axis=1)
    over = total > 1.0 + 1e-12
    if over.any():
        out.loc[over] = out.loc[over].div(total.loc[over], axis=0)
    return out


# ---------------------------------------------------------------------------
# Regime portfolios (Section 5.2).
# ---------------------------------------------------------------------------

def _neg_objective(
    w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, eta: float
) -> float:
    """``-(Sharpe + eta * (expected log-growth))`` for SLSQP minimisation."""
    pm = float(w @ mu)
    pv = float(w @ sigma @ w)
    if pv <= 0:
        return 1e12
    sharpe = pm / np.sqrt(pv)
    growth = pm - 0.5 * pv
    return -(sharpe + eta * growth)


def solve_regime_portfolio(
    mu: np.ndarray,
    sigma: np.ndarray,
    eta: float,
    *,
    cap: float | None = None,
    multistart: int = PORTFOLIO_MULTISTARTS,
    seed: int = 0,
) -> np.ndarray:
    """Long-only, fully invested Sharpe-plus-growth maximiser.

    ``eta = 0`` returns the pure max-Sharpe portfolio; positive ``eta`` adds
    an expected log-growth premium. SLSQP is restarted ``multistart`` times
    from random simplex points and the best objective is returned.
    """
    d = mu.shape[0]
    rng = np.random.default_rng(seed)
    bounds = [(0.0, cap if cap is not None else 1.0) for _ in range(d)]
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    best_w = np.full(d, 1.0 / d)
    best_f = _neg_objective(best_w, mu, sigma, eta)
    starts = [best_w]
    if eta > 0:
        for _ in range(multistart):
            s = rng.dirichlet(np.ones(d))
            if cap is not None:
                s = np.minimum(s, cap)
                s = s / s.sum()
            starts.append(s)
    for w0 in starts:
        try:
            res = minimize(
                _neg_objective,
                w0,
                args=(mu, sigma, eta),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 300, "ftol": 1e-10},
            )
        except Exception:
            continue
        if res.success and res.fun < best_f:
            best_w = np.clip(res.x, 0.0, cap if cap is not None else 1.0)
            if best_w.sum() > 0:
                best_w = best_w / best_w.sum()
            best_f = res.fun
    return best_w


@dataclass
class RegimePortfolios:
    """Four regime-specific long-only, fully invested portfolios."""

    weights: np.ndarray            # (K, d)
    asset_names: tuple[str, ...]
    counts: tuple[int, ...]        # observations per regime
    eta: float


def estimate_seven_asset_portfolios(
    returns: pd.DataFrame,
    hard_labels: pd.Series,
    eta: float,
    *,
    shrink_n: int = PORTFOLIO_SHRINKAGE_N,
    seed: int = 0,
) -> RegimePortfolios:
    """Estimate the four static regime portfolios of Section 5.2.

    ``returns`` is a monthly asset-return DataFrame restricted to the
    estimation window (March 1971-December 1989). ``hard_labels`` names the
    regime for every month in that window. The grand mean shrinks each
    regime mean with equivalent weight ``shrink_n``; the regime covariance
    is regularised with ``1e-5 * I``; both are annualised by 12.
    """
    asset_names = tuple(returns.columns)
    r_bar = returns.mean().values * 12.0
    aligned = pd.concat([returns, hard_labels.rename("regime")], axis=1).dropna()
    weights = np.zeros((4, len(asset_names)))
    counts = []
    for k, name in enumerate(REGIME_NAMES):
        sub = aligned[aligned["regime"] == name][list(asset_names)]
        n_k = len(sub)
        counts.append(n_k)
        if n_k == 0:
            weights[k] = 1.0 / len(asset_names)
            continue
        r_bar_k = sub.mean().values * 12.0
        mu_k = (n_k * r_bar_k + shrink_n * r_bar) / (n_k + shrink_n)
        # Covariance (annualised) + regularisation.
        cov_k = sub.cov().values + 1e-5 * np.eye(len(asset_names))
        cov_k *= 12.0
        weights[k] = solve_regime_portfolio(mu_k, cov_k, eta, seed=seed + k)
    return RegimePortfolios(weights=weights, asset_names=asset_names,
                             counts=tuple(counts), eta=eta)


def regime_portfolios_to_frame(rp: RegimePortfolios) -> pd.DataFrame:
    df = pd.DataFrame(rp.weights, columns=list(rp.asset_names),
                      index=list(REGIME_NAMES))
    df.insert(0, "n", list(rp.counts))
    df.index.name = "regime"
    return df


def score_weighted_asset_weights(
    g_tilde: pd.DataFrame, regime_weights: np.ndarray, asset_names: tuple[str, ...]
) -> pd.DataFrame:
    """w_t = sum_k g_tilde_t(k) * regime_weights[k] (Equation 5.1)."""
    W = g_tilde[list(REGIME_NAMES)].values @ regime_weights  # (T, d)
    return pd.DataFrame(W, index=g_tilde.index, columns=list(asset_names))


# ---------------------------------------------------------------------------
# Backtest with transaction costs (Appendix K).
# ---------------------------------------------------------------------------

def _solve_s_t(a_t: np.ndarray, d_t: np.ndarray, c: float) -> float:
    """Solve for the cost scaling ``s_t`` of Equation (K.1)."""
    def f(s: float) -> float:
        T = float(np.sum(np.abs(s * a_t - d_t)))
        return 1.0 - c * T - s
    try:
        return brentq(f, 0.0, 1.0 + 1e-6)
    except Exception:
        return 1.0


def backtest(
    target_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    *,
    cost_bps: float = TRANSACTION_COST_BPS,
    start_cash: bool = True,
) -> pd.DataFrame:
    """Backtest a sequence of target weight vectors.

    Both frames are month-end indexed. ``target_weights`` gives the target
    allocation for each asset during month ``t``; the remainder sits in cash
    (zero return). Returns a DataFrame with columns ``gross``, ``cost``,
    ``net``, ``wealth`` and ``drawdown``.
    """
    c = cost_bps / 10000.0
    common = target_weights.index.intersection(asset_returns.index)
    tw = target_weights.reindex(common).fillna(0.0)
    ar = asset_returns.reindex(common)
    missing = ar.isna()
    if missing.any().any():
        # Zero return (and zero weight) for any missing asset this month.
        ar = ar.fillna(0.0)
        tw = tw.where(~missing, 0.0)
    d_t = np.zeros(tw.shape[1])  # start in cash
    rows = []
    wealth = 1.0
    peak = 1.0
    for idx, row in tw.iterrows():
        a_t = row.values.astype(float)
        r_t = ar.loc[idx].values.astype(float)
        T_direct = float(np.sum(np.abs(a_t - d_t)))
        if c == 0:
            s_t = 1.0
        else:
            s_t = _solve_s_t(a_t, d_t, c)
        cost = 1.0 - s_t
        gross = float(np.dot(a_t, r_t))
        net = s_t * (1.0 + gross) - 1.0
        wealth *= 1.0 + net
        peak = max(peak, wealth)
        drawdown = wealth / peak - 1.0
        rows.append({"gross": gross, "cost": cost, "net": net,
                     "wealth": wealth, "drawdown": drawdown})
        # Pre-trade drift for next month: realised weights after this month's
        # returns, before any trade. Cash earns zero.
        realised = s_t * a_t * (1.0 + r_t)
        d_t = realised
    return pd.DataFrame(rows, index=tw.index)


def summary_stats(backtest_df: pd.DataFrame) -> dict[str, float]:
    """CAGR, annualised Sharpe (rf=0) and maximum drawdown."""
    r = backtest_df["net"].values
    n = len(r)
    if n == 0:
        return {"cagr": float("nan"), "sharpe": float("nan"), "maxdd": float("nan")}
    wealth = float(backtest_df["wealth"].iloc[-1])
    cagr = wealth ** (MONTHS_PER_YEAR / n) - 1.0
    sharpe = np.sqrt(MONTHS_PER_YEAR) * r.mean() / (r.std(ddof=1) + 1e-12)
    maxdd = float(backtest_df["drawdown"].min())
    return {"cagr": float(cagr), "sharpe": float(sharpe), "maxdd": float(maxdd)}
