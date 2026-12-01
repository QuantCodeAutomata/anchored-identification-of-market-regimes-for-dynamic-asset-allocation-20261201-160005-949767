"""Experiment 4 - monthly portfolio updates vs frozen sleeves.

Section 5.3: three updating rules for the seven-asset portfolios driven by the
semi-supervised SHMM OACI-EM smoothed regime signal, from February 1995
through April 2026:

* ``same_month``: pair each month's return with that month's regime score;
* ``next_month``: pair each month's return with the prior month's score;
* ``frozen``: hold the low-growth (eta = 0) sleeves estimated in experiment 3;
* ``pooled``: a single portfolio that ignores the regime signal (control).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    BOOTSTRAP_BLOCK_MEAN, BOOTSTRAP_REPS, K_REGIMES, MONTHLY_UPDATE_START,
    MONTHS_PER_YEAR, PORTFOLIO_SHRINKAGE_N, REGIME_NAMES, RESTARTS_HMM_WALK_RUN,
    STATIC_PARTITION_END, WALK_FORWARD_START, WEIGHT_CAP_PER_ASSET,
)
from src.data_pipeline import build_panel
from src.portfolio import (
    backtest, estimate_seven_asset_portfolios, score_weighted_asset_weights,
    solve_regime_portfolio, summary_stats,
)
from src.regime import AnchorSpec, fit_model
from src.scores_cache import load_or_run

RESULTS = ROOT / "results"
SEVEN_ASSETS = ("SPXT", "LUATTRUU", "LF98TRUU", "BCOMTR", "DXY", "MXEF", "NEIXCTAT")


def _regime_moments(
    returns: pd.DataFrame, weights: pd.Series, shrink_n: int = PORTFOLIO_SHRINKAGE_N,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and covariance, shrunk toward the pooled moments."""
    r = returns.values
    w = weights.values.astype(float)
    w_pooled = np.ones_like(w) / len(w)
    mu_pooled = np.average(r, axis=0, weights=w_pooled)
    diff_p = r - mu_pooled
    cov_pooled = (diff_p * w_pooled[:, None]).T @ diff_p
    if w.sum() < 1e-12:
        return mu_pooled * 12.0, cov_pooled * 12.0
    w = w / w.sum()
    n_eff = 1.0 / float(np.sum(w ** 2))
    mu_k = np.average(r, axis=0, weights=w)
    diff = r - mu_k
    cov_k = (diff * w[:, None]).T @ diff
    alpha = shrink_n / (shrink_n + max(n_eff, 1.0))
    mu = (1.0 - alpha) * mu_k + alpha * mu_pooled
    cov = (1.0 - alpha) * cov_k + alpha * cov_pooled
    return mu * 12.0, cov * 12.0 + 1e-5 * np.eye(len(mu))


def _rolling_regime_portfolios(
    returns: pd.DataFrame, scores: pd.DataFrame, lag: int,
) -> pd.DataFrame:
    """Monthly re-estimation: lag=0 same-month, lag=1 next-month pairing."""
    idx = scores.index
    cols = list(returns.columns)
    out = pd.DataFrame(np.nan, index=idx, columns=cols)
    for t in idx:
        hist_end = t
        hist_scores = scores.loc[:t]
        if lag > 0:
            hist_scores = hist_scores.shift(lag).dropna(how="any")
        hist_ret = returns.loc[hist_scores.index]
        aligned = hist_ret.dropna(how="any")
        if aligned.shape[0] < 60:
            continue
        hist_scores = hist_scores.reindex(aligned.index)
        w_assets = np.zeros((K_REGIMES, len(cols)))
        for k, name in enumerate(REGIME_NAMES):
            mu, cov = _regime_moments(aligned, hist_scores[name])
            w_assets[k] = solve_regime_portfolio(
                mu, cov, eta=0.0, cap=WEIGHT_CAP_PER_ASSET,
                multistart=4, seed=0,
            )
        current_scores = scores.loc[t].values
        out.loc[t] = current_scores @ w_assets
    return out.dropna(how="any")


def _pooled_portfolio(returns: pd.DataFrame) -> pd.DataFrame:
    """Pooled control: ignore regimes, re-estimate a single 40%-capped
    max-Sharpe portfolio each month."""
    cols = list(returns.columns)
    out = pd.DataFrame(np.nan, index=returns.index, columns=cols)
    for t in returns.index:
        hist = returns.loc[:t].dropna(how="any")
        if hist.shape[0] < 60:
            continue
        mu = hist.mean().values * 12.0
        cov = hist.cov().values * 12.0 + 1e-5 * np.eye(len(cols))
        w = solve_regime_portfolio(mu, cov, eta=0.0, cap=WEIGHT_CAP_PER_ASSET,
                                   multistart=4, seed=0)
        out.loc[t] = w
    return out.dropna(how="any")


def _stationary_bootstrap_sharpe_diff(
    r_a: np.ndarray, r_b: np.ndarray, reps: int, mean_block: int, seed: int = 0,
) -> tuple[float, float, float]:
    """Paired stationary-bootstrap CI for annualised Sharpe difference."""
    rng = np.random.default_rng(seed)
    n = len(r_a)
    p = 1.0 / mean_block
    diffs = np.empty(reps)
    sqrt12 = np.sqrt(MONTHS_PER_YEAR)
    for b in range(reps):
        idx = np.empty(n, dtype=int)
        i = rng.integers(0, n)
        for j in range(n):
            if j > 0 and rng.random() < p:
                i = rng.integers(0, n)
            idx[j] = i
            i = (i + 1) % n
        ra = r_a[idx]
        rb = r_b[idx]
        sa = sqrt12 * ra.mean() / (ra.std(ddof=1) + 1e-12)
        sb = sqrt12 * rb.mean() / (rb.std(ddof=1) + 1e-12)
        diffs[b] = sa - sb
    lo = float(np.quantile(diffs, 0.025))
    hi = float(np.quantile(diffs, 0.975))
    point = float(sqrt12 * r_a.mean() / (r_a.std(ddof=1) + 1e-12)
                  - sqrt12 * r_b.mean() / (r_b.std(ddof=1) + 1e-12))
    return point, lo, hi


def _frozen_portfolio(panel, returns: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Static Section 5.2 low-growth sleeves held constant from 1990 onward."""
    pre_ret = panel.assets[list(SEVEN_ASSETS)].loc[:STATIC_PARTITION_END].dropna(how="any")
    # Treat missing pre-1990 indicator values as a neutral z-score of 0
    # (Appendix A proxies for VIX, BCIT1T, DXY, NEIXCTAT, CU_AU_RATIO are not
    # implemented); keeps the September 1974 Inflation anchor row.
    z_fit = panel.z.loc[:STATIC_PARTITION_END].fillna(0.0)
    anchors = AnchorSpec(
        indices=np.array([z_fit.index.get_loc(pd.Timestamp("1974-09-30"))]),
        target_regime=np.array([1]), hard=np.array([False]),
        b=np.array([0.90]),
    )
    model = fit_model(z_fit.values, family="mixture_gaussian", method="oaci",
                       anchors=anchors, n_restarts=5)
    resp = model.responsibilities(z_fit.values)
    hard = pd.Series([REGIME_NAMES[i] for i in resp.argmax(axis=1)],
                     index=z_fit.index)
    pre_ret = pre_ret.reindex(hard.index).dropna(how="any")
    hard = hard.reindex(pre_ret.index)
    rp = estimate_seven_asset_portfolios(pre_ret, hard, eta=0.0)
    return score_weighted_asset_weights(scores, rp.weights, rp.asset_names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()  # noqa: F841 - placeholder for symmetry with other exps

    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    returns = panel.assets[list(SEVEN_ASSETS)].loc[MONTHLY_UPDATE_START:]

    wf = load_or_run(
        panel.z, family="hmm_student", method="oaci",
        start=WALK_FORWARD_START, n_restarts=RESTARTS_HMM_WALK_RUN,
    )
    scores = wf.smoothed.reindex(returns.index).ffill().dropna()
    returns = returns.reindex(scores.index)

    strategies: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    strategies["same_month"] = _rolling_regime_portfolios(returns, scores, lag=0)
    print(f"[exp4] same_month done in {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    strategies["next_month"] = _rolling_regime_portfolios(returns, scores, lag=1)
    print(f"[exp4] next_month done in {time.time()-t0:.1f}s", flush=True)
    strategies["frozen"] = _frozen_portfolio(panel, returns, scores)
    t0 = time.time()
    strategies["pooled"] = _pooled_portfolio(returns)
    print(f"[exp4] pooled done in {time.time()-t0:.1f}s", flush=True)

    rows = []
    bts: dict[str, pd.DataFrame] = {}
    for name, tw in strategies.items():
        common = tw.index.intersection(returns.index)
        bt = backtest(tw.reindex(common).fillna(0.0), returns.reindex(common))
        bts[name] = bt
        rows.append({"strategy": name, **summary_stats(bt)})
    pd.DataFrame(rows).to_csv(RESULTS / "exp4_update_summary.csv", index=False)

    pair_rows = []
    reps = BOOTSTRAP_REPS if args.full else min(500, BOOTSTRAP_REPS)
    for a, b in [("next_month", "same_month"), ("next_month", "pooled"),
                 ("same_month", "pooled"), ("same_month", "frozen")]:
        if a not in bts or b not in bts:
            continue
        common = bts[a].index.intersection(bts[b].index)
        point, lo, hi = _stationary_bootstrap_sharpe_diff(
            bts[a].loc[common, "net"].values,
            bts[b].loc[common, "net"].values,
            reps=reps, mean_block=BOOTSTRAP_BLOCK_MEAN,
        )
        pair_rows.append({"a": a, "b": b, "diff": point, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(pair_rows).to_csv(RESULTS / "exp4_bootstrap_intervals.csv", index=False)
    print(f"[exp4] wrote results to {RESULTS}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
