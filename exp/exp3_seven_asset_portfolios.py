"""Experiment 3 - seven-asset fixed regime portfolios and backtests.

Section 5.2: the four regime-specific portfolios are estimated from pre-1990
monthly returns on a static Gaussian mixture OACI-EM partition, then held
fixed. Each of the 12 walk-forward specifications feeds its smoothed scores
into the three growth settings ``eta in {0, 20, 40}``.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    BACKTEST_START, GROWTH_SETTINGS, REGIME_NAMES, RESTARTS_HMM_WALK_PAPER,
    RESTARTS_HMM_WALK_RUN, RESTARTS_MIXTURE_PAPER, RESTARTS_MIXTURE_RUN,
    STATIC_PARTITION_END, WALK_FORWARD_START,
)
from src.data_pipeline import build_panel
from src.portfolio import (
    backtest, estimate_seven_asset_portfolios, regime_portfolios_to_frame,
    score_weighted_asset_weights, summary_stats,
)
from src.regime import AnchorSpec, fit_model
from src.scores_cache import load_or_run

RESULTS = ROOT / "results"
SEVEN_ASSETS = ("SPXT", "LUATTRUU", "LF98TRUU", "BCOMTR", "DXY", "MXEF", "NEIXCTAT")
FAMILIES = ("mixture_gaussian", "mixture_student", "hmm_gaussian", "hmm_student")
METHODS = ("oaci", "hungarian", "constrained")
FAMILY_LABEL = {"mixture_gaussian": "GMM", "mixture_student": "SMM",
                "hmm_gaussian": "GHMM", "hmm_student": "SHMM"}
METHOD_LABEL = {"oaci": "OACI", "hungarian": "HUNG", "constrained": "CONST"}


def _static_partition(panel_z: pd.DataFrame) -> pd.Series:
    """Static GMM-OACI partition of March 1971-December 1989 (Section 5.2).

    Only the September 1974 Inflation anchor is eligible; its target is floored
    at 0.90 Inflation responsibility.
    """
    # Indicators unavailable before their native start date (VIX, BCIT1T, DXY,
    # NEIXCTAT, CU_AU_RATIO) contribute a neutral z-score of 0 rather than
    # excluding the month; Appendix A proxies are not implemented.
    z_fit = panel_z.loc[:STATIC_PARTITION_END].fillna(0.0)
    anchors = AnchorSpec(
        indices=np.array([z_fit.index.get_loc(pd.Timestamp("1974-09-30"))]),
        target_regime=np.array([1]),  # Inflation
        hard=np.array([False]),
        b=np.array([0.90]),
    )
    model = fit_model(
        z_fit.values, family="mixture_gaussian", method="oaci",
        anchors=anchors, n_restarts=5,
    )
    resp = model.responsibilities(z_fit.values)
    hard = pd.Series(
        [REGIME_NAMES[i] for i in resp.argmax(axis=1)],
        index=z_fit.index, name="regime",
    )
    return hard


def _benchmarks(asset_returns: pd.DataFrame) -> list[dict]:
    rows = []
    for name, tw in [
        ("B0_buy_hold_equity", pd.DataFrame({
            a: (1.0 if a == "SPXT" else 0.0) for a in asset_returns.columns
        }, index=asset_returns.index)),
        ("B2_equal_weight_7", pd.DataFrame(
            1.0 / asset_returns.shape[1],
            index=asset_returns.index, columns=asset_returns.columns)),
    ]:
        bt = backtest(tw, asset_returns)
        stats = summary_stats(bt)
        rows.append({"family": "-", "method": "-", "eta": name, **stats})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    returns = panel.assets[list(SEVEN_ASSETS)].loc[BACKTEST_START:]
    pre_returns = panel.assets[list(SEVEN_ASSETS)].loc[:STATIC_PARTITION_END].dropna(how="any")
    hard_labels = _static_partition(panel.z)
    pre_returns = pre_returns.reindex(hard_labels.index).dropna(how="any")
    hard_labels = hard_labels.reindex(pre_returns.index)

    portfolios_by_eta = {}
    weight_rows = []
    for eta in GROWTH_SETTINGS:
        rp = estimate_seven_asset_portfolios(pre_returns, hard_labels, eta=eta)
        portfolios_by_eta[eta] = rp
        wdf = regime_portfolios_to_frame(rp)
        wdf.insert(0, "eta", eta)
        weight_rows.append(wdf.reset_index())
    pd.concat(weight_rows, ignore_index=True).to_csv(
        RESULTS / "exp3_regime_portfolio_weights.csv", index=False)

    n_restart_mix = RESTARTS_MIXTURE_PAPER if args.full else RESTARTS_MIXTURE_RUN
    n_restart_hmm = RESTARTS_HMM_WALK_PAPER if args.full else RESTARTS_HMM_WALK_RUN

    rows: list[dict] = _benchmarks(returns)
    for family in args.families:
        for method in args.methods:
            tag = f"{FAMILY_LABEL[family]}-{METHOD_LABEL[method]}"
            n_restarts = n_restart_hmm if family.startswith("hmm") else n_restart_mix
            t0 = time.time()
            try:
                wf = load_or_run(panel.z, family=family, method=method,
                                 start=WALK_FORWARD_START, n_restarts=n_restarts)
            except Exception as exc:  # noqa: BLE001
                print(f"[exp3] {tag} walk-forward FAILED: {exc}", flush=True)
                traceback.print_exc()
                continue
            g_tilde = wf.smoothed.reindex(returns.index).ffill().dropna()
            for eta in GROWTH_SETTINGS:
                rp = portfolios_by_eta[eta]
                target = score_weighted_asset_weights(
                    g_tilde, rp.weights, rp.asset_names,
                ).reindex(returns.index).fillna(0.0)
                bt = backtest(target, returns)
                stats = summary_stats(bt)
                rows.append({"family": FAMILY_LABEL[family],
                             "method": METHOD_LABEL[method],
                             "eta": f"eta={eta:g}", **stats})
            print(f"[exp3] {tag} done in {time.time()-t0:.1f}s", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS / "exp3_seven_asset_backtests.csv", index=False)
    print(f"[exp3] wrote results to {RESULTS}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
