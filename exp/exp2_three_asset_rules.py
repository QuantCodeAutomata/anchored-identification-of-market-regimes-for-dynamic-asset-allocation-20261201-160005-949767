"""Experiment 2 - three-asset rules-based allocation backtests.

Applies the five hand-allocated rules of Section 5.1 (bond-floor, all-weather,
risk-on/risk-off, safe haven, cash shelter) to the smoothed regime scores from
every model-identification specification, and compares them with the buy-and-
hold equity benchmark (B0) and the equal-weight three-asset benchmark (B1).
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    BACKTEST_START, RESTARTS_HMM_WALK_PAPER, RESTARTS_HMM_WALK_RUN,
    RESTARTS_MIXTURE_PAPER, RESTARTS_MIXTURE_RUN, WALK_FORWARD_START,
)
from src.data_pipeline import build_panel
from src.portfolio import THREE_ASSET_RULES, backtest, summary_stats
from src.scores_cache import load_or_run

RESULTS = ROOT / "results"
FAMILIES = ("mixture_gaussian", "mixture_student", "hmm_gaussian", "hmm_student")
METHODS = ("oaci", "hungarian", "constrained")
FAMILY_LABEL = {"mixture_gaussian": "GMM", "mixture_student": "SMM",
                "hmm_gaussian": "GHMM", "hmm_student": "SHMM"}
METHOD_LABEL = {"oaci": "OACI", "hungarian": "HUNG", "constrained": "CONST"}
THREE_ASSETS = ("SPXT", "LUATTRUU", "BCOMTR")


def _benchmarks(asset_returns: pd.DataFrame) -> list[dict]:
    """B0 buy-and-hold equities and B1 equal-weight three assets."""
    rows = []
    for name, tw in [
        ("B0_buy_hold_equity", pd.DataFrame({
            "SPXT": 1.0, "LUATTRUU": 0.0, "BCOMTR": 0.0,
        }, index=asset_returns.index)),
        ("B1_equal_weight_3", pd.DataFrame({
            "SPXT": 1 / 3, "LUATTRUU": 1 / 3, "BCOMTR": 1 / 3,
        }, index=asset_returns.index)),
    ]:
        bt = backtest(tw, asset_returns)
        stats = summary_stats(bt)
        rows.append({"rule": name, "family": "-", "method": "-",
                     "scoring": "benchmark", **stats})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    returns = panel.assets[list(THREE_ASSETS)].loc[BACKTEST_START:]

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
                print(f"[exp2] {tag} walk-forward FAILED: {exc}", flush=True)
                traceback.print_exc()
                continue
            g_tilde = wf.smoothed.reindex(returns.index).fillna(method="ffill").dropna()
            # One hot of the discrete signal for the single-regime comparison.
            discrete = wf.discrete.reindex(g_tilde.index).fillna(method="ffill")
            onehot = pd.DataFrame(0.0, index=g_tilde.index, columns=list(g_tilde.columns))
            for name in onehot.columns:
                onehot[name] = (discrete == name).astype(float)
            for rule_name, rule_fn in THREE_ASSET_RULES.items():
                for scoring, g in (("score_weighted", g_tilde),
                                   ("discrete", onehot)):
                    target = rule_fn(g).reindex(returns.index).fillna(0.0)
                    bt = backtest(target, returns)
                    stats = summary_stats(bt)
                    rows.append({"rule": rule_name,
                                 "family": FAMILY_LABEL[family],
                                 "method": METHOD_LABEL[method],
                                 "scoring": scoring, **stats})
            dt = time.time() - t0
            print(f"[exp2] {tag} done in {dt:.1f}s", flush=True)

    out = RESULTS / "exp2_three_asset_backtests.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[exp2] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
