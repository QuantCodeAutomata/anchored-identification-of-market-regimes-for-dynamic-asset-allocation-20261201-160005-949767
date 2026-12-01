"""Experiment 1 - walk-forward regime identification and macro evaluation.

Fits the four model families (Gaussian / Student-t mixtures, Gaussian /
Student-t HMMs) under the three identification methods (OACI-EM, Hungarian
matching, Constrained EM) in the expanding walk-forward protocol of Section 3,
then evaluates each inferred regime series against NBER recession dates,
year-on-year CPI growth and year-on-year industrial production growth
(Table 2 / Section 4.1).
"""
from __future__ import annotations

import argparse
import json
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
    ANCHOR_DATES, REGIME_NAMES, RESTARTS_HMM_WALK_PAPER, RESTARTS_HMM_WALK_RUN,
    RESTARTS_MIXTURE_PAPER, RESTARTS_MIXTURE_RUN, WALK_FORWARD_START,
)
from src.data_pipeline import build_panel, save_panel_summary
from src.scores_cache import load_or_run

RESULTS = ROOT / "results"
FAMILIES = ("mixture_gaussian", "mixture_student", "hmm_gaussian", "hmm_student")
METHODS = ("oaci", "hungarian", "constrained")
FAMILY_LABEL = {
    "mixture_gaussian": "GMM",
    "mixture_student":  "SMM",
    "hmm_gaussian":     "GHMM",
    "hmm_student":      "SHMM",
}
METHOD_LABEL = {"oaci": "OACI", "hungarian": "HUNG", "constrained": "CONST"}


def _yoy(series: pd.Series) -> pd.Series:
    """Year-on-year growth, percent, aligned to the monthly index."""
    s = series.astype(float).dropna()
    s12 = s.shift(12)
    return (s / s12 - 1.0) * 100.0


def _evaluate_regimes(discrete: pd.Series, fred: pd.DataFrame) -> pd.DataFrame:
    """NBER %, mean CPI YoY and mean INDPRO YoY per regime, excluding anchors."""
    anchor_set = {pd.Timestamp(d) + pd.offsets.MonthEnd(0) for d in ANCHOR_DATES}
    nber = fred.get("USREC") if "USREC" in fred.columns else pd.Series(dtype=float)
    cpi_yoy = _yoy(fred["CPIAUCNS"]) if "CPIAUCNS" in fred.columns else pd.Series(dtype=float)
    ip_yoy = _yoy(fred["INDPRO"]) if "INDPRO" in fred.columns else pd.Series(dtype=float)
    rows = []
    disc = discrete.dropna()
    disc = disc[~disc.index.isin(anchor_set)]
    for name in REGIME_NAMES:
        mask = disc == name
        n = int(mask.sum())
        if n == 0:
            rows.append({"regime": name, "months": 0, "nber_pct": np.nan,
                         "cpi_yoy": np.nan, "ip_yoy": np.nan})
            continue
        idx = disc.index[mask]
        nber_pct = float(nber.reindex(idx).fillna(0.0).mean() * 100.0)
        cpi = float(cpi_yoy.reindex(idx).mean())
        ip = float(ip_yoy.reindex(idx).mean())
        rows.append({"regime": name, "months": n,
                     "nber_pct": nber_pct, "cpi_yoy": cpi, "ip_yoy": ip})
    return pd.DataFrame(rows)


def _label_switch_count(discrete: pd.Series) -> int:
    d = discrete.dropna()
    return int((d.shift() != d).fillna(False).sum()) - 1  # the initial pseudo-transition


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Use the paper restart counts instead of the reduced defaults.")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    save_panel_summary(panel, RESULTS)
    print(f"[exp1] panel: {panel.z.shape[0]} months, indicators {panel.z.shape[1]}", flush=True)

    n_restart_mix = RESTARTS_MIXTURE_PAPER if args.full else RESTARTS_MIXTURE_RUN
    n_restart_hmm = RESTARTS_HMM_WALK_PAPER if args.full else RESTARTS_HMM_WALK_RUN

    aggregate_rows: list[dict] = []
    per_regime_rows: list[pd.DataFrame] = []
    errors: list[dict] = []
    for family in args.families:
        for method in args.methods:
            tag = f"{FAMILY_LABEL[family]}-{METHOD_LABEL[method]}"
            n_restarts = n_restart_hmm if family.startswith("hmm") else n_restart_mix
            t0 = time.time()
            try:
                result = load_or_run(
                    panel.z, family=family, method=method,
                    start=WALK_FORWARD_START, n_restarts=n_restarts,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append({"spec": tag, "error": repr(exc)})
                print(f"[exp1] {tag} FAILED: {exc}", flush=True)
                traceback.print_exc()
                continue
            dt = time.time() - t0
            regimes_df = _evaluate_regimes(result.discrete, panel.fred)
            regimes_df.insert(0, "family", FAMILY_LABEL[family])
            regimes_df.insert(1, "method", METHOD_LABEL[method])
            per_regime_rows.append(regimes_df)
            share = result.discrete.dropna().value_counts(normalize=True).reindex(
                list(REGIME_NAMES)).fillna(0.0)
            aggregate_rows.append({
                "family": FAMILY_LABEL[family], "method": METHOD_LABEL[method],
                "months_scored": int(result.discrete.notna().sum()),
                "label_switches": _label_switch_count(result.discrete),
                "share_Crisis": float(share["Crisis"]),
                "share_Inflation": float(share["Inflation"]),
                "share_Expansion": float(share["Expansion"]),
                "share_Fragile": float(share["Fragile"]),
                "fit_seconds": dt,
            })
            print(f"[exp1] {tag} done in {dt:.1f}s", flush=True)

    if per_regime_rows:
        pd.concat(per_regime_rows, ignore_index=True).to_csv(
            RESULTS / "exp1_regime_evaluation.csv", index=False)
    if aggregate_rows:
        pd.DataFrame(aggregate_rows).to_csv(
            RESULTS / "exp1_specification_summary.csv", index=False)
    (RESULTS / "exp1_errors.json").write_text(json.dumps(errors, indent=2))
    print(f"[exp1] wrote results to {RESULTS}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
