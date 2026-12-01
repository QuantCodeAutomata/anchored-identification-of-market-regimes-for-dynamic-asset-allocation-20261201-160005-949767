"""Expanding walk-forward estimation and discrete signal construction.

For every evaluation month ``t`` from ``WALK_FORWARD_START`` through the end of
the sample, fits the given ``family / method`` combination on the standardised
indicator history ``x_s`` with ``s < t`` (Section 3) and scores the current
month to obtain a vector of regime scores ``g_t``. The scores are then
exponentially smoothed with span 8 and new-observation weight 0.35
(Appendix G, Equation 8) and converted to a discrete trading signal subject to
a four-month minimum dwell time with threshold 0.40 and a Crisis fast-entry /
fast-exit rule at 0.80 / 0.20 (Appendix G).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    ANCHOR_HARD_B,
    ANCHOR_LAG_MONTHS,
    ANCHOR_SPEC,
    CRISIS_FAST_ENTRY,
    CRISIS_FAST_EXIT,
    DWELL_MONTHS,
    DWELL_THRESHOLD,
    IDX_CRISIS,
    IDX_EXPANSION,
    K_REGIMES,
    MAX_EM_ITERATIONS,
    REGIME_NAMES,
    SMOOTH_SPAN,
    SMOOTH_WEIGHT,
    WALK_FORWARD_MIN_OBS,
    WALK_FORWARD_START,
)
from src.regime import AnchorSpec, fit_model, score_new_month


def _anchor_indices_for_window(dates: pd.DatetimeIndex, as_of: pd.Timestamp) -> AnchorSpec:
    """Build an :class:`AnchorSpec` for a training window ending just before
    ``as_of``. An anchor is eligible when its reference date is at least
    ``ANCHOR_LAG_MONTHS`` months before ``as_of`` (Appendix F).
    """
    cutoff = as_of - pd.DateOffset(months=ANCHOR_LAG_MONTHS)
    indices: list[int] = []
    targets: list[int] = []
    hards: list[bool] = []
    for date, regime, hard in ANCHOR_SPEC:
        anchor_ts = pd.Timestamp(date) + pd.offsets.MonthEnd(0)
        if anchor_ts <= cutoff and anchor_ts in dates:
            indices.append(int(np.where(dates == anchor_ts)[0][0]))
            targets.append(int(regime))
            hards.append(bool(hard))
    return AnchorSpec(indices=indices, target_regime=targets, hard=hards)


@dataclass
class WalkForwardResult:
    """Container for the raw, smoothed and discrete signal time series."""

    raw: pd.DataFrame        # (T, K) un-smoothed regime scores
    smoothed: pd.DataFrame   # (T, K) EMA-smoothed scores
    discrete: pd.Series      # (T,) argmax regime after dwell/Crisis rules

    def to_frame(self) -> pd.DataFrame:
        frame = self.smoothed.copy()
        frame.columns = [f"g_tilde_{name}" for name in REGIME_NAMES]
        for i, name in enumerate(REGIME_NAMES):
            frame[f"g_raw_{name}"] = self.raw.iloc[:, i]
        frame["regime"] = self.discrete
        return frame


def _smooth(raw: pd.DataFrame) -> pd.DataFrame:
    """EMA smoothing of Equation (8).

    ``e_t = w g_t + (1 - w) e_{t-1}`` with ``w = SMOOTH_WEIGHT = 0.35`` and the
    first available score providing the initial value. The result is
    renormalised to sum to one.
    """
    w = SMOOTH_WEIGHT
    out = raw.copy()
    first_idx = raw.dropna(how="all").index.min()
    e = raw.loc[first_idx].values.astype(float)
    out.loc[first_idx] = e
    for idx in raw.index[raw.index > first_idx]:
        g = raw.loc[idx].values.astype(float)
        if np.any(np.isnan(g)):
            out.loc[idx] = e
            continue
        e = w * g + (1.0 - w) * e
        out.loc[idx] = e
    # Renormalise each row to a probability vector.
    row_sum = out.sum(axis=1).replace(0.0, np.nan)
    out = out.div(row_sum, axis=0)
    return out


def _discrete_signal(smoothed: pd.DataFrame) -> pd.Series:
    """Discrete trading signal (Appendix G).

    * 4-month minimum dwell with threshold 0.40;
    * Crisis fast-entry at 0.80 and fast-exit at 0.20.
    """
    sig = pd.Series(index=smoothed.index, dtype=object)
    current = int(smoothed.iloc[0].argmax())
    since = 0
    for i, idx in enumerate(smoothed.index):
        row = smoothed.loc[idx].values
        crisis_p = row[IDX_CRISIS]
        if i == 0:
            sig.iloc[i] = REGIME_NAMES[current]
            continue
        top_k = int(row.argmax())
        top_v = float(row[top_k])
        new_state = current
        # Crisis fast rules override dwell.
        if current != IDX_CRISIS and crisis_p >= CRISIS_FAST_ENTRY:
            new_state = IDX_CRISIS
        elif current == IDX_CRISIS and crisis_p < CRISIS_FAST_EXIT:
            new_state = top_k if top_k != IDX_CRISIS else int(np.argsort(row)[-2])
        elif since >= DWELL_MONTHS and top_k != current and top_v >= DWELL_THRESHOLD:
            new_state = top_k
        if new_state == current:
            since += 1
        else:
            since = 0
            current = new_state
        sig.iloc[i] = REGIME_NAMES[current]
    return sig


def run_walkforward(
    panel_z: pd.DataFrame,
    family: str,
    method: str,
    *,
    start: str = WALK_FORWARD_START,
    n_restarts: int = 1,
    min_obs: int = WALK_FORWARD_MIN_OBS,
    max_iter: int = MAX_EM_ITERATIONS,
    refit_frequency: str = "january",
) -> WalkForwardResult:
    """Expanding walk-forward estimation.

    ``panel_z`` is the ``(T, 12)`` DataFrame of standardised indicators,
    month-end indexed. ``refit_frequency`` can be ``'january'`` to refit only
    at the start of each calendar year (matches the paper's workflow) or
    ``'monthly'`` to refit every month.
    """
    panel_z = panel_z.dropna(how="any")
    start_ts = pd.Timestamp(start) + pd.offsets.MonthEnd(0)
    eval_idx = panel_z.index[panel_z.index >= start_ts]
    scores = pd.DataFrame(np.nan, index=eval_idx, columns=list(range(K_REGIMES)))
    fitted = None
    fitted_hist_cols = None
    for t in eval_idx:
        hist = panel_z.loc[panel_z.index < t]
        if hist.shape[0] < min_obs:
            continue
        need_refit = (
            fitted is None
            or refit_frequency == "monthly"
            or (refit_frequency == "january" and t.month == 1)
        )
        if need_refit:
            anchors = _anchor_indices_for_window(hist.index, t)
            fitted = fit_model(
                hist.values,
                family=family,
                method=method,
                anchors=anchors,
                n_restarts=n_restarts,
                max_iter=max_iter,
            )
            fitted_hist_cols = tuple(hist.columns)
        # Score the current month.
        x_new = panel_z.loc[t].values
        resp = score_new_month(fitted, hist.values, x_new, tilt=(method == "oaci"))
        scores.loc[t] = resp
    smoothed = _smooth(scores)
    discrete = _discrete_signal(smoothed)
    scores.columns = list(REGIME_NAMES)
    smoothed.columns = list(REGIME_NAMES)
    return WalkForwardResult(raw=scores, smoothed=smoothed, discrete=discrete)
