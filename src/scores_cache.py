"""On-disk cache for the walk-forward smoothed regime scores.

Scores are stored outside the repository in ``/tmp/aim-regimes-cache`` so later
experiments (Sections 5.1-5.3) can reuse them without re-running Appendix F.
The cache key is derived from family / method / sample window / evaluation
start, and never committed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import WALK_FORWARD_START
from src.walkforward import WalkForwardResult, run_walkforward

CACHE_DIR = Path("/tmp/aim-regimes-cache")


def _key(family: str, method: str, start: str, end: str, wf_start: str, n_restarts: int) -> str:
    raw = json.dumps(
        {"f": family, "m": method, "s": start, "e": end,
         "wf": wf_start, "r": n_restarts},
        sort_keys=True,
    ).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def load_or_run(
    panel_z: pd.DataFrame,
    family: str,
    method: str,
    *,
    start: str = WALK_FORWARD_START,
    n_restarts: int = 1,
    refit_frequency: str = "january",
    use_cache: bool = True,
) -> WalkForwardResult:
    """Return the walk-forward result for ``family`` / ``method``.

    If a cached run with matching key exists on disk, it is reloaded; otherwise
    the walk-forward is run and persisted. The cache lives under ``/tmp`` and
    is never committed.
    """
    panel_z = panel_z.dropna(how="any")
    first = panel_z.index.min().strftime("%Y-%m-%d")
    last = panel_z.index.max().strftime("%Y-%m-%d")
    key = _key(family, method, first, last, start, n_restarts)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    smooth_path = CACHE_DIR / f"{key}_smoothed.parquet"
    raw_path = CACHE_DIR / f"{key}_raw.parquet"
    discrete_path = CACHE_DIR / f"{key}_discrete.parquet"
    if use_cache and smooth_path.exists() and raw_path.exists() and discrete_path.exists():
        smoothed = pd.read_parquet(smooth_path)
        raw = pd.read_parquet(raw_path)
        discrete = pd.read_parquet(discrete_path)["regime"]
        return WalkForwardResult(raw=raw, smoothed=smoothed, discrete=discrete)
    result = run_walkforward(
        panel_z=panel_z, family=family, method=method,
        start=start, n_restarts=n_restarts, refit_frequency=refit_frequency,
    )
    try:
        result.smoothed.to_parquet(smooth_path)
        result.raw.to_parquet(raw_path)
        result.discrete.to_frame(name="regime").to_parquet(discrete_path)
    except Exception:
        pass  # caching is best-effort; failure must not break the run
    return result
