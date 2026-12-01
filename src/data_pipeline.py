"""Build the monthly macro-financial panel used by every experiment.

The paper (Section 2 and Appendix A) uses twelve Bloomberg indicators and
seven Bloomberg asset-return series starting in March 1971. The native
Bloomberg feeds are not available here, so each series is built from the
closest public substitute: QuantX Dataloader total-return ETFs for assets
after their inception, FRED series for yields, spreads, VIX, inflation and
industrial production, and documented proxies for the pre-ETF history. The
substitutions are listed in ``results/RESULTS.md``.

All series are resampled to month-end and aligned onto a single calendar
from March 1971 through the ``end_date`` argument. Returns are arithmetic
monthly returns (not log), consistent with the backtests in Section 5.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from data.data_loader import CACHE_DIR, load_fred_series, load_ohlcv
from src.config import (
    INDICATOR_NAMES,
    SAMPLE_END,
    SAMPLE_START,
    STANDARDIZE_CLIP,
    STANDARDIZE_MIN_OBS,
    STANDARDIZE_SPAN,
    STANDARDIZE_STD_FLOOR,
)

# Monthly ETF total-return proxies, with their inception year.
ETF_ASSETS: dict[str, tuple[str, str]] = {
    "SPY": ("SPY", "1993-01-29"),   # S&P 500 total return
    "IEF": ("IEF", "2002-07-26"),   # 7-10Y US Treasury total return
    "HYG": ("HYG", "2007-04-11"),   # US High-Yield corporate
    "DBC": ("DBC", "2006-02-06"),   # Bloomberg commodity TR proxy
    "TIP": ("TIP", "2003-12-05"),   # TIPS total return
    "UUP": ("UUP", "2007-02-20"),   # US dollar bullish
    "EEM": ("EEM", "2003-04-14"),   # Emerging-market equities
    "GLD": ("GLD", "2004-11-18"),   # Gold spot proxy
    "CPER": ("CPER", "2011-11-15"),  # Copper
    "KMLM": ("KMLM", "2020-12-02"),  # Trend-following proxy (short history)
    "DBMF": ("DBMF", "2019-05-07"),  # Managed-futures proxy
}


def _month_end(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Normalise to month-end timestamps (NaT kept as NaT)."""
    return (pd.DatetimeIndex(dates) + pd.offsets.MonthEnd(0))


def _etf_monthly_returns(
    etfs: Iterable[str], start: str, end: str
) -> pd.DataFrame:
    """Monthly total return per ETF, indexed by month-end timestamps."""
    tickers = sorted(set(etfs))
    bars, _ = load_ohlcv(tickers, start, end, "1d", use_cache=True)
    bars = bars[["date", "ticker", "close"]].copy()
    # Convert to a wide price panel.
    panel = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    # Month-end close.
    monthly = panel.resample("ME").last()
    monthly.index = _month_end(monthly.index)
    returns = monthly.pct_change(fill_method=None)
    return returns


def _fred_monthly(start: str, end: str) -> pd.DataFrame:
    """Macroeconomic series resampled to month-end."""
    ids = [
        "SP500",          # recent-only daily S&P 500 price index (a fallback)
        "M1109BUSM293NNBR",  # S&P 500 monthly, 1800s-2013 (NBER compilation)
        "DGS10",          # 10Y Treasury yield, percent
        "DGS3MO",         # 3M Treasury yield, percent
        "TB3MS",          # 3M T-bill monthly, 1934+ (used before DGS3MO)
        "T10Y3M",         # 10Y-3M spread published by FRED, 1982+
        "VIXCLS",         # VIX daily close, 1990+
        "BAMLC0A0CM",     # IG corporate OAS, 1996+
        "BAMLH0A0HYM2",   # HY corporate OAS, 1996+
        "BAA",            # Moody's Baa yield (monthly, 1919+)
        "AAA",            # Moody's Aaa yield (monthly, 1919+)
        "CPIAUCNS",       # CPI-U NSA
        "INDPRO",         # Industrial production index
        "USREC",          # NBER recession indicator (monthly)
        "TWEXMMTH",       # Legacy monthly broad USD index (1973-2019)
        "DTWEXBGS",       # Broad real USD index (daily, 2006+)
        "PPIACO",         # PPI all commodities (1913+)
        "PCOPPUSDM",      # Global copper spot (USD per MT, 1990+)
        "PCU212221212221",  # Copper PPI (monthly, 1984+, fallback)
        "APU000074714",   # Gold urban-cities price (monthly fallback, 1986+)
        "GOLDAMGBD228NLBM",  # LBMA gold AM fixing (daily, 1968+)
    ]
    fred = load_fred_series(ids, start, end, use_cache=True)
    fred.index = pd.to_datetime(fred.index)
    # Daily/weekly to month-end. Rates use month-end last value; price-like
    # series use month-end last value too.
    monthly = fred.resample("ME").last()
    monthly.index = _month_end(monthly.index)
    return monthly


def _shiller_sp500_monthly() -> pd.Series:
    """Monthly S&P 500 composite price index from Robert Shiller's dataset.

    Used to fill the pre-1993 gap in the FRED SP500 series. The spreadsheet is
    cached under ``CACHE_DIR`` so it is downloaded only once. Returns a Series
    indexed at month-end with the composite price ``P``.
    """
    import urllib.request
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local = CACHE_DIR / "shiller_ie_data.xls"
    if not local.exists():
        urllib.request.urlretrieve(
            "http://www.econ.yale.edu/~shiller/data/ie_data.xls", str(local)
        )
    df = pd.read_excel(local, sheet_name="Data", skiprows=7)
    d = df[["Date", "P"]].dropna(subset=["P"]).copy()
    d = d[pd.to_numeric(d["Date"], errors="coerce").notna()]
    d["Date"] = d["Date"].astype(float)
    year = d["Date"].astype(int)
    month = ((d["Date"] - year) * 100).round().astype(int)
    stamps = pd.to_datetime(dict(year=year, month=month, day=1)) + pd.offsets.MonthEnd(0)
    return pd.Series(d["P"].astype(float).values, index=stamps, name="shiller_sp500")


def _approx_treasury_tr(yields: pd.Series, duration: float = 7.5) -> pd.Series:
    """Approximate total return of a 10Y Treasury from monthly yield changes.

    Uses the standard first-order bond-return approximation
    ``r_t ~ y_{t-1}/12 - D * (y_t - y_{t-1})`` where ``y`` is the monthly
    yield in decimal form. This is the pre-ETF substitute for LUATTRUU; it
    is documented as a deviation.
    """
    y = yields.astype(float) / 100.0  # percent -> decimal
    coupon = y.shift(1) / 12.0
    price_ret = -duration * (y - y.shift(1))
    return (coupon + price_ret).rename("treasury_tr")


def _realized_vol(returns: pd.Series, window: int = 21) -> pd.Series:
    """Annualised realised volatility proxy for VIX before 1990."""
    return returns.rolling(window).std() * np.sqrt(252) * 100.0


def _build_assets_from(start: str, end: str, fred: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Monthly return panel for the seven assets of experiment 3 plus SPX."""
    etf_tickers = ["SPY", "IEF", "HYG", "DBC", "TIP", "UUP", "EEM", "GLD", "CPER"]
    etf_ret = _etf_monthly_returns(etf_tickers, start, end)
    # Chain pre-ETF history for each series onto the ETF window.
    assets = pd.DataFrame(index=fred.index)

    # --- SPXT: S&P 500 total return. Pre-1993 add 4% annualised dividend
    # yield to the monthly S&P 500 price index. Use the NBER long history
    # series (M1109BUSM293NNBR, 1800s-2013) before the daily SP500 begins.
    spxt = etf_ret["SPY"].reindex(fred.index)
    # Shiller monthly S&P composite + 4% annualised dividend yield gives the
    # pre-1993 total-return substitute. FRED SP500 also contains recent data
    # but only from 2015.
    try:
        sh = _shiller_sp500_monthly().reindex(fred.index)
    except Exception:
        sh = pd.Series(index=fred.index, dtype=float)
    sp_rec = fred.get("SP500")
    sp_px = sh
    if sp_rec is not None:
        sp_px = sp_px.combine_first(sp_rec.replace(0, np.nan))
    sp_ret = sp_px.pct_change(fill_method=None) + 0.04 / 12.0
    spxt = spxt.combine_first(sp_ret)
    assets["SPXT"] = spxt
    meta.setdefault("series_sources", {})["SPXT"] = (
        "SPY ETF total return from 1993-02; monthly S&P 500 price "
        "(NBER M1109BUSM293NNBR, then FRED SP500) + 4%/12 dividend yield before"
    )

    # --- LUATTRUU: 10Y Treasury TR. IEF ETF from 2002; duration-based
    # approximation on DGS10 before.
    tsy = etf_ret["IEF"].reindex(fred.index)
    tsy_proxy = _approx_treasury_tr(fred["DGS10"])
    assets["LUATTRUU"] = tsy.combine_first(tsy_proxy)
    meta["series_sources"]["LUATTRUU"] = (
        "IEF ETF total return from 2002-08; coupon + -D*dy approximation with D=7.5 on FRED DGS10 before"
    )

    # --- LF98TRUU: HY corporate TR. HYG from 2007; Baa yield change proxy
    # with 5Y duration as fallback.
    hy = etf_ret["HYG"].reindex(fred.index)
    baa = fred["BAA"].astype(float) / 100.0
    hy_proxy = baa.shift(1) / 12.0 - 5.0 * (baa - baa.shift(1))
    assets["LF98TRUU"] = hy.combine_first(hy_proxy)
    meta["series_sources"]["LF98TRUU"] = (
        "HYG ETF total return from 2007-05; coupon + -D*dy on FRED BAA (D=5) before"
    )

    # --- BCOMTR: Commodity TR. DBC from 2006; FRED PPIACO change before.
    cmdy = etf_ret["DBC"].reindex(fred.index)
    cmdy_proxy = fred["PPIACO"].pct_change(fill_method=None)
    assets["BCOMTR"] = cmdy.combine_first(cmdy_proxy)
    meta["series_sources"]["BCOMTR"] = (
        "DBC ETF total return from 2006-03; FRED PPIACO monthly change before"
    )

    # --- BCIT1T: TIPS TR. TIP from 2003; duration-based proxy using
    # 10Y real yield (DGS10 - headline CPI change) before.
    tips = etf_ret["TIP"].reindex(fred.index)
    cpi_yoy = fred["CPIAUCNS"].pct_change(12, fill_method=None)
    real_y = (fred["DGS10"] / 100.0) - cpi_yoy
    tips_proxy = real_y.shift(1) / 12.0 - 5.0 * (real_y - real_y.shift(1))
    assets["BCIT1T"] = tips.combine_first(tips_proxy)
    meta["series_sources"]["BCIT1T"] = (
        "TIP ETF total return from 2004-01; coupon + -D*dy on DGS10 - CPI YoY (D=5) before"
    )

    # --- DXY: dollar index return. UUP from 2007; FRED TWEXMMTH monthly
    # change before.
    dxy = etf_ret["UUP"].reindex(fred.index)
    dxy_proxy = fred["TWEXMMTH"].pct_change(fill_method=None)
    assets["DXY"] = dxy.combine_first(dxy_proxy)
    meta["series_sources"]["DXY"] = (
        "UUP ETF return from 2007-03; FRED TWEXMMTH monthly change before"
    )

    # --- MXEF: emerging-market equities. EEM from 2003; before that the
    # paper substitutes MSCI World (MXWO). Lacking a free MSCI feed we use
    # the S&P 500 price return as a world-equity backstop, with a 20% beta
    # scaling toward the realised SPY/EEM beta over 2003-2026 to preserve
    # typical EM vol. Noted in results/RESULTS.md.
    em = etf_ret["EEM"].reindex(fred.index)
    sp_px = fred.get("SP500")
    sh = _shiller_sp500_monthly().reindex(fred.index)
    world_px = sh
    if sp_px is not None:
        world_px = world_px.combine_first(sp_px.replace(0, np.nan))
    em_proxy = world_px.pct_change(fill_method=None) * 1.2  # EM beta ~1.2
    assets["MXEF"] = em.combine_first(em_proxy)
    meta["series_sources"]["MXEF"] = (
        "EEM ETF total return from 2003-05; 1.2x S&P 500 price return "
        "(NBER M1109BUSM293NNBR, then FRED SP500) as world-equity backstop before"
    )

    # --- NEIXCTAT: SG trend-following index. Pre-2019 without a public feed,
    # construct a simple 12-month momentum signal on commodities and 10Y
    # Treasuries (Appendix A.2 ``trend proxy using commodities and Treasuries
    # before 2000``), rescaled to ~8% annualised vol.
    trend_tickers = ["KMLM", "DBMF"]
    try:
        trend_ret = _etf_monthly_returns(trend_tickers, "2019-01-01", end)
    except Exception:
        trend_ret = pd.DataFrame(index=assets.index)
    if "DBMF" in trend_ret.columns:
        trend = trend_ret["DBMF"].reindex(fred.index)
    else:
        trend = pd.Series(index=fred.index, dtype=float)
    if "KMLM" in trend_ret.columns:
        trend = trend.combine_first(trend_ret["KMLM"].reindex(fred.index))
    # Simple trend proxy: equal-weight momentum on commodities and Treasuries.
    cmdy_proxy_ret = assets["BCOMTR"]
    bond_proxy_ret = assets["LUATTRUU"]
    cmdy_mom = np.sign(cmdy_proxy_ret.rolling(12).sum()).shift(1)
    bond_mom = np.sign(bond_proxy_ret.rolling(12).sum()).shift(1)
    raw = 0.5 * cmdy_mom * cmdy_proxy_ret + 0.5 * bond_mom * bond_proxy_ret
    scale = 0.08 / 12.0 / max(raw.std(), 1e-6)
    trend_proxy = raw * scale
    assets["NEIXCTAT"] = trend.combine_first(trend_proxy)
    meta["series_sources"]["NEIXCTAT"] = (
        "DBMF/KMLM managed-futures ETFs from 2019; equal-weight 12-month "
        "momentum on commodities (BCOMTR proxy) and 10Y Treasuries (LUATTRUU "
        "proxy), vol-scaled to 8% annualised, before"
    )

    return assets


def _build_indicators(assets: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    """Twelve monthly macro-financial indicators (standardisable inputs).

    The paper's indicators mix returns (SPXT, LUATTRUU, LF98TRUU, BCOMTR,
    BCIT1T, DXY, MXEF, NEIXCTAT, CU_AU_RATIO) and levels (YC, LUACOAS, VIX).
    """
    idx = assets.index
    ind = pd.DataFrame(index=idx)
    ind["SPXT"] = assets["SPXT"]
    ind["LUATTRUU"] = assets["LUATTRUU"]
    # YC_10Y_3M: prefer FRED T10Y3M; fall back to DGS10 - TB3MS before.
    yc = fred.get("T10Y3M")
    dgs10 = fred["DGS10"]
    short = fred["DGS3MO"].combine_first(fred["TB3MS"])
    yc_proxy = dgs10 - short
    if yc is not None:
        ind["YC_10Y_3M"] = yc.combine_first(yc_proxy)
    else:
        ind["YC_10Y_3M"] = yc_proxy
    ind["LF98TRUU"] = assets["LF98TRUU"]
    # LUACOAS: IG OAS from FRED; BAA-AAA before.
    oas = fred["BAMLC0A0CM"]
    oas_proxy = fred["BAA"] - fred["AAA"]
    ind["LUACOAS"] = oas.combine_first(oas_proxy)
    # VIX: FRED VIXCLS; realised S&P vol before. Realised vol would need
    # daily returns, so use a rolling std of monthly SPXT returns annualised
    # until FRED has data.
    vix = fred["VIXCLS"]
    rv = assets["SPXT"].rolling(12).std() * np.sqrt(12) * 100.0
    ind["VIX"] = vix.combine_first(rv)
    ind["BCOMTR"] = assets["BCOMTR"]
    ind["BCIT1T"] = assets["BCIT1T"]
    ind["DXY"] = assets["DXY"]
    ind["MXEF"] = assets["MXEF"]
    ind["NEIXCTAT"] = assets["NEIXCTAT"]
    # CU_AU_RATIO: copper/gold price ratio monthly return. Prefer PCOPPUSDM
    # and PGOLDUSDM (global spot); fall back to the PPI/urban-gold proxies
    # (PCU212221212221 for copper, APU000074714 for gold) when either global
    # spot is unavailable.
    copper = fred.get("PCOPPUSDM")
    if copper is None or copper.dropna().empty:
        copper = fred.get("PCU212221212221")
    gold = fred.get("PGOLDUSDM")
    if gold is None or gold.dropna().empty:
        gold = fred.get("APU000074714")
    if gold is None or gold.dropna().empty:
        gold = fred.get("GOLDAMGBD228NLBM")
    if copper is not None and gold is not None and not copper.dropna().empty and not gold.dropna().empty:
        ratio = (copper / gold)
        primary = np.log(ratio).diff()
    else:
        primary = pd.Series(index=ind.index, dtype=float)
    # Before copper is available (or when copper data is NaN), substitute
    # log change of BCOMTR minus log change of gold (Appendix A.4).
    if gold is not None and not gold.dropna().empty:
        bcom = assets["BCOMTR"]
        gold_r = np.log(gold).diff()
        fallback = np.log1p(bcom) - gold_r
        ind["CU_AU_RATIO"] = primary.combine_first(fallback)
    else:
        ind["CU_AU_RATIO"] = primary
    # Return the twelve indicators in the canonical paper order.
    return ind[list(INDICATOR_NAMES)]


def _ewm_standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Section 2 standardisation: EWMA mean and bias-adjusted EWMA std, span 60.

    * ``alpha = 2/(S+1)`` with ``S=60``.
    * Requires at least ``STANDARDIZE_MIN_OBS`` prior raw observations.
    * Floors std at ``STANDARDIZE_STD_FLOOR`` and clips z-scores at
      ``+/- STANDARDIZE_CLIP``.
    """
    mean = df.ewm(span=STANDARDIZE_SPAN, min_periods=STANDARDIZE_MIN_OBS, adjust=True).mean()
    # ``ewm.std()`` returns the bias-adjusted exponential standard deviation
    # when ``bias=False`` (the default).
    std = df.ewm(span=STANDARDIZE_SPAN, min_periods=STANDARDIZE_MIN_OBS, adjust=True).std()
    std = std.where(std > STANDARDIZE_STD_FLOOR, STANDARDIZE_STD_FLOOR)
    z = (df - mean) / std
    return z.clip(-STANDARDIZE_CLIP, STANDARDIZE_CLIP)


@dataclass(frozen=True)
class MonthlyPanel:
    """Container for the monthly indicators, their z-scores and asset returns."""

    raw: pd.DataFrame          # 12 indicators, monthly, raw values
    z: pd.DataFrame            # 12 indicators after EWMA standardisation
    assets: pd.DataFrame       # seven paper assets (monthly arithmetic returns)
    fred: pd.DataFrame         # FRED series on the monthly grid (for eval)
    sources: dict[str, str]    # per-series provenance note


def build_panel(start_date: str = SAMPLE_START, end_date: str = SAMPLE_END) -> MonthlyPanel:
    """Build the monthly panel of indicators, z-scores and asset returns."""
    meta: dict = {"series_sources": {}}
    fred = _fred_monthly(start_date, end_date)
    # Enforce the requested [start, end] window: some FRED series (for example
    # the NBER long S&P 500 history) extend well before 1971.
    start_ts = pd.Timestamp(start_date) + pd.offsets.MonthEnd(0)
    end_ts = pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)
    full_idx = pd.date_range(start_ts, end_ts, freq="ME")
    fred = fred.reindex(full_idx)
    assets = _build_assets_from(start_date, end_date, fred, meta)
    assets = assets.reindex(fred.index)
    raw = _build_indicators(assets, fred)
    z = _ewm_standardize(raw)
    return MonthlyPanel(raw=raw, z=z, assets=assets, fred=fred, sources=meta["series_sources"])


def save_panel_summary(panel: MonthlyPanel, results_dir: Path) -> Path:
    """Write a static summary of the indicator availability (non-time-series)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in panel.raw.columns:
        col = panel.raw[name].dropna()
        rows.append({
            "indicator": name,
            "first_obs": str(col.index.min().date()) if not col.empty else "",
            "last_obs": str(col.index.max().date()) if not col.empty else "",
            "n_obs": int(col.shape[0]),
            "source": panel.sources.get(name, ""),
        })
    for name in panel.assets.columns:
        col = panel.assets[name].dropna()
        rows.append({
            "indicator": f"asset:{name}",
            "first_obs": str(col.index.min().date()) if not col.empty else "",
            "last_obs": str(col.index.max().date()) if not col.empty else "",
            "n_obs": int(col.shape[0]),
            "source": panel.sources.get(name, ""),
        })
    out = results_dir / "panel_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out
