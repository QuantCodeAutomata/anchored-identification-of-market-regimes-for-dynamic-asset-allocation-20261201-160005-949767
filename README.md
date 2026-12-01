# Anchored Identification of Market Regimes for Dynamic Asset Allocation

Replication of the paper *Anchored Identification of Market Regimes for Dynamic
Asset Allocation*.

## Scope

This repository implements the four experiments summarised below.

1. **Walk-forward regime identification and macroeconomic evaluation** —
   expanding-window fits of four model families (GMM, SMM, GHMM, SHMM) under
   three identification methods (OACI-EM, Hungarian matching, Constrained EM)
   from January 1990 through April 2026, and the macroeconomic evaluation of
   the inferred regimes against NBER recessions, year-on-year CPI growth and
   year-on-year industrial production growth (Table 2).
2. **Three-asset rules-based allocation backtests** — the bond-floor,
   all-weather, risk-on/risk-off, safe-haven and cash-shelter rules on three
   assets (US equities, US Treasuries, commodities) from February 1990 through
   April 2026 (Section 5.1).
3. **Seven-asset fixed regime portfolio estimation and backtests** — four
   regime portfolios estimated on March 1971 – December 1989 by a static GMM
   OACI-EM partition, then held fixed while trading on smoothed scores at three
   growth settings (eta ∈ {0, 20, 40}, Section 5.2).
4. **Monthly portfolio updates** — same-month versus next-month versus frozen
   sleeves under the semi-supervised SHMM signal, from February 1995 through
   April 2026 (Section 5.3).

## Data

Macro-financial indicators and asset returns come from the QuantX Dataloader
REST API (OHLCV bars) and from FRED (macroeconomic series such as CPIAUCNS,
INDPRO, DGS10, DGS3MO, VIXCLS, BAMLH0A0HYM2, BAMLC0A0CM, USREC) via
`pandas-datareader`. Where a Bloomberg series is not available, the closest
public substitute documented in `results/RESULTS.md` is used.

Set the environment variables documented in `.env.example` before running any
script that calls the Dataloader:

```
DATALOADER_API_KEY=...
MASSIVE_API_KEY=...
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the experiments

From the repository root:

```bash
python -m exp.exp1_identification
python -m exp.exp2_three_asset_rules
python -m exp.exp3_seven_asset_portfolios
python -m exp.exp4_monthly_updates
```

The `reproduce.sh` entry point at the repository root runs the test suite and
every experiment with the same commands.

Each experiment overwrites the aggregate summary tables and figures in
`results/`. The numbers and verdicts in `results/RESULTS.md` must be checked
against the freshly saved files and updated by hand after a rerun.

## Tests

```bash
python -m pytest -m "not market_data"   # unit tests on synthetic fixtures
python -m pytest                        # also runs tests that call the APIs
```

Tests marked `market_data` are skipped when `DATALOADER_API_KEY` is not set.

## Results

See `results/RESULTS.md` for the comparison of reproduced metrics against the
paper's values, the verdicts, the "Deviations from the paper" section and the
"Not reproduced" section.
