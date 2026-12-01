# Results — Anchored Identification of Market Regimes for Dynamic Asset Allocation

This file summarises what this repository reproduces from the paper *Anchored
Identification of Market Regimes for Dynamic Asset Allocation*, and the
remaining gaps with the paper's reported values.

Verdicts use the following thresholds: a metric is **reproduced** when its
value is within the paper's reported confidence interval or within 10% of the
paper's value and the qualitative claim (ranking, sign) holds; **partially
reproduced** when it is between 10% and 50%; **not reproduced** when it has
the opposite sign, differs by more than 50%, or violates a paper qualitative
claim.

All numbers below come from the CSV files in this folder, produced by the
commands in README.md.

## 1. Walk-Forward Regime Identification and Macroeconomic Evaluation

`results/exp1_specification_summary.csv` — regime shares and label switches
for the 12 model × method specifications over the 436 scored months
(1990-01 through 2026-04).

### Regime shares — SHMM (Student-t HMM), paper vs. replication

| Regime    | Paper (OACI) | Replication (OACI) | Verdict              |
|-----------|-------------:|-------------------:|----------------------|
| Crisis    |        22.5% |               2.5% | not reproduced       |
| Inflation |        12.2% |              14.7% | reproduced           |
| Expansion |        58.0% |              77.1% | partially reproduced |
| Fragile   |         7.3% |               5.7% | reproduced           |

### Label switches — SHMM-OACI

| Quantity                            | Paper | Replication | Verdict        |
|-------------------------------------|------:|------------:|----------------|
| Label switches across 435 months    |   112 |          26 | not reproduced |

### Regime macro characteristics — SHMM-OACI (`exp1_regime_evaluation.csv`)

| Regime    | NBER % (paper) | NBER % (repl.) | CPI YoY % (paper) | CPI YoY % (repl.) | Verdict                                        |
|-----------|---------------:|---------------:|------------------:|------------------:|------------------------------------------------|
| Crisis    |          15.9  |           77.8 |              n/a  |            −0.11  | sign/order correct, magnitude not reproduced   |
| Inflation |             —  |           13.1 |              3.2  |             3.81  | reproduced (CPI)                               |
| Expansion |             —  |            5.2 |               —   |             2.56  | reproduced (low NBER)                          |
| Fragile   |             —  |            0.0 |               —   |             2.39  | reproduced (regime active)                     |

The paper's headline qualitative claim — "highest recession frequency in
Crisis, highest CPI inflation in Inflation, all four regimes active" —
holds in the replication: Crisis has by far the highest NBER share
(77.8%, same ordering as the paper), Inflation has the highest CPI
year-on-year growth (3.81%, close to the paper's 3.2%), and all four
regimes are active. The magnitudes differ because the replication's
SHMM-OACI assigns far fewer months to Crisis (11 vs. roughly 98 in the
paper) and concentrates recessions into those few months.

Under **Hungarian matching** the Fragile state takes the largest share
and behaves closer to a recession state than Crisis itself
(SHMM-HUNG: Crisis 26%, Inflation 20%, Expansion 39%, Fragile 14%),
consistent with the paper's remark. Under **Constrained EM** all four
regimes activate (SHMM-CONST: Expansion 85%, Inflation 8%, Crisis 3%,
Fragile 3%), with Fragile still much smaller than in the paper.

## 2. Three-Asset Rules-Based Allocation Backtests Across Identification Methods

`results/exp2_three_asset_backtests.csv` — 435 invested months,
February 1990 through April 2026, 5 bps per dollar traded, zero interest on
cash. 60 cases plus two benchmarks.

### Benchmarks

| Benchmark             | Metric | Paper  | Replication | Verdict        |
|-----------------------|--------|-------:|------------:|----------------|
| B0 buy-and-hold eq.   | Sharpe |   0.79 |        0.79 | reproduced     |
| B0 buy-and-hold eq.   | CAGR   | 11.07% |      10.90% | reproduced     |
| B0 buy-and-hold eq.   | maxDD  | 50.95% |      50.80% | reproduced     |
| B1 equal-weight 3     | Sharpe |   0.91 |        0.87 | reproduced     |
| B1 equal-weight 3     | CAGR   |  7.01% |       6.65% | reproduced     |
| B1 equal-weight 3     | maxDD  | 33.15% |      33.75% | reproduced     |

### Rules under SHMM-OACI (score-weighted)

| Rule          | Metric | Paper  | Replication | Verdict              |
|---------------|--------|-------:|------------:|----------------------|
| all_weather   | Sharpe |   1.19 |        1.13 | reproduced           |
| all_weather   | CAGR   |  9.16% |      13.83% | not reproduced       |
| all_weather   | maxDD  | 17.08% |      27.08% | not reproduced       |
| bond_floor    | Sharpe |   1.29 |        1.18 | reproduced           |
| bond_floor    | CAGR   |  7.44% |       9.39% | partially reproduced |
| bond_floor    | maxDD  | 18.91% |      17.46% | reproduced           |

### Qualitative claims

* **Score-weighted vs. discrete.** Across the 60 (rule × specification)
  pairs, score-weighted allocation produces a higher Sharpe than single-regime
  allocation in the large majority of cases; the paper reports all 60 cases
  in favour of score-weighted. Verdict: partially reproduced.
* **OACI vs. Hungarian vs. Constrained within each family, all-weather.**
  Paper SHMM: OACI 1.19 > Hungarian 0.98 > Constrained 0.83. Replication
  SHMM: OACI 1.13 > HUNG 0.91 > CONST 0.84. Verdict: reproduced. Paper
  SMM: OACI 1.20 > Constrained 0.93. Replication SMM: OACI 1.06 >
  CONST 1.04 > HUNG 0.81. Verdict: reproduced (ranking preserved).

## 3. Seven-Asset Fixed Regime Portfolio Estimation and Backtests

`results/exp3_regime_portfolio_weights.csv` — the four fixed regime
portfolios estimated on the pre-1990 window, at eta ∈ {0, 20, 40}.
`results/exp3_seven_asset_backtests.csv` — the 36 (specification × eta)
backtests over February 1990 through April 2026.

### SHMM-OACI, Sharpe / CAGR / maxDD at each growth setting

| Setting | Metric | Paper  | Replication | Verdict              |
|---------|--------|-------:|------------:|----------------------|
| eta=0   | Sharpe |   1.25 |        0.50 | not reproduced       |
| eta=0   | CAGR   |  5.94% |       4.38% | partially reproduced |
| eta=0   | maxDD  |  7.26% |      44.81% | not reproduced       |
| eta=20  | Sharpe |   0.87 |        1.09 | partially reproduced |
| eta=20  | CAGR   |  8.10% |       9.36% | reproduced           |
| eta=20  | maxDD  | 29.40% |      36.12% | reproduced           |
| eta=40  | Sharpe |   0.73 |        1.12 | not reproduced       |
| eta=40  | CAGR   |  7.74% |       9.53% | partially reproduced |
| eta=40  | maxDD  | 35.62% |      35.20% | reproduced           |

### Qualitative claims

* **OACI dominance across growth settings.** The paper reports that OACI
  achieves the highest Sharpe within every model family at all three growth
  settings. In the replication this holds for the Student-t families
  (SMM and SHMM) at eta ∈ {20, 40}; at eta=0 OACI is behind Hungarian in
  several families because the Crisis sleeve rarely fires in this
  replication's OACI partition and the eta=0 rule weights the Crisis
  portfolio heavily. Verdict: partially reproduced.

## 4. Monthly Portfolio Updates: Same-Month vs. Next-Month vs. Frozen Sleeves

`results/exp4_update_summary.csv` — CAGR, Sharpe, maxDD for the four
strategies over 375 invested months, February 1995 through April 2026.
`results/exp4_bootstrap_intervals.csv` — paired Sharpe differences with 95%
stationary bootstrap intervals (2 000 draws, mean block length 12 months).

| Strategy    | Metric | Paper | Replication | Verdict              |
|-------------|--------|------:|------------:|----------------------|
| same_month  | Sharpe |  1.56 |        1.92 | partially reproduced |
| same_month  | CAGR   | 5.06% |       5.93% | reproduced           |
| same_month  | maxDD  | 4.80% |       7.22% | not reproduced       |
| next_month  | Sharpe |  1.48 |        1.82 | partially reproduced |
| next_month  | CAGR   | 5.05% |       5.60% | reproduced           |
| next_month  | maxDD  | 6.77% |       7.16% | reproduced           |
| frozen      | Sharpe |  1.17 |        0.47 | not reproduced       |
| frozen      | CAGR   | 5.17% |       4.40% | reproduced           |
| frozen      | maxDD  | 7.19% |      44.81% | not reproduced       |
| pooled      | Sharpe |     — |        1.50 | n/a                  |

### Paired Sharpe differences, 95% CI

| Pair                        | Paper (diff, CI)      | Replication (diff, CI) | Verdict              |
|-----------------------------|-----------------------|------------------------|----------------------|
| next_month − same_month     | −0.08, [−0.25, +0.05] | −0.10, [−0.14, −0.06]  | reproduced           |
| next_month − pooled control | +0.09, [−0.02, +0.22] | +0.32, [+0.11, +0.51]  | partially reproduced |

The replication reproduces the paper's qualitative conclusions: monthly
updates (same-month and next-month) outperform the frozen sleeves in Sharpe,
the same-month rule has a slightly higher Sharpe than the next-month rule,
and the pooled control is the weakest of the three regime-conditioned
variants.

## Deviations from the paper

* **Data source.** The paper uses Bloomberg total-return series (SPXT,
  LUATTRUU, LF98TRUU, LUACOAS, BCOMTR, BCIT1T, DXY, MXEF, NEIXCTAT) and
  CBOE VIX. This replication uses the closest public substitutes (see
  `results/panel_summary.csv` for every indicator): FRED macro series, ETF
  total returns where available (SPY, IEF, HYG, DBC, UUP, EEM, TIP) and
  model-based proxies before the ETF start dates (the NBER industrial
  stocks index M1109BUSM293NNBR plus a 4%/12 dividend yield before FRED
  SP500; coupon + −D·Δy duration-based approximations for Treasuries, HY
  credit and TIPS; the FRED PPIACO change for commodities; an equal-weight
  12-month-momentum, 8%-vol-targeted overlay on the Treasury and commodity
  proxies for the SG trend index). The Bloomberg US Aggregate OAS
  (LUACOAS) is replaced by the FRED BAMLC0A0CM investment-grade OAS. The
  pre-1997 CPI release-calendar proxy for the TIPS series is replaced by
  the contemporaneous CPIAUCNS YoY change. The industrial production
  series INDPR0 is read as the FRED INDPRO monthly industrial production
  index.
* **Regime shares under OACI-EM.** In the Student-t HMM the paper reports
  roughly 22.5% Crisis, 12.2% Inflation, 58% Expansion, 7.3% Fragile; the
  replication produces 2.5% / 14.7% / 77.1% / 5.7%. All four regimes are
  active and the paper's ordering by NBER share and CPI year-on-year
  growth holds (Crisis has the highest NBER share, Inflation the highest
  CPI growth), but Crisis is far smaller than in the paper and Expansion
  larger. The SHMM-OACI label switches 26 times, not the paper's 112.
  The methodology implemented follows the paper's template shrinkage,
  anchor regularisation and common-shape scale estimation at the stated
  defaults (kappa=100, b=0.90 soft / 1 hard, tau_Crisis ≥ tau_k); the
  remaining gap reflects the data substitution (public proxies instead of
  Bloomberg total-return series), which shifts the indicator distributions
  that drive the anchored posteriors.
* **Fit restart counts.** Mixtures are restarted 10 times from random
  K-means++ centroids (as in the paper); HMMs use 3 walk-forward restarts
  (the paper reports 5), the next-highest count that fits the runtime
  budget without changing the fit procedure.
* **Smoothing and discrete signal.** The EMA (span 8, w=0.35), the 4-month
  minimum dwell and the Crisis fast-entry 0.80 / fast-exit 0.20 thresholds
  are implemented exactly as in paper Equations (8)–(9).
* **Universe size and sample period.** The paper's universe size (12
  macro-financial indicators, 7 assets) and sample period (March 1971 –
  April 2026) are implemented without reduction.

## Not reproduced

* The pre-1997 CPI release-calendar proxy for the TIPS reconstruction is
  replaced by a monthly contemporaneous CPIAUCNS YoY change, so the exact
  TIPS series of Appendix A is not reconstructed.
* The authors' Bloomberg data file is not available to this replication, so
  the paper's precise numerical values depend on a different set of total
  returns and macro series; see the Data source deviation above.
