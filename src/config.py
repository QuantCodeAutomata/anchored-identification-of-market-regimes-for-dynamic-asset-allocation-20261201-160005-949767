"""Parameters of the replication, grouped by experiment.

Every constant below corresponds to a paper equation, table, or textual
specification. The reference is in a comment on the same line or the
immediately preceding block comment.
"""
from __future__ import annotations

import datetime as _dt

# ---------------------------------------------------------------------------
# Paper constants shared by every experiment.
# ---------------------------------------------------------------------------

# Number of latent regimes (Section 3): Crisis, Inflation, Expansion, Fragile.
K_REGIMES: int = 4

# Fixed regime indices (Section 3).
IDX_CRISIS: int = 0
IDX_INFLATION: int = 1
IDX_EXPANSION: int = 2
IDX_FRAGILE: int = 3
REGIME_NAMES: tuple[str, ...] = ("Crisis", "Inflation", "Expansion", "Fragile")

# Twelve standardised monthly macro-financial indicators (Table 1).
INDICATOR_NAMES: tuple[str, ...] = (
    "SPXT",
    "LUATTRUU",
    "YC_10Y_3M",
    "LF98TRUU",
    "LUACOAS",
    "VIX",
    "BCOMTR",
    "BCIT1T",
    "DXY",
    "MXEF",
    "NEIXCTAT",
    "CU_AU_RATIO",
)

# Standardisation (Section 2): EWMA span 60, minimum 36 raw observations,
# alpha = 2/(S+1), std floor 1e-8, z-score clip at +/-4.
STANDARDIZE_SPAN: int = 60
STANDARDIZE_MIN_OBS: int = 36
STANDARDIZE_STD_FLOOR: float = 1e-8
STANDARDIZE_CLIP: float = 4.0

# Panel date range (Section 2). Paper runs March 1971 through April 2026.
SAMPLE_START: str = "1971-03-01"
SAMPLE_END: str = "2026-04-30"

# Walk-forward evaluation (Section 3). First evaluation month is January 1990;
# every fit uses an expanding history with at least 40 raw observations.
WALK_FORWARD_START: str = "1990-01-01"
WALK_FORWARD_MIN_OBS: int = 40

# Student-t emissions: fixed degrees of freedom (Section 3).
STUDENT_T_DF: float = 6.0

# Estimation (Appendix B).
MAX_EM_ITERATIONS: int = 200
EM_TOLERANCE: float = 1e-4
VAR_FLOOR_MIXTURE: float = 1e-4
VAR_FLOOR_HMM: float = 1e-3

# Number of random restarts retained when selecting the best log-likelihood.
# The paper uses 10 K-means-initialised fits for mixtures and 8 or 5 for HMMs;
# the reduced run below shrinks these counts to fit the time budget.
RESTARTS_MIXTURE_PAPER: int = 10
RESTARTS_HMM_STATIC_PAPER: int = 8
RESTARTS_HMM_WALK_PAPER: int = 5
RESTARTS_MIXTURE_RUN: int = 3
RESTARTS_HMM_STATIC_RUN: int = 3
RESTARTS_HMM_WALK_RUN: int = 2

# ---------------------------------------------------------------------------
# OACI-EM (Appendix F).
# ---------------------------------------------------------------------------

# Soft anchor target responsibility b = 0.90; hard Crisis anchors use b = 1.
ANCHOR_SOFT_B: float = 0.90
ANCHOR_HARD_B: float = 1.0

# Anchor dates become eligible 12 months after their calendar month.
ANCHOR_LAG_MONTHS: int = 12

# Template shrinkage weights (Section 3.1 and Appendix F).
TEMPLATE_WEIGHT_DEFAULT: float = 100.0
TEMPLATE_WEIGHT_SPXT_CRISIS: float = 200.0  # doubled for SPXT in Crisis
TEMPLATE_WEIGHT_VIX_CRISIS: float = 200.0
TEMPLATE_WEIGHT_LUACOAS_CRISIS: float = 200.0
TEMPLATE_WEIGHT_VIX_FRAGILE: float = 400.0
TEMPLATE_WEIGHT_LUACOAS_FRAGILE: float = 400.0

# Mean bounds (Appendix E) use eps = 0.25.
MEAN_BOUND_EPS: float = 0.25

# Constrained EM scale clips (Appendix E/F).
SCALE_LOWER_MIXTURE: float = 1e-4
SCALE_LOWER_HMM: float = 1e-3
SCALE_LOWER_CRISIS_STRESS: float = 9.0  # SPXT, VIX, LUACOAS in Crisis
SCALE_UPPER_CRISIS: float = 25.0
SCALE_UPPER_FRAGILE: float = 25.0
SCALE_UPPER_INFLATION: float = 2.25
SCALE_UPPER_EXPANSION: float = 2.25
SCALE_UPPER_FRAGILE_SPXT: float = MEAN_BOUND_EPS ** 2  # = 0.0625

# Mixture weight caps (Section 3.1): redistribute excess from Fragile (<=0.18)
# then Inflation (<=0.22).
MIXTURE_CAP_FRAGILE: float = 0.18
MIXTURE_CAP_INFLATION: float = 0.22

# HMM Dirichlet prior on transition rows (Appendix implementation notes).
HMM_DIRICHLET_PRIOR = (
    (20, 1, 5, 1),
    (1, 20, 4, 1),
    (1, 1, 25, 3),
    (5, 1, 2, 15),
)
MIXTURE_DIRICHLET_ALPHA0: float = 1.5

# OACI template-tilt beta (Equation 3): applied when scoring an out-of-sample
# month.
OACI_TEMPLATE_BETA: float = 0.4

# Soft anchor Lagrange multiplier solver: 12 inner iterations, 0 <= lambda <= 80.
ANCHOR_SOLVER_ITERS: int = 12
ANCHOR_SOLVER_LAMBDA_MAX: float = 80.0

# Common-shape scale estimation sweeps (Appendix B).
COMMON_SHAPE_SWEEPS: int = 12

# ---------------------------------------------------------------------------
# Smoothing and discrete signal (Section 3 / 5).
# ---------------------------------------------------------------------------

# EMA smoothing with span 8 and weight 0.35 on the new score.
SMOOTH_SPAN: int = 8
SMOOTH_WEIGHT: float = 0.35

# Discrete signal (Section 3 and Appendix K).
DWELL_MONTHS: int = 4
DWELL_THRESHOLD: float = 0.40
CRISIS_FAST_ENTRY: float = 0.80
CRISIS_FAST_EXIT: float = 0.20

# Anchor months to exclude from macro-economic evaluation (Section 4.1).
ANCHOR_DATES = (
    _dt.date(2008, 9, 1),
    _dt.date(2008, 10, 1),
    _dt.date(2008, 11, 1),
    _dt.date(2020, 3, 1),
    _dt.date(1974, 9, 1),
    _dt.date(2022, 3, 1),
    _dt.date(2022, 6, 1),
    _dt.date(2022, 9, 1),
    _dt.date(1997, 6, 1),
    _dt.date(2005, 6, 1),
    _dt.date(2016, 6, 1),
    _dt.date(2011, 8, 1),
    _dt.date(2015, 8, 1),
    _dt.date(2018, 12, 1),
)

# Target regime for each anchor (0=Crisis, 1=Inflation, 2=Expansion, 3=Fragile)
# and whether it is a hard Crisis anchor.
ANCHOR_SPEC = (
    (_dt.date(2008, 9, 1), IDX_CRISIS, False),
    (_dt.date(2008, 10, 1), IDX_CRISIS, True),
    (_dt.date(2008, 11, 1), IDX_CRISIS, True),
    (_dt.date(2020, 3, 1), IDX_CRISIS, True),
    (_dt.date(1974, 9, 1), IDX_INFLATION, False),
    (_dt.date(2022, 3, 1), IDX_INFLATION, False),
    (_dt.date(2022, 6, 1), IDX_INFLATION, False),
    (_dt.date(2022, 9, 1), IDX_INFLATION, False),
    (_dt.date(1997, 6, 1), IDX_EXPANSION, False),
    (_dt.date(2005, 6, 1), IDX_EXPANSION, False),
    (_dt.date(2016, 6, 1), IDX_EXPANSION, False),
    (_dt.date(2011, 8, 1), IDX_FRAGILE, False),
    (_dt.date(2015, 8, 1), IDX_FRAGILE, False),
    (_dt.date(2018, 12, 1), IDX_FRAGILE, False),
)

# ---------------------------------------------------------------------------
# Experiment 2 - three-asset rules.
# ---------------------------------------------------------------------------

BACKTEST_START: str = "1990-02-01"   # first invested month
BACKTEST_END: str = "2026-04-30"
TRANSACTION_COST_BPS: float = 5.0    # 5 bps per dollar bought or sold
MONTHS_PER_YEAR: int = 12

# ---------------------------------------------------------------------------
# Experiment 3 - seven-asset portfolios.
# ---------------------------------------------------------------------------

STATIC_PARTITION_END: str = "1989-12-31"
PORTFOLIO_SHRINKAGE_N: int = 24          # equivalent observations
COV_REGULARISATION: float = 1e-5         # added to diagonal before Sigma_k
GROWTH_SETTINGS: tuple[float, ...] = (0.0, 20.0, 40.0)  # eta
PORTFOLIO_MULTISTARTS: int = 8           # restarts for SLSQP when eta > 0

# ---------------------------------------------------------------------------
# Experiment 4 - monthly updates.
# ---------------------------------------------------------------------------

MONTHLY_UPDATE_START: str = "1995-02-01"
WEIGHT_CAP_PER_ASSET: float = 0.40
BOOTSTRAP_REPS: int = 2000
BOOTSTRAP_BLOCK_MEAN: int = 12
