"""Regime models: Gaussian and Student-t mixtures and HMMs with three
identification methods (OACI-EM, Hungarian matching, Constrained EM).

All four model families share a diagonal-covariance EM implementation with
``K = 4`` regimes and fixed index order Crisis=0, Inflation=1, Expansion=2,
Fragile=3 (Section 3). HMM variants add a transition matrix estimated by
Baum-Welch. Student-t emissions use fixed degrees of freedom ``nu = 6`` and the
closed-form latent-scale update ``u_t = (nu + d) / (nu + Mahalanobis^2)``
(Appendix C).

OACI-EM applies the mechanics in Appendices F and G: template-matched K-means
initialisation, anchor adjustment of responsibilities (soft posterior
regularisation to ``b = 0.90``; hard Crisis anchors fixed to one),
template-shrunk mean updates with the six projection bounds, and mixture-weight
caps on Fragile (0.18) and Inflation (0.22). Hungarian matching fits an
unconstrained model and solves the compatibility assignment of Equations (4)
and (D.1). Constrained EM projects the fitted locations onto the boxes of
Appendix E and clips the diagonal scales.

The score for an out-of-sample month returns the mixture responsibility or
HMM filtered state probability; OACI additionally tilts it by the template
alignment of Equation (3) with ``beta = 0.4``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import digamma, logsumexp
from sklearn.cluster import KMeans

from src.config import (
    ANCHOR_HARD_B,
    ANCHOR_SOFT_B,
    ANCHOR_SOLVER_ITERS,
    ANCHOR_SOLVER_LAMBDA_MAX,
    EM_TOLERANCE,
    HMM_DIRICHLET_PRIOR,
    IDX_CRISIS,
    IDX_EXPANSION,
    IDX_FRAGILE,
    IDX_INFLATION,
    INDICATOR_NAMES,
    K_REGIMES,
    MAX_EM_ITERATIONS,
    MEAN_BOUND_EPS,
    MIXTURE_CAP_FRAGILE,
    MIXTURE_CAP_INFLATION,
    MIXTURE_DIRICHLET_ALPHA0,
    OACI_TEMPLATE_BETA,
    SCALE_LOWER_CRISIS_STRESS,
    SCALE_LOWER_HMM,
    SCALE_LOWER_MIXTURE,
    SCALE_UPPER_CRISIS,
    SCALE_UPPER_EXPANSION,
    SCALE_UPPER_FRAGILE,
    SCALE_UPPER_FRAGILE_SPXT,
    SCALE_UPPER_INFLATION,
    STUDENT_T_DF,
    TEMPLATE_WEIGHT_DEFAULT,
    TEMPLATE_WEIGHT_LUACOAS_CRISIS,
    TEMPLATE_WEIGHT_LUACOAS_FRAGILE,
    TEMPLATE_WEIGHT_SPXT_CRISIS,
    TEMPLATE_WEIGHT_VIX_CRISIS,
    TEMPLATE_WEIGHT_VIX_FRAGILE,
    VAR_FLOOR_HMM,
    VAR_FLOOR_MIXTURE,
)

ModelFamily = Literal["GMM", "SMM", "GHMM", "SHMM"]
IdentMethod = Literal["oaci", "hungarian", "constrained"]

# ---------------------------------------------------------------------------
# Table I.6 sign templates (mean / volatility) and Table D.5 multipliers.
# ---------------------------------------------------------------------------

# Rows indexed by regime (Crisis, Inflation, Expansion, Fragile), columns by
# the twelve indicators in ``INDICATOR_NAMES`` order (SPXT, LUATTRUU, YC_10Y_3M,
# LF98TRUU, LUACOAS, VIX, BCOMTR, BCIT1T, DXY, MXEF, NEIXCTAT, CU_AU_RATIO).
SIGN_TEMPLATE_MEAN: np.ndarray = np.array(
    [
        # SPXT  LUATTRUU  YC  LF98  LUACOAS  VIX  BCOM  BCIT  DXY  MXEF  NEIX  CU_AU
        [-1,    +1,       -1, -1,   +1,     +1,  -1,   -1,   +1,  -1,   +1,   -1],  # Crisis
        [-1,    -1,       +1,  0,    0,      0,  +1,   +1,  -1,    0,    0,   +1],  # Inflation
        [+1,    +1,        0, +1,   -1,     -1,  -1,    0,   0,    0,    0,   +1],  # Expansion
        [+1,     0,       -1,  0,   +1,     +1,   0,    0,   0,   +1,   -1,    0],  # Fragile
    ],
    dtype=float,
)

SIGN_TEMPLATE_VOL: np.ndarray = np.array(
    [
        [+1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1],  # Crisis
        [ 0, +1, +1,  0,  0,  0, +1, +1, +1,  0,  0, +1],  # Inflation
        [-1, -1,  0, -1, -1, -1, -1, -1,  0, -1,  0, -1],  # Expansion
        [+1, +1, +1, +1, +1, +1,  0, +1, +1, +1, +1, +1],  # Fragile
    ],
    dtype=float,
)

# Hungarian multipliers b_{r,j} (Table D.5). Entries not listed in the paper's
# table default to 1.0. SPXT/VIX/LUACOAS columns under Crisis and Fragile are
# weighted toward the stress regimes; Inflation gives extra weight to BCIT1T,
# BCOMTR, DXY, LUATTRUU and YC_10Y_3M; Expansion to LF98TRUU; and the Fragile
# row gives MXEF 1.5. Values beyond the eight rows retrieved from Table D.5
# default to 1.0.
HUNGARIAN_MULTIPLIERS: np.ndarray = np.ones((K_REGIMES, len(INDICATOR_NAMES)), dtype=float)
_IDX = {name: i for i, name in enumerate(INDICATOR_NAMES)}
HUNGARIAN_MULTIPLIERS[IDX_EXPANSION, _IDX["LUATTRUU"]] = 2.0
HUNGARIAN_MULTIPLIERS[IDX_INFLATION, _IDX["DXY"]] = 1.25
HUNGARIAN_MULTIPLIERS[IDX_FRAGILE, _IDX["MXEF"]] = 1.5
HUNGARIAN_MULTIPLIERS[IDX_INFLATION, _IDX["BCIT1T"]] = 2.0
HUNGARIAN_MULTIPLIERS[IDX_CRISIS, _IDX["SPXT"]] = 2.0
HUNGARIAN_MULTIPLIERS[IDX_CRISIS, _IDX["VIX"]] = 2.0
HUNGARIAN_MULTIPLIERS[IDX_CRISIS, _IDX["LUACOAS"]] = 2.0
HUNGARIAN_MULTIPLIERS[IDX_FRAGILE, _IDX["VIX"]] = 1.5
HUNGARIAN_MULTIPLIERS[IDX_FRAGILE, _IDX["LUACOAS"]] = 1.5

# Appendix F template-shrinkage weights kappa_{k,j} and six projection bounds.
TEMPLATE_KAPPA: np.ndarray = np.full((K_REGIMES, len(INDICATOR_NAMES)), TEMPLATE_WEIGHT_DEFAULT)
for k in range(K_REGIMES):
    # SPXT, VIX, LUACOAS doubled, with the two exceptions below.
    TEMPLATE_KAPPA[k, _IDX["SPXT"]] = TEMPLATE_WEIGHT_SPXT_CRISIS
    TEMPLATE_KAPPA[k, _IDX["VIX"]] = TEMPLATE_WEIGHT_VIX_CRISIS
    TEMPLATE_KAPPA[k, _IDX["LUACOAS"]] = TEMPLATE_WEIGHT_LUACOAS_CRISIS
TEMPLATE_KAPPA[IDX_EXPANSION, _IDX["SPXT"]] = TEMPLATE_WEIGHT_DEFAULT  # exception
TEMPLATE_KAPPA[IDX_FRAGILE, _IDX["VIX"]] = TEMPLATE_WEIGHT_VIX_FRAGILE
TEMPLATE_KAPPA[IDX_FRAGILE, _IDX["LUACOAS"]] = TEMPLATE_WEIGHT_LUACOAS_FRAGILE

# OACI mean targets t_{k,j} = eps * s^mu_{k,j}; Expansion SPXT uses 0.4 eps.
MEAN_TARGETS: np.ndarray = MEAN_BOUND_EPS * SIGN_TEMPLATE_MEAN.copy()
MEAN_TARGETS[IDX_EXPANSION, _IDX["SPXT"]] = 0.4 * MEAN_BOUND_EPS * SIGN_TEMPLATE_MEAN[IDX_EXPANSION, _IDX["SPXT"]]

# Six hard mean-projection bounds used by OACI-EM.
_EPS = MEAN_BOUND_EPS
OACI_PROJECTIONS: list[tuple[int, int, float, float]] = [
    # (regime, feature, lower, upper). ``-inf``/``+inf`` leave one side free.
    (IDX_CRISIS, _IDX["SPXT"], -np.inf, -2 * _EPS),
    (IDX_CRISIS, _IDX["VIX"], _EPS, np.inf),
    (IDX_INFLATION, _IDX["VIX"], -np.inf, 0.0),
    (IDX_INFLATION, _IDX["LUACOAS"], -np.inf, 0.0),
    (IDX_INFLATION, _IDX["BCOMTR"], 2.5 * _EPS, np.inf),
    (IDX_INFLATION, _IDX["BCIT1T"], 2.5 * _EPS, np.inf),
]

# Appendix E mean constraints for Constrained EM.
CONSTRAINED_MEAN_BOUNDS: list[tuple[int, int, float, float]] = [
    (IDX_CRISIS, _IDX["SPXT"], -np.inf, -2 * _EPS),
    (IDX_INFLATION, _IDX["SPXT"], -np.inf, -_EPS),
    (IDX_EXPANSION, _IDX["SPXT"], 0.0, np.inf),
    (IDX_FRAGILE, _IDX["SPXT"], 0.0, _EPS),
    (IDX_CRISIS, _IDX["VIX"], _EPS, np.inf),
    (IDX_INFLATION, _IDX["VIX"], -np.inf, 0.0),
    (IDX_EXPANSION, _IDX["VIX"], -np.inf, 0.0),
    (IDX_FRAGILE, _IDX["VIX"], _EPS, np.inf),
    (IDX_CRISIS, _IDX["LUACOAS"], _EPS, np.inf),
    (IDX_INFLATION, _IDX["LUACOAS"], -np.inf, 0.0),
    (IDX_EXPANSION, _IDX["LUACOAS"], -np.inf, 0.0),
    (IDX_FRAGILE, _IDX["LUACOAS"], _EPS, np.inf),
    (IDX_INFLATION, _IDX["BCOMTR"], 2.5 * _EPS, np.inf),
    (IDX_INFLATION, _IDX["BCIT1T"], 2.5 * _EPS, np.inf),
    (IDX_INFLATION, _IDX["DXY"], -np.inf, -1.5 * _EPS),
    (IDX_INFLATION, _IDX["LUATTRUU"], -np.inf, -1.5 * _EPS),
    (IDX_INFLATION, _IDX["YC_10Y_3M"], 1.5 * _EPS, np.inf),
    (IDX_INFLATION, _IDX["CU_AU_RATIO"], 1.5 * _EPS, np.inf),
    (IDX_EXPANSION, _IDX["LF98TRUU"], 0.0, np.inf),
]

# Per-regime per-feature scale clips (Appendix E).
def _scale_bounds(is_hmm: bool) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full((K_REGIMES, len(INDICATOR_NAMES)), SCALE_LOWER_HMM if is_hmm else SCALE_LOWER_MIXTURE)
    hi = np.empty((K_REGIMES, len(INDICATOR_NAMES)))
    hi[IDX_CRISIS, :] = SCALE_UPPER_CRISIS
    hi[IDX_INFLATION, :] = SCALE_UPPER_INFLATION
    hi[IDX_EXPANSION, :] = SCALE_UPPER_EXPANSION
    hi[IDX_FRAGILE, :] = SCALE_UPPER_FRAGILE
    hi[IDX_FRAGILE, _IDX["SPXT"]] = SCALE_UPPER_FRAGILE_SPXT
    for fname in ("SPXT", "VIX", "LUACOAS"):
        lo[IDX_CRISIS, _IDX[fname]] = SCALE_LOWER_CRISIS_STRESS
    return lo, hi


# ---------------------------------------------------------------------------
# Low-level helpers.
# ---------------------------------------------------------------------------

def _log_gauss_diag(X: np.ndarray, mu: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """Log-density of diagonal Gaussians, shape (n, K)."""
    n, d = X.shape
    K = mu.shape[0]
    out = np.empty((n, K))
    for k in range(K):
        diff = X - mu[k]
        out[:, k] = (
            -0.5 * d * np.log(2 * np.pi)
            - 0.5 * np.sum(np.log(sigma2[k]))
            - 0.5 * np.sum(diff * diff / sigma2[k], axis=1)
        )
    return out


def _log_t_diag(X: np.ndarray, mu: np.ndarray, sigma2: np.ndarray, nu: float) -> np.ndarray:
    """Log-density of diagonal multivariate Student-t, shape (n, K)."""
    from scipy.special import gammaln

    n, d = X.shape
    K = mu.shape[0]
    out = np.empty((n, K))
    const = gammaln((nu + d) / 2.0) - gammaln(nu / 2.0) - 0.5 * d * np.log(nu * np.pi)
    for k in range(K):
        diff = X - mu[k]
        mahal = np.sum(diff * diff / sigma2[k], axis=1)
        logdet = np.sum(np.log(sigma2[k]))
        out[:, k] = const - 0.5 * logdet - 0.5 * (nu + d) * np.log1p(mahal / nu)
    return out


def _u_t_latent(X: np.ndarray, mu: np.ndarray, sigma2: np.ndarray, nu: float) -> np.ndarray:
    """Closed-form Student-t latent precision ``u_t`` (Appendix C)."""
    n, d = X.shape
    K = mu.shape[0]
    u = np.empty((n, K))
    for k in range(K):
        diff = X - mu[k]
        mahal = np.sum(diff * diff / sigma2[k], axis=1)
        u[:, k] = (nu + d) / (nu + mahal)
    return u


def _template_initial_means(X: np.ndarray, random_state: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Match K-means centroids to regime mean templates by signed alignment.

    Returns means (K, d) ordered as Crisis=0, Inflation=1, Expansion=2,
    Fragile=3 and the labels assigned to each training observation.
    """
    km = KMeans(n_clusters=K_REGIMES, n_init=5, random_state=random_state).fit(X)
    centroids = km.cluster_centers_
    # Score matrix S[r, i] = signed alignment of centroid i with template r.
    S = np.zeros((K_REGIMES, K_REGIMES))
    for r in range(K_REGIMES):
        signs = SIGN_TEMPLATE_MEAN[r]
        for i in range(K_REGIMES):
            S[r, i] = float(np.sum(signs * centroids[i]))
    # Hungarian maximises total score by minimising -S.
    r_idx, i_idx = linear_sum_assignment(-S)
    reorder = np.empty(K_REGIMES, dtype=int)
    reorder[r_idx] = i_idx
    means = centroids[reorder]
    labels = np.array([int(np.where(reorder == lbl)[0][0]) for lbl in km.labels_])
    return means, labels


def _solve_soft_anchor(gamma: np.ndarray, k_star: int, b: float) -> np.ndarray:
    """Posterior regularisation projecting ``gamma`` onto ``{p: p_{k*} >= b}``.

    The KL-closest vector multiplies the current responsibilities for
    non-target regimes by a common factor ``s <= 1`` (Appendix F, Ganchev
    et al. 2010).
    """
    if gamma[k_star] >= b:
        return gamma
    non_target = 1.0 - gamma[k_star]
    if non_target <= 0.0:
        return gamma
    s = (1.0 - b) / non_target
    out = gamma.copy()
    out *= s
    out[k_star] = b
    return out / out.sum()


def _redistribute_cap(weights: np.ndarray, k_star: int, cap: float) -> np.ndarray:
    """Cap mixture weight ``weights[k_star]`` at ``cap`` and redistribute."""
    w = weights.copy()
    if w[k_star] <= cap:
        return w
    excess = w[k_star] - cap
    w[k_star] = cap
    # Redistribute proportionally among the other regimes.
    other = [k for k in range(K_REGIMES) if k != k_star]
    rest_sum = w[other].sum()
    if rest_sum > 0:
        w[other] += excess * w[other] / rest_sum
    else:
        w[other] += excess / len(other)
    return w / w.sum()


def _project_means_oaci(mu: np.ndarray) -> np.ndarray:
    """Apply the six OACI mean-projection bounds in place and return mu."""
    out = mu.copy()
    for k, j, lo, hi in OACI_PROJECTIONS:
        out[k, j] = max(min(out[k, j], hi), lo)
    return out


def _project_means_constrained(mu: np.ndarray) -> np.ndarray:
    """Project means onto the Appendix E boxes."""
    out = mu.copy()
    for k, j, lo, hi in CONSTRAINED_MEAN_BOUNDS:
        out[k, j] = max(min(out[k, j], hi), lo)
    return out


def _clip_scales(sigma2: np.ndarray, is_hmm: bool) -> np.ndarray:
    lo, hi = _scale_bounds(is_hmm)
    return np.minimum(np.maximum(sigma2, lo), hi)


# ---------------------------------------------------------------------------
# Fitted-model container.
# ---------------------------------------------------------------------------

@dataclass
class RegimeModel:
    """Fitted parameters for all four families plus optional HMM transitions."""

    family: ModelFamily
    method: IdentMethod
    weights: np.ndarray            # (K,) initial / mixture weights
    means: np.ndarray              # (K, d)
    sigma2: np.ndarray             # (K, d) diagonal scales
    transition: np.ndarray | None  # (K, K) for HMM, None for mixtures
    log_likelihood: float
    is_hmm: bool = False
    is_student_t: bool = False
    nu: float = STUDENT_T_DF
    feature_names: tuple[str, ...] = INDICATOR_NAMES

    # ---- E-step ------------------------------------------------------------

    def log_emission(self, X: np.ndarray) -> np.ndarray:
        if self.is_student_t:
            return _log_t_diag(X, self.means, self.sigma2, self.nu)
        return _log_gauss_diag(X, self.means, self.sigma2)

    def responsibilities(self, X: np.ndarray) -> np.ndarray:
        """Mixture responsibilities / HMM filtered probabilities."""
        log_em = self.log_emission(X)
        if not self.is_hmm:
            logw = np.log(self.weights + 1e-16)[None, :]
            log_post = log_em + logw
            log_post -= logsumexp(log_post, axis=1, keepdims=True)
            return np.exp(log_post)
        return _hmm_filter(log_em, np.log(self.weights + 1e-16), np.log(self.transition + 1e-16))


def _hmm_filter(log_em: np.ndarray, log_pi: np.ndarray, log_A: np.ndarray) -> np.ndarray:
    """Forward-algorithm filtered probabilities (last column is the posterior
    over the last observation given all observations up to that point)."""
    n, K = log_em.shape
    alpha = np.empty((n, K))
    alpha[0] = log_pi + log_em[0]
    alpha[0] -= logsumexp(alpha[0])
    for t in range(1, n):
        alpha[t] = log_em[t] + logsumexp(alpha[t - 1][:, None] + log_A, axis=0)
        alpha[t] -= logsumexp(alpha[t])
    return np.exp(alpha)


def _hmm_forward_backward(log_em: np.ndarray, log_pi: np.ndarray, log_A: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Standard forward-backward returning smoothed probabilities, pairwise
    posteriors xi summed over time, and the log-likelihood."""
    n, K = log_em.shape
    alpha = np.empty((n, K))
    alpha[0] = log_pi + log_em[0]
    for t in range(1, n):
        alpha[t] = log_em[t] + logsumexp(alpha[t - 1][:, None] + log_A, axis=0)
    log_lik = float(logsumexp(alpha[-1]))
    beta = np.empty((n, K))
    beta[-1] = 0.0
    for t in range(n - 2, -1, -1):
        beta[t] = logsumexp(log_A + (log_em[t + 1] + beta[t + 1])[None, :], axis=1)
    log_gamma = alpha + beta - log_lik
    gamma = np.exp(log_gamma)
    xi_sum = np.zeros((K, K))
    for t in range(n - 1):
        log_xi = (
            alpha[t][:, None]
            + log_A
            + (log_em[t + 1] + beta[t + 1])[None, :]
            - log_lik
        )
        xi_sum += np.exp(log_xi)
    return gamma, xi_sum, log_lik


# ---------------------------------------------------------------------------
# M-step updates.
# ---------------------------------------------------------------------------

def _m_step_mixture_weights(resp: np.ndarray, alpha0: float = MIXTURE_DIRICHLET_ALPHA0) -> np.ndarray:
    """Dirichlet-regularised mixture-weight update."""
    counts = resp.sum(axis=0) + (alpha0 - 1.0)
    counts = np.maximum(counts, 1e-8)
    return counts / counts.sum()


def _m_step_means_scales(
    X: np.ndarray,
    resp: np.ndarray,
    u: np.ndarray | None,
    is_hmm: bool,
    method: IdentMethod,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and diagonal second-moment update.

    When ``u`` is not None, Student-t latent precisions enter the numerator
    of the mean and the diagonal residual moment (Appendix C.4-C.5).
    OACI-EM applies the template-shrinkage of Appendix F; Constrained EM
    projects onto the Appendix E boxes after the plain update.
    """
    n, d = X.shape
    K = resp.shape[1]
    if u is None:
        w = resp
    else:
        w = resp * u
    N_k = resp.sum(axis=0)
    W_k = w.sum(axis=0)
    W_k = np.maximum(W_k, 1e-8)
    mu_hat = (w.T @ X) / W_k[:, None]
    if method == "oaci":
        kappa = TEMPLATE_KAPPA
        tgt = MEAN_TARGETS
        mu = (W_k[:, None] * mu_hat + kappa * tgt) / (W_k[:, None] + kappa)
        # Inflation VIX and LUACOAS shrink toward zero with weight 4*kappa.
        for fname in ("VIX", "LUACOAS"):
            j = _IDX[fname]
            mu[IDX_INFLATION, j] = (
                W_k[IDX_INFLATION] * mu_hat[IDX_INFLATION, j]
                / (W_k[IDX_INFLATION] + 4 * TEMPLATE_WEIGHT_DEFAULT)
            )
    else:
        mu = mu_hat
    # Scales are computed about ``mu`` (OACI uses the template-shrunk mean,
    # then projects the location without recomputing the scale).
    sigma2 = np.empty((K, d))
    for k in range(K):
        diff = X - mu[k]
        sigma2[k] = (w[:, k][:, None] * diff * diff).sum(axis=0) / np.maximum(N_k[k], 1e-8)
    if method == "oaci":
        mu = _project_means_oaci(mu)
    elif method == "constrained":
        mu = _project_means_constrained(mu)
    var_floor = VAR_FLOOR_HMM if is_hmm else VAR_FLOOR_MIXTURE
    sigma2 = np.maximum(sigma2, var_floor)
    sigma2 = _clip_scales(sigma2, is_hmm)
    return mu, sigma2


def _common_shape_scales(sigma2: np.ndarray) -> np.ndarray:
    """Factor the diagonal scales as sigma2[k, j] = tau[k] * v[j].

    Alternating-update fixed-point for the common-shape parameterisation
    (Appendix F): ``tau[k] = mean_j sigma2[k, j] / v[j]`` and
    ``v[j] = mean_k sigma2[k, j] / tau[k]``. Twelve sweeps are enough for
    convergence in practice.
    """
    K, d = sigma2.shape
    tau = sigma2.mean(axis=1)
    v = np.ones(d)
    for _ in range(12):
        v = np.mean(sigma2 / np.maximum(tau, 1e-12)[:, None], axis=0)
        v = np.maximum(v, 1e-12)
        tau = np.mean(sigma2 / v[None, :], axis=1)
        tau = np.maximum(tau, 1e-12)
    # Enforce tau_Crisis >= tau_k for all k by pooling the stress regimes.
    tau_max = max(tau[IDX_CRISIS], tau.max())
    tau[IDX_CRISIS] = tau_max
    return tau[:, None] * v[None, :]


# ---------------------------------------------------------------------------
# Full EM fits.
# ---------------------------------------------------------------------------

@dataclass
class AnchorSpec:
    """Index of eligible anchors for a given training window."""

    indices: list[int] = field(default_factory=list)   # positions in X
    target_regime: list[int] = field(default_factory=list)
    hard: list[bool] = field(default_factory=list)
    b: list[float] = field(default_factory=list)       # soft-anchor strength


def _fit_em(
    X: np.ndarray,
    family: ModelFamily,
    method: IdentMethod,
    anchors: AnchorSpec | None,
    *,
    random_state: int = 0,
    max_iter: int = MAX_EM_ITERATIONS,
    tol: float = EM_TOLERANCE,
) -> RegimeModel:
    """Fit one restart of the given model family under the given method.

    ``anchors`` is used only by OACI-EM. ``family`` picks mixture vs HMM and
    Gaussian vs Student-t emissions.
    """
    n, d = X.shape
    family = _canonical_family(family)
    is_hmm = family in ("GHMM", "SHMM")
    is_student = family in ("SMM", "SHMM")
    # ---- Initialisation ---------------------------------------------------
    means, labels = _template_initial_means(X, random_state=random_state)
    if method == "oaci":
        means = _project_means_oaci(means)
    elif method == "constrained":
        means = _project_means_constrained(means)
    sigma2 = np.ones((K_REGIMES, d))
    for k in range(K_REGIMES):
        mask = labels == k
        if mask.sum() > 1:
            sigma2[k] = np.var(X[mask], axis=0)
    sigma2 = np.maximum(sigma2, VAR_FLOOR_HMM if is_hmm else VAR_FLOOR_MIXTURE)
    sigma2 = _clip_scales(sigma2, is_hmm)
    weights = np.bincount(labels, minlength=K_REGIMES).astype(float)
    weights = weights / weights.sum()
    if is_hmm:
        prior = np.array(HMM_DIRICHLET_PRIOR, dtype=float)
        trans = prior / prior.sum(axis=1, keepdims=True)
    else:
        trans = None
    prev_ll = -np.inf
    for it in range(max_iter):
        # ---- E-step --------------------------------------------------------
        if is_student:
            log_em = _log_t_diag(X, means, sigma2, STUDENT_T_DF)
            u = _u_t_latent(X, means, sigma2, STUDENT_T_DF)
        else:
            log_em = _log_gauss_diag(X, means, sigma2)
            u = None
        if is_hmm:
            log_pi = np.log(weights + 1e-16)
            log_A = np.log(trans + 1e-16)
            resp, xi_sum, ll = _hmm_forward_backward(log_em, log_pi, log_A)
        else:
            logw = np.log(weights + 1e-16)[None, :]
            log_post = log_em + logw
            ll_vec = logsumexp(log_post, axis=1)
            ll = float(ll_vec.sum())
            resp = np.exp(log_post - ll_vec[:, None])
        # ---- Anchor adjustment (OACI only) --------------------------------
        if method == "oaci" and anchors is not None:
            resp = resp.copy()
            for idx, k_star, hard in zip(anchors.indices, anchors.target_regime, anchors.hard):
                if idx < 0 or idx >= n:
                    continue
                if hard:
                    v = np.zeros(K_REGIMES)
                    v[k_star] = 1.0
                    resp[idx] = v
                else:
                    resp[idx] = _solve_soft_anchor(resp[idx], k_star, ANCHOR_SOFT_B)
        # ---- M-step --------------------------------------------------------
        if is_hmm:
            weights = resp[0] / resp[0].sum()
        else:
            weights = _m_step_mixture_weights(resp)
            if method == "oaci":
                weights = _redistribute_cap(weights, IDX_FRAGILE, MIXTURE_CAP_FRAGILE)
                weights = _redistribute_cap(weights, IDX_INFLATION, MIXTURE_CAP_INFLATION)
        means, sigma2 = _m_step_means_scales(X, resp, u, is_hmm, method)
        if method == "oaci":
            sigma2 = _common_shape_scales(sigma2)
            sigma2 = _clip_scales(sigma2, is_hmm)
        if is_hmm:
            prior = np.array(HMM_DIRICHLET_PRIOR, dtype=float)
            trans = xi_sum + (prior - 1.0)
            trans = np.maximum(trans, 1e-6)
            trans = trans / trans.sum(axis=1, keepdims=True)
        # Convergence
        if abs(ll - prev_ll) < tol * max(1.0, abs(prev_ll)):
            break
        prev_ll = ll
    return RegimeModel(
        family=family,
        method=method,
        weights=weights,
        means=means,
        sigma2=sigma2,
        transition=trans,
        log_likelihood=ll,
        is_hmm=is_hmm,
        is_student_t=is_student,
    )


# ---------------------------------------------------------------------------
# Hungarian matching: fit unconstrained, then reassign label indices.
# ---------------------------------------------------------------------------

def _hungarian_relabel(model: RegimeModel) -> RegimeModel:
    """Solve the agreement assignment (4) + (D.1) and reorder components."""
    K, d = model.means.shape
    # Inverse-root average diagonal scale across fitted components (D.1).
    avg_sigma2 = np.maximum(model.sigma2.mean(axis=0), 1e-12)
    w_j = 1.0 / np.sqrt(avg_sigma2)
    # Agreement score S[r, i] = b_{r,j} * w_j * s^mu_{r,j} * mu_{i,j} summed
    # over j (Equation 4).
    S = np.zeros((K, K))
    for r in range(K):
        signs = SIGN_TEMPLATE_MEAN[r]
        mul = HUNGARIAN_MULTIPLIERS[r]
        for i in range(K):
            S[r, i] = float(np.sum(mul * w_j * signs * model.means[i]))
    r_idx, i_idx = linear_sum_assignment(-S)
    reorder = np.empty(K, dtype=int)
    reorder[r_idx] = i_idx
    out = RegimeModel(
        family=model.family,
        method="hungarian",
        weights=model.weights[reorder],
        means=model.means[reorder],
        sigma2=model.sigma2[reorder],
        transition=None if model.transition is None else model.transition[reorder][:, reorder],
        log_likelihood=model.log_likelihood,
        is_hmm=model.is_hmm,
        is_student_t=model.is_student_t,
    )
    return out


# ---------------------------------------------------------------------------
# Public fit entry points.
# ---------------------------------------------------------------------------

_FAMILY_ALIASES = {
    "mixture_gaussian": "GMM", "mixture_student": "SMM",
    "hmm_gaussian": "GHMM", "hmm_student": "SHMM",
    "GMM": "GMM", "SMM": "SMM", "GHMM": "GHMM", "SHMM": "SHMM",
}


def _canonical_family(family: str) -> str:
    """Accept both short (``GMM``/``SMM``/``GHMM``/``SHMM``) and long
    (``mixture_gaussian`` etc.) family names and return the short form."""
    if family not in _FAMILY_ALIASES:
        raise ValueError(f"Unknown model family: {family!r}")
    return _FAMILY_ALIASES[family]


def fit_model(
    X: np.ndarray,
    family: ModelFamily,
    method: IdentMethod,
    anchors: AnchorSpec | None = None,
    *,
    n_restarts: int = 1,
    max_iter: int = MAX_EM_ITERATIONS,
) -> RegimeModel:
    """Fit the given model family under the given identification method.

    ``n_restarts`` runs are kept; the one with the highest log-likelihood is
    returned. Hungarian matching relabels the best unconstrained restart;
    OACI-EM and Constrained EM apply their respective anchor/projection
    machinery during estimation.
    """
    best: RegimeModel | None = None
    for r in range(n_restarts):
        if method == "hungarian":
            # Fit unconstrained EM (no projection, no caps, no anchors) then
            # reorder components via the Hungarian assignment (Section 3, D.1).
            model = _fit_em(X, family, "hungarian", anchors=None, random_state=r, max_iter=max_iter)
            model = _hungarian_relabel(model)
        else:
            model = _fit_em(X, family, method, anchors=anchors, random_state=r, max_iter=max_iter)
        if best is None or model.log_likelihood > best.log_likelihood:
            best = model
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Scoring an out-of-sample month.
# ---------------------------------------------------------------------------

def _template_tilt(x: np.ndarray) -> np.ndarray:
    """Alignment of ``x`` with each regime's mean template (Equation 3)."""
    align = np.zeros(K_REGIMES)
    for r in range(K_REGIMES):
        signs = SIGN_TEMPLATE_MEAN[r]
        active = signs != 0
        if active.any():
            align[r] = float(np.mean(signs[active] * x[active]))
    return align


def score_new_month(
    model: RegimeModel,
    X_hist: np.ndarray,
    x_new: np.ndarray,
    tilt: bool = True,
) -> np.ndarray:
    """Return the four regime scores for the out-of-sample month ``x_new``.

    For mixtures, returns mixture responsibilities adjusted by the OACI
    template-tilt (3) with ``beta = 0.4`` when ``tilt`` is true. For HMMs,
    filters the full history plus ``x_new`` and returns the last filtered
    probability vector, again optionally tilted.
    """
    X = np.vstack([X_hist, x_new[None, :]])
    resp = model.responsibilities(X)[-1]
    if tilt and model.method == "oaci":
        align = _template_tilt(x_new)
        logp = np.log(resp + 1e-16) + OACI_TEMPLATE_BETA * align
        logp -= logsumexp(logp)
        resp = np.exp(logp)
    return resp
