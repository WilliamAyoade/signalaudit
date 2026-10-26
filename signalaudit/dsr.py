"""Probabilistic and deflated Sharpe ratios (Bailey & Lopez de Prado 2012, 2014).

All Sharpe ratios here are per-period (not annualized); kurtosis is raw (normal = 3).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def psr(sr: float, sr_benchmark: float, n_obs: int, skew: float, kurt: float) -> float:
    """Probability that the true Sharpe exceeds sr_benchmark given the estimate sr."""
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n_obs - 1) / denom))


def expected_max_sr(var_sr: float, n_trials: int) -> float:
    """Expected maximum Sharpe among n_trials independent trials with true Sharpe 0."""
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def dsr(sr: float, var_sr: float, n_trials: int, n_obs: int, skew: float, kurt: float) -> float:
    return psr(sr, expected_max_sr(var_sr, n_trials), n_obs, skew, kurt)


def sr_moments(returns) -> tuple[float, int, float, float]:
    """Per-period Sharpe, number of observations, skewness and raw kurtosis of a return series."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    return (
        float(r.mean() / r.std(ddof=1)),
        len(r),
        float(stats.skew(r)),
        float(stats.kurtosis(r, fisher=False)),
    )
