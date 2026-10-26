"""Empirical Bayes (normal-normal) shrinkage of in-sample mean returns.

Model: observed mean m_i ~ N(mu_i, s_i^2), true mean mu_i ~ N(m0, tau^2).
Posterior mean: m0 + tau^2 / (tau^2 + s_i^2) * (m_i - m0).
m0 and tau^2 are estimated from the cross-section by maximum likelihood (marginal m_i ~ N(m0, tau^2 + s_i^2)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize


def estimate_prior(means, ses) -> tuple[float, float]:
    m = np.asarray(means, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2

    def neg_ll(log_tau2: float) -> float:
        tot = np.exp(log_tau2) + v
        w = 1 / tot
        m0 = np.sum(w * m) / np.sum(w)
        return 0.5 * np.sum(np.log(tot) + (m - m0) ** 2 / tot)

    tau2_mom = max(np.var(m) - v.mean(), 1e-12)
    res = optimize.minimize_scalar(
        neg_ll, bounds=(np.log(tau2_mom) - 10, np.log(tau2_mom) + 10), method="bounded"
    )
    tau2 = float(np.exp(res.x))
    w = 1 / (tau2 + v)
    return float(np.sum(w * m) / np.sum(w)), tau2


def eb_shrink(means, ses, prior_mean: float | None = None, prior_var: float | None = None):
    """Return (shrunk means, prior mean, prior variance). Pass prior_var to override the estimate."""
    m = np.asarray(means, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    if prior_mean is None or prior_var is None:
        m0_hat, tau2_hat = estimate_prior(m, np.sqrt(v))
        prior_mean = m0_hat if prior_mean is None else prior_mean
        prior_var = tau2_hat if prior_var is None else prior_var
    if np.isinf(prior_var):
        return m.copy(), prior_mean, prior_var
    b = prior_var / (prior_var + v)
    shrunk = prior_mean + b * (m - prior_mean)
    if isinstance(means, pd.Series):
        shrunk = pd.Series(shrunk, index=means.index)
    return shrunk, prior_mean, prior_var


def forecast_eval(forecast: pd.Series, outcome: pd.Series) -> dict:
    """Cross-sectional regression outcome = a + b * forecast, plus the forecast's mean squared error."""
    df = pd.concat([forecast.rename("f"), outcome.rename("y")], axis=1).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df["f"])).fit()
    return {
        "n": len(df),
        "slope": float(res.params["f"]),
        "slope_se": float(res.bse["f"]),
        "intercept": float(res.params["const"]),
        "r2": float(res.rsquared),
        "mse": float(np.mean((df["y"] - df["f"]) ** 2)),
    }
