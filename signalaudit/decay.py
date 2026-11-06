"""McLean-Pontiff (2016) style decay regression.

R_it = a_i + b_OOS * OOS_it + b_Post * Post_it + e_it, signal fixed effects, SEs clustered by month.
Fixed effects are removed by within-signal demeaning (Frisch-Waugh-Lovell); the cluster-robust
covariance uses the small-sample factor G/(G-1) * (N-1)/(N-K) with K counting the fixed effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def decay_regression(long: pd.DataFrame, columns: list[str] | None = None) -> dict:
    """`long` has columns month, signal, ret, period (IS / OOS / POST / PRE). PRE rows are dropped.

    `columns` are the regressors. The default is ["OOS", "Post"], built from `period`.
    Pass a list to replace the post-publication dummy (event-time buckets, interactions).
    OOS and Post are always rebuilt from `period` when requested. Any other name must
    already be a column of `long`. With the default columns the returned keys are unchanged.
    """
    df = long[long["period"].isin(["IS", "OOS", "POST"])].copy()
    requested = ["OOS", "Post"] if columns is None else list(columns)
    if "OOS" in requested:
        df["OOS"] = (df["period"] == "OOS").astype(float)
    if "Post" in requested:
        df["Post"] = (df["period"] == "POST").astype(float)
    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise KeyError(f"decay_regression missing columns: {missing}")

    cols = ["ret", *requested]
    demeaned = df[cols] - df.groupby("signal")[cols].transform("mean")
    y = demeaned["ret"].to_numpy()
    X = demeaned[requested].to_numpy()

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta

    scores = pd.DataFrame(X * resid[:, None]).groupby(df["month"].to_numpy()).sum().to_numpy()
    meat = scores.T @ scores
    n, g = len(y), scores.shape[0]
    k = X.shape[1] + df["signal"].nunique()
    corr = g / (g - 1) * (n - 1) / (n - k)
    cov = corr * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))

    is_means = df[df["period"] == "IS"].groupby("signal")["ret"].mean()
    is_mean = float(is_means.mean())
    out = {
        "n_obs": int(n),
        "n_signals": int(df["signal"].nunique()),
        "n_months": int(g),
        "is_mean": is_mean,
    }
    if requested == ["OOS", "Post"]:
        out.update(
            {
                "beta_oos": float(beta[0]),
                "t_oos": float(beta[0] / se[0]),
                "beta_post": float(beta[1]),
                "t_post": float(beta[1] / se[1]),
                "decay_oos_pct": float(-beta[0] / is_mean * 100),
                "decay_post_pct": float(-beta[1] / is_mean * 100),
            }
        )
    if columns is not None:
        out["columns"] = requested
        out["beta"] = {c: float(b) for c, b in zip(requested, beta)}
        out["se"] = {c: float(s) for c, s in zip(requested, se)}
        out["t"] = {c: float(b / s) for c, b, s in zip(requested, beta, se)}
        out["cov"] = cov
    return out
