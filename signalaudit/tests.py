"""Single-signal tests (Newey-West t-stats, factor alphas) and multiple-testing corrections."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .load import FACTORS

NW_LAGS = 6
HLZ_T = 3.0


def nw_mean(x, lags: int = NW_LAGS) -> tuple[float, float, float]:
    """Mean, Newey-West (Bartlett kernel) standard error and t-stat of a return series."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    mu = x.mean()
    u = x - mu
    s = u @ u / n
    for lag in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag]) / n
    se = np.sqrt(s / n)
    return float(mu), float(se), float(mu / se)


def factor_alpha(y: pd.Series, factors: pd.DataFrame, lags: int = NW_LAGS) -> tuple[float, float, int]:
    """Alpha (per month) and its Newey-West t-stat from y on FF5 + momentum (overlapping months)."""
    df = pd.concat([y.rename("y"), factors[FACTORS]], axis=1, join="inner").dropna()
    if len(df) < 24:
        return np.nan, np.nan, len(df)
    res = sm.OLS(df["y"], sm.add_constant(df[FACTORS])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    return float(res.params["const"]), float(res.tvalues["const"]), len(df)


def signal_stats(panel: pd.DataFrame, labels: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Per-signal in-sample mean / NW t / alpha, plus OOS and post-publication means."""
    rows = {}
    for s in panel.columns:
        r, lab = panel[s], labels[s]
        is_r = r[lab == "IS"]
        mu, se, t = nw_mean(is_r)
        a, ta, na = factor_alpha(is_r, factors)
        post = r[lab == "POST"]
        oos = r[lab == "OOS"]
        rows[s] = {
            "is_months": len(is_r),
            "is_mean": mu,
            "is_se": se,
            "is_t": t,
            "is_sharpe_ann": is_r.mean() / is_r.std() * np.sqrt(12),
            "is_alpha": a,
            "is_alpha_t": ta,
            "is_alpha_months": na,
            "oos_months": len(oos),
            "oos_mean": oos.mean() if len(oos) else np.nan,
            "post_months": len(post),
            "post_mean": post.mean() if len(post) else np.nan,
            "post_t": nw_mean(post)[2] if len(post) > 12 else np.nan,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "signal"
    return out


def two_sided_p(t) -> np.ndarray:
    return 2 * stats.norm.sf(np.abs(np.asarray(t, dtype=float)))


def benjamini_yekutieli(pvals, alpha: float = 0.05) -> np.ndarray:
    """BY (2001) step-up FDR control, valid under arbitrary dependence."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    thresh = alpha * np.arange(1, m + 1) / (m * c_m)
    below = np.nonzero(p[order] <= thresh)[0]
    reject = np.zeros(m, dtype=bool)
    if below.size:
        reject[order[: below.max() + 1]] = True
    return reject


def holm(pvals, alpha: float = 0.05) -> np.ndarray:
    return multipletests(pvals, alpha=alpha, method="holm")[0]


def discoveries(t: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Which signals each rule 'discovers'. Signals are signed so a discovery needs t > 0."""
    p = two_sided_p(t.values)
    pos = t.values > 0
    return pd.DataFrame(
        {
            "naive_1.96": t.values > stats.norm.ppf(1 - alpha / 2),
            "hlz_3.0": t.values > HLZ_T,
            "holm_5pct": holm(p, alpha) & pos,
            "by_5pct": benjamini_yekutieli(p, alpha) & pos,
        },
        index=t.index,
    )


def multiple_testing_summary(st: pd.DataFrame, min_post_months: int = 60) -> pd.DataFrame:
    """Discoveries per rule and the share of them with a positive post-publication mean
    (among discoveries with at least `min_post_months` of post-publication data)."""
    disc = discoveries(st["is_t"])
    has_post = st["post_months"] >= min_post_months
    rows = []
    for rule in disc.columns:
        d = disc[rule]
        sub = st[d & has_post]
        rows.append(
            {
                "rule": rule,
                "discovered": int(d.sum()),
                "with_post_data": len(sub),
                "share_post_positive": float((sub["post_mean"] > 0).mean()) if len(sub) else np.nan,
                "mean_is_return": float(st.loc[d, "is_mean"].mean()),
                "mean_post_return": float(sub["post_mean"].mean()) if len(sub) else np.nan,
            }
        )
    not_disc = ~disc["by_5pct"] & has_post
    rows.append(
        {
            "rule": "not_by_5pct",
            "discovered": int((~disc["by_5pct"]).sum()),
            "with_post_data": int(not_disc.sum()),
            "share_post_positive": float((st.loc[not_disc, "post_mean"] > 0).mean()),
            "mean_is_return": float(st.loc[~disc["by_5pct"], "is_mean"].mean()),
            "mean_post_return": float(st.loc[not_disc, "post_mean"].mean()),
        }
    )
    return pd.DataFrame(rows).set_index("rule")
