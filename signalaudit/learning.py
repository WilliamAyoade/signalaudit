"""How fast published return signals decay, and what is knowable on publication day.

Event-time retention and the half-life use the same fixed-effects regression as
`decay.decay_regression`. Trait regressions ask which kinds of signals keep their
returns. The publication-day model predicts the post-publication mean from
information that exists when the paper comes out.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests

from .decay import decay_regression
from .load import DATA, month_ordinal
from .shrink import eb_shrink, estimate_prior, forecast_eval
from .tests import nw_mean

# Google Scholar counts in SignalDoc are dated September 2025.
CITE_ASOF_YEAR = 2025 + 9 / 12

FINANCE_JOURNALS = {
    "JF": "Journal of Finance",
    "JFE": "Journal of Financial Economics",
    "RFS": "Review of Financial Studies",
    "JFQA": "Journal of Financial and Quantitative Analysis",
    "ROF": "Review of Finance",
    "MS": "Management Science",
    "JFM": "Journal of Financial Markets",
    "FAJ": "Financial Analysts Journal",
    "JFR": "Journal of Financial Research",
    "JOIM": "Journal of Investment Management",
    "JEmpFin": "Journal of Empirical Finance",
}
ACCOUNTING_JOURNALS = {
    "AR": "The Accounting Review",
    "JAE": "Journal of Accounting and Economics",
    "JAR": "Journal of Accounting Research",
    "RAS": "Review of Accounting Studies",
    "CAR": "Contemporary Accounting Research",
    "BAR": "British Accounting Review",
    "JBFA": "Journal of Business Finance & Accounting",
    "RFQA": "Review of Quantitative Finance and Accounting",
}
OTHER_JOURNALS = {
    "JPE": "Journal of Political Economy",
    "QJE": "Quarterly Journal of Economics",
    "RED": "Review of Economic Dynamics",
    "Book": "Book",
    "WP": "Working paper",
    "Other": "Other",
}

# Other / Options / 13F / Event are pooled. Names are the regression levels.
DATA_TYPE_MAP = {
    "Accounting": "accounting",
    "Price": "price",
    "Analyst": "analyst",
    "Trading": "trading",
}

# One regression per trait. The reference level is the omitted category.
TRAIT_SPECS = (
    {"name": "journal", "column": "journal_group", "ref": "finance", "levels": ("accounting", "other")},
    {"name": "cost", "column": "cost_group", "ref": "low", "levels": ("high",)},
    {"name": "data", "column": "data_type", "ref": "accounting", "levels": ("price", "analyst", "trading", "other")},
    {"name": "form", "column": "form", "ref": "continuous", "levels": ("discrete",)},
    {"name": "era", "column": "era", "ref": "pre-2000", "levels": ("2000-2009", "2010+")},
)
JOINT_TRAITS = ("journal", "cost", "data", "era")

# name, first month after the publication year (1 = January), last month, midpoint in years.
# 10+ is open; its midpoint is the mean elapsed time of the rows in the bucket.
BUCKETS = (
    ("0-1", 1, 12, 0.5),
    ("1-2", 13, 24, 1.5),
    ("2-3", 25, 36, 2.5),
    ("3-5", 37, 60, 4.0),
    ("5-10", 61, 120, 7.5),
    ("10+", 121, None, None),
)

FEATURE_COLS = [
    "is_mean",
    "is_t",
    "is_years",
    "pub_year",
    "journal_accounting",
    "journal_other",
    "data_price",
    "data_analyst",
    "data_trading",
    "data_other",
    "monthly",
    "equal_weight",
    "no_filter",
    "form_discrete",
]

Z95 = float(stats.norm.ppf(0.975))
BLOCK = 12
ERA_MIN_SIGNALS = 20


def bucket_column(name: str) -> str:
    return "Post_" + name.replace("-", "_").replace("+", "plus")


def event_columns() -> list[str]:
    return ["OOS", *[bucket_column(name) for name, *_ in BUCKETS]]


def interaction_column(trait: str, level: str) -> str:
    safe = str(level).replace("+", "plus").replace("-", "_")
    return f"Post_x_{trait}_{safe}"


def journal_group(code: str) -> str:
    if code in FINANCE_JOURNALS:
        return "finance"
    if code in ACCOUNTING_JOURNALS:
        return "accounting"
    return "other"


def journal_name(code: str) -> str:
    return (
        FINANCE_JOURNALS.get(code)
        or ACCOUNTING_JOURNALS.get(code)
        or OTHER_JOURNALS.get(code)
        or str(code)
    )


def era_label(year: int) -> str:
    if year < 2000:
        return "pre-2000"
    if year <= 2009:
        return "2000-2009"
    return "2010+"


def traits(data_dir: Path = DATA, signals: pd.Index | None = None) -> pd.DataFrame:
    """One row per predictor kept in the audit, with the traits used below.

    High cost, as the original paper built the portfolio: monthly rebalance and
    equal weight and no price or exchange filter. Anything else is low cost.
    """
    raw = pd.read_csv(data_dir / "SignalDoc.csv")
    raw = raw[raw["Cat.Signal"] == "Predictor"].set_index("Acronym")
    raw.index.name = "signal"
    if signals is not None:
        raw = raw.loc[signals]

    journal = raw["Journal"].astype(str)
    period = pd.to_numeric(raw["Portfolio Period"], errors="coerce")
    weight = raw["Stock Weight"].astype(str)
    filt = raw["Filter"]
    cites = pd.to_numeric(raw["GScholarCites202509"], errors="coerce").fillna(0.0)
    pub = pd.to_numeric(raw["Year"], errors="coerce").astype(int)
    # Years from the January after publication through September 2025.
    years = np.maximum(CITE_ASOF_YEAR - (pub.to_numpy() + 1), 1 / 12)

    monthly = period.eq(1.0)
    equal_weight = weight.eq("EW")
    no_filter = filt.isna() | (filt.fillna("").astype(str).str.strip() == "")
    high_cost = monthly & equal_weight & no_filter
    data_raw = raw["Cat.Data"].astype(str)
    out = pd.DataFrame(
        {
            "journal": journal,
            "journal_name": journal.map(journal_name),
            "journal_group": journal.map(journal_group),
            "data_type_raw": data_raw,
            "data_type": data_raw.map(lambda v: DATA_TYPE_MAP.get(v, "other")),
            "form": raw["Cat.Form"].astype(str).str.lower(),
            "pub_year": pub,
            "era": pub.map(era_label),
            "portfolio_period": period,
            "stock_weight": weight,
            "monthly": monthly.to_numpy(),
            "equal_weight": equal_weight.to_numpy(),
            "no_filter": no_filter.to_numpy(),
            "high_cost": high_cost.to_numpy(),
            "cost_group": np.where(high_cost, "high", "low"),
            "citations": cites.to_numpy(),
            "years_since_pub": years,
            "log_cites_per_year": np.log1p(cites.to_numpy() / years),
        },
        index=raw.index,
    )
    out.index.name = "signal"
    return out


def journal_mapping(tr: pd.DataFrame) -> pd.DataFrame:
    counts = tr.groupby(["journal", "journal_group", "journal_name"]).size().rename("n")
    out = counts.reset_index().sort_values(["journal_group", "n", "journal"], ascending=[True, False, True])
    return out.reset_index(drop=True)


def signal_strength(panel: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """In-sample Newey-West moments and the post-publication mean. No factor alphas."""
    rows = {}
    for signal in panel.columns:
        ret, lab = panel[signal], labels[signal]
        is_ret = ret[lab == "IS"]
        mu, se, tstat = nw_mean(is_ret)
        post = ret[lab == "POST"]
        rows[signal] = {
            "is_months": int(len(is_ret)),
            "is_mean": mu,
            "is_se": se,
            "is_t": tstat,
            "post_months": int(len(post)),
            "post_mean": float(post.mean()) if len(post) else np.nan,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "signal"
    return out


def shrink_baseline(strength: pd.DataFrame, min_post: int = 60) -> dict:
    """Full-sample empirical-Bayes forecast, the same comparison as M4."""
    shrunk, prior_mean, prior_var = eb_shrink(strength["is_mean"], strength["is_se"])
    has = strength["post_months"] >= min_post
    post = strength.loc[has, "post_mean"]
    raw = forecast_eval(strength.loc[has, "is_mean"], post)
    shr = forecast_eval(shrunk[has], post)
    return {
        "prior_mean": prior_mean,
        "prior_sd": float(np.sqrt(prior_var)),
        "raw": raw,
        "shrunk": shr,
    }


def add_event_dummies(long: pd.DataFrame, doc: pd.DataFrame) -> pd.DataFrame:
    """Years-since-publication buckets on POST rows. Month 1 is the January after publication."""
    df = long.copy()
    pub = df["signal"].map(doc["pub_year"]).to_numpy()
    month = df["month"]
    m_ord = month_ordinal(month.dt.year.to_numpy(), month.dt.month.to_numpy())
    months_after = m_ord - month_ordinal(pub, np.full(len(df), 12))
    df["months_after_pub"] = months_after
    df["years_after_pub"] = months_after / 12.0
    post = df["period"].to_numpy() == "POST"
    for name, first, last, _mid in BUCKETS:
        if last is None:
            mask = post & (months_after >= first)
        else:
            mask = post & (months_after >= first) & (months_after <= last)
        df[bucket_column(name)] = mask.astype(float)
    return df


def _retention(effect: float, se: float, is_mean: float) -> dict:
    if not np.isfinite(is_mean) or is_mean == 0 or not np.isfinite(se):
        return {"retention": np.nan, "retention_se": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    retention = 1.0 + effect / is_mean
    retention_se = se / abs(is_mean)
    return {
        "retention": float(retention),
        "retention_se": float(retention_se),
        "ci_low": float(retention - Z95 * retention_se),
        "ci_high": float(retention + Z95 * retention_se),
    }


def event_time_table(long: pd.DataFrame, doc: pd.DataFrame | None = None) -> dict:
    """Retention by years since publication, with a delta-method 95% interval.

    `long` may already carry the bucket columns. Otherwise pass `doc`.
    """
    df = long if bucket_column("0-1") in long.columns else add_event_dummies(long, doc)
    df = _ensure_period_dummies(df)
    columns = _active_columns(df, event_columns())
    fit = decay_regression(df, columns=columns)
    used = df["period"].isin(["IS", "OOS", "POST"])
    buckets = []
    for name, _first, _last, midpoint in BUCKETS:
        col = bucket_column(name)
        if col not in fit["beta"]:
            continue
        rows = df.loc[used & (df[col] == 1)]
        if midpoint is None:
            midpoint = float(rows["years_after_pub"].mean()) if len(rows) else np.nan
        rec = {
            "name": name,
            "column": col,
            "midpoint": float(midpoint),
            "n_signals": int(rows["signal"].nunique()),
            "n_obs": int(len(rows)),
            "beta": fit["beta"][col],
            "se": fit["se"][col],
            "t": fit["t"][col],
        }
        rec.update(_retention(fit["beta"][col], fit["se"][col], fit["is_mean"]))
        buckets.append(rec)
    return {
        "buckets": buckets,
        "is_mean": fit["is_mean"],
        "n_obs": fit["n_obs"],
        "n_signals": fit["n_signals"],
        "n_months": fit["n_months"],
        "beta_oos": fit["beta"].get("OOS", np.nan),
        "t_oos": fit["t"].get("OOS", np.nan),
    }


def _retention_curve(t, r_inf, h):
    return r_inf + (1.0 - r_inf) * np.exp(-np.log(2) * np.asarray(t, float) / h)


def fit_half_life(buckets: list[dict], min_signals: int = 0) -> dict:
    """Weighted NLS of retention(t) = r_inf + (1 - r_inf) exp(-ln2 * t / h)."""
    rows = [
        b
        for b in buckets
        if b["n_signals"] >= min_signals and np.isfinite(b["retention"]) and np.isfinite(b["retention_se"])
    ]
    out = {"h": np.nan, "r_inf": np.nan, "n_buckets": len(rows), "buckets_used": [b["name"] for b in rows]}
    if len(rows) < 3:
        return out
    t = np.array([b["midpoint"] for b in rows], float)
    y = np.array([b["retention"] for b in rows], float)
    se = np.maximum(np.array([b["retention_se"] for b in rows], float), 1e-8)
    starts = ((0.5, 5.0), (0.4, 3.0), (0.2, 8.0), (0.6, 1.5))
    best = None
    best_sse = np.inf
    for p0 in starts:
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                popt, _ = optimize.curve_fit(
                    _retention_curve,
                    t,
                    y,
                    p0=p0,
                    bounds=([0.0, 0.1], [1.0, 30.0]),
                    sigma=se,
                    absolute_sigma=False,
                    maxfev=20000,
                )
        except (RuntimeError, ValueError):
            continue
        resid = y - _retention_curve(t, *popt)
        sse = float(np.sum((resid / se) ** 2))
        if sse < best_sse:
            best_sse = sse
            best = popt
    if best is None:
        return out
    out["r_inf"] = float(best[0])
    out["h"] = float(best[1])
    return out


def _design(df: pd.DataFrame, columns: list[str]) -> dict:
    """Arrays for the fixed-effects estimator, aligned with `decay_regression`."""
    sub = df[df["period"].isin(["IS", "OOS", "POST"])].copy()
    if "OOS" in columns:
        sub["OOS"] = (sub["period"] == "OOS").astype(float)
    signal, _ = pd.factorize(sub["signal"].to_numpy(), sort=False)
    month, _ = pd.factorize(sub["month"].to_numpy(), sort=True)
    order = np.argsort(month, kind="mergesort")
    splits = np.flatnonzero(np.diff(month[order])) + 1
    groups = np.split(order, splits)
    return {
        "y": sub["ret"].to_numpy(float),
        "X": sub[columns].to_numpy(float),
        "signal": signal.astype(np.int32),
        "month": month.astype(np.int32),
        "is_row": (sub["period"].to_numpy() == "IS"),
        "years": sub["years_after_pub"].to_numpy(float) if "years_after_pub" in sub.columns else None,
        "groups": groups,
        "columns": list(columns),
    }


def _demean(values: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    if values.ndim == 1:
        sums = np.bincount(codes, weights=values, minlength=n_groups)
        means = np.divide(sums, counts, out=np.zeros(n_groups), where=counts > 0)
        return values - means[codes]
    out = np.empty_like(values, dtype=float)
    for j in range(values.shape[1]):
        sums = np.bincount(codes, weights=values[:, j], minlength=n_groups)
        means = np.divide(sums, counts, out=np.zeros(n_groups), where=counts > 0)
        out[:, j] = values[:, j] - means[codes]
    return out


def _fit_core(y, X, signal, cluster, is_row) -> dict | None:
    n_sig_span = int(signal.max()) + 1
    y_d = _demean(y, signal, n_sig_span)
    X_d = _demean(X, signal, n_sig_span)
    present = np.bincount(signal, minlength=n_sig_span) > 0
    n_signals = int(present.sum())
    n, k = len(y), X.shape[1]
    if n <= k + n_signals + 1:
        return None
    xtx = X_d.T @ X_d
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return None
    beta = xtx_inv @ (X_d.T @ y_d)
    resid = y_d - X_d @ beta
    _, cluster_codes = np.unique(cluster, return_inverse=True)
    g = int(cluster_codes.max()) + 1
    scores = np.zeros((g, k))
    weighted = X_d * resid[:, None]
    for j in range(k):
        scores[:, j] = np.bincount(cluster_codes, weights=weighted[:, j], minlength=g)
    meat = scores.T @ scores
    corr = g / (g - 1) * (n - 1) / (n - (k + n_signals))
    cov = corr * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    is_sum = np.bincount(signal[is_row], weights=y[is_row], minlength=n_sig_span)
    is_cnt = np.bincount(signal[is_row], minlength=n_sig_span).astype(float)
    has = is_cnt > 0
    if not has.any():
        return None
    is_mean = float(np.mean(is_sum[has] / is_cnt[has]))
    return {"beta": beta, "se": se, "is_mean": is_mean, "cov": cov}


def fit_decay_numpy(df: pd.DataFrame, columns: list[str]) -> dict:
    """Same estimator as `decay_regression`, on arrays. Used by the bootstrap."""
    design = _design(df, columns)
    fit = _fit_core(design["y"], design["X"], design["signal"], design["month"], design["is_row"])
    if fit is None:
        raise np.linalg.LinAlgError("numpy decay fit failed")
    beta = {c: float(b) for c, b in zip(columns, fit["beta"])}
    se = {c: float(s) for c, s in zip(columns, fit["se"])}
    tstat = {c: float(beta[c] / se[c]) for c in columns}
    return {"beta": beta, "se": se, "t": tstat, "is_mean": fit["is_mean"], "columns": list(columns)}


def bootstrap_half_life(
    df: pd.DataFrame,
    buckets: list[dict],
    n_boot: int = 1000,
    seed: int = 0,
    block: int = BLOCK,
) -> dict:
    """Block bootstrap of the half-life. Months are drawn in blocks of 12, with replacement.

    Each draw refits the event-time regression and the weighted half-life curve.
    The 10+ midpoint is recomputed on the draw; closed buckets keep their midpoints.
    """
    columns = event_columns()
    design = _design(df, columns)
    # The reported point estimate comes from decay_regression. The bootstrap must
    # be the same estimator, so check the array fit before drawing.
    check = fit_decay_numpy(df, columns)
    ref = decay_regression(df, columns=columns)
    for col in columns:
        if abs(check["beta"][col] - ref["beta"][col]) > 1e-6 * (1 + abs(ref["beta"][col])):
            raise RuntimeError(f"bootstrap engine disagrees on {col}")

    groups = design["groups"]
    n_months = len(groups)
    block_ids = [np.arange(i, min(i + block, n_months)) for i in range(0, n_months, block)]
    block_rows = [np.concatenate([groups[i] for i in ids]) for ids in block_ids]
    col_of = {c: i for i, c in enumerate(columns)}
    fixed_mid = {b["column"]: b["midpoint"] for b in buckets if b["name"] != "10+"}
    ten = bucket_column("10+")
    rng = np.random.default_rng(seed)
    h_draws = []
    r_draws = []
    for i in range(n_boot):
        if n_boot >= 100 and i % 200 == 0:
            print(f"  bootstrap {i}/{n_boot}, kept {len(h_draws)}", flush=True)
        chosen = rng.integers(0, len(block_rows), size=len(block_rows))
        pieces = []
        clusters = []
        for draw_i, b in enumerate(chosen):
            rows = block_rows[b]
            pieces.append(rows)
            clusters.append(design["month"][rows] + draw_i * (n_months + 1))
        idx = np.concatenate(pieces)
        cluster = np.concatenate(clusters)
        fit = _fit_core(
            design["y"][idx],
            design["X"][idx],
            design["signal"][idx],
            cluster,
            design["is_row"][idx],
        )
        if fit is None or not np.isfinite(fit["is_mean"]) or fit["is_mean"] == 0:
            continue
        boot_buckets = []
        x_rows = design["X"][idx]
        years = None if design["years"] is None else design["years"][idx]
        for bucket in buckets:
            j = col_of[bucket["column"]]
            beta = float(fit["beta"][j])
            se = float(fit["se"][j])
            if not np.isfinite(se) or se <= 0:
                continue
            rec = {
                "name": bucket["name"],
                "column": bucket["column"],
                "n_signals": ERA_MIN_SIGNALS,
                "retention_se": se / abs(fit["is_mean"]),
                "retention": 1.0 + beta / fit["is_mean"],
            }
            if bucket["column"] == ten:
                sel = x_rows[:, j] > 0.5
                if years is None or not sel.any():
                    continue
                rec["midpoint"] = float(years[sel].mean())
            else:
                rec["midpoint"] = fixed_mid[bucket["column"]]
            boot_buckets.append(rec)
        fitted = fit_half_life(boot_buckets, min_signals=0)
        if np.isfinite(fitted["h"]) and np.isfinite(fitted["r_inf"]):
            h_draws.append(fitted["h"])
            r_draws.append(fitted["r_inf"])
    h_arr = np.asarray(h_draws, float)
    r_arr = np.asarray(r_draws, float)
    def _ci(arr):
        if len(arr) < 50:
            return [np.nan, np.nan]
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return [float(lo), float(hi)]

    return {
        "n_boot": n_boot,
        "n_boot_ok": int(len(h_arr)),
        "block": block,
        "seed": seed,
        "h_ci": _ci(h_arr),
        "r_inf_ci": _ci(r_arr),
        "h_draws": h_arr,
        "r_inf_draws": r_arr,
    }


def era_half_lives(df: pd.DataFrame, tr: pd.DataFrame) -> dict:
    """The same curve, fit inside each publication era. Buckets with < 20 signals are left out."""
    out = {}
    for era, signals in tr.groupby("era").groups.items():
        sub = df[df["signal"].isin(signals)]
        table = event_time_table(sub)
        fitted = fit_half_life(table["buckets"], min_signals=ERA_MIN_SIGNALS)
        fitted["n_signals"] = int(len(signals))
        fitted["bucket_n"] = {b["name"]: b["n_signals"] for b in table["buckets"]}
        out[str(era)] = fitted
    return out


EARLY_MONTHS = 60  # "early" = the first five years after publication


def era_speed_columns(df: pd.DataFrame, tr: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Two eras (published before 2000 / 2000 on) x two windows (first 5 years / later).

    One regression with signal fixed effects: OOS per era, then POST x window x era dummies.
    Retention for (era, window) = 1 + beta / that era's average in-sample mean.
    """
    out = df.copy()
    pub = out["signal"].map(tr["pub_year"]).to_numpy()
    era2 = np.where(pub < 2000, "pre2000", "post2000")
    post = out["period"].to_numpy() == "POST"
    oos = out["period"].to_numpy() == "OOS"
    early = out["months_after_pub"].to_numpy() <= EARLY_MONTHS
    cols = []
    for era in ("pre2000", "post2000"):
        e = era2 == era
        out[f"OOS_{era}"] = (oos & e).astype(float); cols.append(f"OOS_{era}")
        out[f"early_{era}"] = (post & early & e).astype(float); cols.append(f"early_{era}")
        out[f"late_{era}"] = (post & ~early & e).astype(float); cols.append(f"late_{era}")
    out["era2"] = era2
    counts = {era: int(out.loc[out["era2"] == era, "signal"].nunique()) for era in ("pre2000", "post2000")}
    return out, cols, counts


def _era_is_means(y, signal, is_row, era_codes) -> dict:
    n_sig = int(signal.max()) + 1
    s = np.bincount(signal[is_row], weights=y[is_row], minlength=n_sig)
    c = np.bincount(signal[is_row], minlength=n_sig).astype(float)
    sig_era = np.full(n_sig, -1)
    sig_era[signal] = era_codes
    out = {}
    for code, name in ((0, "pre2000"), (1, "post2000")):
        has = (c > 0) & (sig_era == code)
        out[name] = float(np.mean(s[has] / c[has])) if has.any() else np.nan
    return out


def _era_speed_stats(beta: dict, is_means: dict) -> dict:
    st = {}
    for era in ("pre2000", "post2000"):
        for w in ("early", "late"):
            st[f"{w}_{era}"] = 1.0 + beta[f"{w}_{era}"] / is_means[era]
    st["early_diff"] = st["early_post2000"] - st["early_pre2000"]
    st["late_diff"] = st["late_post2000"] - st["late_pre2000"]
    # Speed: how much of each era's long-run (late) drop is already done in the first five years.
    for era in ("pre2000", "post2000"):
        late_drop = 1.0 - st[f"late_{era}"]
        st[f"share_early_{era}"] = (1.0 - st[f"early_{era}"]) / late_drop if abs(late_drop) > 1e-9 else np.nan
    return st


def era_speed(df: pd.DataFrame, tr: pd.DataFrame, n_boot: int = 1000, seed: int = 0, block: int = BLOCK) -> dict:
    """Do markets learn faster now? Retention in the first five years after publication and later,
    for papers published before 2000 vs from 2000 on, with month-block bootstrap CIs."""
    data, cols, counts = era_speed_columns(df, tr)
    design = _design(data, cols)
    sub = data[data["period"].isin(["IS", "OOS", "POST"])]
    era_codes_rows = (sub["era2"].to_numpy() == "post2000").astype(int)
    fit = _fit_core(design["y"], design["X"], design["signal"], design["month"], design["is_row"])
    beta = {c: float(b) for c, b in zip(cols, fit["beta"])}
    se = {c: float(v) for c, v in zip(cols, fit["se"])}
    is_means = _era_is_means(design["y"], design["signal"], design["is_row"], era_codes_rows)
    point = _era_speed_stats(beta, is_means)
    # Interaction test for "early retention differs by era": t-stat of the difference in returns
    # is not the retention difference (eras have their own in-sample means), so the bootstrap CI is the test.
    groups = design["groups"]
    n_months = len(groups)
    block_rows = [np.concatenate([groups[i] for i in range(j, min(j + block, n_months))]) for j in range(0, n_months, block)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(block_rows), size=len(block_rows))
        idx = np.concatenate([block_rows[b] for b in chosen])
        cluster = np.concatenate([design["month"][block_rows[b]] + k * (n_months + 1) for k, b in enumerate(chosen)])
        Xd = design["X"][idx]
        # A draw can miss every month of a nuisance column (e.g. a short OOS window); drop it for that draw.
        live = [j for j, c in enumerate(cols) if Xd[:, j].any()]
        if not all(cols.index(c) in live for c in cols if not c.startswith("OOS_")):
            continue
        f = _fit_core(design["y"][idx], Xd[:, live], design["signal"][idx], cluster, design["is_row"][idx])
        if f is None:
            continue
        ism = _era_is_means(design["y"][idx], design["signal"][idx], design["is_row"][idx], era_codes_rows[idx])
        if not all(np.isfinite(v) and v != 0 for v in ism.values()):
            continue
        draws.append(_era_speed_stats({cols[j]: float(bv) for j, bv in zip(live, f["beta"])}, ism))
    dr = pd.DataFrame(draws)
    ci = {k: [float(dr[k].quantile(0.025)), float(dr[k].quantile(0.975))] for k in point} if len(dr) >= 50 else {}
    p_early = float(2 * min((dr["early_diff"] >= 0).mean(), (dr["early_diff"] <= 0).mean())) if len(dr) else np.nan
    p_late = float(2 * min((dr["late_diff"] >= 0).mean(), (dr["late_diff"] <= 0).mean())) if len(dr) else np.nan
    return {
        "point": point,
        "ci": ci,
        "p_early_diff": p_early,
        "p_late_diff": p_late,
        "n_boot": n_boot,
        "n_boot_ok": int(len(dr)),
        "block": block,
        "n_signals": counts,
        "is_means": is_means,
        "beta": beta,
        "se": se,
        "early_months": EARLY_MONTHS,
        "draws": dr,
    }


def _ensure_period_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """OOS and Post are rebuilt by the regression; create them here so callers can inspect them."""
    if "OOS" not in df.columns or "Post" not in df.columns:
        df = df.copy()
    if "OOS" not in df.columns:
        df["OOS"] = (df["period"] == "OOS").astype(float)
    if "Post" not in df.columns:
        df["Post"] = (df["period"] == "POST").astype(float)
    return df


def _active_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    used = df["period"].isin(["IS", "OOS", "POST"])
    keep = []
    for col in columns:
        if col not in df.columns:
            continue
        if df.loc[used, col].std(ddof=0) > 0:
            keep.append(col)
    return keep


def _in_span(df: pd.DataFrame, column: str, others: list[str], tol: float = 1e-8) -> bool:
    used = df["period"].isin(["IS", "OOS", "POST"])
    y = df.loc[used, column].to_numpy(float)
    norm = np.linalg.norm(y)
    if norm == 0 or not others:
        return norm == 0
    x = df.loc[used, others].to_numpy(float)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    return float(np.linalg.norm(resid)) <= tol * norm


def _add_interactions(df: pd.DataFrame, tr: pd.DataFrame, specs) -> list[str]:
    """Attach Post x level columns. Levels with no signals are skipped. Returns the new names."""
    names = []
    post = df["period"].to_numpy() == "POST"
    for spec in specs:
        levels = tr[spec["column"]]
        for level in spec["levels"]:
            member = df["signal"].map(levels).to_numpy() == level
            if not member.any():
                continue
            name = interaction_column(spec["name"], level)
            df[name] = (post & member).astype(float)
            names.append(name)
    return names


def _group_record(effect, se, is_mean, n, level, ref=False) -> dict:
    rec = {"level": level, "n": int(n), "is_mean": float(is_mean) if np.isfinite(is_mean) else np.nan, "reference": ref}
    rec["effect"] = float(effect)
    rec["effect_se"] = float(se) if np.isfinite(se) else np.nan
    rec.update(_retention(effect, se, is_mean))
    return rec


def estimate_from_specs(
    long: pd.DataFrame,
    tr: pd.DataFrame,
    specs,
    is_mean: pd.Series,
    drop_redundant_journal: bool = True,
) -> dict:
    """Pooled post-publication interactions for one or several traits.

    Signal fixed effects absorb the trait itself. A journal interaction that is an
    exact restatement of the other regressors (a pure stand-in for data type) is
    dropped and its coefficient is zero: it has no partial effect.
    """
    df = _ensure_period_dummies(long)
    interactions = _add_interactions(df, tr, specs)
    columns = _active_columns(df, ["OOS", "Post", *interactions])
    dropped = []
    if drop_redundant_journal:
        for col in list(columns):
            if not col.startswith("Post_x_journal_"):
                continue
            others = [c for c in columns if c != col]
            if _in_span(df, col, others):
                columns.remove(col)
                dropped.append(col)
    fit = decay_regression(df, columns=columns)
    by_trait = {}
    records = []
    for spec in specs:
        groups = {}
        member = tr[spec["column"]]
        ref = spec["ref"]
        ref_signals = member.index[member == ref]
        ref_mean = float(is_mean.reindex(ref_signals).mean())
        ref_effect, ref_se = fit["beta"]["Post"], fit["se"]["Post"]
        groups[ref] = _group_record(ref_effect, ref_se, ref_mean, len(ref_signals), ref, ref=True)
        for level in spec["levels"]:
            col = interaction_column(spec["name"], level)
            level_signals = member.index[member == level]
            if len(level_signals) == 0:
                continue
            level_mean = float(is_mean.reindex(level_signals).mean())
            if col in dropped or col not in fit["beta"]:
                effect, se, beta, beta_se, tstat = ref_effect, np.nan, 0.0, np.nan, 0.0
                pvalue = 1.0
            else:
                w = np.zeros(len(fit["columns"]))
                w[fit["columns"].index("Post")] = 1.0
                w[fit["columns"].index(col)] = 1.0
                beta_vec = np.array([fit["beta"][c] for c in fit["columns"]])
                effect = float(w @ beta_vec)
                se = float(np.sqrt(w @ fit["cov"] @ w))
                beta = fit["beta"][col]
                beta_se = fit["se"][col]
                tstat = fit["t"][col]
                pvalue = float(2 * stats.norm.sf(abs(tstat)))
            rec = _group_record(effect, se, level_mean, len(level_signals), level)
            rec.update(
                {
                    "trait": spec["name"],
                    "beta": float(beta),
                    "beta_se": float(beta_se) if np.isfinite(beta_se) else np.nan,
                    "t": float(tstat),
                    "p": float(pvalue),
                    "dropped": col in dropped,
                }
            )
            groups[level] = rec
            records.append(rec)
        by_trait[spec["name"]] = {"ref": ref, "groups": groups}
    return {"by_trait": by_trait, "interactions": records, "dropped": dropped, "is_mean": fit["is_mean"]}


def apply_holm(records: list[dict]) -> None:
    if not records:
        return
    adj = multipletests([r["p"] for r in records], method="holm")[1]
    for rec, p_adj in zip(records, adj):
        rec["holm_p"] = float(p_adj)


def per_signal_is_mean(long: pd.DataFrame) -> pd.Series:
    is_rows = long[long["period"] == "IS"]
    return is_rows.groupby("signal")["ret"].mean()


def interaction_tstat(long: pd.DataFrame, in_group: pd.Series) -> float:
    """t-stat on Post x 1{signal in group}. `in_group` is indexed by signal."""
    df = long.copy()
    flag = df["signal"].map(in_group)
    if flag.isna().any():
        raise KeyError("in_group is missing a signal that appears in the panel")
    df["Post_x"] = ((df["period"].to_numpy() == "POST") & flag.to_numpy().astype(bool)).astype(float)
    fit = decay_regression(df, columns=["OOS", "Post", "Post_x"])
    return float(fit["t"]["Post_x"])


def attention_splits(long: pd.DataFrame, tr: pd.DataFrame, is_mean: pd.Series) -> dict:
    """Within each journal group, a median split on log citations per year. Descriptive."""
    out = {}
    for group, sub in tr.groupby("journal_group"):
        median = float(sub["log_cites_per_year"].median())
        high = sub["log_cites_per_year"] >= median
        df = _ensure_period_dummies(long[long["signal"].isin(sub.index)])
        flag = df["signal"].map(high)
        df["Post_x_high"] = ((df["period"].to_numpy() == "POST") & flag.to_numpy().astype(bool)).astype(float)
        columns = _active_columns(df, ["OOS", "Post", "Post_x_high"])
        if "Post" not in columns or "Post_x_high" not in columns:
            out[str(group)] = {"n": int(len(sub)), "median": median, "skipped": True}
            continue
        fit = decay_regression(df, columns=columns)
        low_signals = sub.index[~high.to_numpy()]
        high_signals = sub.index[high.to_numpy()]
        low_mean = float(is_mean.reindex(low_signals).mean())
        high_mean = float(is_mean.reindex(high_signals).mean())
        low = _group_record(fit["beta"]["Post"], fit["se"]["Post"], low_mean, len(low_signals), "low-cite", ref=True)
        w = np.zeros(len(fit["columns"]))
        w[fit["columns"].index("Post")] = 1.0
        w[fit["columns"].index("Post_x_high")] = 1.0
        beta_vec = np.array([fit["beta"][c] for c in fit["columns"]])
        effect = float(w @ beta_vec)
        se = float(np.sqrt(max(w @ fit["cov"] @ w, 0.0)))
        high_rec = _group_record(effect, se, high_mean, len(high_signals), "high-cite")
        high_rec["t"] = fit["t"]["Post_x_high"]
        out[str(group)] = {
            "n": int(len(sub)),
            "n_low": int(len(low_signals)),
            "n_high": int(len(high_signals)),
            "median_log_cites_per_year": median,
            "low": low,
            "high": high_rec,
            "skipped": False,
        }
    return out


def fit_joint_retention(long, tr, is_mean) -> dict:
    """Joint model plus finance and accounting retention at the mean of the other traits."""
    specs = [s for s in TRAIT_SPECS if s["name"] in JOINT_TRAITS]
    # Order data before journal inside the collinearity check by fitting them
    # together; journal columns are the ones eligible to be dropped.
    df = _ensure_period_dummies(long)
    _add_interactions(df, tr, specs)
    interactions = []
    for spec in specs:
        for level in spec["levels"]:
            col = interaction_column(spec["name"], level)
            if col in df.columns:
                interactions.append(col)
    columns = _active_columns(df, ["OOS", "Post", *interactions])
    dropped = []
    for col in list(columns):
        if col.startswith("Post_x_journal_") and _in_span(df, col, [c for c in columns if c != col]):
            columns.remove(col)
            dropped.append(col)
    reg = decay_regression(df, columns=columns)
    shares = {}
    for col in columns:
        if col in ("OOS", "Post"):
            continue
        shares[col] = float(tr_share(tr, col))

    def effect_of(journal_level: str | None) -> tuple[float, float]:
        w = np.zeros(len(reg["columns"]))
        w[reg["columns"].index("Post")] = 1.0
        for col, share in shares.items():
            if col.startswith("Post_x_journal_"):
                continue
            w[reg["columns"].index(col)] = share
        if journal_level is not None:
            col = interaction_column("journal", journal_level)
            if col in reg["columns"]:
                w[reg["columns"].index(col)] = 1.0
        beta_vec = np.array([reg["beta"][c] for c in reg["columns"]])
        effect = float(w @ beta_vec)
        se = float(np.sqrt(max(float(w @ reg["cov"] @ w), 0.0)))
        return effect, se

    out_groups = {}
    for level in ("finance", "accounting", "other"):
        signals = tr.index[tr["journal_group"] == level]
        if len(signals) == 0:
            continue
        extra = None if level == "finance" else level
        if extra is not None and interaction_column("journal", extra) in dropped:
            extra = None
        effect, se = effect_of(extra)
        out_groups[level] = _group_record(effect, se, float(is_mean.reindex(signals).mean()), len(signals), level)

    interactions = []
    for spec in specs:
        for level in spec["levels"]:
            col = interaction_column(spec["name"], level)
            if col in dropped:
                interactions.append(
                    {"trait": spec["name"], "level": level, "beta": 0.0, "t": 0.0, "p": 1.0, "dropped": True}
                )
            elif col in reg["beta"]:
                tstat = reg["t"][col]
                interactions.append(
                    {
                        "trait": spec["name"],
                        "level": level,
                        "beta": reg["beta"][col],
                        "t": tstat,
                        "p": float(2 * stats.norm.sf(abs(tstat))),
                        "dropped": False,
                    }
                )
    apply_holm(interactions)
    return {"groups": out_groups, "interactions": interactions, "dropped": dropped}


def tr_share(tr: pd.DataFrame, column: str) -> float:
    """Share of signals for which this Post x trait column equals one."""
    # column is Post_x_{trait}_{level}
    rest = column[len("Post_x_") :]
    for spec in TRAIT_SPECS:
        prefix = spec["name"] + "_"
        if rest.startswith(prefix):
            level = rest[len(prefix) :]
            level = level.replace("plus", "+").replace("_", "-")
            # 2000-2009 survived the hyphen round-trip; 2010+ became 2010plus -> 2010+.
            # pre-2000 is the reference and has no column. 2000-2009 is stored with
            # hyphens converted to underscores, so the reverse is ambiguous for that
            # one name. Handle the known levels explicitly.
            known = {
                "journal_accounting": ("journal_group", "accounting"),
                "journal_other": ("journal_group", "other"),
                "cost_high": ("cost_group", "high"),
                "data_price": ("data_type", "price"),
                "data_analyst": ("data_type", "analyst"),
                "data_trading": ("data_type", "trading"),
                "data_other": ("data_type", "other"),
                "form_discrete": ("form", "discrete"),
                "era_2000_2009": ("era", "2000-2009"),
                "era_2010plus": ("era", "2010+"),
            }
            if rest not in known:
                raise KeyError(rest)
            trait_col, trait_level = known[rest]
            return float((tr[trait_col] == trait_level).mean())
    raise KeyError(column)


def scale_returns(long: pd.DataFrame, strength: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Divide each signal by its in-sample mean. Keeps signals with in-sample t > 1.96."""
    keep = strength.index[strength["is_t"] > 1.96]
    sub = long[long["signal"].isin(keep)].copy()
    mu = strength.loc[keep, "is_mean"]
    sub["ret"] = sub["ret"].to_numpy() / sub["signal"].map(mu).to_numpy()
    return sub, pd.Series(1.0, index=keep)


def prediction_frame(tr: pd.DataFrame, strength: pd.DataFrame, min_post: int = 60) -> pd.DataFrame:
    df = tr.join(strength, how="inner")
    df = df[df["post_months"] >= min_post].copy()
    df["is_years"] = df["is_months"] / 12.0
    df["y"] = df["post_mean"]
    df["journal_accounting"] = (df["journal_group"] == "accounting").astype(float)
    df["journal_other"] = (df["journal_group"] == "other").astype(float)
    for level in ("price", "analyst", "trading", "other"):
        df[f"data_{level}"] = (df["data_type"] == level).astype(float)
    df["monthly"] = df["monthly"].astype(float)
    df["equal_weight"] = df["equal_weight"].astype(float)
    df["no_filter"] = df["no_filter"].astype(float)
    df["form_discrete"] = (df["form"] == "discrete").astype(float)
    return df


def _scores(y, yhat) -> dict:
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    rho = stats.spearmanr(y, yhat).statistic if len(y) > 2 else np.nan
    return {
        "r2": float(1 - sse / sst) if sst > 0 else np.nan,
        "mse": float(np.mean((y - yhat) ** 2)),
        "spearman": float(rho),
        "n": int(len(y)),
    }


def _baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    prior_mean, prior_var = estimate_prior(train["is_mean"], train["is_se"])
    shrunk, _, _ = eb_shrink(test["is_mean"], test["is_se"], prior_mean=prior_mean, prior_var=prior_var)
    return np.asarray(shrunk, float)


def _linear_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Strength-only line: OLS of post-publication mean on in-sample mean and t, fit on the training papers.
    Unlike the shrinkage forecast it learns the average post-publication haircut, so it is the fair
    comparison for the trait models."""
    X = np.column_stack([np.ones(len(train)), train["is_mean"].to_numpy(float), train["is_t"].to_numpy(float)])
    coef, *_ = np.linalg.lstsq(X, train["y"].to_numpy(float), rcond=None)
    Xt = np.column_stack([np.ones(len(test)), test["is_mean"].to_numpy(float), test["is_t"].to_numpy(float)])
    return Xt @ coef


def _ridge_search(train: pd.DataFrame, test: pd.DataFrame):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])
    n_inner = 5 if len(train) >= 40 else 3
    search = GridSearchCV(
        pipe,
        {"ridge__alpha": np.logspace(-3, 3, 13)},
        cv=n_inner,
        scoring="neg_mean_squared_error",
    )
    search.fit(train[FEATURE_COLS].to_numpy(float), train["y"].to_numpy(float))
    pred = search.predict(test[FEATURE_COLS].to_numpy(float))
    return pred, search


def _tree_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        max_depth=3,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=10,
        random_state=seed,
    )
    model.fit(train[FEATURE_COLS].to_numpy(float), train["y"].to_numpy(float))
    return model.predict(test[FEATURE_COLS].to_numpy(float))


def cross_validate_models(frame: pd.DataFrame, n_splits: int = 10, n_repeats: int = 20, seed: int = 0) -> dict:
    """Repeated K-fold scores. The shrinkage prior, the scaler, and the ridge penalty
    are fit on the training papers of each fold."""
    from sklearn.model_selection import KFold

    keys = ("baseline", "linear", "ridge", "trees")
    acc = {k: [] for k in keys}
    for rep in range(n_repeats):
        folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        pred = {k: np.empty(len(frame)) for k in keys}
        y = frame["y"].to_numpy(float)
        for fold_i, (tr_idx, te_idx) in enumerate(folds.split(frame)):
            train, test = frame.iloc[tr_idx], frame.iloc[te_idx]
            pred["baseline"][te_idx] = _baseline_predict(train, test)
            pred["linear"][te_idx] = _linear_predict(train, test)
            pred["ridge"][te_idx], _ = _ridge_search(train, test)
            pred["trees"][te_idx] = _tree_predict(train, test, seed + rep * n_splits + fold_i)
        for key in keys:
            acc[key].append(_scores(y, pred[key]))
    summary = {}
    for key in keys:
        summary[key] = {
            "r2": float(np.mean([r["r2"] for r in acc[key]])),
            "mse": float(np.mean([r["mse"] for r in acc[key]])),
            "spearman": float(np.nanmean([r["spearman"] for r in acc[key]])),
            "r2_std": float(np.std([r["r2"] for r in acc[key]], ddof=1)) if n_repeats > 1 else 0.0,
        }
    summary["n_splits"] = n_splits
    summary["n_repeats"] = n_repeats
    summary["n"] = int(len(frame))
    return summary


def time_split_models(frame: pd.DataFrame, train_through: int = 2004, seed: int = 0) -> dict:
    """Fit on papers published through `train_through`. Score papers published after that."""
    train = frame[frame["pub_year"] <= train_through]
    test = frame[frame["pub_year"] > train_through]
    pred = {
        "baseline": _baseline_predict(train, test),
        "linear": _linear_predict(train, test),
        "trees": _tree_predict(train, test, seed),
    }
    ridge_hat, search = _ridge_search(train, test)
    pred["ridge"] = ridge_hat
    y = test["y"].to_numpy(float)
    out = {key: _scores(y, hat) for key, hat in pred.items()}
    coef = search.best_estimator_.named_steps["ridge"].coef_
    order = np.argsort(-np.abs(coef))
    out["ridge_alpha"] = float(search.best_params_["ridge__alpha"])
    out["top_features"] = [
        {"feature": FEATURE_COLS[i], "coefficient": float(coef[i])} for i in order[:5]
    ]
    out["n_train"] = int(len(train))
    out["n_test"] = int(len(test))
    out["train_through"] = train_through
    return out


def full_sample_ridge_features(frame: pd.DataFrame) -> list[dict]:
    """Largest standardized ridge coefficients on the full prediction sample."""
    hat, search = _ridge_search(frame, frame)
    del hat
    coef = search.best_estimator_.named_steps["ridge"].coef_
    order = np.argsort(-np.abs(coef))
    return [{"feature": FEATURE_COLS[i], "coefficient": float(coef[i])} for i in order[:5]]


def evaluate_prediction(frame: pd.DataFrame, n_splits: int = 10, n_repeats: int = 20, seed: int = 0) -> dict:
    cv = cross_validate_models(frame, n_splits=n_splits, n_repeats=n_repeats, seed=seed)
    split = time_split_models(frame, seed=seed)
    top = full_sample_ridge_features(frame)
    beats = {}
    beats_linear = {}
    for key in ("ridge", "trees"):
        beats[key] = bool(cv[key]["mse"] < cv["baseline"]["mse"] and split[key]["mse"] < split["baseline"]["mse"])
        beats_linear[key] = bool(cv[key]["mse"] < cv["linear"]["mse"] and split[key]["mse"] < split["linear"]["mse"])
    # A trait model counts only if it beats BOTH the shrinkage forecast and the strength-only line.
    beats = {k: beats[k] and beats_linear[k] for k in beats}
    winner = None
    if any(beats.values()):
        cands = [k for k, ok in beats.items() if ok]
        winner = min(cands, key=lambda k: split[k]["mse"])
    improvement = None
    if winner is not None and split["baseline"]["mse"] > 0:
        improvement = float((split["baseline"]["mse"] - split[winner]["mse"]) / split["baseline"]["mse"] * 100)
    best_key = min(("baseline", "linear", "ridge", "trees"), key=lambda k: split[k]["mse"])
    vs_linear = {
        k: float((split["linear"]["mse"] - split[k]["mse"]) / split["linear"]["mse"] * 100) for k in ("ridge", "trees")
    }
    vs_linear_cv = {
        k: float((cv["linear"]["mse"] - cv[k]["mse"]) / cv["linear"]["mse"] * 100) for k in ("ridge", "trees")
    }
    if winner is not None:
        improvement = float((split["linear"]["mse"] - split[winner]["mse"]) / split["linear"]["mse"] * 100)
    return {
        "beats_linear": beats_linear,
        "vs_linear_time_split_pct": vs_linear,
        "vs_linear_cv_pct": vs_linear_cv,
        "cv": cv,
        "time_split": split,
        "top_features": top,
        "beats_baseline": beats,
        "winner": winner,
        "time_split_mse_improvement_pct": improvement,
        "spearman_best": split[best_key]["spearman"],
        "spearman_best_model": best_key,
    }


def save_figures(event: dict, single: dict, joint: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    path.mkdir(parents=True, exist_ok=True)
    buckets = event["buckets"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    x = np.array([b["midpoint"] for b in buckets])
    y = np.array([b["retention"] for b in buckets])
    lo = np.array([b["ci_low"] for b in buckets])
    hi = np.array([b["ci_high"] for b in buckets])
    ax.fill_between(x, lo, hi, color="C0", alpha=0.18, linewidth=0)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", color="C0", capsize=3, zorder=3)
    fit = event["half_life"]
    if np.isfinite(fit["h"]) and np.isfinite(fit["r_inf"]):
        grid = np.linspace(float(np.min(x)), float(np.max(x)), 200)
        ax.plot(grid, _retention_curve(grid, fit["r_inf"], fit["h"]), color="C1", linewidth=1.8)
    ax.axhline(1.0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([b["name"] for b in buckets])
    ax.set_xlabel("Years since publication")
    ax.set_ylabel("Share of the in-sample mean still earned")
    ax.set_title("Return retained after publication")
    handles = [
        Line2D([0], [0], marker="o", color="C0", linestyle="", label=f"{b['name']} (n={b['n_signals']})")
        for b in buckets
    ]
    if np.isfinite(fit["h"]):
        handles.append(Line2D([0], [0], color="C1", label=f"Half-life fit ({fit['h']:.1f} years)"))
    ax.legend(
        handles=handles,
        fontsize=8,
        title="Signals in the bucket",
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )
    ax.set_ylim(min(0.0, float(np.nanmin(lo)) - 0.05), max(1.15, float(np.nanmax(hi)) + 0.08))
    fig.tight_layout()
    fig.savefig(path / "event_time.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    panels = [
        ("journal", "Journal"),
        ("cost", "Trading cost, as originally built"),
        ("data", "Data the signal uses"),
        ("era", "Publication era"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6))
    for ax, (key, title) in zip(axes.ravel(), panels):
        groups = single["by_trait"][key]["groups"]
        # Reference first, then the spec order.
        spec = next(s for s in TRAIT_SPECS if s["name"] == key)
        levels = [spec["ref"], *spec["levels"]]
        levels = [lv for lv in levels if lv in groups]
        vals = [groups[lv]["retention"] for lv in levels]
        yerr = np.array(
            [
                [
                    groups[lv]["retention"] - groups[lv]["ci_low"],
                    groups[lv]["ci_high"] - groups[lv]["retention"],
                ]
                for lv in levels
            ]
        ).T
        xpos = np.arange(len(levels))
        bars = ax.bar(xpos, vals, color="C0", alpha=0.85)
        ax.errorbar(xpos, vals, yerr=yerr, fmt="none", ecolor="black", capsize=3, linewidth=1)
        ax.axhline(1.0, color="0.5", linewidth=0.8, linestyle="--")
        ax.set_xticks(xpos)
        ax.set_xticklabels(levels)
        ax.set_ylabel("Retention after publication")
        if key == "journal" and "journal_accounting" in {
            f"{r['trait']}_{r['level']}" for r in joint["interactions"]
        }:
            jt = next(r for r in joint["interactions"] if r["trait"] == "journal" and r["level"] == "accounting")
            ax.set_title(f"{title}\njoint accounting t = {jt['t']:.2f}, Holm p = {jt['holm_p']:.2g}")
        else:
            ax.set_title(title)
        ax.legend(
            bars,
            [f"{lv} (n={groups[lv]['n']})" for lv in levels],
            fontsize=8,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.28),
            ncol=3,
        )
        finite = [groups[lv]["ci_high"] for lv in levels if np.isfinite(groups[lv]["ci_high"])]
        ax.set_ylim(0, max(1.15, max(finite) * 1.05 if finite else 1.15))
    fig.suptitle("Post-publication retention by trait (single-trait models, 95% CI)", fontsize=12)
    fig.subplots_adjust(hspace=0.72, wspace=0.28, top=0.90)
    fig.savefig(path / "decay_by_group.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _fmt_ret(rec: dict) -> str:
    if rec is None or not np.isfinite(rec.get("retention", np.nan)):
        return "na"
    return f"{rec['retention']:.2f}"


def _fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "na"
    return f"{p:.3g}"


def _era_speed_line(es) -> str:
    if not es:
        return "era speed: not run"
    p, ci = es["point"], es["ci"]
    def f(k):
        return f"{p[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]" if k in ci else f"{p[k]:.2f}"
    n = es["n_signals"]
    return (
        f"era speed (retention, first {es['early_months'] // 12} yrs after pub / later; month-block bootstrap 95% CI, "
        f"{es['n_boot_ok']} draws): pre-2000 (n {n['pre2000']}) early {f('early_pre2000')} late {f('late_pre2000')} ; "
        f"2000+ (n {n['post2000']}) early {f('early_post2000')} late {f('late_post2000')} ; "
        f"early difference {f('early_diff')} (p {es['p_early_diff']:.3f}) ; late difference {f('late_diff')} (p {es['p_late_diff']:.3f})"
    )


def render_section(metrics: dict) -> str:
    m8, m9, m10, m11 = metrics["M8"], metrics["M9"], metrics["M10"], metrics["M11"]
    buckets = " ; ".join(
        f"{b['name']} {b['retention']:.2f} [{b['ci_low']:.2f}, {b['ci_high']:.2f}]" for b in m8["buckets"]
    )
    h = m8["half_life"]
    era_bits = []
    for name in ("pre-2000", "2000-2009", "2010+"):
        era = m8["eras"].get(name, {})
        hv, rv = era.get("h", np.nan), era.get("r_inf", np.nan)
        label = "2000-09" if name == "2000-2009" else name
        era_bits.append(
            f"{label} h {hv:.2f} r_inf {rv:.2f}" if np.isfinite(hv) and np.isfinite(rv) else f"{label} h na r_inf na"
        )
    journal = m9["single"]["by_trait"]["journal"]["groups"]
    j_int = next(r for r in m9["single"]["interactions"] if r["trait"] == "journal" and r["level"] == "accounting")
    j_joint = next(r for r in m9["joint"]["interactions"] if r["trait"] == "journal" and r["level"] == "accounting")
    cost = m9["single"]["by_trait"]["cost"]["groups"]
    c_int = next(r for r in m9["single"]["interactions"] if r["trait"] == "cost" and r["level"] == "high")
    data = m9["single"]["by_trait"]["data"]["groups"]
    form = m9["single"]["by_trait"]["form"]["groups"]
    att = m9["attention"]
    att_bits = []
    for group in ("finance", "accounting", "other"):
        block = att.get(group, {})
        if block.get("skipped", True):
            att_bits.append(f"{group} na")
        else:
            att_bits.append(f"{group} low-cite {_fmt_ret(block['low'])} high-cite {_fmt_ret(block['high'])}")
    scaled_j = next(r for r in m9["scaled"]["interactions"] if r["trait"] == "journal" and r["level"] == "accounting")
    scaled_c = next(r for r in m9["scaled"]["interactions"] if r["trait"] == "cost" and r["level"] == "high")
    cv, split = m10["cv"], m10["time_split"]
    top = ", ".join(f["feature"] for f in m10["top_features"])
    mapping = metrics["journal_mapping_text"]
    lines = [
        "## M8 Speed (event-time retention; half-life)",
        f"retention by years since pub: {buckets}",
        (
            f"half-life {h['h']:.2f} yrs [{h['h_ci'][0]:.2f}, {h['h_ci'][1]:.2f}] ; "
            f"long-run retention r_inf {h['r_inf']:.2f} [{h['r_inf_ci'][0]:.2f}, {h['r_inf_ci'][1]:.2f}]"
        ),
        "by era: " + " ; ".join(era_bits),
        _era_speed_line(m8.get("era_speed")),
        "## M9 What makes an idea spread (retention after publication; interaction t ; Holm p)",
        (
            f"journal: finance {_fmt_ret(journal['finance'])} vs accounting {_fmt_ret(journal['accounting'])} "
            f"(t {j_int['t']:.2f} ; Holm {_fmt_p(j_int['holm_p'])}) ; "
            f"joint model t {j_joint['t']:.2f} (Holm {_fmt_p(j_joint['holm_p'])})"
        ),
        (
            f"cost: high {_fmt_ret(cost['high'])} vs low {_fmt_ret(cost['low'])} "
            f"(t {c_int['t']:.2f} ; Holm {_fmt_p(c_int['holm_p'])}) ; "
            f"data: accounting {_fmt_ret(data['accounting'])} price {_fmt_ret(data['price'])} "
            f"analyst {_fmt_ret(data['analyst'])} trading {_fmt_ret(data['trading'])} other {_fmt_ret(data['other'])}"
        ),
        (
            f"form: continuous {_fmt_ret(form['continuous'])} discrete {_fmt_ret(form['discrete'])} ; "
            f"attention (descriptive): " + " ; ".join(att_bits)
        ),
        (
            f"scaled-return version (in-sample t>1.96, n={m9['scaled_n']}): "
            f"journal t {scaled_j['t']:.2f} ; cost t {scaled_c['t']:.2f}"
        ),
        "## M10 Predicting survival at publication "
        f"(n {m10['n']})",
        (
            f"10x20 CV R^2: baseline {cv['baseline']['r2']:.3f} ; strength-only line {cv['linear']['r2']:.3f} ; ridge {cv['ridge']['r2']:.3f} ; "
            f"trees {cv['trees']['r2']:.3f} | MSE ratio vs baseline: "
            f"ridge {cv['ridge']['mse'] / cv['baseline']['mse']:.3f} ; "
            f"trees {cv['trees']['mse'] / cv['baseline']['mse']:.3f}"
        ),
        (
            f"time split (fit <=2004, test 2005+, n_test {split['n_test']}): "
            f"R^2 baseline {split['baseline']['r2']:.3f} ; strength-only line {split['linear']['r2']:.3f} ; ridge {split['ridge']['r2']:.3f} ; "
            f"trees {split['trees']['r2']:.3f} ; Spearman best {m10['spearman_best']:.3f}"
        ),
        (
            f"vs strength-only line (MSE reduction): CV ridge {m10['vs_linear_cv_pct']['ridge']:.1f}% trees {m10['vs_linear_cv_pct']['trees']:.1f}% ; "
            f"time split ridge {m10['vs_linear_time_split_pct']['ridge']:.1f}% trees {m10['vs_linear_time_split_pct']['trees']:.1f}% ; winner {m10['winner']}"
        ),
        f"top features: {top}",
        "## M11",
        f"pytest {m11['pytest_passed']} passing ; runtime {m11['runtime_sec']:.0f} s",
        "",
        "### Learning notes",
        f"- {mapping}",
        (
            f"- M8: retention is 1 + bucket coefficient / average in-sample mean "
            f"({m8['is_mean'] * 100:.3f}%/mo). Intervals on the buckets are delta-method 95% CIs. "
            f"The half-life interval is a percentile CI from {h['n_boot_ok']} of {h['n_boot']} "
            f"block bootstraps (12-month blocks). The 10+ midpoint is the mean years since publication "
            f"of the signal-months in that bucket"
            + (
                f" ({next(b['midpoint'] for b in m8['buckets'] if b['name'] == '10+'):.1f} years)."
                if any(b["name"] == "10+" for b in m8["buckets"])
                else "."
            )
            + (
                " The fitted half-life is on the lower bound of 0.1 years: the precisely estimated buckets are already near the long-run retention, so the path is not a slow exponential."
                if np.isfinite(h["h"]) and h["h"] <= 0.15
                else ""
            )
        ),
        (
            f"- M8 sanity: retention in the first post-publication year is {m8['buckets'][0]['retention']:.2f}; "
            f"M3 out-of-sample retention is {m8['oos_retention']:.2f} and post-publication retention is "
            f"{m8['post_retention']:.2f}. First-year retention "
            f"{'lies between them' if m8['sanity_first_year_between'] else 'does not lie between them'}."
        ),
        (
            "- M9: finance is the journal reference, low cost is the cost reference, accounting data is the "
            "data reference, continuous is the form reference, and pre-2000 is the era reference. "
            "Holm adjusts every single-trait interaction together, and separately every joint-model interaction. "
            "The joint journal coefficient is the one to quote: it holds cost, data type, and era in the same regression. "
            f"Joint retention at the sample mix of those controls: finance {_fmt_ret(m9['joint']['groups'].get('finance'))}, "
            f"accounting {_fmt_ret(m9['joint']['groups'].get('accounting'))}. "
            "Scaled regressions divide each signal by its own in-sample mean and keep signals with in-sample t > 1.96, "
            "so a near-zero in-sample mean cannot blow the ratio up. Citations are measured in 2025 and are descriptive only. "
            "The t-stat is the difference in post-publication returns; retention then divides by that group's own "
            "in-sample mean, so the two can rank groups differently. "
            + (
                "No interaction, single-trait or joint, has a Holm p-value below 5%."
                if not any(r.get("holm_p", 1) < 0.05 for r in m9["single"]["interactions"] + m9["joint"]["interactions"])
                else "Interactions with a Holm p-value below 5% are the ones quoted as findings."
            )
            + " Era half-lives are not used as a comparison when a fit sits on the 0.1-year or zero long-run bound."
        ),
        (
            f"- M10: baseline is the normal-normal shrinkage forecast, with the prior re-estimated on the training "
            f"papers of each split. Full-sample shrinkage MSE is {m10['full_sample_shrunk_mse']:.6e} "
            f"(M4 shrunk MSE {m10['m4_shrunk_mse']:.6e}). "
            "The shrinkage forecast has no post-publication haircut, so it overpredicts every signal (negative R^2). "
            "The strength-only line (OLS of post-publication mean on in-sample mean and t, fit on each split's "
            "training papers) learns that haircut and is the fair comparison. "
            f"A model is counted as a winner only when its MSE is lower than BOTH baselines on the repeated cross-validation "
            f"and on the post-2004 papers; the quoted improvement is against the strength-only line. Winner: {m10['winner']}. "
            "Top features are the five largest full-sample standardized ridge coefficients. No citation feature is used."
        ),
    ]
    return "\n".join(lines) + "\n"


def splice_results(path: Path, section: str) -> None:
    """Insert the M8-M11 block after M7 and before the notes divider."""
    text = path.read_text()
    start = text.find("\n## M8")
    divider = "\n---\n"
    block = "\n" + section.strip() + "\n"
    if start == -1:
        at = text.find(divider)
        text = (text.rstrip() + "\n" + block) if at == -1 else text[:at] + block + text[at:]
    else:
        at = text.find(divider, start)
        text = text[:start] + block + ("" if at == -1 else text[at:])
    path.write_text(text)


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(json_ready(obj), indent=2))
