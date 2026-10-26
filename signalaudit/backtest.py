"""Walk-forward portfolio construction and evaluation.

At each year-end Y a strategy sees only `train`: returns dated <= December of Y, for signals
whose paper was published in year <= Y. Weights are held for the 12 months of Y+1 and scaled
to a 10% annualized volatility using the trailing `vol_window` months of training returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .load import FACTORS
from .tests import HLZ_T, factor_alpha, nw_mean

Strategy = Callable[[pd.DataFrame], "pd.Series | dict[str, pd.Series]"]


@dataclass
class Fold:
    year: int
    rebalance: pd.Period
    train_first: pd.Period
    train_last: pd.Period
    test_first: pd.Period
    test_last: pd.Period
    n_signals: int
    max_pub_year: int
    weights: dict[str, pd.Series] = field(default_factory=dict, repr=False)
    leverage: dict[str, float] = field(default_factory=dict, repr=False)


def eligible_signals(panel, doc, year, train_start, min_obs) -> list[str]:
    reb = pd.Period(f"{year}-12", "M")
    published = doc.index[doc["pub_year"] <= year]
    window = panel.loc[train_start:reb, panel.columns.intersection(published)]
    counts = window.notna().sum()
    return sorted(counts.index[counts >= min_obs])


def walk_forward(
    panel: pd.DataFrame,
    doc: pd.DataFrame,
    strategies: dict[str, Strategy],
    first_year: int = 1990,
    last_year: int | None = None,
    train_start: str = "1963-07",
    vol_target: float = 0.10,
    vol_window: int = 60,
    min_obs: int = 60,
) -> tuple[pd.DataFrame, list[Fold]]:
    if last_year is None:
        last_year = panel.index.max().year - 1
    rets: dict[str, list[pd.Series]] = {}
    folds: list[Fold] = []
    for year in range(first_year, last_year + 1):
        reb = pd.Period(f"{year}-12", "M")
        sigs = eligible_signals(panel, doc, year, train_start, min_obs)
        train = panel.loc[train_start:reb, sigs].copy()
        test = panel.loc[reb + 1 : reb + 12, sigs]
        assert train.index.max() <= reb, "training data runs past the rebalance date"
        assert test.index.min() > reb
        assert (doc.loc[sigs, "pub_year"] <= year).all(), "unpublished signal in training set"

        fold = Fold(
            year=year,
            rebalance=reb,
            train_first=train.index.min(),
            train_last=train.index.max(),
            test_first=test.index.min(),
            test_last=test.index.max(),
            n_signals=len(sigs),
            max_pub_year=int(doc.loc[sigs, "pub_year"].max()),
        )
        for name, fn in strategies.items():
            out = fn(train.copy())
            variants = out if isinstance(out, dict) else {name: out}
            for vname, w in variants.items():
                w = w.reindex(sigs).fillna(0.0)
                hist = train.iloc[-vol_window:].fillna(0.0) @ w
                sd = hist.std() * np.sqrt(12)
                lev = vol_target / sd if sd > 0 else 0.0
                fold.weights[vname] = w * lev
                fold.leverage[vname] = lev
                rets.setdefault(vname, []).append(test.fillna(0.0) @ (w * lev))
        folds.append(fold)
    returns = pd.DataFrame({k: pd.concat(v) for k, v in rets.items()})
    returns.index.name = "month"
    return returns, folds


# --- strategies: each sees only the training window ---------------------------------------

def equal_weight(train: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0 / train.shape[1], index=train.columns)


def equal_weight_t3(train: pd.DataFrame) -> pd.Series:
    t = train.apply(lambda c: nw_mean(c)[2])
    passed = t[t > HLZ_T].index
    w = pd.Series(0.0, index=train.columns)
    if len(passed):
        w[passed] = 1.0 / len(passed)
    return w


def top_sharpe(train: pd.DataFrame, n: int = 10) -> pd.Series:
    sr = train.mean() / train.std()
    top = sr.nlargest(n).index
    w = pd.Series(0.0, index=train.columns)
    w[top] = 1.0 / len(top)
    return w


# --- evaluation ---------------------------------------------------------------------------

def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r.fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def evaluate(returns: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, r in returns.items():
        a, ta, _ = factor_alpha(r, factors[FACTORS])
        rows[name] = {
            "months": int(r.notna().sum()),
            "ann_mean": float(r.mean() * 12),
            "ann_vol": float(r.std() * np.sqrt(12)),
            "sharpe_ann": float(r.mean() / r.std() * np.sqrt(12)) if r.std() > 0 else np.nan,
            "max_drawdown": max_drawdown(r),
            "alpha_ann": a * 12,
            "alpha_t": ta,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
