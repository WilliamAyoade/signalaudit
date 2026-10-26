"""Kozak-Nagel-Santosh (2020) style SDF: PCA + L2-penalized mean-variance weights.

Signals are scaled to unit volatility over the training window, their covariance is
estimated on demeaned returns (pairwise, then projected to the nearest PSD matrix), and the
SDF weights in scaled units are  b = Q_K (Lambda_K + gamma I)^-1 Q_K' mu  where Q_K, Lambda_K are
the top-K principal components. gamma and K are chosen by time-series cross-validation using
the KNS out-of-sample cross-sectional R^2 = 1 - ||mu_2 - Sigma_2 b||^2 / ||mu_2||^2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

K_GRID = (1, 2, 3, 5, 10, 15, 20, 30)
GAMMA_GRID = tuple(float(g) for g in np.logspace(-2, 2, 9))
MIN_OBS = 24


def grid() -> list[tuple[int, float]]:
    return [(k, g) for k in K_GRID for g in GAMMA_GRID]


def config_name(k: int, g: float) -> str:
    return f"kns_K{k}_g{g:.3g}"


def moments(z: pd.DataFrame, min_obs: int = MIN_OBS) -> tuple[np.ndarray, np.ndarray]:
    """Mean vector and PSD covariance of (already scaled) returns with missing values."""
    mu = z.mean().to_numpy()
    cov = z.cov(min_periods=min_obs).to_numpy()
    diag = np.nanvar(z.to_numpy(), axis=0, ddof=1)
    cov = np.where(np.isnan(cov), 0.0, cov)
    np.fill_diagonal(cov, diag)
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    cov = (vecs * np.clip(vals, 1e-8, None)) @ vecs.T
    return mu, cov


class PCs:
    """Eigen-decomposition of one covariance, reused across the (K, gamma) grid."""

    def __init__(self, cov: np.ndarray):
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        self.vals, self.vecs = vals[order], vecs[:, order]

    def weights(self, mu: np.ndarray, k: int, gamma: float) -> np.ndarray:
        k = min(k, len(self.vals))
        q = self.vecs[:, :k]
        return q @ ((q.T @ mu) / (self.vals[:k] + gamma))


def kns_r2(mu2: np.ndarray, cov2: np.ndarray, b: np.ndarray) -> float:
    return float(1 - np.sum((mu2 - cov2 @ b) ** 2) / np.sum(mu2**2))


def cross_validate(z: pd.DataFrame, n_splits: int = 3) -> pd.DataFrame:
    """Mean out-of-fold score for every (K, gamma). Folds are forward-only (expanding window).

    cv_r2 is the KNS cross-sectional R^2 (headline criterion); cv_sharpe is the Sharpe ratio of
    the fold's SDF portfolio (robustness variant)."""
    r2 = {cfg: [] for cfg in grid()}
    sharpe = {cfg: [] for cfg in grid()}
    for tr_idx, te_idx in TimeSeriesSplit(n_splits=n_splits).split(z):
        tr, te = z.iloc[tr_idx], z.iloc[te_idx]
        cols = (tr.notna().sum() >= MIN_OBS) & (te.notna().sum() >= MIN_OBS)
        tr, te = tr.loc[:, cols], te.loc[:, cols]
        sd = tr.std()
        mu1, cov1 = moments(tr / sd)
        mu2, cov2 = moments(te / sd)
        te_z = (te / sd).fillna(0.0).to_numpy()
        pcs = PCs(cov1)
        for k, g in grid():
            b = pcs.weights(mu1, k, g)
            r2[(k, g)].append(kns_r2(mu2, cov2, b))
            p = te_z @ b
            sharpe[(k, g)].append(p.mean() / p.std())
    return pd.DataFrame(
        [{"K": k, "gamma": g, "cv_r2": np.mean(r2[(k, g)]), "cv_sharpe": np.mean(sharpe[(k, g)])}
         for k, g in grid()]
    )


def kns_family(train: pd.DataFrame, log: list | None = None) -> dict[str, pd.Series]:
    """Raw-return weights for every fixed (K, gamma) grid point, the CV-selected 'kns_cv'
    (KNS R^2 criterion) and 'kns_cv_sharpe' (fold-Sharpe criterion)."""
    sd = train.std()
    z = train / sd
    mu, cov = moments(z)
    pcs = PCs(cov)
    out = {}
    for k, g in grid():
        out[config_name(k, g)] = pd.Series(pcs.weights(mu, k, g), index=train.columns) / sd
    cv = cross_validate(z)
    best = cv.loc[cv["cv_r2"].idxmax()]
    best_sr = cv.loc[cv["cv_sharpe"].idxmax()]
    out["kns_cv"] = out[config_name(int(best["K"]), float(best["gamma"]))]
    out["kns_cv_sharpe"] = out[config_name(int(best_sr["K"]), float(best_sr["gamma"]))]
    if log is not None:
        log.append(
            {
                "train_end": str(train.index.max()),
                "n_signals": train.shape[1],
                "K": int(best["K"]),
                "gamma": float(best["gamma"]),
                "cv_r2": float(best["cv_r2"]),
                "K_sharpe_crit": int(best_sr["K"]),
                "gamma_sharpe_crit": float(best_sr["gamma"]),
                "cv_sharpe": float(best_sr["cv_sharpe"]),
            }
        )
    return out
