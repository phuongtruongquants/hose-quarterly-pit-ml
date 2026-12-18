"""Estimators for the Tier 3 cross-sectional regressions (numpy only).

Fama-MacBeth (1973) slopes with Newey-West HAC errors; pooled month-fixed-effect OLS with
Cameron-Gelbach-Miller (2011) two-way clustered errors; restricted wild cluster bootstrap-t by month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def rank_center(s: pd.Series) -> pd.Series:
    """Percentile rank minus 0.5, so a slope is the return across the full cross-section."""
    return s.rank(pct=True) - 0.5


def hac_mean(x, lags: int = 3, small_sample: bool = False) -> dict:
    """Mean of a monthly series with a Newey-West standard error.

    small_sample=True applies the n/(n-1) correction used for every portfolio spread in src/08."""
    x = np.asarray(x, float)
    n, e = len(x), np.asarray(x, float) - np.mean(x)
    v = e @ e / n + sum(2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    se = float(np.sqrt(v / (n - 1 if small_sample else n)))
    t = float(x.mean() / se)
    return {"coef": float(x.mean()), "se": se, "t": t, "p": float(2 * norm.sf(abs(t))), "n_months": n}


def ols_hac(y, X, lags: int = 3) -> dict:
    """OLS intercept with Newey-West errors, n/(n-k) corrected."""
    y, X = np.asarray(y, float), np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    n, k = X.shape
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    s = X * (y - X @ b)[:, None]
    meat = s.T @ s
    for lag in range(1, lags + 1):
        g = s[lag:].T @ s[:-lag]
        meat += (1 - lag / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.diag(inv @ meat @ inv) * n / (n - k))
    return {"coef": float(b[0]), "t": float(b[0] / se[0]), "p": float(2 * norm.sf(abs(b[0] / se[0])))}


def monthly_slopes(df: pd.DataFrame, y: str, xs: list[str]) -> pd.DataFrame:
    """One cross-sectional regression a month; returns the slope series."""
    out = {}
    for month, g in df.groupby("formation_date", sort=True):
        X = np.column_stack([np.ones(len(g)), g[xs].to_numpy(float)])
        out[month] = np.linalg.lstsq(X, g[y].to_numpy(float), rcond=None)[0][1:]
    return pd.DataFrame(out, index=xs).T


def _cluster_meat(scores: np.ndarray, ids: np.ndarray) -> np.ndarray:
    n_g = ids.max() + 1
    s = np.column_stack([np.bincount(ids, scores[:, j], n_g) for j in range(scores.shape[1])])
    return s.T @ s * n_g / (n_g - 1)


def _se(X, u, inv, ids) -> np.ndarray:
    n, k = X.shape
    adj = (n - 1) / (n - k)  # month effects are nested in the month clusters, so they are not counted
    return np.sqrt(np.clip(np.diag(inv @ (_cluster_meat(X * u[:, None], ids) * adj) @ inv), 0, None))


def _cgm_se(X, u, inv, firm, month) -> np.ndarray:
    """Pure CGM: V_firm + V_month - V_white. NaN, not a patched value, if a variance is not positive."""
    white = np.arange(len(u))
    v = _se(X, u, inv, firm) ** 2 + _se(X, u, inv, month) ** 2 - _se(X, u, inv, white) ** 2
    return np.sqrt(np.where(v > 0, v, np.nan))


def pooled_month_fe(df: pd.DataFrame, y: str, xs: list[str], test: str, n_boot: int = 0, seed: int = 20261215) -> dict:
    """Pooled month-FE OLS for the coefficient `test`, with naive, firm, month and CGM errors."""
    dm = df[[y] + xs] - df.groupby("formation_date")[[y] + xs].transform("mean")
    Y, X, j = dm[y].to_numpy(float), dm[xs].to_numpy(float), xs.index(test)
    firm, month = pd.factorize(df["ticker"])[0], pd.factorize(df["formation_date"])[0]
    n, k, t_n = len(Y), len(xs), month.max() + 1
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ Y
    u = Y - X @ b
    cgm = _cgm_se(X, u, inv, firm, month)[j]
    out = {"coef": float(b[j]), "naive_se": float(np.sqrt(u @ u / (n - k - t_n) * inv[j, j])),
           "firm_se": float(_se(X, u, inv, firm)[j]), "time_se": float(_se(X, u, inv, month)[j]), "cgm_se": float(cgm)}
    out["cgm_t"] = out["coef"] / cgm
    out["cgm_p"] = float(2 * norm.sf(abs(out["cgm_t"])))
    out["naive_t"] = out["coef"] / out["naive_se"]
    if n_boot:
        # Null imposed: drop `test`, then flip whole months of residuals at random.
        Xr = np.delete(X, j, axis=1)
        fit = Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0] if k > 1 else np.zeros(n)
        ur, rng, hits, ok = Y - fit, np.random.default_rng(seed), 0, 0
        for _ in range(n_boot):
            ys = fit + ur * rng.choice([-1.0, 1.0], t_n)[month]
            bs = inv @ X.T @ ys
            ts = bs[j] / _cgm_se(X, ys - X @ bs, inv, firm, month)[j]
            if np.isfinite(ts):
                ok, hits = ok + 1, hits + (abs(ts) >= abs(out["cgm_t"]))
        out["wild_p"], out["wild_reps"] = hits / ok, ok
    return out
