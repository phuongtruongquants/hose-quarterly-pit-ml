"""Runs exactly the three tests of 04_analysis_plan_audit_adjustment.md (hashed in LOCK.txt before this ran).

T1 predictability of income-decreasing year-end audit adjustments (expanding-window logistic, out of sample).
T2 do end-Feb..end-Apr returns reflect the realised adjustment?
T3 do they reflect the PREDICTED adjustment (ex-ante mispricing)?
Reads frozen data and 03_audit_adjustment_panel.parquet. Writes only to this folder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FEATS = ["roa_sp", "loss_sp", "q4_spike", "accruals_ttm", "debt_to_assets_q", "log_assets", "prior_down5"]


def panel() -> pd.DataFrame:
    d = pd.read_parquet(OUT / "03_audit_adjustment_panel.parquet")
    d = d[d["q4_self_prepared"] & (d["q4_fye_month"] == 12) & d["fiscal_year"].between(2015, 2023)].copy()
    q = pd.read_parquet(ROOT / "data/clean/hose_quarterly_financials.parquet")
    q4 = q[(q["period"] == "Q4") & (q["scope"] == "consolidated")][["ticker", "fiscal_year", "accruals_ttm", "debt_to_assets_q"]]
    d = d.merge(q4, on=["ticker", "fiscal_year"], how="left")
    scale = d["q4_total_assets"].where(d["q4_total_assets"] > 0)
    d["roa_sp"] = d["sum4"] / scale
    d["loss_sp"] = (d["sum4"] < 0).astype(float)
    d["q4_spike"] = (d["Q4"] - d[["Q1", "Q2", "Q3"]].mean(axis=1)) / scale
    d["log_assets"] = np.log(scale)
    denom = np.maximum(d["sum4"].abs(), 0.01 * scale)
    d["down5"] = (d["audit_adj"] / denom <= -0.05).astype(int)
    d["adj_to_assets_sp"] = d["audit_adj"] / scale
    d = d.sort_values(["ticker", "fiscal_year"])
    prev = d[["ticker", "fiscal_year", "down5"]].assign(fiscal_year=lambda x: x.fiscal_year + 1).rename(
        columns={"down5": "prior_down5"})
    d = d.merge(prev, on=["ticker", "fiscal_year"], how="left")
    d["prior_down5"] = d["prior_down5"].fillna(0.0)
    return d.dropna(subset=["roa_sp"])


def window_returns() -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "data/clean/hose_daily_market.parquet", columns=["ticker", "trade_date", "close_adj"])
    m["trade_date"] = pd.to_datetime(m["trade_date"])
    m = m.dropna(subset=["close_adj"])
    m["ym"] = m["trade_date"].dt.to_period("M")
    last = m.sort_values("trade_date").groupby(["ticker", "ym"]).tail(1)
    feb = last[last["ym"].dt.month == 2].assign(year=lambda x: x.ym.dt.year)[["ticker", "year", "close_adj"]]
    apr = last[last["ym"].dt.month == 4].assign(year=lambda x: x.ym.dt.year)[["ticker", "year", "close_adj"]]
    r = feb.merge(apr, on=["ticker", "year"], suffixes=("_feb", "_apr"))
    r["ret"] = r["close_adj_apr"] / r["close_adj_feb"] - 1
    r["fiscal_year"] = r["year"] - 1
    return r[["ticker", "fiscal_year", "ret"]]


def winsor(s: pd.Series, lo=0.01, hi=0.99) -> pd.Series:
    return s.clip(s.quantile(lo), s.quantile(hi))


def t1(d: pd.DataFrame) -> pd.DataFrame:
    preds = []
    for y in range(2018, 2024):
        tr, te = d[d.fiscal_year < y], d[d.fiscal_year == y]
        X_tr, X_te = tr[FEATS].copy(), te[FEATS].copy()
        med = X_tr.median()
        X_tr, X_te = X_tr.fillna(med), X_te.fillna(med)
        for c in FEATS:  # winsorise continuous features on training bounds
            if c not in ("loss_sp", "prior_down5"):
                lo, hi = X_tr[c].quantile(0.01), X_tr[c].quantile(0.99)
                X_tr[c], X_te[c] = X_tr[c].clip(lo, hi), X_te[c].clip(lo, hi)
        mu, sd = X_tr.mean(), X_tr.std().replace(0, 1)
        lr = LogisticRegression(C=1e6, max_iter=2000).fit((X_tr - mu) / sd, tr["down5"])
        p = lr.predict_proba((X_te - mu) / sd)[:, 1]
        preds.append(te.assign(p_down5=p, base_rate=tr["down5"].mean()))
    return pd.concat(preds)


def fm_slope(df: pd.DataFrame, x: str, y: str = "exret") -> dict:
    slopes = []
    for _, g in df.groupby("fiscal_year"):
        g = g.dropna(subset=[x, y])
        X = np.column_stack([np.ones(len(g)), g[x]])
        slopes.append(np.linalg.lstsq(X, g[y], rcond=None)[0][1])
    s = np.array(slopes)
    t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
    return {"years": len(s), "mean_slope": s.mean(), "t": t, "p": 2 * norm.sf(abs(t)), "years_negative": int((s < 0).sum())}


def pooled_fe_cluster_year(df: pd.DataFrame, x: str, y: str = "exret") -> dict:
    g = df.dropna(subset=[x, y]).copy()
    for c in (x, y):
        g[c] = g[c] - g.groupby("fiscal_year")[c].transform("mean")
    X, Y = g[[x]].to_numpy(float), g[y].to_numpy(float)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    u = Y - X @ b
    ids = pd.factorize(g["fiscal_year"])[0]
    G = ids.max() + 1
    sc = np.bincount(ids, X[:, 0] * u, G)
    inv = 1 / (X[:, 0] @ X[:, 0])
    se = np.sqrt(inv * (sc @ sc) * inv * G / (G - 1))
    t = b[0] / se
    return {"coef": b[0], "t": t, "p": 2 * norm.sf(abs(t)), "clusters": G, "n": len(g)}


def main() -> None:
    d = panel().merge(window_returns(), on=["ticker", "fiscal_year"], how="inner")
    d["ret_w"] = d.groupby("fiscal_year")["ret"].transform(winsor)
    d["exret"] = d["ret_w"] - d.groupby("fiscal_year")["ret_w"].transform("mean")
    d["adj_w"] = d.groupby("fiscal_year")["adj_to_assets_sp"].transform(winsor)
    print("sample with returns:", len(d), "| down5 rate:", round(d.down5.mean(), 3), "| years:", sorted(d.fiscal_year.unique()))

    p = t1(d)
    auc = roc_auc_score(p["down5"], p["p_down5"])
    auc_prior = roc_auc_score(p["down5"], p["prior_down5"] + 1e-9 * p["roa_sp"].rank())
    brier = np.mean((p["p_down5"] - p["down5"]) ** 2)
    brier_ref = np.mean((p["base_rate"] - p["down5"]) ** 2)
    print(f"\nT1  OOS 2018-2023: n={len(p)}, AUC={auc:.3f} (prior_down5 alone {auc_prior:.3f}), "
          f"Brier skill={1 - brier / brier_ref:.3f}  -> {'PASS' if auc >= 0.65 and brier < brier_ref else 'FAIL'}")
    by_year = p.groupby("fiscal_year").apply(lambda g: pd.Series({"n": len(g), "rate": g.down5.mean(),
                                              "auc": roc_auc_score(g.down5, g.p_down5) if g.down5.nunique() > 1 else np.nan}))
    print(by_year.round(3).to_string())
    full = LogisticRegression(C=1e6, max_iter=2000)
    X = d[FEATS].fillna(d[FEATS].median())
    Xs = (X - X.mean()) / X.std()
    full.fit(Xs, d["down5"])
    print("standardised coefficients (full sample, descriptive):", dict(zip(FEATS, np.round(full.coef_[0], 3))))

    t2_fm, t2_pool = fm_slope(d, "adj_w"), pooled_fe_cluster_year(d, "adj_w")
    print(f"\nT2  realised adj/assets -> Feb-Apr excess return: FM {t2_fm} | pooled {t2_pool}")

    p["exret"] = d.set_index(["ticker", "fiscal_year"]).loc[pd.MultiIndex.from_frame(p[["ticker", "fiscal_year"]]), "exret"].to_numpy()
    p["p_rank"] = p.groupby("fiscal_year")["p_down5"].rank(pct=True)
    t3_fm, t3_pool = fm_slope(p, "p_rank"), pooled_fe_cluster_year(p, "p_rank")
    top = p["p_rank"] > 2 / 3
    spread = p.groupby("fiscal_year").apply(lambda g: g.loc[g.p_rank > 2 / 3, "exret"].mean() - g.loc[g.p_rank <= 2 / 3, "exret"].mean())
    verdict = "PASS" if (t3_pool["coef"] < 0 and t3_pool["p"] < 0.05 and t3_fm["years_negative"] >= 4) else "FAIL"
    print(f"\nT3  predicted P(down5) rank -> Feb-Apr excess return: FM {t3_fm} | pooled {t3_pool} -> {verdict}")
    print("top-tercile minus rest, by year (pp):", (spread * 100).round(2).to_dict(), "| mean", round(spread.mean() * 100, 2))
    p.to_csv(OUT / "05_oos_predictions.csv", index=False)
    pd.DataFrame([{"test": "T1", "auc": auc, "auc_prior_only": auc_prior, "brier_skill": 1 - brier / brier_ref},
                  {"test": "T2_fm", **t2_fm}, {"test": "T2_pooled", **t2_pool},
                  {"test": "T3_fm", **t3_fm}, {"test": "T3_pooled", **t3_pool},
                  {"test": "T3_spread_mean_pp", "coef": spread.mean() * 100}]).to_csv(OUT / "05_results.csv", index=False)


if __name__ == "__main__":
    main()
