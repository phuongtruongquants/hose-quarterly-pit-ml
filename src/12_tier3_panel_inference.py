"""Tier 3 cross-sectional inference (ethics form signed 8 December 2026), run on 15 December 2026.

The form planned "Fama-MacBeth / two-way clustered regressions" for its two conditional hypotheses. This script
applies that method to the frozen Stage 2 scores. It was first run AFTER the portfolio results were known.

Main specification  y ~ z_Base + dz, with dz = z_Qtr - z_Base. The dz coefficient, its error and its p-value are
identical to those on z_Qtr in y ~ z_Base + z_Qtr; only the z_Base coefficient changes meaning.
Reads frozen inputs only. Writes outputs/tables/table_tier3_*.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from panel_inference_estimators import hac_mean, monthly_slopes, ols_hac, pooled_month_fe, rank_center

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"
MODELS = {"Fixed Rule": "score_nonml", "Elastic Net": "score_elasticnet", "Boosted Trees": "score_histgbdt"}
KEYS = ["formation_date", "ticker"]
ANN = 1200.0  # monthly fraction -> per cent a year
N_BOOT = 4999


def load_panel() -> pd.DataFrame:
    a = pd.read_parquet(ROOT / "data/diagnostics/arm_a_oos_predictions.parquet")
    b = pd.read_parquet(ROOT / "data/diagnostics/arm_b_oos_predictions.parquet")
    extra = ["raw_roe_novelty", "raw_margin_novelty"]
    m = a[KEYS + ["ret_next_1m", "adtv_60d_med", "annual_report_age_days", *MODELS.values()]].merge(
        b[KEYS + [*MODELS.values(), *extra]], on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == 13074 and m["formation_date"].nunique() == 72, "frozen panel changed"
    m = m.sort_values(KEYS).reset_index(drop=True)
    by = m.groupby("formation_date")
    m["y_win"] = by["ret_next_1m"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    m["y_raw"] = m["ret_next_1m"]
    m["y_rank"] = by["ret_next_1m"].transform(rank_center)
    for name, col in MODELS.items():
        m[f"{name}|base"] = by[f"{col}_a"].transform(rank_center)
        m[f"{name}|qtr"] = by[f"{col}_b"].transform(rank_center)
        m[f"{name}|dz"] = m[f"{name}|qtr"] - m[f"{name}|base"]
    # Conditioning variables for the two hypotheses in the ethics form.
    m["liquidity"] = by["adtv_60d_med"].transform(rank_center)
    novelty = [m.assign(v=m[c].abs()).groupby("formation_date")["v"].transform(rank_center) for c in extra]
    m["novelty"] = pd.concat(novelty, axis=1).mean(axis=1).fillna(0.0)
    return m


def main_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target, scale in (("y_win", ANN), ("y_raw", ANN), ("y_rank", 1.0)):
        for name in MODELS:
            base, qtr, dz = (f"{name}|{s}" for s in ("base", "qtr", "dz"))
            full = monthly_slopes(m, target, [base, dz])
            swap = monthly_slopes(m, target, [qtr])[qtr] - monthly_slopes(m, target, [base])[base]
            alone = monthly_slopes(m, target, [dz])[dz]
            b, d, s, o = (hac_mean(x) for x in (full[base], full[dz], swap, alone))
            p = pooled_month_fe(m, target, [base, dz], dz, N_BOOT if target == "y_win" else 0)
            row = {"target": target, "model": name, "n_obs": len(m), "n_months": 72,
                   "corr_base_qtr": m[base].corr(m[qtr]), "corr_base_dz": m[base].corr(m[dz]), "sd_dz": m[dz].std()}
            for tag, r in (("b_base", b), ("b_dz", d), ("replace_slope", s), ("dz_alone", o)):
                row |= {tag: r["coef"] * scale, f"{tag}_se": r["se"] * scale, f"{tag}_t": r["t"], f"{tag}_p": r["p"]}
            row["b_dz_per_sd"] = row["b_dz"] * row["sd_dz"]
            row["b_dz_mde80"] = 2.8016 * row["b_dz_se"]
            for c in ("coef", "naive_se", "firm_se", "time_se", "cgm_se"):
                row[f"panel_{c}"] = p[c] * scale
            row |= {f"panel_{c}": p.get(c) for c in ("naive_t", "cgm_t", "cgm_p", "wild_p", "wild_reps")}
            years = full.index.year
            for lo in (2020, 2022, 2024):
                r = hac_mean(full[dz][(years >= lo) & (years <= lo + 1)])
                row |= {f"b_dz_{lo}_{lo + 1}": r["coef"] * scale, f"b_dz_{lo}_{lo + 1}_t": r["t"]}
            rows.append(row)
    out = pd.DataFrame(rows)
    out["b_dz_q_fdr_3models"] = out.groupby("target")["b_dz_p"].transform(bh)
    out["replace_slope_q_fdr_3models"] = out.groupby("target")["replace_slope_p"].transform(bh)
    return out


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values."""
    s = p.sort_values(ascending=False)
    q = (s * len(s) / np.arange(len(s), 0, -1)).cummin().clip(upper=1)
    return q.reindex(p.index)


def conditional_table(m: pd.DataFrame) -> pd.DataFrame:
    """Ethics-form H1 (older annual report, novelty) and H2 (liquidity): does the dz slope vary?

    Novelty and liquidity vary across firms, so they enter as interactions (slope change across the full ranking).
    Annual-report age is nearly common to all firms in a month, so stale and fresh months are compared,
    using the same 240-day cut-off as Table 4.3.
    """
    stale = m.groupby("formation_date")["annual_report_age_days"].median() >= 240
    rows = []
    for name in MODELS:
        base, dz = f"{name}|base", f"{name}|dz"
        s = monthly_slopes(m, "y_win", [base, dz])[dz]
        flag = stale.reindex(s.index).to_numpy()
        old, new = hac_mean(s[flag]), hac_mean(s[~flag])
        t = (old["coef"] - new["coef"]) / np.hypot(old["se"], new["se"])
        rows.append({"model": name, "condition": "H1 stale minus fresh annual report", "coef": (old["coef"] - new["coef"]) * ANN,
                     "t": t, "p": 2 * norm.sf(abs(t)), "stale_slope": old["coef"] * ANN, "fresh_slope": new["coef"] * ANN,
                     "stale_months": int(flag.sum())})
        for label, mod in (("H1 novelty", "novelty"), ("H2 liquidity", "liquidity")):
            xs = [base, dz, mod, "x"]
            d = m.assign(x=m[dz] * m[mod])
            r, p = hac_mean(monthly_slopes(d, "y_win", xs)["x"]), pooled_month_fe(d, "y_win", xs, "x")
            rows.append({"model": name, "condition": label, "coef": r["coef"] * ANN, "t": r["t"], "p": r["p"], "cgm_t": p["cgm_t"]})
    out = pd.DataFrame(rows)
    out["q_fdr_9"] = bh(out["p"])
    return out


def portfolio_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Where the Quarterly - Baseline gain sits, and the 2020-2023 window used to compare with Tran et al. (2026)."""
    ff = pd.read_parquet(ROOT / "data/clean/vn_ff4_monthly.parquet")[["formation_date", "MKT_VW_RF", "SMB", "HML", "MOM"]]
    legs, windows = [], []
    for name, col in MODELS.items():
        a, b = (pd.read_csv(TABLES / f"{arm}_monthly_{col}.csv", parse_dates=["formation_date"]) for arm in ("arm_a_v2", "arm_b"))
        d = a.merge(b, on="formation_date", suffixes=("_a", "_b")).merge(ff, on="formation_date", how="left")
        series = {"top_fifth_gross": d.q5_ret_b - d.q5_ret_a, "bottom_fifth_avoided_gross": d.q1_ret_a - d.q1_ret_b,
                  "top_fifth_net": d.net_ret_tiered_b - d.net_ret_tiered_a}
        for leg, s in series.items():
            r = hac_mean(s, small_sample=True)
            legs.append({"model": name, "leg": leg, "ann_pct": r["coef"] * ANN, "t": r["t"], "p": r["p"]})
        for label, lo, hi in (("2020-2023", 2020, 2023), ("2024-2025", 2024, 2025), ("2020-2025", 2020, 2025)):
            w = d[d.formation_date.dt.year.between(lo, hi)]
            s = w.net_ret_tiered_b - w.net_ret_tiered_a
            r, f = hac_mean(s, small_sample=True), ols_hac(s, w[["MKT_VW_RF", "SMB", "HML", "MOM"]])
            windows.append({"model": name, "window": label, "months": len(w), "base_net": w.net_ret_tiered_a.mean() * ANN,
                            "qtr_net": w.net_ret_tiered_b.mean() * ANN, "delta_net": r["coef"] * ANN, "t": r["t"], "p": r["p"],
                            "delta_ff4_alpha": f["coef"] * ANN, "ff4_t": f["t"]})
    return pd.DataFrame(legs), pd.DataFrame(windows)


def main() -> None:
    m = load_panel()
    res, cond = main_table(m), conditional_table(m)
    legs, windows = portfolio_tables()
    for name, df in (("panel_inference", res), ("conditional", cond), ("portfolio_legs", legs), ("window_2020_2023", windows)):
        df.to_csv(TABLES / f"table_tier3_{name}.csv", index=False)
        print(f"\n== {name}\n", df.round(4).T.to_string() if name == "panel_inference" else df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
