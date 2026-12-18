"""Stage 2 Prep Pipeline (100% real data already on disk — zero Stage 1 overwrites):
  - Module A: Monthly Vietnam 1Y Gov Bond Risk-Free Rate (`data/clean/vn_rf_monthly.parquet`)
  - Module B: Cash Dividend Total-Return Audit (`data/diagnostics/total_return_dividend_audit.csv`)
  - Module C: Self-Contained Vietnam 4-Factor Model VN-FF4 (`data/clean/vn_ff4_monthly.parquet`)
  - Module D: Clean Non-Financial HOSE Earnings Drift (`outputs/tables/table_nonfin_event_drift.csv`,
              `outputs/figures/fig1_nonfin_event_drift.png`)
  - Module E: Clean Non-Financial Arm 0 Baseline with real Rf, CAPM & VN-FF4 alpha, Break-Even TC*
              (`outputs/tables/table_nonfin_arm0_baseline.csv`, `table_nonfin_arm0_by_regime.csv`,
               `nonfin_arm0_fold_audit.csv`, `nonfin_arm0_monthly_*.csv`)
  - Module F: 48-Filing Vendor Audit Timestamp Overwrite Figure
              (`outputs/figures/fig2_audit_timestamp_overwrites.png`)
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
AUX_DIR = ROOT / "data" / "raw_auxiliary"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
AUDIT_DIR = ROOT / "outputs" / "audit"


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


proto = _load_mod("proto_mod", "src/02_event_drift_and_prototype.py")
contract = _load_mod("fin_contract", "src/03_financial_schema_contract.py")


# ---------------------------------------------------------------------------
# MODULE A: MONTHLY VIETNAM 1Y GOV BOND RISK-FREE RATE
# ---------------------------------------------------------------------------
def build_vn_rf_monthly(fiin_path: Path) -> pd.DataFrame:
    rf_daily = contract.load_fiin_data1_rf(fiin_path)
    rf_daily = rf_daily.sort_values("trade_date").reset_index(drop=True)
    rf_daily["ym"] = rf_daily["trade_date"].dt.to_period("M")

    me = rf_daily.groupby("ym", as_index=False).last()
    full_idx = pd.period_range(me["ym"].min(), me["ym"].max(), freq="M")
    me = me.set_index("ym").reindex(full_idx).ffill().reset_index().rename(columns={"index": "ym"})
    me["year_month"] = me["ym"].astype(str)
    me = me[["year_month", "trade_date", "rf_1y_ann_pct", "rf_monthly"]].copy()

    out_path = CLEAN_DIR / "vn_rf_monthly.parquet"
    me.to_parquet(out_path, index=False)
    print(
        f"[Module A - Rf] Built {len(me)} months ({me['year_month'].min()}..{me['year_month'].max()}), "
        f"mean 1Y yield={me['rf_1y_ann_pct'].mean():.2f}% (min={me['rf_1y_ann_pct'].min():.2f}%, "
        f"max={me['rf_1y_ann_pct'].max():.2f}%) -> {out_path.name}"
    )
    return me


# ---------------------------------------------------------------------------
# MODULE B: CASH DIVIDEND TOTAL-RETURN AUDIT (Close_Adjusted vs Raw + CashDiv)
# ---------------------------------------------------------------------------
def run_cash_dividend_audit(
    fiin_path: Path, hose_nf: pd.DataFrame, nonfin_tickers: list[str]
) -> pd.DataFrame:
    divs = contract.load_fiin_data1_cash_dividends(fiin_path, tickers=nonfin_tickers)
    divs = divs[
        (divs["exright_date"] >= "2016-01-05")
        & (divs["exright_date"] <= "2025-12-31")
        & (divs["cash_div_vnd"] >= 500.0)
    ].copy()
    # Aggregate same-day cash dividends for a ticker
    divs = (
        divs.groupby(["organ_code", "exright_date"], as_index=False)["cash_div_vnd"]
        .sum()
        .rename(columns={"organ_code": "ticker", "exright_date": "trade_date"})
    )

    px = hose_nf[["ticker", "trade_date", "close_raw", "close_adj", "ret_adj"]].sort_values(
        ["ticker", "trade_date"]
    ).copy()
    px["prev_close_raw"] = px.groupby("ticker")["close_raw"].shift(1)
    px["prev_close_adj"] = px.groupby("ticker")["close_adj"].shift(1)

    m = px.merge(divs, on=["ticker", "trade_date"], how="inner")
    m = m[(m["prev_close_raw"] > 0) & (m["close_raw"] > 0) & m["ret_adj"].notna()].copy()

    m["ret_raw"] = m["close_raw"] / m["prev_close_raw"] - 1.0
    m["ret_total_cashdiv"] = (m["close_raw"] + m["cash_div_vnd"]) / m["prev_close_raw"] - 1.0
    m["div_yield_pct"] = 100.0 * m["cash_div_vnd"] / m["prev_close_raw"]

    # Keep clean pure-cash-dividend ex-dates (no simultaneous stock split/bonus issue distorting raw price)
    clean = m[
        (m["ret_raw"].abs() < 0.25)
        & (m["ret_total_cashdiv"].abs() < 0.10)
        & (m["div_yield_pct"] >= 1.0)
        & (m["div_yield_pct"] <= 20.0)
    ].copy()
    clean["err_vs_total_bps"] = (clean["ret_adj"] - clean["ret_total_cashdiv"]).abs() * 10000.0
    clean["err_vs_raw_bps"] = (clean["ret_adj"] - clean["ret_raw"]).abs() * 10000.0
    clean["matches_total_within_25bps"] = clean["err_vs_total_bps"] <= 25.0
    clean["matches_raw_within_25bps"] = clean["err_vs_raw_bps"] <= 25.0

    out_path = DIAG_DIR / "total_return_dividend_audit.csv"
    clean.sort_values(["trade_date", "ticker"]).to_csv(out_path, index=False, encoding="utf-8-sig")

    med_tot = float(clean["err_vs_total_bps"].median()) if len(clean) else np.nan
    med_raw = float(clean["err_vs_raw_bps"].median()) if len(clean) else np.nan
    pct_tot = float(100.0 * clean["matches_total_within_25bps"].mean()) if len(clean) else np.nan
    pct_raw = float(100.0 * clean["matches_raw_within_25bps"].mean()) if len(clean) else np.nan
    print(
        f"[Module B - Dividend Audit] {len(clean):,} clean non-fin cash-dividend ex-dates (div yield 1%-20%): "
        f"median |ret_adj - ret_total_div| = {med_tot:.2f} bps ({pct_tot:.1f}% within 25 bps) vs "
        f"median |ret_adj - ret_raw| = {med_raw:.2f} bps ({pct_raw:.1f}% within 25 bps) -> {out_path.name}"
    )
    return clean


# ---------------------------------------------------------------------------
# MODULE C: SELF-CONTAINED VIETNAM 4-FACTOR MODEL (VN-FF4)
# ---------------------------------------------------------------------------
def _vw_return(df: pd.DataFrame) -> float:
    w = df["market_cap_vnd"].values
    r = df["ret_next_1m"].values
    s = np.sum(w)
    if s <= 0 or len(df) == 0:
        return np.nan
    return float(np.sum(w * r) / s)


def build_vn_ff4_monthly(
    panel_nf: pd.DataFrame, rf_monthly_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rf_map = rf_monthly_df.set_index("year_month")["rf_monthly"].to_dict()
    df = panel_nf.copy()
    df["form_ym"] = df["formation_date"].dt.to_period("M").astype(str)
    df["ret_ym"] = df["return_end_date"].dt.to_period("M").astype(str)
    df["bm"] = np.where(df["pb"] > 0, 1.0 / df["pb"], np.nan)

    rows = []
    for dt, g in df.groupby("formation_date", sort=True):
        if dt < pd.Timestamp("2016-06-01"):
            continue
        g_base = g[(g["market_cap_vnd"] > 0) & g["ret_next_1m"].notna()].copy()
        if len(g_base) < 20:
            continue

        # Size median breakpoint (strictly at formation_date t)
        sz_med = g_base["market_cap_vnd"].median()
        g_base["sz"] = np.where(g_base["market_cap_vnd"] <= sz_med, "S", "B")

        # 2x3 Size x Value (B/M = 1/PB)
        g_bm = g_base[g_base["bm"].notna()].copy()
        if len(g_bm) < 18:
            continue
        q30_bm, q70_bm = g_bm["bm"].quantile([0.30, 0.70]).values
        g_bm["val"] = np.where(g_bm["bm"] <= q30_bm, "L", np.where(g_bm["bm"] >= q70_bm, "H", "N"))

        buckets_bm = {
            (s, v): _vw_return(g_bm[(g_bm["sz"] == s) & (g_bm["val"] == v)])
            for s in ("S", "B")
            for v in ("L", "N", "H")
        }
        smb = np.nanmean([buckets_bm[("S", "L")], buckets_bm[("S", "N")], buckets_bm[("S", "H")]]) - np.nanmean(
            [buckets_bm[("B", "L")], buckets_bm[("B", "N")], buckets_bm[("B", "H")]]
        )
        hml = np.nanmean([buckets_bm[("S", "H")], buckets_bm[("B", "H")]]) - np.nanmean(
            [buckets_bm[("S", "L")], buckets_bm[("B", "L")]]
        )

        # 2x3 Size x Momentum (ret_12m_skip1m)
        g_mom = g_base[g_base["ret_12m_skip1m"].notna()].copy()
        if len(g_mom) >= 18:
            q30_m, q70_m = g_mom["ret_12m_skip1m"].quantile([0.30, 0.70]).values
            g_mom["mom"] = np.where(
                g_mom["ret_12m_skip1m"] <= q30_m, "D", np.where(g_mom["ret_12m_skip1m"] >= q70_m, "U", "M")
            )
            buckets_mom = {
                (s, m_lbl): _vw_return(g_mom[(g_mom["sz"] == s) & (g_mom["mom"] == m_lbl)])
                for s in ("S", "B")
                for m_lbl in ("D", "U")
            }
            mom = np.nanmean([buckets_mom[("S", "U")], buckets_mom[("B", "U")]]) - np.nanmean(
                [buckets_mom[("S", "D")], buckets_mom[("B", "D")]]
            )
        else:
            mom = np.nan

        form_ym = g_base["form_ym"].iloc[0]
        ret_ym = g_base["ret_ym"].iloc[0]
        rf_m = rf_map.get(form_ym, np.nan)
        vni_ret = float(g_base["vni_ret_next_1m"].iloc[0])
        mkt_vw = _vw_return(g_base)

        rows.append(
            {
                "formation_date": dt,
                "return_end_date": g_base["return_end_date"].iloc[0],
                "form_ym": form_ym,
                "ret_ym": ret_ym,
                "n_stocks_vw": len(g_base),
                "n_stocks_bm": len(g_bm),
                "n_stocks_mom": len(g_mom),
                "RF": rf_m,
                "VNI_RET": vni_ret,
                "MKT_RF": vni_ret - rf_m,
                "MKT_VW_RF": mkt_vw - rf_m,
                "SMB": float(smb),
                "HML": float(hml),
                "MOM": float(mom) if pd.notna(mom) else np.nan,
            }
        )

    ff4 = pd.DataFrame(rows).sort_values("formation_date").reset_index(drop=True)
    # Require valid MOM (starts once 252 trading days exist, i.e., ~2017-01 onwards; keep all rows, flag)
    out_path = CLEAN_DIR / "vn_ff4_monthly.parquet"
    ff4.to_parquet(out_path, index=False)

    # Summary statistics for Full (2017-2025) and OOS (2020-2025)
    sum_rows = []
    for lbl, sub in [
        ("Full Valid FF4 (2017-2025)", ff4[ff4["formation_date"] >= "2017-01-01"]),
        ("OOS Window (2020-2025)", ff4[ff4["formation_date"] >= "2020-01-01"]),
    ]:
        for fac in ("MKT_RF", "MKT_VW_RF", "SMB", "HML", "MOM", "RF"):
            s = sub[fac].dropna()
            st = proto.hac_mean_stats(s)
            vol_ann = float(s.std(ddof=1) * np.sqrt(12.0)) if len(s) > 1 else np.nan
            sum_rows.append(
                {
                    "window": lbl,
                    "factor": fac,
                    "months": len(s),
                    "mean_monthly_pct": st["mean"] * 100.0,
                    "mean_ann_pct": st["mean"] * 12.0 * 100.0,
                    "vol_ann_pct": vol_ann * 100.0,
                    "t_hac": st["t_hac"],
                    "p_hac": st["p_hac"],
                }
            )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(DIAG_DIR / "vn_ff4_summary.csv", index=False)
    print(
        f"[Module C - VN-FF4] Built {len(ff4)} monthly factor observations "
        f"({ff4['form_ym'].min()}..{ff4['form_ym'].max()}; OOS 2020-2025 complete rows="
        f"{ff4[ff4['formation_date'] >= '2020-01-01'][['MKT_RF','SMB','HML','MOM','RF']].dropna().shape[0]})"
    )
    return ff4, sum_df


# ---------------------------------------------------------------------------
# MODULE D: CLEAN NON-FINANCIAL HOSE EARNINGS DRIFT + FIG 1
# ---------------------------------------------------------------------------
def run_nonfin_event_drift(hose_nf: pd.DataFrame, vni_df: pd.DataFrame, bb_df: pd.DataFrame) -> pd.DataFrame:
    vni = vni_df[vni_df["index_code"] == "VNINDEX"][["trade_date", "ret_index"]].rename(
        columns={"ret_index": "vni_ret"}
    )
    mkt = hose_nf[["ticker", "trade_date", "close_raw", "close_adj", "matched_val_vnd", "ret_adj"]].copy()
    mkt = mkt.sort_values(["ticker", "trade_date"])
    mkt["prior_days"] = mkt.groupby("ticker").cumcount() + 1
    mkt["adtv_60d_med"] = mkt.groupby("ticker")["matched_val_vnd"].transform(
        lambda s: s.rolling(60, min_periods=30).median()
    )
    mkt = mkt.merge(vni, on="trade_date", how="inner")
    mkt["abn_ret"] = np.where(mkt["ret_adj"].abs() <= 0.35, mkt["ret_adj"] - mkt["vni_ret"], np.nan)

    ticker_panels = {}
    for tk, g in mkt.groupby("ticker", sort=False):
        g = g.sort_values("trade_date").reset_index(drop=True)
        ticker_panels[tk] = {
            "dates": g["trade_date"].values,
            "abn_ret": g["abn_ret"].values,
            "close_raw": g["close_raw"].values,
            "prior_days": g["prior_days"].values,
            "adtv_60d_med": g["adtv_60d_med"].values,
        }

    ev = bb_df[
        bb_df["ticker"].isin(ticker_panels)
        & bb_df["period_code"].isin(["Q1", "Q2", "Q3", "Q4", "Y_PRELIM_Q4"])
        & bb_df["fiscal_year"].notna()
        & bb_df["actual_eps"].notna()
    ].copy()
    ev["event_year"] = ev["event_date"].dt.year
    ev = ev.sort_values(["ticker", "fiscal_year", "period_code", "event_date"]).drop_duplicates(
        subset=["ticker", "fiscal_year", "period_code"], keep="first"
    )
    lag = ev[["ticker", "fiscal_year", "period_code", "actual_eps"]].copy()
    lag["fiscal_year"] = lag["fiscal_year"] + 1
    lag = lag.rename(columns={"actual_eps": "actual_eps_lag4"})
    ev = ev.merge(lag, on=["ticker", "fiscal_year", "period_code"], how="left")
    ev["delta_eps"] = ev["actual_eps"] - ev["actual_eps_lag4"]
    ev = ev[(ev["event_year"] >= 2016) & (ev["event_year"] <= 2025)].copy()

    event_rows = []
    car_paths = []
    for row in ev.itertuples(index=False):
        panel = ticker_panels.get(row.ticker)
        if panel is None or pd.isna(row.effective_trade_date):
            continue
        dates = panel["dates"]
        pos = int(np.searchsorted(dates, np.datetime64(row.effective_trade_date), side="left"))
        if pos < 21 or pos + 20 >= len(dates):
            continue
        if (pd.Timestamp(dates[pos]) - pd.Timestamp(row.effective_trade_date)).days > 5:
            continue
        pre_idx = pos - 21
        if panel["prior_days"][pre_idx] < 120:
            continue
        adtv_pre = panel["adtv_60d_med"][pre_idx]
        if np.isnan(adtv_pre) or adtv_pre < 1.0e9:
            continue
        price_pre = panel["close_raw"][pre_idx]
        if np.isnan(price_pre) or price_pre <= 0:
            continue

        win_abn = panel["abn_ret"][pos - 20 : pos + 21]
        if np.isnan(win_abn).sum() > 3:
            continue
        w = np.nan_to_num(win_abn, nan=0.0)
        event_rows.append(
            {
                "ticker": row.ticker,
                "event_date": row.event_date,
                "effective_trade_date": pd.Timestamp(dates[pos]),
                "event_year": row.event_year,
                "period_code": row.period_code,
                "sue_price": row.delta_eps / price_pre if pd.notna(row.delta_eps) else np.nan,
                "surprise_pct": row.surprise_pct,
                "car_pre_m20_m1": float(w[0:20].sum()),
                "car_react_0_p1": float(w[20:22].sum()),
                "car_post_p2_p5": float(w[22:26].sum()),
                "car_post_p6_p20": float(w[26:41].sum()),
                "car_post_p2_p20": float(w[22:41].sum()),
                "car_0_p20": float(w[20:41].sum()),
            }
        )
        car_paths.append(np.cumsum(w))

    edf = pd.DataFrame(event_rows)
    car_matrix = np.vstack(car_paths)
    edf["sue_quintile"] = np.nan
    for yr, idx in edf.groupby("event_year").groups.items():
        sub = edf.loc[idx, "sue_price"].dropna()
        if len(sub) >= 25:
            lo, hi = sub.quantile(0.01), sub.quantile(0.99)
            w = sub.clip(lo, hi)
            q = pd.qcut(w.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(float)
            edf.loc[q.index, "sue_quintile"] = q

    def _spread_row(df_sub: pd.DataFrame, group_label: str, sort_type: str = "SUE Q5-Q1") -> dict:
        if sort_type == "SUE Q5-Q1":
            hi_g = df_sub[df_sub["sue_quintile"] == 5]
            lo_g = df_sub[df_sub["sue_quintile"] == 1]
        else:
            hi_g = df_sub[df_sub["surprise_pct"] > 0]
            lo_g = df_sub[df_sub["surprise_pct"] < 0]

        rec = {
            "group": group_label,
            "sort_type": sort_type,
            "n_total": len(df_sub),
            "n_hi": len(hi_g),
            "n_lo": len(lo_g),
        }
        for col, short in [
            ("car_pre_m20_m1", "pre_m20_m1"),
            ("car_react_0_p1", "react_0_p1"),
            ("car_post_p2_p5", "post_p2_p5"),
            ("car_post_p6_p20", "post_p6_p20"),
            ("car_post_p2_p20", "post_p2_p20"),
            ("car_0_p20", "total_0_p20"),
        ]:
            if len(hi_g) >= 5 and len(lo_g) >= 5:
                diff = float(hi_g[col].mean() - lo_g[col].mean())
                se = float(np.sqrt(hi_g[col].var(ddof=1) / len(hi_g) + lo_g[col].var(ddof=1) / len(lo_g)))
                t_val, p_val = stats.ttest_ind(hi_g[col], lo_g[col], equal_var=False)
                rec[f"spread_{short}"] = diff
                rec[f"se_{short}"] = se
                rec[f"t_{short}"] = float(t_val)
                rec[f"p_{short}"] = float(p_val)
            else:
                rec[f"spread_{short}"] = np.nan
                rec[f"se_{short}"] = np.nan
                rec[f"t_{short}"] = np.nan
                rec[f"p_{short}"] = np.nan
        return rec

    valid_sue = edf[edf["sue_quintile"].notna()]
    summary_rows = [_spread_row(valid_sue, "Full Sample (2016-2025)")]
    regime_specs = [
        ("Regime: 2016-2019", 2016, 2019),
        ("Regime: 2020-2021", 2020, 2021),
        ("Regime: 2022-2023", 2022, 2023),
        ("Regime: 2024-2025", 2024, 2025),
        ("Regime: 2023-2025", 2023, 2025),
    ]
    for lbl, y0, y1 in regime_specs:
        summary_rows.append(_spread_row(valid_sue[(valid_sue["event_year"] >= y0) & (valid_sue["event_year"] <= y1)], lbl))
    for yr in range(2016, 2026):
        summary_rows.append(_spread_row(valid_sue[valid_sue["event_year"] == yr], f"Year {yr}"))
    cons_df = edf[edf["surprise_pct"].notna()]
    summary_rows.append(_spread_row(cons_df, "Consensus Subset (2016-2025)", sort_type="BB Surprise Pos-Neg"))

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(TABLE_DIR / "table_nonfin_event_drift.csv", index=False)
    print(f"[Module D - Non-Fin Event Drift] {len(edf):,} liquid non-fin HOSE events ({len(valid_sue):,} YoY SUE) -> table_nonfin_event_drift.csv")

    # Publication-ready 300-DPI Figure 1
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    days_axis = np.arange(-20, 21)
    q5_curve = car_matrix[(edf["sue_quintile"] == 5).values].mean(axis=0) * 100.0
    q1_curve = car_matrix[(edf["sue_quintile"] == 1).values].mean(axis=0) * 100.0
    spread_curve = q5_curve - q1_curve

    ax0 = axes[0]
    ax0.plot(days_axis, q5_curve, label="Q5 (Top YoY EPS News)", color="#1b6ca8", linewidth=2.2)
    ax0.plot(days_axis, q1_curve, label="Q1 (Bottom YoY EPS News)", color="#c0392b", linewidth=2.2)
    ax0.plot(days_axis, spread_curve, label="Q5 − Q1 Spread", color="#2c3e50", linestyle="--", linewidth=1.9)
    ax0.axvline(0, color="black", linestyle=":", linewidth=1.2, label="t=0 (First Tradable Session)")
    ax0.axvspan(2, 20, color="#27ae60", alpha=0.07, label="Post-Drift Window [+2, +20]")
    ax0.axhline(0, color="gray", linewidth=0.7)
    ax0.set_title("A. Non-Financial HOSE Event-Time CAR [−20, +20] (2016–2025)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Trading Days Relative to Verified Announcement (t = 0)")
    ax0.set_ylabel("Cumulative Market-Adjusted Return (%)")
    ax0.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax0.grid(alpha=0.25)

    # Panel B: 4-Regime Pre-Announcement vs Post-Announcement with 95% CI error bars & t-stats
    reg_labels = ["Regime: 2016-2019", "Regime: 2020-2021", "Regime: 2022-2023", "Regime: 2024-2025"]
    reg_short = ["2016–2019\n(Pre-COVID)", "2020–2021\n(Retail Boom)", "2022–2023\n(Stress & Recov.)", "2024–2025\n(Pre-Upgrade)"]
    rdf = res_df[res_df["group"].isin(reg_labels)].set_index("group").loc[reg_labels].reset_index()

    x = np.arange(len(rdf))
    w = 0.32
    ax1 = axes[1]
    pre_vals = rdf["spread_pre_m20_m1"].values * 100.0
    pre_ci = 1.96 * rdf["se_pre_m20_m1"].values * 100.0
    post_vals = rdf["spread_post_p2_p20"].values * 100.0
    post_ci = 1.96 * rdf["se_post_p2_p20"].values * 100.0

    b1 = ax1.bar(x - w / 2, pre_vals, width=w, yerr=pre_ci, capsize=3.5, label="Pre-Ann [−20, −1] (Leakage)", color="#e67e22", alpha=0.9)
    b2 = ax1.bar(x + w / 2, post_vals, width=w, yerr=post_ci, capsize=3.5, label="Post-Drift [+2, +20] (PEAD)", color="#27ae60", alpha=0.9)
    ax1.axhline(0, color="black", linewidth=0.8)

    for i in range(len(rdf)):
        t_pre = rdf.loc[i, "t_pre_m20_m1"]
        t_post = rdf.loc[i, "t_post_p2_p20"]
        y_pre = pre_vals[i] + pre_ci[i] + 0.25 if pre_vals[i] >= 0 else pre_vals[i] - pre_ci[i] - 0.55
        y_post = post_vals[i] + post_ci[i] + 0.25 if post_vals[i] >= 0 else post_vals[i] - post_ci[i] - 0.55
        ax1.text(x[i] - w / 2, y_pre, f"t={t_pre:.1f}", ha="center", va="bottom", fontsize=7.8, color="#a04000", fontweight="bold")
        ax1.text(x[i] + w / 2, y_post, f"t={t_post:.1f}", ha="center", va="bottom", fontsize=7.8, color="#196f3d", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_short, fontsize=8.8)
    ax1.set_title("B. Pre-Leakage vs. Post-Drift Attenuation by Regime (±95% CI)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Q5 − Q1 CAR Spread (%)")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_path = FIG_DIR / "fig1_nonfin_event_drift.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved {fig_path}")
    return res_df


# ---------------------------------------------------------------------------
# MODULE E: CLEAN NON-FINANCIAL ARM 0 BASELINE WITH REAL Rf, VN-FF4 & TC*
# ---------------------------------------------------------------------------
def _ff_alpha_hac(excess_ret: pd.Series, factors_df: pd.DataFrame, factor_cols: list[str], maxlags: int = 3) -> dict:
    df = pd.concat([excess_ret.rename("y"), factors_df[factor_cols]], axis=1).dropna()
    n = len(df)
    if n < len(factor_cols) + 6:
        return {"alpha_ann": np.nan, "alpha_t_hac": np.nan, "alpha_p_hac": np.nan, "beta_mkt": np.nan}
    X = np.column_stack([np.ones(n), df[factor_cols].values])
    beta, _se, t_vals, p_vals = proto._ols_newey_west(df["y"].values, X, maxlags=maxlags)
    return {
        "alpha_ann": float(beta[0] * 12.0),
        "alpha_t_hac": float(t_vals[0]),
        "alpha_p_hac": float(p_vals[0]),
        "beta_mkt": float(beta[1]),
    }


def summarize_nonfin_portfolio(port_df: pd.DataFrame, ff4_df: pd.DataFrame, label: str, method: str) -> dict:
    p = port_df.merge(
        ff4_df[["formation_date", "RF", "MKT_RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
        on="formation_date",
        how="left",
    )
    n = len(p)
    ic_st = proto.hac_mean_stats(p["rank_ic"])
    mean_to = float(p["turnover_one_way"].mean())
    gross_ann = float(p["gross_ret"].mean() * 12.0)
    rf_ann = float(p["RF"].mean() * 12.0)
    vni_ann = float(p["vni_ret"].mean() * 12.0)

    out = {
        "window": label,
        "method": method,
        "months": n,
        "mean_n_elig": float(p["n_eligible"].mean()),
        "mean_n_hold": float(p["n_holdings"].mean()),
        "mean_rank_ic": ic_st["mean"],
        "rank_ic_t_hac": ic_st["t_hac"],
        "mean_roc_auc": float(p["roc_auc"].mean()),
        "mean_turnover_1way": mean_to,
        "gross_ret_ann": gross_ann,
        "rf_ann": rf_ann,
        "vni_ret_ann": vni_ann,
    }

    for bps in (15, 30, 50):
        nr = p[f"net_ret_{bps}bps"]
        ex_rf = nr - p["RF"]
        ann_net = float(nr.mean() * 12.0)
        vol_ex = float(ex_rf.std(ddof=1) * np.sqrt(12.0))
        out[f"net_ret_{bps}bps_ann"] = ann_net
        out[f"excess_sharpe_{bps}bps"] = float((ex_rf.mean() * 12.0) / vol_ex) if vol_ex > 0 else np.nan
        if bps == 30:
            capm = _ff_alpha_hac(ex_rf, p, ["MKT_RF"])
            ff4 = _ff_alpha_hac(ex_rf, p, ["MKT_RF", "SMB", "HML", "MOM"])
            sp_vni = proto.hac_mean_stats(nr - p["vni_ret"])
            out["mdd_30bps"] = proto.max_drawdown(nr)
            out["excess_vni_30bps_ann"] = sp_vni["mean"] * 12.0
            out["excess_vni_30bps_t_hac"] = sp_vni["t_hac"]
            out["capm_alpha_30bps_ann"] = capm["alpha_ann"]
            out["capm_alpha_30bps_t_hac"] = capm["alpha_t_hac"]
            out["capm_beta_30bps"] = capm["beta_mkt"]
            out["ff4_alpha_30bps_ann"] = ff4["alpha_ann"]
            out["ff4_alpha_30bps_t_hac"] = ff4["alpha_t_hac"]

    # Exact Break-Even One-Way Trading Cost TC* (bps)
    # 1) TC*_vs_VNI: where mean(gross_ret - vni_ret) - 2 * (TC*/10000) * mean(TO) == 0
    gross_spread_vni_m = float((p["gross_ret"] - p["vni_ret"]).mean())
    out["breakeven_tc_vs_vni_bps"] = (
        (gross_spread_vni_m / (2.0 * mean_to)) * 10000.0 if mean_to > 0 else np.nan
    )
    # 2) TC*_FF4: exact linear OLS break-even where VN-FF4 alpha(net - RF) == 0
    ff4_gross = _ff_alpha_hac(p["gross_ret"] - p["RF"], p, ["MKT_RF", "SMB", "HML", "MOM"])
    ff4_to = _ff_alpha_hac(p["turnover_one_way"], p, ["MKT_RF", "SMB", "HML", "MOM"])
    if pd.notna(ff4_gross["alpha_ann"]) and pd.notna(ff4_to["alpha_ann"]) and ff4_to["alpha_ann"] > 0:
        out["breakeven_tc_ff4_alpha_bps"] = (ff4_gross["alpha_ann"] / (2.0 * ff4_to["alpha_ann"])) * 10000.0
    else:
        out["breakeven_tc_ff4_alpha_bps"] = np.nan
    return out


def run_nonfin_arm0_baseline(
    panel_nf: pd.DataFrame, ff4_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    std_panel = proto.cross_sectional_standardize(panel_nf, proto.FEATURE_COLS_ARM0)
    std_panel["score_nonml"] = (
        std_panel["ret_12m_skip1m"]
        - std_panel["ret_1m"]
        - std_panel["vol_60d"]
        - std_panel["pb"]
        + std_panel["log_adtv_60d"]
    ) / 5.0

    oos_years = [2020, 2021, 2022, 2023, 2024, 2025]
    oos_chunks = []
    fold_audit_rows = []
    en_grid = [(c, l1) for c in (0.01, 0.1, 1.0) for l1 in (0.2, 0.5, 0.8)]
    gb_grid = [(d, lr, l2) for d in (2, 3) for lr in (0.03, 0.05) for l2 in (1.0, 10.0)]

    for yr in oos_years:
        test_df = std_panel[std_panel["formation_date"].dt.year == yr].copy()
        if test_df.empty:
            continue
        first_test_date = test_df["formation_date"].min()
        train_df = std_panel[
            (std_panel["formation_date"] >= "2017-01-01")
            & (std_panel["return_end_date"] <= first_test_date)
        ].copy()
        assert train_df["return_end_date"].max() <= first_test_date, "Look-ahead leak detected!"

        best_en_score, best_en_params = -999.0, (0.1, 0.5)
        for c_val, l1_val in en_grid:
            clf = LogisticRegression(
                penalty="elasticnet", solver="saga", C=c_val, l1_ratio=l1_val, max_iter=2000, random_state=42
            )
            sc = proto._eval_cv_rank_ic(clf, train_df, proto.FEATURE_COLS_ARM0)
            if pd.notna(sc) and sc > best_en_score:
                best_en_score, best_en_params = sc, (c_val, l1_val)

        en_final = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=best_en_params[0],
            l1_ratio=best_en_params[1],
            max_iter=2000,
            random_state=42,
        )
        en_final.fit(train_df[proto.FEATURE_COLS_ARM0].values, train_df["y_above_med"].values)
        en_converged = bool(np.all(en_final.n_iter_ < 2000))
        test_df["score_elasticnet"] = en_final.predict_proba(test_df[proto.FEATURE_COLS_ARM0].values)[:, 1]

        best_gb_score, best_gb_params = -999.0, (2, 0.03, 10.0)
        for d_val, lr_val, l2_val in gb_grid:
            clf = HistGradientBoostingClassifier(
                max_depth=d_val,
                learning_rate=lr_val,
                l2_regularization=l2_val,
                max_iter=150,
                random_state=42,
            )
            sc = proto._eval_cv_rank_ic(clf, train_df, proto.FEATURE_COLS_ARM0)
            if pd.notna(sc) and sc > best_gb_score:
                best_gb_score, best_gb_params = sc, (d_val, lr_val, l2_val)

        gb_final = HistGradientBoostingClassifier(
            max_depth=best_gb_params[0],
            learning_rate=best_gb_params[1],
            l2_regularization=best_gb_params[2],
            max_iter=150,
            random_state=42,
        )
        gb_final.fit(train_df[proto.FEATURE_COLS_ARM0].values, train_df["y_above_med"].values)
        test_df["score_histgbdt"] = gb_final.predict_proba(test_df[proto.FEATURE_COLS_ARM0].values)[:, 1]

        fold_audit_rows.append(
            {
                "oos_year": yr,
                "train_rows": len(train_df),
                "train_months": int(train_df["formation_date"].nunique()),
                "train_max_return_end_date": str(train_df["return_end_date"].max().date()),
                "test_first_formation_date": str(first_test_date.date()),
                "test_months": int(test_df["formation_date"].nunique()),
                "en_best_C": best_en_params[0],
                "en_best_l1": best_en_params[1],
                "en_converged": en_converged,
                "en_n_iter": int(np.max(en_final.n_iter_)),
                "gb_best_depth": best_gb_params[0],
                "gb_best_lr": best_gb_params[1],
                "gb_best_l2": best_gb_params[2],
            }
        )
        oos_chunks.append(test_df)

    oos_df = pd.concat(oos_chunks, ignore_index=True)
    # Save exact OOS universe ticker list for unit-test audit
    oos_df[["formation_date", "ticker"]].to_parquet(
        DIAG_DIR / "nonfin_arm0_oos_universe.parquet", index=False
    )

    fold_audit_df = pd.DataFrame(fold_audit_rows)
    fold_audit_df.to_csv(TABLE_DIR / "nonfin_arm0_fold_audit.csv", index=False)

    full_rows = []
    regime_rows = []
    regimes = [
        ("2020-2021 (Retail Boom)", 2020, 2021),
        ("2022-2023 (Stress & Recovery)", 2022, 2023),
        ("2024-2025 (Recent 2Y)", 2024, 2025),
        ("2023-2025 (Recent 3Y)", 2023, 2025),
    ]
    for method_name, col in [
        ("Non-ML Scoring Rule", "score_nonml"),
        ("Elastic Net Logistic", "score_elasticnet"),
        ("Shallow HistGBDT", "score_histgbdt"),
    ]:
        port = proto.compute_top_quintile_portfolio(oos_df, col)
        port.to_csv(TABLE_DIR / f"nonfin_arm0_monthly_{col}.csv", index=False)
        full_rows.append(summarize_nonfin_portfolio(port, ff4_df, "Full OOS (2020-2025)", method_name))
        for r_label, y0, y1 in regimes:
            sub = port[(port["formation_date"].dt.year >= y0) & (port["formation_date"].dt.year <= y1)]
            regime_rows.append(summarize_nonfin_portfolio(sub, ff4_df, r_label, method_name))

    full_df = pd.DataFrame(full_rows)
    regime_df = pd.DataFrame(regime_rows)
    full_df.to_csv(TABLE_DIR / "table_nonfin_arm0_baseline.csv", index=False)
    regime_df.to_csv(TABLE_DIR / "table_nonfin_arm0_by_regime.csv", index=False)
    print("[Module E - Non-Fin Arm 0] Saved table_nonfin_arm0_baseline.csv & table_nonfin_arm0_by_regime.csv")
    return full_df, regime_df, fold_audit_df


# ---------------------------------------------------------------------------
# MODULE F: 48-FILING VENDOR AUDIT TIMESTAMP OVERWRITE FIGURE (FIG 2)
# ---------------------------------------------------------------------------
def plot_audit_timestamp_overwrites() -> Path:
    audit = pd.read_csv(AUDIT_DIR / "stratified_filing_audit_sheet.csv")
    summ = pd.read_csv(TABLE_DIR / "table_audit_vendor_timestamp_summary.csv")
    q_summ = summ[(summ["panel"] == "by_quarter") & (summ["group"].isin(["Q1", "Q2", "Q3", "Q4"]))].copy()
    q_order = ["Q1", "Q2", "Q3", "Q4"]
    q_summ["group"] = pd.Categorical(q_summ["group"], categories=q_order, ordered=True)
    q_summ = q_summ.sort_values("group").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    # Panel A: Grouped bar chart by quarter (% Within ±3d vs % Vendor Overwrite > +20d)
    ax0 = axes[0]
    x = np.arange(len(q_summ))
    w = 0.35
    b_match = ax0.bar(x - w / 2, q_summ["pct_within_3d"], width=w, color="#2980b9", label="Exact Match (|Gap| ≤ 3 days)")
    b_over = ax0.bar(x + w / 2, q_summ["pct_gt_20d"], width=w, color="#c0392b", label="Vendor Overwrite (Gap > +20 days)")
    for idx_i, r in q_summ.iterrows():
        ax0.text(idx_i - w / 2, r["pct_within_3d"] + 2.0, f"{r['pct_within_3d']:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#1b4f72", fontweight="bold")
        ax0.text(idx_i + w / 2, r["pct_gt_20d"] + 2.0, f"{r['pct_gt_20d']:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#922b21", fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"{r['group']}\n(n={int(r['n'])})" for _, r in q_summ.iterrows()], fontsize=9.2)
    ax0.set_ylim(0, 108)
    ax0.set_ylabel("Share of Audited Filings (%)")
    ax0.set_title("A. Timestamp Alignment vs. Vendor Overwrites by Quarter (n = 48)", fontsize=10.5, fontweight="bold")
    ax0.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Strip scatter of date_gap_days across Q1-Q4 (clipping SBT +300d at +100 with explicit callout)
    ax1 = axes[1]
    rng = np.random.default_rng(7)
    y_map = {"Q1": 3, "Q2": 2, "Q3": 1, "Q4": 0}
    clip_hi = 100.0

    ax1.axvspan(20, 45, color="#f39c12", alpha=0.12, label="H1 Review Cluster (+20 to +45d)")
    ax1.axvspan(45, 95, color="#c0392b", alpha=0.10, label="FY Audit Cluster (+45 to +95d)")
    ax1.axvline(0, color="gray", linestyle="-", linewidth=0.9)
    ax1.axvline(20, color="#c0392b", linestyle="--", linewidth=1.3, label="Overwrite Threshold (+20d)")

    for q in q_order:
        sub = audit[audit["quarter"] == q].copy()
        y_base = y_map[q]
        jitter = rng.uniform(-0.18, 0.18, size=len(sub))
        gaps = sub["date_gap_days"].astype(float).values
        x_plot = np.minimum(gaps, clip_hi)
        over_mask = gaps > 20
        ax1.scatter(x_plot[~over_mask], y_base + jitter[~over_mask], color="#2980b9", s=42, alpha=0.85, edgecolors="white", linewidth=0.5)
        ax1.scatter(x_plot[over_mask], y_base + jitter[over_mask], color="#c0392b", s=52, alpha=0.92, edgecolors="white", linewidth=0.5)

        # Annotate extreme clipped outlier (SBT +300d)
        for g_val, tk, yj in zip(gaps, sub["ticker"].values, jitter):
            if g_val > clip_hi:
                ax1.annotate(
                    f"{tk} (+{int(g_val)}d)",
                    xy=(clip_hi, y_base + yj),
                    xytext=(64, y_base + 0.30),
                    arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.0),
                    fontsize=8.2,
                    fontweight="bold",
                    color="#922b21",
                )

    ax1.set_yticks([3, 2, 1, 0])
    ax1.set_yticklabels(["Q1", "Q2 (H1 Rev.)", "Q3", "Q4 (FY Aud.)"], fontsize=9.2)
    ax1.set_xlim(-88, 108)
    ax1.set_xlabel("Vendor public_date − Bloomberg event_date (Calendar Days)")
    ax1.set_title("B. Lag Distribution Across 48 Stratified Non-Financial Filings", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.8, loc="lower left")
    ax1.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig_path = FIG_DIR / "fig2_audit_timestamp_overwrites.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved {fig_path}")
    return fig_path


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fiin_path = AUX_DIR / "Fiin_Data1.xlsx"
    assert fiin_path.exists(), f"Missing {fiin_path}"

    master = pd.read_parquet(CLEAN_DIR / "hose_company_master.parquet")
    nonfin_tickers = sorted(master.loc[master["is_non_financial"], "ticker"].astype(str).str.upper().unique().tolist())

    hose_all = pd.read_parquet(CLEAN_DIR / "hose_daily_market.parquet")
    hose_all["ticker"] = hose_all["ticker"].astype(str).str.strip().str.upper()
    hose_nf = hose_all[hose_all["ticker"].isin(nonfin_tickers)].copy()
    vni_df = pd.read_parquet(CLEAN_DIR / "vn_indices_daily.parquet")
    pb_df = pd.read_parquet(CLEAN_DIR / "hose_daily_pb.parquet")
    bb_df = pd.read_parquet(CLEAN_DIR / "bloomberg_events_clean.parquet")
    print(f"[Universe] Filtered strictly to {hose_nf['ticker'].nunique()} active non-financial HOSE tickers ({len(hose_nf):,} daily rows)")

    # Module A: Vietnam 1Y Gov Bond Rf
    rf_monthly = build_vn_rf_monthly(fiin_path)

    # Module B: Cash Dividend Total-Return Audit
    run_cash_dividend_audit(fiin_path, hose_nf, nonfin_tickers)

    # Build clean non-financial monthly market panel (silencing harmless divide-by-zero log warnings)
    with np.errstate(divide="ignore", invalid="ignore"):
        panel_nf = proto.build_monthly_market_panel(hose_nf, vni_df, pb_df)
    print(
        f"[Non-Fin Monthly Panel] {len(panel_nf):,} stock-months across {panel_nf['formation_date'].nunique()} months "
        f"({panel_nf['formation_date'].min().date()}..{panel_nf['formation_date'].max().date()})"
    )

    # Module C: VN-FF4 monthly factors
    ff4_df, ff4_sum = build_vn_ff4_monthly(panel_nf, rf_monthly)
    print("\n--- VN-FF4 Factor Summary ---")
    print(ff4_sum.to_string(index=False))

    # Module D: Non-Financial Event Drift + Figure 1
    drift_df = run_nonfin_event_drift(hose_nf, vni_df, bb_df)
    print("\n--- Non-Financial Event Drift (Full & Regimes) ---")
    cols_d = ["group", "n_total", "spread_pre_m20_m1", "t_pre_m20_m1", "spread_react_0_p1", "t_react_0_p1", "spread_post_p2_p20", "t_post_p2_p20"]
    print(drift_df[drift_df["group"].str.startswith(("Full", "Regime"))][cols_d].to_string(index=False))

    # Module E: Non-Financial Arm 0 Baseline + VN-FF4 Alpha + Break-Even TC*
    full_df, regime_df, _ = run_nonfin_arm0_baseline(panel_nf, ff4_df)
    print("\n--- Non-Financial Arm 0 Baseline (Full OOS 2020-2025) ---")
    cols_e = [
        "method", "mean_rank_ic", "rank_ic_t_hac", "mean_turnover_1way",
        "gross_ret_ann", "net_ret_30bps_ann", "excess_sharpe_30bps",
        "capm_alpha_30bps_ann", "capm_alpha_30bps_t_hac",
        "ff4_alpha_30bps_ann", "ff4_alpha_30bps_t_hac",
        "breakeven_tc_vs_vni_bps", "breakeven_tc_ff4_alpha_bps",
    ]
    print(full_df[cols_e].to_string(index=False))

    # Module F: 48-Filing Audit Timestamp Overwrite Figure 2
    plot_audit_timestamp_overwrites()


if __name__ == "__main__":
    main()
