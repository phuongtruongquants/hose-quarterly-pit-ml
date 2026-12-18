"""Standalone Post-Hoc Feasibility Check: Long-Only T+2 to T+20 Event-Driven Earnings Drift on HOSE.

Conducted transparently post-hoc (after locking Stage 2 hypotheses under Section 3.5 anti-HARKing
governance) to test whether real-time Long-Only Q5 earnings-surprise trades (ranked strictly against
trailing 365-day past events) survive realistic round-trip HOSE trading costs relative to the
contemporaneous equal-weight HOSE non-financial market.

Outputs:
  outputs/tables/table_posthoc_t2_feasibility.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
OUT_CSV = ROOT / "outputs" / "tables" / "table_posthoc_t2_feasibility.csv"


def tier_oneway_bps(adtv: float) -> float:
    if adtv >= 20e9:
        return 20.0
    if adtv >= 10e9:
        return 30.0
    if adtv >= 3e9:
        return 50.0
    if adtv >= 1e9:
        return 80.0
    return 120.0


def month_cluster_t(series: pd.Series, dates_s: pd.Series) -> float:
    m = pd.Series(series.values, index=pd.to_datetime(dates_s.values)).groupby(pd.Grouper(freq="ME")).mean().dropna()
    if len(m) < 3 or m.std(ddof=1) == 0:
        return float("nan")
    return float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))


def main() -> None:
    hose = pd.read_parquet(CLEAN_DIR / "hose_daily_market.parquet")
    vni_all = pd.read_parquet(CLEAN_DIR / "vn_indices_daily.parquet")
    bb = pd.read_parquet(CLEAN_DIR / "bloomberg_events_clean.parquet")
    master = pd.read_parquet(CLEAN_DIR / "hose_company_master.parquet")

    nf_tickers = set(master[master["is_non_financial"] == True]["ticker"])
    vni = vni_all[vni_all["index_code"] == "VNINDEX"][["trade_date", "ret_index"]].rename(
        columns={"ret_index": "vni_ret"}
    )
    mkt = hose[hose["ticker"].isin(nf_tickers)][
        ["ticker", "trade_date", "close_raw", "close_adj", "matched_val_vnd", "ret_adj"]
    ].copy()
    mkt = mkt.sort_values(["ticker", "trade_date"])
    mkt["prior_days"] = mkt.groupby("ticker").cumcount() + 1
    mkt["adtv_60d_med"] = mkt.groupby("ticker")["matched_val_vnd"].transform(
        lambda s: s.rolling(60, min_periods=30).median()
    )
    mkt["ret_clean"] = np.where(mkt["ret_adj"].abs() <= 0.35, mkt["ret_adj"], np.nan)

    ew_daily = (
        mkt[mkt["adtv_60d_med"] >= 1e9]
        .groupby("trade_date")["ret_clean"]
        .mean()
        .rename("ew_ret")
        .reset_index()
    )
    mkt = mkt.merge(vni, on="trade_date", how="inner").merge(ew_daily, on="trade_date", how="inner")

    panels = {}
    for tk, g in mkt.groupby("ticker", sort=False):
        g = g.sort_values("trade_date").reset_index(drop=True)
        panels[tk] = {
            "dates": g["trade_date"].values,
            "ret": g["ret_clean"].values,
            "vni": g["vni_ret"].values,
            "ew": g["ew_ret"].values,
            "close_raw": g["close_raw"].values,
            "prior_days": g["prior_days"].values,
            "adtv": g["adtv_60d_med"].values,
        }

    ev = bb[
        bb["ticker"].isin(nf_tickers)
        & bb["period_code"].isin(["Q1", "Q2", "Q3", "Q4", "Y_PRELIM_Q4"])
        & bb["fiscal_year"].notna()
        & bb["actual_eps"].notna()
    ].copy()
    ev["event_year"] = ev["event_date"].dt.year
    ev = ev.sort_values(["ticker", "fiscal_year", "period_code", "event_date"]).drop_duplicates(
        subset=["ticker", "fiscal_year", "period_code"], keep="first"
    )
    lag = ev[["ticker", "fiscal_year", "period_code", "actual_eps"]].copy()
    lag["fiscal_year"] += 1
    lag = lag.rename(columns={"actual_eps": "actual_eps_lag4"})
    ev = ev.merge(lag, on=["ticker", "fiscal_year", "period_code"], how="left")
    ev["delta_eps"] = ev["actual_eps"] - ev["actual_eps_lag4"]
    ev = ev[(ev["event_year"] >= 2016) & (ev["event_year"] <= 2025)].copy()

    rows = []
    for r in ev.itertuples(index=False):
        p = panels.get(r.ticker)
        if p is None or pd.isna(r.effective_trade_date):
            continue
        dates = p["dates"]
        pos = int(np.searchsorted(dates, np.datetime64(r.effective_trade_date), side="left"))
        if pos < 21 or pos + 20 >= len(dates):
            continue
        if (pd.Timestamp(dates[pos]) - pd.Timestamp(r.effective_trade_date)).days > 5:
            continue
        pre_idx = pos - 21
        adtv_entry = p["adtv"][pos + 1]
        if p["prior_days"][pre_idx] < 120 or np.isnan(adtv_entry) or adtv_entry < 1.0e9:
            continue
        price_pre = p["close_raw"][pre_idx]
        if np.isnan(price_pre) or price_pre <= 0 or pd.isna(r.delta_eps):
            continue

        win_ret = p["ret"][pos + 2 : pos + 21]
        win_vni = p["vni"][pos + 2 : pos + 21]
        win_ew = p["ew"][pos + 2 : pos + 21]
        if np.isnan(win_ret).sum() > 2:
            continue
        bhar_s = float(np.prod(1.0 + np.nan_to_num(win_ret, nan=0.0)) - 1.0)
        bhar_vni = float(np.prod(1.0 + np.nan_to_num(win_vni, nan=0.0)) - 1.0)
        bhar_ew = float(np.prod(1.0 + np.nan_to_num(win_ew, nan=0.0)) - 1.0)
        ow = tier_oneway_bps(float(adtv_entry))
        rows.append(
            {
                "ticker": r.ticker,
                "eff_date": pd.Timestamp(dates[pos]),
                "year": r.event_year,
                "sue": float(r.delta_eps / price_pre),
                "adtv": float(adtv_entry),
                "rt_bps": 2.0 * ow,
                "ex_vni": bhar_s - bhar_vni,
                "ex_ew": bhar_s - bhar_ew,
            }
        )

    edf = pd.DataFrame(rows).sort_values("eff_date").reset_index(drop=True)
    pit_q = []
    sue_arr, dt_arr = edf["sue"].values, edf["eff_date"].values
    for i in range(len(edf)):
        cur = dt_arr[i]
        hist = sue_arr[(dt_arr >= cur - np.timedelta64(365, "D")) & (dt_arr < cur)]
        pit_q.append(np.nan if len(hist) < 50 else min(5, max(1, int(np.ceil(float((hist <= sue_arr[i]).mean()) * 5)))))
    edf["pit_q"] = pit_q

    slices = [
        ("Full PIT (2017–2025, ADTV ≥ 1B)", edf[(edf["year"] >= 2017) & edf["pit_q"].notna()]),
        ("OOS Window (2020–2025, ADTV ≥ 1B)", edf[(edf["year"] >= 2020) & edf["pit_q"].notna()]),
        ("OOS Institutional (2020–2025, ADTV ≥ 3B)", edf[(edf["year"] >= 2020) & (edf["adtv"] >= 3e9) & edf["pit_q"].notna()]),
        ("Recent Regime (2024–2025, ADTV ≥ 1B)", edf[(edf["year"] >= 2024) & edf["pit_q"].notna()]),
        ("Recent Institutional (2024–2025, ADTV ≥ 3B)", edf[(edf["year"] >= 2024) & (edf["adtv"] >= 3e9) & edf["pit_q"].notna()]),
    ]

    out_rows = []
    for label, sub in slices:
        q5 = sub[sub["pit_q"] == 5]
        q1 = sub[sub["pit_q"] == 1]
        rt = q5["rt_bps"] / 10000.0
        net_tier = q5["ex_ew"] - rt
        net_30 = q5["ex_ew"] - 0.0060
        net_50 = q5["ex_ew"] - 0.0100
        out_rows.append(
            {
                "sample_slice": label,
                "n_q5_events": len(q5),
                "n_q1_events": len(q1),
                "mean_rt_tiered_bps": round(float(rt.mean() * 10000.0), 1),
                "q5_gross_vs_ew_pct": round(float(q5["ex_ew"].mean() * 100.0), 2),
                "q1_gross_vs_ew_pct": round(float(q1["ex_ew"].mean() * 100.0), 2),
                "q5_minus_q1_pct": round(float((q5["ex_ew"].mean() - q1["ex_ew"].mean()) * 100.0), 2),
                "q5_net_30ow_pct": round(float(net_30.mean() * 100.0), 2),
                "q5_net_50ow_pct": round(float(net_50.mean() * 100.0), 2),
                "q5_net_tiered_pct": round(float(net_tier.mean() * 100.0), 2),
                "month_cluster_t_tiered": round(month_cluster_t(net_tier, q5["eff_date"]), 2),
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(out_df)} rows to {OUT_CSV}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
