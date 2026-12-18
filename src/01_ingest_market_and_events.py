"""Stage 1 Data Ingestion: HOSE daily market, VN indices, HOSE daily P/B, and Bloomberg EVTS.

Reads raw read-only Excel exports from:
  - P/HOSE/*.xlsx (43 FiinProX daily trading files)
  - 100PB/FiinProX_DE_Du_lieu_giao_dich_Chi_so_&_Nganh_Theo_ngay_20261126.xlsx
  - 100PB/HOSE+HNX/HOSE+HNX/HOSE batch1..5.xlsx
  - Announcement Date_Bloomberg/{2015-2019,2019-2022,2022-2024,2025-2026}.xlsx
  - Proposal_Evaluation_Output/VN30_2015_2025_HOSE_filing_evidence_all66.csv (timestamp lag cross-check)

Outputs clean Parquet datasets under data/clean/ and diagnostics under data/diagnostics/.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"

HOSE_COLS = [
    "stt",
    "ticker",
    "company_name",
    "trade_date",
    "open_raw",
    "high_raw",
    "low_raw",
    "close_raw",
    "avg_price",
    "price_change",
    "pct_change",
    "adj_ratio",
    "open_adj",
    "ref_adj",
    "high_adj",
    "low_adj",
    "close_adj",
    "matched_vol",
    "matched_val_vnd",
    "put_vol",
    "put_val_vnd",
    "total_vol",
    "total_val_vnd",
    "avg_shares",
    "diluted_shares",
    "shares_outstanding",
    "listed_shares",
    "free_float_shares",
]

NUMERIC_HOSE_COLS = [
    "open_raw",
    "high_raw",
    "low_raw",
    "close_raw",
    "avg_price",
    "price_change",
    "pct_change",
    "adj_ratio",
    "open_adj",
    "ref_adj",
    "high_adj",
    "low_adj",
    "close_adj",
    "matched_vol",
    "matched_val_vnd",
    "put_vol",
    "put_val_vnd",
    "total_vol",
    "total_val_vnd",
    "avg_shares",
    "diluted_shares",
    "shares_outstanding",
    "listed_shares",
    "free_float_shares",
]


def _clean_num(val):
    if val is None or val == "" or val == "--" or val == "-":
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if not s or s in ("--", "-", "NULL", "None", "N/A"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def ingest_vn_indices() -> pd.DataFrame:
    path = ROOT / "100PB" / "FiinProX_DE_Du_lieu_giao_dich_Chi_so_&_Nganh_Theo_ngay_20261126.xlsx"
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = []
    for r in ws.iter_rows(min_row=9, values_only=True):
        if not r or r[1] is None or r[3] is None or r[4] is None:
            continue
        rows.append(
            {
                "index_code": str(r[1]).strip(),
                "level": str(r[2]).strip() if r[2] is not None else "",
                "trade_date": pd.to_datetime(r[3]),
                "close": _clean_num(r[4]),
                "open": _clean_num(r[5]),
                "low": _clean_num(r[6]),
                "high": _clean_num(r[7]),
                "change": _clean_num(r[8]),
                "total_vol": _clean_num(r[9]),
                "total_val_vnd": _clean_num(r[10]),
            }
        )
    wb.close()
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["index_code", "trade_date", "close"])
    df = df.sort_values(["index_code", "trade_date"]).drop_duplicates(
        subset=["index_code", "trade_date"], keep="last"
    )
    df["ret_index"] = df.groupby("index_code")["close"].pct_change()
    out = CLEAN_DIR / "vn_indices_daily.parquet"
    df.to_parquet(out, index=False)
    print(f"[Indices] {len(df):,} rows, {df['index_code'].nunique()} indices -> {out.name}")
    return df


def ingest_hose_daily_market() -> tuple[pd.DataFrame, dict]:
    hose_dir = ROOT / "P" / "HOSE"
    files = sorted(hose_dir.glob("*.xlsx"), key=lambda p: int(p.stem.split("Parrt")[-1]))
    assert len(files) == 43, f"Expected 43 HOSE daily files, found {len(files)}"

    frames = []
    total_raw_rows = 0
    dropped_empty_close = 0
    bad_numeric_cells = 0

    for fp in files:
        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
        ws = wb.active
        batch = []
        for r in ws.iter_rows(min_row=9, values_only=True):
            if not r or len(r) < 17:
                continue
            tk = r[1]
            dt = r[3]
            if tk is None or dt is None:
                continue
            total_raw_rows += 1
            if r[7] is None or r[7] == "":
                dropped_empty_close += 1
                continue
            rec = list(r[:28])
            if len(rec) < 28:
                rec.extend([None] * (28 - len(rec)))
            batch.append(rec)
        wb.close()
        if batch:
            frames.append(pd.DataFrame(batch, columns=HOSE_COLS))

    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=["stt"])
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["company_name"] = df["company_name"].astype(str).str.strip()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")

    for col in NUMERIC_HOSE_COLS:
        raw_non_null = df[col].notna() & (df[col].astype(str).str.strip() != "")
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad_numeric_cells += int((raw_non_null & df[col].isna()).sum())

    df = df.dropna(subset=["ticker", "trade_date", "close_raw", "close_adj"])
    df = df[df["close_raw"] > 0].copy()
    df["market_cap_vnd"] = df["close_raw"] * df["shares_outstanding"]

    # Deduplicate keeping row with most non-null fields if duplicates exist
    df = df.sort_values(["ticker", "trade_date"]).drop_duplicates(
        subset=["ticker", "trade_date"], keep="last"
    ).reset_index(drop=True)

    # Daily adjusted return & continuity check
    df["prev_close_adj"] = df.groupby("ticker")["close_adj"].shift(1)
    df["ret_adj"] = df["close_adj"] / df["prev_close_adj"] - 1.0
    # Cross-check against FiinProX pct_change / ref_adj where available
    df["ret_from_ref_adj"] = np.where(
        df["ref_adj"] > 0, df["close_adj"] / df["ref_adj"] - 1.0, np.nan
    )

    n_gt25 = int((df["ret_adj"].abs() > 0.25).sum())
    n_gt50 = int((df["ret_adj"].abs() > 0.50).sum())
    pct_bad_num = bad_numeric_cells / max(1, len(df) * len(NUMERIC_HOSE_COLS))

    out = CLEAN_DIR / "hose_daily_market.parquet"
    df.drop(columns=["prev_close_adj"]).to_parquet(out, index=False)

    stats = {
        "files_read": len(files),
        "total_raw_rows": total_raw_rows,
        "dropped_empty_close": dropped_empty_close,
        "clean_rows": len(df),
        "unique_tickers": int(df["ticker"].nunique()),
        "min_date": str(df["trade_date"].min().date()),
        "max_date": str(df["trade_date"].max().date()),
        "bad_numeric_cells": bad_numeric_cells,
        "bad_numeric_rate": pct_bad_num,
        "extreme_ret_gt25pct": n_gt25,
        "extreme_ret_gt50pct": n_gt50,
    }
    print(
        f"[HOSE Market] {stats['clean_rows']:,} rows, {stats['unique_tickers']} tickers "
        f"({stats['min_date']}..{stats['max_date']}), |ret|>25%: {n_gt25}, |ret|>50%: {n_gt50}"
    )
    return df, stats


def ingest_hose_daily_pb() -> pd.DataFrame:
    pb_dir = ROOT / "100PB" / "HOSE+HNX" / "HOSE+HNX"
    files = sorted(pb_dir.glob("HOSE batch*.xlsx"))
    assert len(files) >= 5, f"Expected >=5 HOSE P/B files, found {len(files)}"
    melted = []
    for fp in files:
        wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
        ws = wb.active
        it = ws.iter_rows(min_row=8, values_only=True)
        ticker_row = next(it)
        _label_row = next(it)
        tickers = [str(x).strip().upper() if x is not None else None for x in ticker_row[2:]]
        valid_cols = [(i + 2, tk) for i, tk in enumerate(tickers) if tk]
        recs = []
        for r in it:
            if not r or r[1] is None:
                continue
            dt = r[1]
            for ci, tk in valid_cols:
                if ci < len(r) and r[ci] is not None and r[ci] != "":
                    val = _clean_num(r[ci])
                    if not np.isnan(val):
                        recs.append((tk, dt, val))
        wb.close()
        if recs:
            melted.append(pd.DataFrame(recs, columns=["ticker", "trade_date", "pb"]))

    df = pd.concat(melted, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["ticker", "trade_date", "pb"])
    df = df.sort_values(["ticker", "trade_date"]).drop_duplicates(
        subset=["ticker", "trade_date"], keep="last"
    ).reset_index(drop=True)
    out = CLEAN_DIR / "hose_daily_pb.parquet"
    df.to_parquet(out, index=False)
    print(f"[HOSE P/B] {len(df):,} rows, {df['ticker'].nunique()} tickers -> {out.name}")
    return df


def _parse_bb_period(period_raw: str) -> tuple[str, int | None, str]:
    """Normalize Bloomberg period strings like 'Q1 24 ', 'Y 23 ', 'S1 25 '."""
    s = re.sub(r"\s+", " ", str(period_raw or "").strip().upper())
    m = re.match(r"^(Q[1-4]|Y|S1|S2)\s+(\d{2,4})$", s)
    if not m:
        return s, None, ""
    code, yr_s = m.group(1), m.group(2)
    yr = int(yr_s) + 2000 if len(yr_s) == 2 else int(yr_s)
    if code == "Y":
        return f"{yr}-Y_PRELIM_Q4", yr, "Y_PRELIM_Q4"
    return f"{yr}-{code}", yr, code


def ingest_bloomberg_events(vnindex_dates: np.ndarray) -> pd.DataFrame:
    bb_dir = ROOT / "Announcement Date_Bloomberg"
    files = ["2015-2019.xlsx", "2019-2022.xlsx", "2022-2024.xlsx", "2025-2026.xlsx"]
    rows = []
    for fn in files:
        wb = openpyxl.load_workbook(bb_dir / fn, read_only=True, data_only=True)
        ws = wb.active
        for r in ws.iter_rows(min_row=2, values_only=True):
            if not r or len(r) < 7:
                continue
            dt_type = str(r[3]).strip().upper() if r[3] is not None else ""
            ev_type = str(r[5]).strip().upper() if r[5] is not None else ""
            if dt_type != "C" or ev_type != "ER":
                continue
            if r[1] is None or r[2] is None or r[6] is None:
                continue
            ticker = str(r[1]).strip().split()[0].upper()
            ev_dt = pd.to_datetime(r[2], errors="coerce")
            if pd.isna(ev_dt):
                continue
            ev_date = ev_dt.normalize()
            ev_time = str(r[4]).strip() if r[4] not in (None, "", "--") else ""
            period_raw = str(r[6]).strip()
            period_clean, fy, pcode = _parse_bb_period(period_raw)
            actual_eps = _clean_num(r[15]) if len(r) > 15 else np.nan
            actual_src = str(r[16]).strip() if len(r) > 16 and r[16] is not None else ""
            est_eps = _clean_num(r[17]) if len(r) > 17 else np.nan
            surp_pct = _clean_num(r[18]) if len(r) > 18 else np.nan
            desc = str(r[20]).strip() if len(r) > 20 and r[20] is not None else ""
            rows.append(
                {
                    "ticker": ticker,
                    "company_name_bb": str(r[0]).strip() if r[0] is not None else "",
                    "event_date": ev_date,
                    "event_time": ev_time,
                    "date_type": dt_type,
                    "event_type": ev_type,
                    "period_raw": period_raw,
                    "period_clean": period_clean,
                    "fiscal_year": fy,
                    "period_code": pcode,
                    "actual_eps": actual_eps,
                    "actual_source": actual_src,
                    "estimate_eps": est_eps,
                    "surprise_pct": surp_pct,
                    "description": desc,
                    "source_file": fn,
                }
            )
        wb.close()

    df = pd.DataFrame(rows)
    # Prefer rows with populated time and estimate when deduplicating overlapping exports
    df["_quality"] = (
        (df["event_time"] != "").astype(int) * 2
        + df["estimate_eps"].notna().astype(int)
        + df["actual_eps"].notna().astype(int)
    )
    df = (
        df.sort_values(["ticker", "period_clean", "event_date", "_quality"])
        .drop_duplicates(subset=["ticker", "period_clean", "event_date"], keep="last")
        .drop(columns=["_quality"])
        .reset_index(drop=True)
    )

    # Quarter key for cross-checking against HOSE (maps Y_PRELIM_Q4 -> YYYY-Q4 while retaining period_code)
    df["quarter_key"] = np.where(
        df["period_code"] == "Y_PRELIM_Q4",
        df["fiscal_year"].astype("Int64").astype(str) + "-Q4",
        np.where(
            df["period_code"].isin(["Q1", "Q2", "Q3", "Q4"]),
            df["fiscal_year"].astype("Int64").astype(str) + "-" + df["period_code"],
            "",
        ),
    )

    # Strictly conservative next HOSE trading day: first VNINDEX trading date > event_date
    vni_sorted = np.sort(vnindex_dates)
    idx_next = np.searchsorted(vni_sorted, df["event_date"].values.astype("datetime64[ns]"), side="right")
    eff_dates = np.where(idx_next < len(vni_sorted), vni_sorted[np.minimum(idx_next, len(vni_sorted) - 1)], np.datetime64("NaT"))
    df["effective_trade_date"] = pd.to_datetime(eff_dates)

    out = CLEAN_DIR / "bloomberg_events_clean.parquet"
    df.to_parquet(out, index=False)
    n_q = int(df["period_code"].isin(["Q1", "Q2", "Q3", "Q4"]).sum())
    n_y = int((df["period_code"] == "Y_PRELIM_Q4").sum())
    print(
        f"[Bloomberg EVTS] {len(df):,} deduplicated C/ER events ({n_q:,} Q1-Q4, {n_y:,} Y_PRELIM_Q4, "
        f"{df['ticker'].nunique()} tickers) -> {out.name}"
    )
    return df


def build_diagnostics(
    hose_df: pd.DataFrame,
    vni_df: pd.DataFrame,
    bb_df: pd.DataFrame,
    hose_stats: dict,
) -> None:
    # 1. Monthly investability & liquidity attrition (2016-2025)
    vni_cal = vni_df[vni_df["index_code"] == "VNINDEX"].sort_values("trade_date")
    vni_cal["ym"] = vni_cal["trade_date"].dt.to_period("M")
    month_ends = vni_cal.groupby("ym")["trade_date"].max()
    month_ends = month_ends[(month_ends >= "2016-01-01") & (month_ends <= "2025-12-31")]

    # Precompute rolling 60d median matched_val_vnd & cumulative trading day count per ticker
    hose_sorted = hose_df.sort_values(["ticker", "trade_date"]).copy()
    hose_sorted["prior_days"] = hose_sorted.groupby("ticker").cumcount() + 1
    hose_sorted["adtv_60d_med"] = (
        hose_sorted.groupby("ticker")["matched_val_vnd"]
        .transform(lambda s: s.rolling(60, min_periods=30).median())
    )

    # Take last available trade record on or within 5 days before each month-end
    hose_sorted["ym"] = hose_sorted["trade_date"].dt.to_period("M")
    me_snap = hose_sorted.groupby(["ticker", "ym"]).tail(1).copy()
    me_snap = me_snap[me_snap["ym"].isin(month_ends.index)].copy()
    me_snap["month_end_date"] = me_snap["ym"].map(month_ends)
    me_snap["days_stale"] = (me_snap["month_end_date"] - me_snap["trade_date"]).dt.days
    me_snap = me_snap[me_snap["days_stale"] <= 5].copy()

    cov_rows = []
    for ym, grp in me_snap.groupby("ym"):
        n_active = len(grp)
        g120 = grp[grp["prior_days"] >= 120]
        cov_rows.append(
            {
                "year_month": str(ym),
                "year": ym.year,
                "active_hose_tickers": n_active,
                "eligible_120d": len(g120),
                "eligible_adtv_0p5b": int((g120["adtv_60d_med"] >= 0.5e9).sum()),
                "eligible_adtv_1b": int((g120["adtv_60d_med"] >= 1.0e9).sum()),
                "eligible_adtv_3b": int((g120["adtv_60d_med"] >= 3.0e9).sum()),
            }
        )
    cov_df = pd.DataFrame(cov_rows)
    cov_out = DIAG_DIR / "stage1_coverage_report.csv"
    cov_df.to_csv(cov_out, index=False)

    # 2. Bloomberg overlap by year with P/HOSE tickers
    hose_tickers = set(hose_df["ticker"].unique())
    bb_hose = bb_df[bb_df["ticker"].isin(hose_tickers) & bb_df["quarter_key"].ne("")].copy()
    bb_hose["event_year"] = bb_hose["event_date"].dt.year
    bb_yr = (
        bb_hose[(bb_hose["event_year"] >= 2016) & (bb_hose["event_year"] <= 2025)]
        .groupby("event_year")
        .agg(
            bb_events=("ticker", "size"),
            bb_unique_tickers=("ticker", "nunique"),
            bb_with_time=("event_time", lambda s: int((s != "").sum())),
            bb_with_surprise=("surprise_pct", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )

    # 3. Cross-check Bloomberg vs. existing VN30 HOSE filing createdDate (all 66 VN30 tickers)
    hose_ev_path = ROOT / "Proposal_Evaluation_Output" / "VN30_2015_2025_HOSE_filing_evidence_all66.csv"
    lag_summary = {}
    if hose_ev_path.exists():
        hev = pd.read_csv(hose_ev_path, encoding="utf-8-sig")
        hev = hev[
            (hev["filename_matches_ticker"] == "yes")
            & (hev["hose_report_type"] == "Quý")
            & hev["report_period_candidate"].notna()
        ].copy()
        hev["hose_created_date"] = pd.to_datetime(hev["hose_created_at_ict"], errors="coerce").dt.tz_localize(None).dt.normalize()
        # Earliest HOSE quarterly file created date per (ticker, period)
        hev_min = (
            hev.dropna(subset=["hose_created_date"])
            .groupby(["ticker", "report_period_candidate"], as_index=False)["hose_created_date"]
            .min()
        )
        bb_q = (
            bb_df[bb_df["quarter_key"].ne("")]
            .groupby(["ticker", "quarter_key"], as_index=False)["event_date"]
            .min()
        )
        merged = hev_min.merge(
            bb_q, left_on=["ticker", "report_period_candidate"], right_on=["ticker", "quarter_key"], how="inner"
        )
        merged["lag_days"] = (merged["hose_created_date"] - merged["event_date"]).dt.days
        # Filter obvious mis-parsed outliers > 180d for clean summary while reporting raw count
        sane = merged[merged["lag_days"].abs() <= 180]
        lag_summary = {
            "matched_pairs": len(merged),
            "sane_pairs_le180d": len(sane),
            "median_lag_days": float(sane["lag_days"].median()) if len(sane) else np.nan,
            "mean_lag_days": float(sane["lag_days"].mean()) if len(sane) else np.nan,
            "pct_exact_same_day": float((sane["lag_days"] == 0).mean() * 100) if len(sane) else np.nan,
            "pct_within_1day": float((sane["lag_days"].abs() <= 1).mean() * 100) if len(sane) else np.nan,
            "pct_within_3days": float((sane["lag_days"].abs() <= 3).mean() * 100) if len(sane) else np.nan,
            "pct_gt_7days": float((sane["lag_days"].abs() > 7).mean() * 100) if len(sane) else np.nan,
        }
        merged.to_csv(DIAG_DIR / "vn30_bloomberg_vs_hose_lag.csv", index=False)

    # Check extreme daily returns sample
    ext = hose_df[hose_df["ret_adj"].abs() > 0.25][
        ["ticker", "trade_date", "close_raw", "close_adj", "ref_adj", "ret_adj", "ret_from_ref_adj"]
    ].copy()
    ext.to_csv(DIAG_DIR / "hose_extreme_returns_gt25pct.csv", index=False)

    # Yearly mean investability summary
    cov_yr = (
        cov_df.groupby("year")
        .agg(
            months=("year_month", "size"),
            mean_active=("active_hose_tickers", "mean"),
            mean_120d=("eligible_120d", "mean"),
            mean_adtv_0p5b=("eligible_adtv_0p5b", "mean"),
            mean_adtv_1b=("eligible_adtv_1b", "mean"),
            mean_adtv_3b=("eligible_adtv_3b", "mean"),
            min_adtv_1b=("eligible_adtv_1b", "min"),
        )
        .reset_index()
    )

    lines = [
        "# Stage 1 Data Ingestion & Quality Diagnostics",
        "",
        "## 1. Clean Parquet Datasets Built",
        f"- `hose_daily_market.parquet`: **{hose_stats['clean_rows']:,}** valid rows across **{hose_stats['unique_tickers']}** HOSE tickers (`{hose_stats['min_date']}` to `{hose_stats['max_date']}`), from {hose_stats['files_read']} Excel exports (dropped {hose_stats['dropped_empty_close']:,} empty pre-IPO/non-trading rows; numeric parse failure rate: `{hose_stats['bad_numeric_rate']:.6%}`).",
        f"- `vn_indices_daily.parquet`: **{len(vni_df):,}** rows across **{vni_df['index_code'].nunique()}** indices.",
        f"- `bloomberg_events_clean.parquet`: **{len(bb_df):,}** deduplicated confirmed (`C/ER`) events across **{bb_df['ticker'].nunique()}** tickers (`{bb_df['event_date'].min().date()}` to `{bb_df['event_date'].max().date()}`).",
        f"- Daily adjusted return continuity check: **{hose_stats['extreme_ret_gt25pct']}** rows with `|ret_adj| > 25%` and **{hose_stats['extreme_ret_gt50pct']}** rows with `|ret_adj| > 50%` (out of {hose_stats['clean_rows']:,} rows = `{hose_stats['extreme_ret_gt50pct']/max(1,hose_stats['clean_rows']):.4%}`; saved in `hose_extreme_returns_gt25pct.csv`).",
        "",
        "## 2. Monthly HOSE Investability Breadth (2016–2025, All P/HOSE Sectors Before ICB Filter)",
        "",
        "| Year | Months | Mean Active | Mean ≥120d | Mean ADTV≥0.5B | Mean ADTV≥1B | Min ADTV≥1B | Mean ADTV≥3B |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in cov_yr.iterrows():
        lines.append(
            f"| {int(r['year'])} | {int(r['months'])} | {r['mean_active']:.1f} | {r['mean_120d']:.1f} | "
            f"{r['mean_adtv_0p5b']:.1f} | **{r['mean_adtv_1b']:.1f}** | {int(r['min_adtv_1b'])} | {r['mean_adtv_3b']:.1f} |"
        )

    lines += [
        "",
        "## 3. Bloomberg Quarterly Event Coverage Matched to P/HOSE Tickers (2016–2025)",
        "",
        "| Year | Matched Quarterly Events | Unique HOSE Tickers | With Intraday Time | With Consensus Surprise |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, r in bb_yr.iterrows():
        lines.append(
            f"| {int(r['event_year'])} | {int(r['bb_events']):,} | {int(r['bb_unique_tickers'])} | "
            f"{int(r['bb_with_time'])} | {int(r['bb_with_surprise'])} |"
        )

    if lag_summary:
        lines += [
            "",
            "## 4. Timestamp Cross-Check: HOSE `createdDate` vs. Bloomberg EVTS (66 Historical VN30 Tickers)",
            f"- Matched `(ticker, quarter)` pairs: **{lag_summary['matched_pairs']:,}** ({lag_summary['sane_pairs_le180d']:,} within ±180 days).",
            f"- Median lag (`HOSE createdDate - Bloomberg event_date`): **{lag_summary['median_lag_days']:.1f} days** (Mean: {lag_summary['mean_lag_days']:.2f} days).",
            f"- Exact same calendar day: **{lag_summary['pct_exact_same_day']:.1f}%** | Within ±1 day: **{lag_summary['pct_within_1day']:.1f}%** | Within ±3 days: **{lag_summary['pct_within_3days']:.1f}%** | >7 days apart: **{lag_summary['pct_gt_7days']:.1f}%**.",
        ]

    md_out = DIAG_DIR / "stage1_audit_summary.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Diagnostics] Wrote {cov_out.name} and {md_out.name}")


def main():
    t0 = time.time()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    vni_df = ingest_vn_indices()
    vni_dates = vni_df.loc[vni_df["index_code"] == "VNINDEX", "trade_date"].values
    hose_df, hose_stats = ingest_hose_daily_market()
    _pb_df = ingest_hose_daily_pb()
    bb_df = ingest_bloomberg_events(vni_dates)
    build_diagnostics(hose_df, vni_df, bb_df, hose_stats)
    print(f"Stage 1 ingestion finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
