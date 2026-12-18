"""Stage 2 Financial Statement Schema Contract, Unit Normalizer & Anti-Look-Ahead Joiner.

Supports BOTH FiinProX (Data Explorer / MCP) and Vietcap IQ MCP exports placed in
`data/raw_financials/`, plus auxiliary loaders for `Fiin_Data1.xlsx` (YieldCurve Rf
and CashDividendPayout Total-Return verification) if copied into `data/raw_auxiliary/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CANONICAL_META_COLS = [
    "ticker",
    "fiscal_year",
    "period",         # Q1, Q2, Q3, Q4, H1_REV, FY_AUD
    "period_end",     # datetime64[ns]
    "scope",          # consolidated / parent
    "audit_status",   # unaudited / reviewed / audited / unknown
    "public_date",    # vendor public_date (nullable datetime64[ns])
    "source_vendor",  # fiinprox / vietcap
]

CANONICAL_VAS_COLS = [
    "net_revenue",
    "gross_profit",
    "ebit",
    "npat",
    "parent_npat",
    "cash_equiv",
    "current_assets",
    "total_assets",
    "current_liab",
    "total_liab",
    "total_equity",
    "cfo",
]

BS_CF_COLS = [
    "cash_equiv",
    "current_assets",
    "total_assets",
    "current_liab",
    "total_liab",
    "total_equity",
    "cfo",
]

IS_COLS = ["net_revenue", "gross_profit", "ebit", "npat", "parent_npat"]

# Flexible Vietnamese & English column alias mapping for FiinProX / Vietcap exports
COLUMN_ALIASES = {
    "ticker": ["ticker", "mã", "ma", "symbol", "mã ck", "stock_code"],
    "fiscal_year": ["fiscal_year", "year", "năm", "nam", "yearreport"],
    "period": ["period", "quarter", "quý", "quy", "lengthreport", "kỳ"],
    "period_end": ["period_end", "period_end_date", "ngày kết thúc kỳ"],
    "scope": ["scope", "loại", "loai", "type"],
    "audit_status": ["audit_status", "trạng thái kiểm toán", "audit"],
    "public_date": ["public_date", "publicdate", "release_date", "ngày công bố"],
    "net_revenue": ["net_revenue", "doanh thu thuần", "revenue", "net_sales"],
    "gross_profit": ["gross_profit", "lợi nhuận gộp"],
    "ebit": ["ebit", "operating_profit", "lợi nhuận thuần từ hđkd", "lợi nhuận từ hđkd"],
    "npat": ["npat", "net_income", "lợi nhuận sau thuế", "profit_after_tax"],
    "parent_npat": ["parent_npat", "lợi nhuận sau thuế của cổ đông công ty mẹ", "net_profit_parent"],
    "cash_equiv": ["cash_equiv", "tiền và các khoản tương đương tiền", "cash"],
    "current_assets": ["current_assets", "tài sản ngắn hạn"],
    "total_assets": ["total_assets", "tổng cộng tài sản", "tổng tài sản"],
    "current_liab": ["current_liab", "nợ ngắn hạn"],
    "total_liab": ["total_liab", "nợ phải trả", "tổng nợ phải trả"],
    "total_equity": ["total_equity", "vốn chủ sở hữu"],
    "cfo": ["cfo", "operating_cash_flow", "lưu chuyển tiền thuần từ hoạt động kinh doanh"],
}


def normalize_vietcap_units(
    df: pd.DataFrame,
    bs_cf_in_billions: bool = True,
    is_in_billions: bool = False,
) -> pd.DataFrame:
    """Convert Vietcap IQ billion-VND balance sheet / cash flow values to VND.

    Verified on 6 Dec 2026: Vietcap MCP returns Income Statement in VND, while
    Balance Sheet and Cash Flow are returned in billion VND.
    """
    out = df.copy()
    if bs_cf_in_billions:
        for col in BS_CF_COLS:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce") * 1.0e9
    if is_in_billions:
        for col in IS_COLS:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce") * 1.0e9

    # Scale sanity check: for non-missing positive total_assets & net_revenue,
    # total_assets should not be < 1e6 VND (would indicate unscaled billion VND).
    if "total_assets" in out.columns:
        pos_assets = out["total_assets"].dropna()
        pos_assets = pos_assets[pos_assets > 0]
        if len(pos_assets) > 0 and float(pos_assets.median()) < 1.0e8:
            raise ValueError(
                f"Unit scale error: median total_assets={pos_assets.median():.2f} looks like billion VND, not VND."
            )
    return out


def compute_conservative_availability(
    fin_df: pd.DataFrame,
    bb_events_df: pd.DataFrame,
    vnindex_dates: Iterable[pd.Timestamp],
    statutory_annual_lag_days: int = 90,
) -> pd.DataFrame:
    """Assign strict anti-look-ahead `effective_available_date` for Arm A & Arm B.

    Rules:
      - Quarterly / Q4 preliminary (Arm B):
          raw_avail = max(bloomberg_event_date, vendor_public_date)
          (prevents assigning restated/reviewed vendor figures back to an earlier preliminary date,
           e.g. ASM Q2/2019 where Bloomberg=2019-07-31 but Vietcap/Fiin restated public_date=2019-09-03).
      - Audited Annual (Arm A):
          NEVER uses Bloomberg January `Y_PRELIM_Q4` event_date!
          Uses verified vendor audited-annual `public_date`, falling back to
          `period_end + statutory_annual_lag_days` (Circular 96/2020/TT-BTC: 90 days) when missing.
      - Final `effective_available_date` = strictly the NEXT HOSE trading day (`> raw_avail`),
        ensuring zero intraday or same-day look-ahead leakage.
    """
    out = fin_df.copy()
    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    out["period"] = out["period"].astype(str).str.strip().str.upper()
    out["period_end"] = pd.to_datetime(out["period_end"], errors="coerce")
    out["public_date"] = pd.to_datetime(out["public_date"], errors="coerce")

    # Build Bloomberg quarterly lookup (mapping Y_PRELIM_Q4 -> Q4 for Arm B matching only)
    bb = bb_events_df.copy()
    bb["bb_period_match"] = np.where(bb["period_code"] == "Y_PRELIM_Q4", "Q4", bb["period_code"])
    bb_q = (
        bb[bb["bb_period_match"].isin(["Q1", "Q2", "Q3", "Q4"])]
        .groupby(["ticker", "fiscal_year", "bb_period_match"], as_index=False)["event_date"]
        .min()
        .rename(columns={"bb_period_match": "period", "event_date": "bloomberg_event_date"})
    )

    out = out.merge(bb_q, on=["ticker", "fiscal_year", "period"], how="left")

    is_annual = out["period"].isin(["FY", "FY_AUD", "ANNUAL", "Y_AUD"])
    # For Arm A (Audited Annual), blank out any Bloomberg match (which is January Q4 preliminary)
    out.loc[is_annual, "bloomberg_event_date"] = pd.NaT

    raw_avail = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    # Arm B quarterly: max(bloomberg_event_date, vendor public_date) where both exist
    q_mask = ~is_annual
    both_q = q_mask & out["bloomberg_event_date"].notna() & out["public_date"].notna()
    raw_avail.loc[both_q] = np.maximum(
        out.loc[both_q, "bloomberg_event_date"].values,
        out.loc[both_q, "public_date"].values,
    )
    only_bb = q_mask & out["bloomberg_event_date"].notna() & out["public_date"].isna()
    raw_avail.loc[only_bb] = out.loc[only_bb, "bloomberg_event_date"]
    only_v = q_mask & out["bloomberg_event_date"].isna() & out["public_date"].notna()
    raw_avail.loc[only_v] = out.loc[only_v, "public_date"]

    # Arm A audited annual: vendor public_date if >= period_end + 30d, else conservative statutory 90d lag
    ann_valid_pub = is_annual & out["public_date"].notna() & (
        out["public_date"] >= out["period_end"] + pd.Timedelta(days=30)
    )
    raw_avail.loc[ann_valid_pub] = out.loc[ann_valid_pub, "public_date"]
    ann_fallback = is_annual & (~ann_valid_pub) & out["period_end"].notna()
    raw_avail.loc[ann_fallback] = out.loc[ann_fallback, "period_end"] + pd.Timedelta(days=statutory_annual_lag_days)

    out["raw_available_date"] = raw_avail

    # Flag probable vendor overwrite / review lag when vendor public_date > bloomberg_event_date + 20d
    out["vendor_overwrite_lag_days"] = (out["public_date"] - out["bloomberg_event_date"]).dt.days
    out["probable_overwrite_flag"] = out["vendor_overwrite_lag_days"] > 20

    # Map strictly to NEXT HOSE trading day (> raw_available_date)
    cal = np.sort(pd.to_datetime(list(vnindex_dates)).values.astype("datetime64[ns]"))
    eff = np.full(len(out), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid_mask = out["raw_available_date"].notna().values
    if valid_mask.any():
        idx = np.searchsorted(cal, out.loc[valid_mask, "raw_available_date"].values.astype("datetime64[ns]"), side="right")
        valid_idx = idx < len(cal)
        eff_sub = np.full(valid_mask.sum(), np.datetime64("NaT"), dtype="datetime64[ns]")
        eff_sub[valid_idx] = cal[idx[valid_idx]]
        eff[valid_mask] = eff_sub

    out["effective_available_date"] = pd.to_datetime(eff)
    return out


def validate_no_lookahead(panel_df: pd.DataFrame) -> None:
    """Assert strict point-in-time invariants before modeling."""
    if "effective_available_date" in panel_df.columns and "formation_date" in panel_df.columns:
        valid = panel_df.dropna(subset=["effective_available_date", "formation_date"])
        leaks = valid[valid["effective_available_date"] > valid["formation_date"]]
        if len(leaks) > 0:
            raise AssertionError(f"Look-ahead violation: {len(leaks)} rows have effective_available_date > formation_date")


def load_fiin_data1_rf(fiin_data1_path: Path) -> pd.DataFrame:
    """Extract Vietnam 1-year Government Bond yield from Fiin_Data1.xlsx as monthly Risk-Free Rate."""
    wb = openpyxl.load_workbook(fiin_data1_path, read_only=True, data_only=True)
    ws = wb[" dbo . FGFB_BOTV_DR_YieldCurve "]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r and len(r) > 9 and str(r[9]).strip().lower() in ("1 years", "1 year"):
            rows.append({"trade_date": pd.to_datetime(r[2]), "rf_1y_ann_pct": float(r[6])})
    wb.close()
    df = pd.DataFrame(rows).dropna().sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    df["rf_monthly"] = (1.0 + df["rf_1y_ann_pct"] / 100.0) ** (1.0 / 12.0) - 1.0
    return df


def load_fiin_data1_cash_dividends(fiin_data1_path: Path, tickers: list[str] | None = None) -> pd.DataFrame:
    """Extract cash dividend payouts from Fiin_Data1.xlsx to audit Close_Adjusted = Total Return."""
    wb = openpyxl.load_workbook(fiin_data1_path, read_only=True, data_only=True)
    ws = wb["stx_cpa_CashDividendPayout"]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r or r[1] is None or r[4] is None:
            continue
        rows.append(
            {
                "organ_code": str(r[1]).strip(),
                "public_date": pd.to_datetime(r[2], errors="coerce"),
                "exright_date": pd.to_datetime(r[4], errors="coerce"),
                "payout_date": pd.to_datetime(r[5], errors="coerce"),
                "cash_div_vnd": pd.to_numeric(r[6], errors="coerce"),
                "dividend_year": r[8],
            }
        )
    wb.close()
    df = pd.DataFrame(rows).dropna(subset=["exright_date", "cash_div_vnd"])
    if tickers:
        df = df[df["organ_code"].isin(tickers)]
    return df.sort_values(["organ_code", "exright_date"]).reset_index(drop=True)
