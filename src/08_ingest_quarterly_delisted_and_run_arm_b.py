"""Stage 2 v2 Master Pipeline (Forensic Audit Clean Rebuild):
  - Module 1: Clean Quarterly BCTC Ingestion & Deterministic FYE-Aware Bloomberg Matching
              + FYE-Aware Circular 96/2020 Anti-Overwrite Guards (Zero Wrong-Period Look-Ahead)
  - Module 2: Matched Arm A v2 & Arm B v2 Panels on `trade_date` (`bm_ann` vs `bm_q`,
              zero `pb <= 0` trap, zero quarterly book-value leakage into Arm A, zero `q_missing_flag`)
  - Module 3: Orthogonal Expanding Walk-Forward (2020-2025 = 72 OOS months):
              * Cross-sectional rank scaling [-1, +1] (VIF < 15, cond < 50)
              * Fair 13-vs-13 Non-ML Scoring Rule (+ separate 15-signal ablation)
              * 1/N-scaled Elastic Net Logistic + Fold Coefficient Attribution
              * early_stopping=False 10-Seed Bagged Shallow HistGBDT + Seed Sensitivity & Permutation Importance
  - Module 4: Total-Return VN-FF4 (MKT_VW_RF + full factor loadings), Tiered Liquidity TC,
              Full Risk Management & Q1-Q5 Picking vs. Avoidance / Top-80% Ex-Q1 Overlay,
              EW vs. VW (10% cap), BH-FDR q-values, Bailey-Lopez de Prado DSR, H2/H3/H4 tests
  - Module 5: Clean HOSE-Only Delisted Backfill (truncated strictly at `hose_delist_date`, excl. IBC,
              no UPCoM/OTC leakage, clean shared Price+Accounting features) & Full All-3-Model Robustness
  - Module 6: CIO Operational Economics & AUM Capacity-Cost Governance ($5M / $20M / $50M)

NEVER modifies any raw file in `data/raw_financials/` or breaks Stage 1 / Stage 2 Arm A v1 parquets.
"""

from __future__ import annotations

import importlib.util
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
RAW_FIN_DIR = ROOT / "data" / "raw_financials"
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
TABLE_DIR = ROOT / "outputs" / "tables"


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


proto = _load_mod("proto_mod", "src/02_event_drift_and_prototype.py")
arma = _load_mod("arma_mod", "src/07_ingest_annual_and_run_arm_a.py")

# Exact 10-for-10 symmetric non-redundant accounting ratios
# (excluding ebit/current_assets/current_liab [100% NaN in Q], debt_to_equity [rank-identical to debt_to_assets],
#  and roa [DuPont redundancy ROA = ROE*(1 - D/A)], achieving cond < 10 and max_VIF < 10)
ANNUAL_RATIO_COLS_V2 = [
    "roe_ann",
    "gp_assets_ann",
    "gross_margin_ann",
    "net_margin_ann",
    "cfo_assets_ann",
    "accruals_ann",
    "debt_to_assets_ann",
    "asset_growth_ann",
    "rev_growth_ann",
    "npat_change_assets_ann",
]

QUARTERLY_RATIO_COLS_V2 = [
    "roe_ttm",
    "gp_assets_ttm",
    "gross_margin_ttm",
    "net_margin_ttm",
    "cfo_assets_ttm",
    "accruals_ttm",
    "debt_to_assets_q",
    "asset_growth_q_yoy",
    "rev_growth_q_yoy",
    "npat_sue_assets_q",
]

MARKET_COLS_V2 = [
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m_skip1m",
    "vol_60d",
    "log_mcap",
    "log_adtv_60d",
    "turnover_60d",
]

FEATURE_COLS_ARM_A = MARKET_COLS_V2 + ["bm_ann", "neg_equity_flag_ann"] + ANNUAL_RATIO_COLS_V2
FEATURE_COLS_ARM_B = (
    MARKET_COLS_V2
    + ["bm_q", "neg_equity_flag_q"]
    + QUARTERLY_RATIO_COLS_V2
    + ["roe_novelty_q_minus_ann", "margin_novelty_q_minus_ann", "report_age_days"]
)

# Clean price + accounting feature subset for HOSE-only delisted robustness (no missing-microstructure NaN imputation!)
DELIST_MARKET_COLS = ["ret_1m", "ret_3m", "ret_6m", "ret_12m_skip1m", "vol_60d"]
DELIST_FEATURE_COLS_A = DELIST_MARKET_COLS + ["neg_equity_flag_ann"] + ANNUAL_RATIO_COLS_V2
DELIST_FEATURE_COLS_B = (
    DELIST_MARKET_COLS
    + ["neg_equity_flag_q"]
    + QUARTERLY_RATIO_COLS_V2
    + ["roe_novelty_q_minus_ann", "margin_novelty_q_minus_ann", "report_age_days"]
)

HISTGBDT_SEEDS = [42, 7, 101, 2024, 13, 29, 53, 89, 137, 251]
EULER_GAMMA = 0.5772156649015329


def _next_trading_day(raw_dates: pd.Series, cal_sorted: np.ndarray) -> pd.Series:
    eff = np.full(len(raw_dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = raw_dates.notna().values
    if valid.any():
        arr = pd.to_datetime(raw_dates.loc[valid]).to_numpy(dtype="datetime64[ns]")
        idx = np.searchsorted(cal_sorted, arr, side="right")
        ok = idx < len(cal_sorted)
        sub = np.full(valid.sum(), np.datetime64("NaT"), dtype="datetime64[ns]")
        sub[ok] = cal_sorted[idx[ok]]
        eff[valid] = sub
    return pd.Series(pd.to_datetime(eff), index=raw_dates.index)


def _infer_fye_months(bb_df: pd.DataFrame) -> dict[str, int]:
    """Infer each ticker's fiscal year-end month deterministically from Bloomberg Q1 announcement dates."""
    q1 = bb_df[bb_df["period_code"] == "Q1"].copy()
    q1["ticker"] = q1["ticker"].astype(str).str.strip().str.upper()
    q1["ev_month"] = pd.to_datetime(q1["event_date"]).dt.month
    med_m = q1.groupby("ticker")["ev_month"].median()
    fye_map: dict[str, int] = {}
    for tk, m in med_m.items():
        m_int = int(round(float(m)))
        if m_int in (7, 8):
            fye_map[tk] = 3
        elif m_int in (10, 11):
            fye_map[tk] = 6
        elif m_int in (1, 2):
            fye_map[tk] = 9
        else:
            fye_map[tk] = 12
    return fye_map


def _build_exact_bloomberg_calendar_map(bb_df: pd.DataFrame, fye_map: dict[str, int]) -> pd.DataFrame:
    """Deterministically map every Bloomberg (ticker, fiscal_year, period_code) to exact calendar period_end.
    Eliminates 100% of wrong-period merge_asof look-ahead matches (e.g., Q1 matched to prior FY audit).
    """
    bb = bb_df[bb_df["period_code"].isin(["Q1", "Q2", "Q3", "Q4", "Y_PRELIM_Q4"])][
        ["ticker", "event_date", "fiscal_year", "period_code"]
    ].dropna().copy()
    bb["ticker"] = bb["ticker"].astype(str).str.strip().str.upper()
    bb["event_date"] = pd.to_datetime(bb["event_date"])
    bb["fiscal_year"] = pd.to_numeric(bb["fiscal_year"], errors="coerce").astype(int)
    bb["fye_month"] = bb["ticker"].map(fye_map).fillna(12).astype(int)

    q_num_map = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Y_PRELIM_Q4": 4}
    bb["q_num"] = bb["period_code"].map(q_num_map).astype(int)

    # Quarter q_num of fiscal year Y ending in (Y, fye_month) ends (4 - q_num) * 3 months before (Y, fye_month)
    total_months = bb["fiscal_year"] * 12 + (bb["fye_month"] - 1) - (4 - bb["q_num"]) * 3
    cal_yr = total_months // 12
    cal_mo = (total_months % 12) + 1
    bb["cal_period_end"] = pd.to_datetime(
        {"year": cal_yr, "month": cal_mo, "day": 1}
    ) + pd.offsets.MonthEnd(0)

    bb["bb_lag_days"] = (bb["event_date"] - bb["cal_period_end"]).dt.days
    is_fye_q = bb["q_num"] == 4
    # Enforce realistic announcement window: >= 10d after quarter-end (zero premature/prior-year leaks),
    # <= 75d for interim quarters Q1-Q3 and <= 120d for FYE quarters (allowing audited FYE release).
    valid_lag = (bb["bb_lag_days"] >= 10) & (
        np.where(is_fye_q, bb["bb_lag_days"] <= 120, bb["bb_lag_days"] <= 75)
    )
    bb_clean = bb[valid_lag].sort_values(["ticker", "cal_period_end", "event_date"]).copy()
    bb_exact = bb_clean.drop_duplicates(subset=["ticker", "cal_period_end"], keep="first")[
        ["ticker", "cal_period_end", "event_date", "bb_lag_days", "period_code"]
    ].rename(
        columns={
            "cal_period_end": "period_end",
            "event_date": "bloomberg_event_date",
            "period_code": "bb_period_code",
        }
    )
    return bb_exact


def _compute_quarterly_ratios(qdf: pd.DataFrame) -> pd.DataFrame:
    """Compute 12 strictly backward-looking TTM/YoY quarterly ratios on consecutive calendar quarters."""
    df = qdf.copy()
    q_num_map = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}
    df["q_num"] = df["period"].map(q_num_map).astype(int)
    df["q_idx"] = df["fiscal_year"] * 4 + df["q_num"]
    df = df.sort_values(["ticker", "q_idx"]).reset_index(drop=True)

    g = df.groupby("ticker", sort=False)
    consec_4q = (df["q_idx"] - g["q_idx"].shift(3)) == 3
    consec_yoy = (df["q_idx"] - g["q_idx"].shift(4)) == 4

    def _ttm(col: str) -> pd.Series:
        s = g[col].transform(lambda x: x.rolling(4, min_periods=4).sum())
        return s.where(consec_4q)

    rev_ttm = _ttm("net_revenue")
    gp_ttm = _ttm("gross_profit")
    npat_ttm = _ttm("npat")
    pnpat_ttm = _ttm("parent_npat")
    cfo_ttm = _ttm("cfo")

    prev_rev_q = g["net_revenue"].shift(4).where(consec_yoy)
    prev_npat_q = g["npat"].shift(4).where(consec_yoy)
    prev_ta_q = g["total_assets"].shift(4).where(consec_yoy)

    df["roe_ttm"] = arma._safe_div(pnpat_ttm, df["total_equity"], require_pos_den=True)
    df["roa_ttm"] = arma._safe_div(npat_ttm, df["total_assets"], require_pos_den=True)
    df["gp_assets_ttm"] = arma._safe_div(gp_ttm, df["total_assets"], require_pos_den=True)
    df["gross_margin_ttm"] = arma._safe_div(gp_ttm, rev_ttm, require_pos_den=True)
    df["net_margin_ttm"] = arma._safe_div(npat_ttm, rev_ttm, require_pos_den=True)
    df["cfo_assets_ttm"] = arma._safe_div(cfo_ttm, df["total_assets"], require_pos_den=True)
    df["accruals_ttm"] = arma._safe_div(npat_ttm - cfo_ttm, df["total_assets"], require_pos_den=True)
    df["debt_to_equity_q"] = arma._safe_div(df["total_liab"], df["total_equity"], require_pos_den=True)
    df["debt_to_assets_q"] = arma._safe_div(df["total_liab"], df["total_assets"], require_pos_den=True)
    df["asset_growth_q_yoy"] = arma._safe_div(df["total_assets"] - prev_ta_q, prev_ta_q, require_pos_den=True)
    df["rev_growth_q_yoy"] = arma._safe_div(df["net_revenue"] - prev_rev_q, prev_rev_q, require_pos_den=True)
    df["npat_sue_assets_q"] = arma._safe_div(df["npat"] - prev_npat_q, prev_ta_q, require_pos_den=True)
    return df


# ---------------------------------------------------------------------------
# MODULE 1: CLEAN QUARTERLY BCTC INGESTION & FYE-AWARE DUAL VINTAGE DATING
# ---------------------------------------------------------------------------
def ingest_clean_quarterly_financials(
    bb_df: pd.DataFrame, cal_sorted: np.ndarray
) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    parts = [pd.read_csv(RAW_FIN_DIR / f"03_fin_quarterly_part{i}.csv", low_memory=False) for i in (1, 2, 3)]
    df = pd.concat(parts, ignore_index=True)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["period"] = df["period"].astype(str).str.strip().str.upper()
    df["fiscal_year"] = pd.to_numeric(df["fiscal_year"], errors="coerce").astype(int)
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")

    assert len(df) == 12388, f"Expected 12,388 quarterly rows, got {len(df)}"
    assert df["ticker"].nunique() == 304, f"Expected 304 unique quarterly tickers, got {df['ticker'].nunique()}"
    assert df.duplicated(subset=["ticker", "fiscal_year", "period"]).sum() == 0, "Duplicate quarterly keys!"

    core_vas = [
        "net_revenue", "gross_profit", "npat", "parent_npat",
        "cash_equiv", "total_assets", "total_liab", "total_equity", "cfo",
    ]
    for c in core_vas:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["total_equity_raw"] = df["total_equity"].copy()
    bs_gap = (df["total_assets"] - df["total_liab"] - df["total_equity_raw"]).abs()
    c200_mask = (df["fiscal_year"] <= 2017) & (bs_gap > 1.0e6) & ((df["total_assets"] - df["total_liab"]) > 0)
    df["q_equity_reconciled_flag"] = c200_mask
    df.loc[c200_mask, "total_equity"] = df.loc[c200_mask, "total_assets"] - df.loc[c200_mask, "total_liab"]

    # Deterministic FYE-aware exact matching on (ticker, period_end) — ZERO wrong-period look-ahead
    fye_map = _infer_fye_months(bb_df)
    bb_exact = _build_exact_bloomberg_calendar_map(bb_df, fye_map)
    df["fye_month"] = df["ticker"].map(fye_map).fillna(12).astype(int)
    df = df.merge(bb_exact, on=["ticker", "period_end"], how="left")

    matched_bb = df[df["bloomberg_event_date"].notna()]
    assert (matched_bb["bb_lag_days"] >= 10).all(), "Bloomberg wrong-period look-ahead (<10d) detected!"

    # (1) Naive Vintage: Bloomberg exact-period announcement date (fallback period_end + 30d) -> next trading day
    raw_naive = df["bloomberg_event_date"].fillna(df["period_end"] + pd.Timedelta(days=30))
    df["raw_avail_naive"] = raw_naive
    df["eff_avail_naive"] = _next_trading_day(raw_naive, cal_sorted)

    # (2) Conservative Anti-Overwrite (PRIMARY LOCKED, FYE-aware Circular 96/2020):
    #     - Unaudited: raw_naive -> next trading day
    #     - Audited/Reviewed ('Đã kiểm toán') at firm's true FYE month: max(raw_naive, period_end + 90d)
    #     - Audited/Reviewed ('Đã kiểm toán') at interim/H1 month: max(raw_naive, period_end + 60d)
    is_aud = df["audit_status"].astype(str).str.strip() == "Đã kiểm toán"
    is_true_fye = df["period_end"].dt.month == df["fye_month"]
    statutory_floor = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    statutory_floor.loc[is_aud & is_true_fye] = df.loc[is_aud & is_true_fye, "period_end"] + pd.Timedelta(days=90)
    statutory_floor.loc[is_aud & (~is_true_fye)] = df.loc[is_aud & (~is_true_fye), "period_end"] + pd.Timedelta(days=60)

    raw_cons = raw_naive.copy()
    mask_floor = statutory_floor.notna()
    raw_cons.loc[mask_floor] = np.maximum(
        raw_naive.loc[mask_floor].to_numpy(dtype="datetime64[ns]"),
        statutory_floor.loc[mask_floor].to_numpy(dtype="datetime64[ns]"),
    )
    df["raw_avail_conservative"] = raw_cons
    df["eff_avail_conservative"] = _next_trading_day(raw_cons, cal_sorted)
    df["conservative_delay_days"] = (df["raw_avail_conservative"] - df["raw_avail_naive"]).dt.days

    df = _compute_quarterly_ratios(df)

    # Save audit summary of full-population 12,388-row overwrite structure
    audit_rows = []
    for per in ("Q1", "Q2", "Q3", "Q4"):
        sub = df[df["period"] == per]
        n = len(sub)
        n_aud = int((sub["audit_status"] == "Đã kiểm toán").sum())
        n_bb = int(sub["bloomberg_event_date"].notna().sum())
        med_lag = float(sub["bb_lag_days"].median())
        min_lag = float(sub["bb_lag_days"].min()) if n_bb > 0 else np.nan
        med_delay = float(sub["conservative_delay_days"].median())
        audit_rows.append(
            {
                "period": per,
                "n_rows": n,
                "n_audited_or_reviewed": n_aud,
                "pct_audited_or_reviewed": round(100.0 * n_aud / n, 2),
                "n_bb_matched": n_bb,
                "pct_bb_matched": round(100.0 * n_bb / n, 2),
                "median_bb_lag_days": med_lag,
                "min_bb_lag_days": min_lag,
                "median_conservative_extra_delay_days": med_delay,
            }
        )
    audit_rows.append(
        {
            "period": "ALL",
            "n_rows": len(df),
            "n_audited_or_reviewed": int(is_aud.sum()),
            "pct_audited_or_reviewed": round(100.0 * is_aud.mean(), 2),
            "n_bb_matched": int(df["bloomberg_event_date"].notna().sum()),
            "pct_bb_matched": round(100.0 * df["bloomberg_event_date"].notna().mean(), 2),
            "median_bb_lag_days": float(df["bb_lag_days"].median()),
            "min_bb_lag_days": float(df["bb_lag_days"].min()),
            "median_conservative_extra_delay_days": float(df["conservative_delay_days"].median()),
        }
    )
    pd.DataFrame(audit_rows).to_csv(DIAG_DIR / "quarterly_audit_summary.csv", index=False, encoding="utf-8-sig")

    out_path = CLEAN_DIR / "hose_quarterly_financials.parquet"
    df.to_parquet(out_path, index=False)
    print(
        f"[Module 1 - Quarterly Clean v2] {len(df):,} rows, {df['ticker'].nunique()} tickers | "
        f"Exact-period BB match={100*df['bloomberg_event_date'].notna().mean():.1f}% "
        f"(min lag={df['bb_lag_days'].min():.0f}d, 0 wrong-period leaks) | "
        f"Audited/Reviewed: Q2={100*(df.loc[df['period']=='Q2','audit_status']=='Đã kiểm toán').mean():.1f}%, "
        f"Q4={100*(df.loc[df['period']=='Q4','audit_status']=='Đã kiểm toán').mean():.1f}%"
    )
    return df, fye_map, bb_exact


# ---------------------------------------------------------------------------
# MODULE 2: MATCHED ARM A v2 & ARM B v2 PANELS ON `trade_date` (PURE bm_ann vs bm_q)
# ---------------------------------------------------------------------------
def build_matched_v2_panels(
    panel_a_orig: pd.DataFrame, ann_df: pd.DataFrame, q_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base_cols = [
        "formation_date", "return_end_date", "trade_date", "ticker",
        "market_cap_vnd", "adtv_60d_med", "vni_ret_next_1m", "ret_next_1m", "y_above_med",
    ] + MARKET_COLS_V2
    base = panel_a_orig[base_cols].copy()
    base["trade_date"] = pd.to_datetime(base["trade_date"])
    base["formation_date"] = pd.to_datetime(base["formation_date"])
    base["return_end_date"] = pd.to_datetime(base["return_end_date"])
    base = base.sort_values(["trade_date", "ticker"]).reset_index(drop=True)

    # Pure Annual join strictly on `trade_date` (<= trade_date)
    ann_sub = ann_df[ann_df["effective_available_date"].notna()][
        ["ticker", "fiscal_year", "period", "period_end", "effective_available_date", "total_equity"]
        + ANNUAL_RATIO_COLS_V2
    ].rename(
        columns={
            "fiscal_year": "ann_fiscal_year",
            "period": "ann_period",
            "period_end": "ann_period_end",
            "effective_available_date": "ann_effective_available_date",
            "total_equity": "total_equity_ann",
        }
    ).sort_values(["ann_effective_available_date", "ticker"]).reset_index(drop=True)

    pa_v2 = pd.merge_asof(
        base,
        ann_sub,
        left_on="trade_date",
        right_on="ann_effective_available_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=540),
    )
    m_ann = pa_v2[pa_v2["ann_effective_available_date"].notna()]
    assert (m_ann["ann_effective_available_date"] <= m_ann["trade_date"]).all(), "Annual look-ahead > trade_date!"

    # Pure Annual Book-to-Market (ZERO quarterly pb leakage, ZERO negative-equity value trap!)
    pa_v2["bm_ann"] = np.where(
        (pa_v2["total_equity_ann"] > 0) & (pa_v2["market_cap_vnd"] > 0),
        pa_v2["total_equity_ann"] / pa_v2["market_cap_vnd"],
        np.nan,
    )
    pa_v2["neg_equity_flag_ann"] = np.where(
        pa_v2["total_equity_ann"].notna() & (pa_v2["total_equity_ann"] <= 0), 1.0, 0.0
    )
    pa_v2["annual_report_age_days"] = (pa_v2["trade_date"] - pa_v2["ann_period_end"]).dt.days.astype(float)
    pa_v2 = pa_v2.sort_values(["formation_date", "ticker"]).reset_index(drop=True)
    assert len(pa_v2) == len(panel_a_orig)
    pa_v2.to_parquet(CLEAN_DIR / "panel_arm_a_nonfin_v2.parquet", index=False)

    def _attach_q(avail_col: str, out_name: str) -> pd.DataFrame:
        q_sub = q_df[q_df[avail_col].notna()][
            ["ticker", "fiscal_year", "period", "period_end", "audit_status", "fye_month", avail_col, "total_equity"]
            + QUARTERLY_RATIO_COLS_V2
        ].rename(
            columns={
                "fiscal_year": "q_fiscal_year",
                "period": "q_period",
                "period_end": "q_period_end",
                "audit_status": "q_audit_status",
                avail_col: "q_effective_available_date",
                "total_equity": "total_equity_q",
            }
        ).sort_values(["q_effective_available_date", "ticker"]).reset_index(drop=True)

        pb = pd.merge_asof(
            pa_v2.sort_values(["trade_date", "ticker"]).reset_index(drop=True),
            q_sub,
            left_on="trade_date",
            right_on="q_effective_available_date",
            by="ticker",
            direction="backward",
            tolerance=pd.Timedelta(days=365),
        )
        mq = pb[pb["q_effective_available_date"].notna()]
        assert (mq["q_effective_available_date"] <= mq["trade_date"]).all(), f"Q look-ahead > trade_date in {out_name}!"
        assert (mq["q_effective_available_date"] <= mq["formation_date"]).all(), f"Q look-ahead > formation_date in {out_name}!"
        if avail_col == "eff_avail_conservative":
            is_aud_q = mq["q_audit_status"] == "Đã kiểm toán"
            is_fye_q = mq["q_period_end"].dt.month == mq["fye_month"]
            fye_aud = mq[is_aud_q & is_fye_q]
            int_aud = mq[is_aud_q & (~is_fye_q)]
            assert (fye_aud["q_effective_available_date"] > fye_aud["q_period_end"] + pd.Timedelta(days=90)).all()
            assert (int_aud["q_effective_available_date"] > int_aud["q_period_end"] + pd.Timedelta(days=60)).all()

        pb["bm_q"] = np.where(
            (pb["total_equity_q"] > 0) & (pb["market_cap_vnd"] > 0),
            pb["total_equity_q"] / pb["market_cap_vnd"],
            np.nan,
        )
        pb["neg_equity_flag_q"] = np.where(
            pb["total_equity_q"].notna() & (pb["total_equity_q"] <= 0), 1.0, 0.0
        )
        pb["report_age_days"] = (pb["trade_date"] - pb["q_period_end"]).dt.days.astype(float)
        pb["roe_novelty_q_minus_ann"] = pb["roe_ttm"] - pb["roe_ann"]
        pb["margin_novelty_q_minus_ann"] = pb["net_margin_ttm"] - pb["net_margin_ann"]
        pb = pb.sort_values(["formation_date", "ticker"]).reset_index(drop=True)
        assert len(pb) == len(pa_v2)
        pb.to_parquet(CLEAN_DIR / out_name, index=False)

        oos = pb[pb["formation_date"] >= "2020-01-01"]
        print(
            f"[Module 2 - {out_name}] {len(pb):,} rows | OOS q_match={100*oos['q_effective_available_date'].notna().mean():.2f}%, "
            f"TTM ROE={100*oos['roe_ttm'].notna().mean():.2f}%, bm_q>0={100*oos['bm_q'].notna().mean():.2f}%, "
            f"neg_eq={int(oos['neg_equity_flag_q'].sum())}"
        )
        return pb

    pb_cons = _attach_q("eff_avail_conservative", "panel_arm_b_nonfin.parquet")
    pb_naive = _attach_q("eff_avail_naive", "panel_arm_b_naive_nonfin.parquet")
    return pa_v2, pb_cons, pb_naive


# ---------------------------------------------------------------------------
# MODULE 3: CROSS-SECTIONAL RANK SCALING, COLLINEARITY CHECK & WALK-FORWARD
# ---------------------------------------------------------------------------
def rank_standardize_cross_section(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Gu-Kelly-Xiu (2020) cross-sectional centered percentile rank in [-1, +1]; binary flags preserved."""
    out = df.copy()
    binary_flags = {"neg_equity_flag_ann", "neg_equity_flag_q"}
    for col in feature_cols:
        if col in binary_flags:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
        else:
            s = pd.to_numeric(out[col], errors="coerce")
            ranked = s.groupby(out["formation_date"]).rank(pct=True)
            out[col] = (2.0 * ranked - 1.0).fillna(0.0).astype(float)
    return out


def compute_collinearity_diagnostics(
    panel_a: pd.DataFrame, panel_b: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for arm_lbl, df_raw, cols in [
        ("Arm A v2 (20 features)", panel_a, FEATURE_COLS_ARM_A),
        ("Arm B v2 Orthogonal (23 features)", panel_b, FEATURE_COLS_ARM_B),
    ]:
        sub = rank_standardize_cross_section(df_raw[df_raw["formation_date"] >= "2020-01-01"], cols)
        X = sub[cols].values.astype(float)
        # Standardize columns for exact VIF & correlation condition number
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Z = (X - mu) / sd
        corr = np.corrcoef(Z, rowvar=False)
        eigvals = np.linalg.eigvalsh(corr)
        cond_num = float(np.sqrt(np.max(eigvals) / max(np.min(eigvals), 1e-12)))
        inv_corr = np.linalg.pinv(corr)
        vifs = np.diag(inv_corr)
        for c, v, s_val in zip(cols, vifs, X.std(axis=0)):
            rows.append(
                {
                    "arm": arm_lbl,
                    "feature": c,
                    "vif": float(v),
                    "oos_std": float(s_val),
                    "arm_condition_number": cond_num,
                    "arm_max_vif": float(np.max(vifs)),
                }
            )
    diag = pd.DataFrame(rows)
    diag.to_csv(DIAG_DIR / "feature_collinearity_v2.csv", index=False)
    for arm_lbl, g in diag.groupby("arm"):
        print(
            f"[Collinearity Check] {arm_lbl}: cond={g['arm_condition_number'].iloc[0]:.2f}, "
            f"max_VIF={g['arm_max_vif'].iloc[0]:.2f} ({g.loc[g['vif'].idxmax(), 'feature']}), "
            f"min_std={g['oos_std'].min():.4f}"
        )
    return diag


def _compute_nonml_score(std_panel: pd.DataFrame, arm: str, delist_mode: bool = False) -> pd.Series:
    """Exact Fair 13-vs-13 Non-ML Composite (or 11-vs-11 without microstructure in delist_mode)."""
    if delist_mode:
        if arm == "A":
            return (
                -std_panel["ret_1m"]
                + std_panel["ret_6m"]
                + std_panel["ret_12m_skip1m"]
                - std_panel["vol_60d"]
                + std_panel["roe_ann"]
                + std_panel["gp_assets_ann"]
                + std_panel["net_margin_ann"]
                + std_panel["cfo_assets_ann"]
                - std_panel["accruals_ann"]
                - std_panel["debt_to_assets_ann"]
                + std_panel["npat_change_assets_ann"]
            ) / 11.0 - 2.0 * std_panel["neg_equity_flag_ann"]
        return (
            -std_panel["ret_1m"]
            + std_panel["ret_6m"]
            + std_panel["ret_12m_skip1m"]
            - std_panel["vol_60d"]
            + std_panel["roe_ttm"]
            + std_panel["gp_assets_ttm"]
            + std_panel["net_margin_ttm"]
            + std_panel["cfo_assets_ttm"]
            - std_panel["accruals_ttm"]
            - std_panel["debt_to_assets_q"]
            + std_panel["npat_sue_assets_q"]
        ) / 11.0 - 2.0 * std_panel["neg_equity_flag_q"]

    if arm == "A":
        return (
            -std_panel["ret_1m"]
            + std_panel["ret_6m"]
            + std_panel["ret_12m_skip1m"]
            - std_panel["vol_60d"]
            + std_panel["log_adtv_60d"]
            + std_panel["bm_ann"]
            + std_panel["roe_ann"]
            + std_panel["gp_assets_ann"]
            + std_panel["net_margin_ann"]
            + std_panel["cfo_assets_ann"]
            - std_panel["accruals_ann"]
            - std_panel["debt_to_assets_ann"]
            + std_panel["npat_change_assets_ann"]
        ) / 13.0 - 2.0 * std_panel["neg_equity_flag_ann"]

    return (
        -std_panel["ret_1m"]
        + std_panel["ret_6m"]
        + std_panel["ret_12m_skip1m"]
        - std_panel["vol_60d"]
        + std_panel["log_adtv_60d"]
        + std_panel["bm_q"]
        + std_panel["roe_ttm"]
        + std_panel["gp_assets_ttm"]
        + std_panel["net_margin_ttm"]
        + std_panel["cfo_assets_ttm"]
        - std_panel["accruals_ttm"]
        - std_panel["debt_to_assets_q"]
        + std_panel["npat_sue_assets_q"]
    ) / 13.0 - 2.0 * std_panel["neg_equity_flag_q"]


def _eval_cv_rank_ic_factory(model_factory, train_sub: pd.DataFrame, feature_cols: list[str], n_splits: int = 3) -> float:
    months = sorted(train_sub["formation_date"].unique())
    if len(months) < 18:
        return np.nan
    val_size = max(4, len(months) // (n_splits + 2))
    ics = []
    for k in range(n_splits):
        val_end_idx = len(months) - (n_splits - 1 - k) * val_size
        val_start_idx = val_end_idx - val_size
        if val_start_idx < 10:
            continue
        val_months = set(months[val_start_idx:val_end_idx])
        first_val_date = min(val_months)
        tr = train_sub[train_sub["return_end_date"] <= first_val_date]
        va = train_sub[train_sub["formation_date"].isin(val_months)]
        if len(tr) < 100 or len(va) < 50:
            continue
        clf = model_factory(len(tr))
        clf.fit(tr[feature_cols].values, tr["y_above_med"].values)
        preds = clf.predict_proba(va[feature_cols].values)[:, 1]
        va_tmp = va[["formation_date", "ret_next_1m"]].copy()
        va_tmp["pred"] = preds
        for _, grp in va_tmp.groupby("formation_date"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", stats.ConstantInputWarning)
                ic, _ = stats.spearmanr(grp["pred"], grp["ret_next_1m"])
            if not np.isnan(ic):
                ics.append(ic)
    return float(np.mean(ics)) if ics else np.nan


def _perm_ic_importance(
    models: list, test_df: pd.DataFrame, feature_cols: list[str], base_preds: np.ndarray, n_repeats: int = 3
) -> dict[str, float]:
    """Fast OOS Rank-IC drop permutation importance for bagged HistGBDT."""
    def _mean_ic(preds: np.ndarray) -> float:
        tmp = test_df[["formation_date", "ret_next_1m"]].copy()
        tmp["p"] = preds
        ics = []
        for _, g in tmp.groupby("formation_date"):
            ic, _ = stats.spearmanr(g["p"], g["ret_next_1m"])
            if not np.isnan(ic):
                ics.append(ic)
        return float(np.mean(ics)) if ics else 0.0

    base_ic = _mean_ic(base_preds)
    X_base = test_df[feature_cols].values.copy()
    rng = np.random.default_rng(42)
    imp = {}
    for j, col in enumerate(feature_cols):
        drops = []
        for _ in range(n_repeats):
            X_perm = X_base.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            p_perm = np.mean([m.predict_proba(X_perm)[:, 1] for m in models], axis=0)
            drops.append(base_ic - _mean_ic(p_perm))
        imp[col] = float(np.mean(drops))
    return imp


def run_walkforward_v2(
    panel: pd.DataFrame,
    feature_cols: list[str],
    arm_type: str,
    arm_label: str = "",
    run_models: tuple[str, ...] = ("nonml", "elasticnet", "histgbdt"),
    delist_mode: bool = False,
    record_attribution: bool = False,
    record_seed_preds: bool = False,
    train_start: str = "2017-01-01",
    oos_years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    std_panel = rank_standardize_cross_section(panel, feature_cols)
    if "nonml" in run_models:
        std_panel["score_nonml"] = _compute_nonml_score(std_panel, arm_type, delist_mode=delist_mode)
        if arm_type == "B" and (not delist_mode):
            std_panel["score_nonml_15ablation"] = (
                std_panel["score_nonml"] * 13.0
                + 26.0 * std_panel["neg_equity_flag_q"]
                + std_panel["roe_novelty_q_minus_ann"]
                - std_panel["report_age_days"]
            ) / 15.0 - 2.0 * std_panel["neg_equity_flag_q"]

    en_grid = [(a, l1) for a in (1e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1) for l1 in (0.1, 0.5, 0.9)]
    gb_grid = [(d, l2) for d in (2, 3) for l2 in (5.0, 25.0, 100.0)]

    oos_chunks = []
    fold_rows = []
    attr_rows = []

    for yr in oos_years:
        test_df = std_panel[std_panel["formation_date"].dt.year == yr].copy()
        if test_df.empty:
            continue
        first_test_date = test_df["formation_date"].min()
        train_df = std_panel[
            (std_panel["formation_date"] >= train_start)
            & (std_panel["return_end_date"] <= first_test_date)
        ].copy()
        assert train_df["return_end_date"].max() <= first_test_date, f"Walk-forward leak in {yr}!"

        rec = {
            "arm": arm_label or arm_type,
            "oos_year": yr,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "train_min_formation_date": train_df["formation_date"].min().strftime("%Y-%m-%d"),
            "train_max_return_end_date": train_df["return_end_date"].max().strftime("%Y-%m-%d"),
            "test_first_formation_date": first_test_date.strftime("%Y-%m-%d"),
            "early_stopping": False,
        }

        if "elasticnet" in run_models:
            best_sc, best_p = -999.0, (0.03, 0.5)
            for a_val, l1_val in en_grid:
                sc = _eval_cv_rank_ic_factory(
                    lambda n_tr, av=a_val, l1v=l1_val: LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        C=1.0 / (av * max(n_tr, 1)),
                        l1_ratio=l1v,
                        max_iter=2500,
                        tol=1e-3,
                        random_state=42,
                    ),
                    train_df,
                    feature_cols,
                )
                if pd.notna(sc) and sc > best_sc:
                    best_sc, best_p = sc, (a_val, l1_val)

            c_final = 1.0 / (best_p[0] * len(train_df))
            en_final = LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                C=c_final,
                l1_ratio=best_p[1],
                max_iter=2500,
                tol=1e-3,
                random_state=42,
            )
            en_final.fit(train_df[feature_cols].values, train_df["y_above_med"].values)
            test_df["score_elasticnet"] = en_final.predict_proba(test_df[feature_cols].values)[:, 1]
            coefs = en_final.coef_[0]
            rec["en_best_alpha"] = best_p[0]
            rec["en_best_C"] = c_final
            rec["en_best_l1"] = best_p[1]
            rec["en_n_iter"] = int(en_final.n_iter_[0])
            rec["en_converged"] = bool(en_final.n_iter_[0] < 2500)
            rec["en_n_nonzero"] = int(np.sum(np.abs(coefs) > 1e-6))
            rec["en_max_abs_coef"] = float(np.max(np.abs(coefs)))

            if record_attribution:
                for col_name, cf in zip(feature_cols, coefs):
                    attr_rows.append(
                        {
                            "arm": arm_label or arm_type,
                            "model": "Elastic Net Logistic",
                            "oos_year": yr,
                            "feature": col_name,
                            "value": float(cf),
                            "metric": "standardized_rank_coef",
                        }
                    )

        if "histgbdt" in run_models:
            best_sc, best_p = -999.0, (2, 25.0)
            for d_val, l2_val in gb_grid:
                sc = _eval_cv_rank_ic_factory(
                    lambda _n_tr, dv=d_val, l2v=l2_val: HistGradientBoostingClassifier(
                        max_depth=dv,
                        learning_rate=0.03,
                        l2_regularization=l2v,
                        max_iter=100,
                        min_samples_leaf=50,
                        max_bins=63,
                        max_features=0.8,
                        early_stopping=False,
                        random_state=42,
                    ),
                    train_df,
                    feature_cols,
                )
                if pd.notna(sc) and sc > best_sc:
                    best_sc, best_p = sc, (d_val, l2_val)

            X_tr, y_tr = train_df[feature_cols].values, train_df["y_above_med"].values
            X_te = test_df[feature_cols].values
            bag_models = []
            seed_preds = []
            for sd in HISTGBDT_SEEDS:
                gb = HistGradientBoostingClassifier(
                    max_depth=best_p[0],
                    learning_rate=0.03,
                    l2_regularization=best_p[1],
                    max_iter=100,
                    min_samples_leaf=50,
                    max_bins=63,
                    max_features=0.8,
                    early_stopping=False,
                    random_state=sd,
                )
                gb.fit(X_tr, y_tr)
                bag_models.append(gb)
                pr = gb.predict_proba(X_te)[:, 1]
                seed_preds.append(pr)
                if record_seed_preds:
                    test_df[f"score_histgbdt_s{sd}"] = pr

            bag_prob = np.mean(seed_preds, axis=0)
            test_df["score_histgbdt"] = bag_prob
            rec["gb_best_depth"] = best_p[0]
            rec["gb_best_l2"] = best_p[1]
            rec["gb_n_seeds"] = len(HISTGBDT_SEEDS)

            if record_attribution:
                p_imp = _perm_ic_importance(bag_models, test_df, feature_cols, bag_prob, n_repeats=3)
                for col_name, imp_val in p_imp.items():
                    attr_rows.append(
                        {
                            "arm": arm_label or arm_type,
                            "model": "Shallow HistGBDT (10-Seed Bag)",
                            "oos_year": yr,
                            "feature": col_name,
                            "value": float(imp_val),
                            "metric": "oos_rank_ic_perm_drop",
                        }
                    )

        fold_rows.append(rec)
        oos_chunks.append(test_df)

    oos_df = pd.concat(oos_chunks, ignore_index=True)
    # Attach ONLY unstandardized conditional keys not already present unstandardized
    raw_rename = {"ret_1m": "raw_ret_1m"}
    if "roe_novelty_q_minus_ann" in panel.columns:
        raw_rename.update(
            {
                "report_age_days": "raw_report_age_days",
                "roe_novelty_q_minus_ann": "raw_roe_novelty",
                "margin_novelty_q_minus_ann": "raw_margin_novelty",
            }
        )
    raw_keys = panel[["formation_date", "ticker"] + list(raw_rename.keys())].rename(columns=raw_rename)
    oos_df = oos_df.merge(raw_keys, on=["formation_date", "ticker"], how="left")
    return oos_df, pd.DataFrame(fold_rows), pd.DataFrame(attr_rows)


# ---------------------------------------------------------------------------
# MODULE 4: PORTFOLIO ENGINE (TIERED TC, EW/VW, BUFFER, Q1-Q5, RISK, FDR/DSR)
# ---------------------------------------------------------------------------
def _tiered_one_way_bps(adtv_vnd: np.ndarray) -> np.ndarray:
    """Realistic HOSE one-way liquidity-tiered transaction cost (bps)."""
    a = np.where(np.isnan(adtv_vnd), 3.0e9, adtv_vnd)
    return np.select(
        [a >= 20.0e9, a >= 5.0e9, a >= 3.0e9, a >= 1.0e9],
        [20.0, 35.0, 50.0, 85.0],
        default=120.0,
    )


def _cap_weights(raw_w: np.ndarray, cap: float = 0.10) -> np.ndarray:
    w = raw_w / np.sum(raw_w)
    if cap is None or cap >= 1.0 or len(w) <= int(np.ceil(1.0 / cap)):
        return w
    for _ in range(15):
        over = w > cap
        if not np.any(over):
            break
        excess = np.sum(w[over] - cap)
        w[over] = cap
        under = ~over
        if not np.any(under) or np.sum(w[under]) <= 0:
            break
        w[under] += excess * (w[under] / np.sum(w[under]))
    return w / np.sum(w)


def compute_portfolio_v2(
    pred_df: pd.DataFrame,
    score_col: str,
    weighting: str = "ew",
    top_q: float = 0.20,
    buffer_hold_q: float | None = None,
    cap_weight: float = 0.10,
) -> pd.DataFrame:
    """Monthly long-only portfolio with exact stock-level tiered TC, flat 15/30/50 bps, EW/VW, buffer, Q1-Q5, Top-80% Ex-Q1."""
    rows = []
    prev_w: dict[str, float] = {}
    prev_w_top80: dict[str, float] = {}

    for dt, grp in pred_df.groupby("formation_date", sort=True):
        g = grp.dropna(subset=[score_col, "ret_next_1m"]).copy()
        n = len(g)
        if n < 10:
            continue

        # Cross-sectional Rank IC & ROC-AUC
        ic, _ = stats.spearmanr(g[score_col], g["ret_next_1m"])
        y = g["y_above_med"].values
        if len(np.unique(y)) == 2:
            r_sc = stats.rankdata(g[score_col].values)
            n1 = int(np.sum(y == 1))
            n0 = len(y) - n1
            auc = float((np.sum(r_sc[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))
        else:
            auc = np.nan

        g = g.sort_values([score_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
        k_top = max(5, int(np.floor(n * top_q)))

        if buffer_hold_q is not None and prev_w:
            k_buf = max(k_top, int(np.floor(n * buffer_hold_q)))
            buf_set = set(g.iloc[:k_buf]["ticker"])
            kept = [tk for tk in g["ticker"] if (tk in prev_w) and (tk in buf_set)]
            chosen = list(kept)
            for tk in g["ticker"]:
                if len(chosen) >= k_top:
                    break
                if tk not in chosen:
                    chosen.append(tk)
            sel = g[g["ticker"].isin(chosen[:k_top])].copy()
        else:
            sel = g.iloc[:k_top].copy()

        def _slice_weights(sub_df: pd.DataFrame) -> np.ndarray:
            if weighting == "vw" and "market_cap_vnd" in sub_df.columns and sub_df["market_cap_vnd"].notna().any():
                mc = sub_df["market_cap_vnd"].fillna(sub_df["market_cap_vnd"].median()).clip(lower=1.0).values
                return _cap_weights(mc, cap=cap_weight)
            return np.full(len(sub_df), 1.0 / len(sub_df))

        w_arr = _slice_weights(sel)
        curr_w = dict(zip(sel["ticker"].values, w_arr))
        cost_map = dict(zip(g["ticker"].values, _tiered_one_way_bps(g["adtv_60d_med"].values if "adtv_60d_med" in g.columns else np.full(n, np.nan))))

        all_tks = set(prev_w.keys()) | set(curr_w.keys())
        if prev_w:
            abs_dw = {tk: abs(curr_w.get(tk, 0.0) - prev_w.get(tk, 0.0)) for tk in all_tks}
            to_1way = 0.5 * sum(abs_dw.values())
            tiered_cost = sum(abs_dw[tk] * (cost_map.get(tk, 50.0) / 10000.0) for tk in all_tks)
        else:
            to_1way = 0.0
            tiered_cost = 0.0

        gross_ret = float(np.sum(w_arr * sel["ret_next_1m"].values))
        ew_univ_ret = float(g["ret_next_1m"].mean())
        vni_ret = float(g["vni_ret_next_1m"].iloc[0])

        # Quintiles Q5 (top 20%) .. Q1 (bottom 20%) & Top-80% Ex-Q1 Risk Overlay (consistent EW/VW weighting)
        edges = np.linspace(0, n, 6, dtype=int)
        q_rets = []
        for qi in range(5):
            q_sub = g.iloc[edges[qi]:edges[qi + 1]]
            q_w = _slice_weights(q_sub)
            q_rets.append(float(np.sum(q_w * q_sub["ret_next_1m"].values)))
        q5_r, q4_r, q3_r, q2_r, q1_r = q_rets

        top80 = g.iloc[:edges[4]]
        w80_arr = _slice_weights(top80)
        w80 = dict(zip(top80["ticker"].values, w80_arr))
        if prev_w_top80:
            all80 = set(prev_w_top80.keys()) | set(w80.keys())
            abs80 = {tk: abs(w80.get(tk, 0.0) - prev_w_top80.get(tk, 0.0)) for tk in all80}
            to80 = 0.5 * sum(abs80.values())
            tc80_tiered = sum(abs80[tk] * (cost_map.get(tk, 50.0) / 10000.0) for tk in all80)
        else:
            to80 = 0.0
            tc80_tiered = 0.0
        top80_gross = float(np.sum(w80_arr * top80["ret_next_1m"].values))

        # End-of-month drifted weights before next rebalance (exact holding-period weight drift)
        denom_sel = max(1.0 + gross_ret, 1e-6)
        drifted_w = {
            tk: float(w_i * max(1.0 + r_i, 0.0) / denom_sel)
            for tk, w_i, r_i in zip(sel["ticker"].values, w_arr, sel["ret_next_1m"].values)
        }
        s_dw = sum(drifted_w.values())
        prev_w = {tk: v / s_dw for tk, v in drifted_w.items()} if s_dw > 1e-12 else curr_w

        denom_80 = max(1.0 + top80_gross, 1e-6)
        drifted_80 = {
            tk: float(w_i * max(1.0 + r_i, 0.0) / denom_80)
            for tk, w_i, r_i in zip(top80["ticker"].values, w80_arr, top80["ret_next_1m"].values)
        }
        s_d80 = sum(drifted_80.values())
        prev_w_top80 = {tk: v / s_d80 for tk, v in drifted_80.items()} if s_d80 > 1e-12 else w80

        rows.append(
            {
                "formation_date": dt,
                "n_eligible": n,
                "n_selected": len(sel),
                "rank_ic": float(ic) if pd.notna(ic) else np.nan,
                "roc_auc": auc,
                "turnover_one_way": float(to_1way),
                "tiered_cost_drag": float(tiered_cost),
                "avg_tiered_bps_1way": float(10000.0 * tiered_cost / (2.0 * to_1way)) if to_1way > 1e-6 else np.nan,
                "gross_ret": gross_ret,
                "net_ret_15bps": gross_ret - (2.0 * 15.0 / 10000.0) * to_1way,
                "net_ret_30bps": gross_ret - (2.0 * 30.0 / 10000.0) * to_1way,
                "net_ret_50bps": gross_ret - (2.0 * 50.0 / 10000.0) * to_1way,
                "net_ret_tiered": gross_ret - tiered_cost,
                "ew_univ_ret": ew_univ_ret,
                "vni_ret": vni_ret,
                "q5_ret": q5_r,
                "q4_ret": q4_r,
                "q3_ret": q3_r,
                "q2_ret": q2_r,
                "q1_ret": q1_r,
                "top80_gross_ret": top80_gross,
                "top80_turnover_1way": float(to80),
                "top80_net_tiered": top80_gross - tc80_tiered,
                "top80_net_30bps": top80_gross - (2.0 * 30.0 / 10000.0) * to80,
            }
        )
    return pd.DataFrame(rows)


def _ff4_full_hac(excess_ret: pd.Series, ff4_sub: pd.DataFrame, maxlags: int = 3) -> dict:
    """Total-Return VN-FF4 (MKT_VW_RF, SMB, HML, MOM) regression returning alpha, ALL betas, and R^2."""
    df = pd.concat(
        [excess_ret.rename("y"), ff4_sub[["MKT_VW_RF", "SMB", "HML", "MOM"]]], axis=1
    ).dropna()
    n = len(df)
    if n < 12:
        return {
            "alpha_ann": np.nan, "alpha_t_hac": np.nan, "alpha_p_hac": np.nan,
            "b_mkt_vw": np.nan, "b_smb": np.nan, "b_hml": np.nan, "b_mom": np.nan, "r2": np.nan,
        }
    y = df["y"].values
    X = np.column_stack([np.ones(n), df[["MKT_VW_RF", "SMB", "HML", "MOM"]].values])
    beta, _se, t_vals, p_vals = proto._ols_newey_west(y, X, maxlags=maxlags)
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    return {
        "alpha_ann": float(beta[0] * 12.0),
        "alpha_t_hac": float(t_vals[0]),
        "alpha_p_hac": float(p_vals[0]),
        "b_mkt_vw": float(beta[1]),
        "b_smb": float(beta[2]),
        "b_hml": float(beta[3]),
        "b_mom": float(beta[4]),
        "r2": float(r2),
    }


def _deflated_sharpe_ratio(excess_ret: pd.Series, n_trials: int = 12, sr_var_trials: float = 0.01) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1]."""
    r = pd.Series(excess_ret).dropna().astype(float)
    t = len(r)
    if t < 12 or r.std(ddof=1) <= 1e-12:
        return np.nan
    sr = float(r.mean() / r.std(ddof=1))
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (normal=3)
    sr_se = float(np.sqrt(max((1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)) / (t - 1.0), 1e-12)))
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    sr_star = float(np.sqrt(max(sr_var_trials, 1e-6)) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))
    return float(stats.norm.cdf((sr - sr_star) / sr_se))


def _bh_fdr(p_vals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_vals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok):
        return q
    p_ok = p[ok]
    m = len(p_ok)
    order = np.argsort(p_ok)
    ranked = p_ok[order]
    q_ord = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1.0))
        q_ord[i] = val
        prev = val
    q_ok = np.empty(m, dtype=float)
    q_ok[order] = np.clip(q_ord, 0.0, 1.0)
    q[ok] = q_ok
    return q


def _risk_metrics(ret_series: pd.Series, rf_series: pd.Series) -> dict:
    r = pd.Series(ret_series).dropna().astype(float)
    rf = pd.Series(rf_series).loc[r.index].fillna(0.0).astype(float)
    ex = r - rf
    vol_ann = float(r.std(ddof=1) * np.sqrt(12.0)) if len(r) > 1 else np.nan
    ex_vol_ann = float(ex.std(ddof=1) * np.sqrt(12.0)) if len(ex) > 1 else np.nan
    down = np.minimum(ex.values, 0.0)
    down_vol_ann = float(np.sqrt(np.mean(down ** 2)) * np.sqrt(12.0)) if len(down) > 0 else np.nan
    mean_ex_ann = float(ex.mean() * 12.0)
    sharpe = float(mean_ex_ann / ex_vol_ann) if (ex_vol_ann and ex_vol_ann > 1e-12) else np.nan
    sortino = float(mean_ex_ann / down_vol_ann) if (down_vol_ann and down_vol_ann > 1e-12) else np.nan
    mdd = proto.max_drawdown(r)
    calmar = float((r.mean() * 12.0) / abs(mdd)) if (pd.notna(mdd) and abs(mdd) > 1e-6) else np.nan
    worst_m = float(r.min()) if len(r) > 0 else np.nan
    q05 = np.quantile(r.values, 0.05) if len(r) >= 5 else np.nan
    cvar5 = float(r.values[r.values <= q05].mean()) if pd.notna(q05) else np.nan
    return {
        "ret_ann": float(r.mean() * 12.0),
        "vol_ann": vol_ann,
        "downside_vol_ann": down_vol_ann,
        "excess_sharpe": sharpe,
        "sortino": sortino,
        "mdd": mdd,
        "calmar": calmar,
        "worst_month": worst_m,
        "cvar_5pct": cvar5,
    }


def summarize_v2(
    port_df: pd.DataFrame, ff4_df: pd.DataFrame, window_lbl: str, method_lbl: str, arm_lbl: str = ""
) -> dict:
    m = port_df.merge(
        ff4_df[["formation_date", "RF", "MKT_RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
        on="formation_date",
        how="left",
    ).sort_values("formation_date").reset_index(drop=True)

    ic_s = proto.hac_mean_stats(m["rank_ic"])
    rm_tiered = _risk_metrics(m["net_ret_tiered"], m["RF"])
    rm_30 = _risk_metrics(m["net_ret_30bps"], m["RF"])

    capm_t = proto.capm_alpha_hac(m["net_ret_tiered"] - m["RF"], m["MKT_VW_RF"])
    capm_30 = proto.capm_alpha_hac(m["net_ret_30bps"] - m["RF"], m["MKT_VW_RF"])
    ff4_g = _ff4_full_hac(m["gross_ret"] - m["RF"], m)
    ff4_t = _ff4_full_hac(m["net_ret_tiered"] - m["RF"], m)
    ff4_30 = _ff4_full_hac(m["net_ret_30bps"] - m["RF"], m)

    to_1way = float(m["turnover_one_way"].mean())
    gross_ann = float(m["gross_ret"].mean() * 12.0)
    vni_ann = float(m["vni_ret"].mean() * 12.0)
    ew_ann = float(m["ew_univ_ret"].mean() * 12.0)
    mkt_vw_ann = float((m["MKT_VW_RF"] + m["RF"]).mean() * 12.0)

    # Break-even one-way bps for FF4 alpha > 0 and Excess > EW_UNIV
    tc_star_ff4 = float(10000.0 * ff4_g["alpha_ann"] / (24.0 * to_1way)) if (to_1way > 1e-6 and pd.notna(ff4_g["alpha_ann"])) else np.nan
    tc_star_ew = float(10000.0 * (gross_ann - ew_ann) / (24.0 * to_1way)) if to_1way > 1e-6 else np.nan
    tc_star_vni = float(10000.0 * (gross_ann - vni_ann) / (24.0 * to_1way)) if to_1way > 1e-6 else np.nan

    bear = m[(m["formation_date"].dt.year >= 2022) & (m["formation_date"].dt.year <= 2023)]
    rec2 = m[(m["formation_date"].dt.year >= 2024) & (m["formation_date"].dt.year <= 2025)]
    rm_bear = _risk_metrics(bear["net_ret_tiered"], bear["RF"]) if len(bear) >= 6 else {"ret_ann": np.nan, "mdd": np.nan}
    rm_rec2 = _risk_metrics(rec2["net_ret_tiered"], rec2["RF"]) if len(rec2) >= 6 else {"ret_ann": np.nan, "mdd": np.nan}

    return {
        "arm": arm_lbl,
        "window": window_lbl,
        "method": method_lbl,
        "months": len(m),
        "mean_n_elig": float(m["n_eligible"].mean()),
        "mean_rank_ic": ic_s["mean"],
        "rank_ic_t_hac": ic_s["t_hac"],
        "mean_roc_auc": float(m["roc_auc"].mean()),
        "mean_turnover_1way": to_1way,
        "mean_tiered_bps_1way": float(m["avg_tiered_bps_1way"].mean()),
        "gross_ret_ann": gross_ann,
        "net_ret_15bps_ann": float(m["net_ret_15bps"].mean() * 12.0),
        "net_ret_30bps_ann": float(m["net_ret_30bps"].mean() * 12.0),
        "net_ret_50bps_ann": float(m["net_ret_50bps"].mean() * 12.0),
        "net_ret_tiered_ann": rm_tiered["ret_ann"],
        "ew_univ_ret_ann": ew_ann,
        "vni_ret_ann": vni_ann,
        "mkt_vw_ret_ann": mkt_vw_ann,
        "excess_vs_ew_tiered_ann": rm_tiered["ret_ann"] - ew_ann,
        "excess_vs_vni_tiered_ann": rm_tiered["ret_ann"] - vni_ann,
        "vol_tiered_ann": rm_tiered["vol_ann"],
        "downside_vol_tiered_ann": rm_tiered["downside_vol_ann"],
        "excess_sharpe_30bps": rm_30["excess_sharpe"],
        "excess_sharpe_tiered": rm_tiered["excess_sharpe"],
        "sortino_tiered": rm_tiered["sortino"],
        "mdd_30bps": rm_30["mdd"],
        "mdd_tiered": rm_tiered["mdd"],
        "calmar_tiered": rm_tiered["calmar"],
        "worst_month_tiered": rm_tiered["worst_month"],
        "cvar_5pct_tiered": rm_tiered["cvar_5pct"],
        "bear_2022_23_net_tiered_ann": rm_bear["ret_ann"],
        "bear_2022_23_mdd_tiered": rm_bear["mdd"],
        "recent_2024_25_net_tiered_ann": rm_rec2["ret_ann"],
        "capm_alpha_30bps_ann": capm_30["alpha_ann"],
        "capm_alpha_30bps_t_hac": capm_30["alpha_t_hac"],
        "capm_alpha_tiered_ann": capm_t["alpha_ann"],
        "capm_alpha_tiered_t_hac": capm_t["alpha_t_hac"],
        "ff4_alpha_30bps_ann": ff4_30["alpha_ann"],
        "ff4_alpha_30bps_t_hac": ff4_30["alpha_t_hac"],
        "ff4_alpha_tiered_ann": ff4_t["alpha_ann"],
        "ff4_alpha_tiered_t_hac": ff4_t["alpha_t_hac"],
        "b_mkt_vw": ff4_t["b_mkt_vw"],
        "b_smb": ff4_t["b_smb"],
        "b_hml": ff4_t["b_hml"],
        "b_mom": ff4_t["b_mom"],
        "ff4_r2": ff4_t["r2"],
        "breakeven_tc_ff4_alpha_bps": tc_star_ff4,
        "breakeven_tc_vs_ew_bps": tc_star_ew,
        "breakeven_tc_vs_vni_bps": tc_star_vni,
        "deflated_sharpe_prob": _deflated_sharpe_ratio(m["net_ret_tiered"] - m["RF"], n_trials=12),
    }


def _paired_spread_v2(
    port_hi: pd.DataFrame,
    port_lo: pd.DataFrame,
    ff4_df: pd.DataFrame,
    label: str,
    comparison: str,
    method: str,
) -> dict:
    m = port_hi.merge(port_lo, on="formation_date", suffixes=("_hi", "_lo")).merge(
        ff4_df[["formation_date", "RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
        on="formation_date",
        how="left",
    ).sort_values("formation_date").reset_index(drop=True)

    d_ic = proto.hac_mean_stats(m["rank_ic_hi"] - m["rank_ic_lo"])
    d_gross = proto.hac_mean_stats(m["gross_ret_hi"] - m["gross_ret_lo"])
    d_15 = proto.hac_mean_stats(m["net_ret_15bps_hi"] - m["net_ret_15bps_lo"])
    d_30 = proto.hac_mean_stats(m["net_ret_30bps_hi"] - m["net_ret_30bps_lo"])
    d_50 = proto.hac_mean_stats(m["net_ret_50bps_hi"] - m["net_ret_50bps_lo"])
    d_tier = proto.hac_mean_stats(m["net_ret_tiered_hi"] - m["net_ret_tiered_lo"])

    capm_t = proto.capm_alpha_hac(m["net_ret_tiered_hi"] - m["net_ret_tiered_lo"], m["MKT_VW_RF"])
    ff4_t = _ff4_full_hac(m["net_ret_tiered_hi"] - m["net_ret_tiered_lo"], m)
    ff4_30 = _ff4_full_hac(m["net_ret_30bps_hi"] - m["net_ret_30bps_lo"], m)

    d_to = float((m["turnover_one_way_hi"] - m["turnover_one_way_lo"]).mean())
    dg_ann = float(d_gross["mean"] * 12.0)

    if dg_ann <= 0.0:
        inc_tc_star = 0.0
        tc_note = "Negative gross spread"
    elif d_to <= 1e-6:
        inc_tc_star = np.nan
        tc_note = "Dominates (ΔTO <= 0)"
    else:
        inc_tc_star = float(10000.0 * dg_ann / (24.0 * d_to))
        tc_note = f"{inc_tc_star:.1f} bps"

    return {
        "window": label,
        "comparison": comparison,
        "method": method,
        "months": len(m),
        "delta_rank_ic": d_ic["mean"],
        "delta_rank_ic_t_hac": d_ic["t_hac"],
        "delta_rank_ic_p_hac": d_ic["p_hac"],
        "delta_roc_auc": float((m["roc_auc_hi"] - m["roc_auc_lo"]).mean()),
        "delta_turnover_1way": d_to,
        "delta_gross_ann": dg_ann,
        "delta_gross_t_hac": d_gross["t_hac"],
        "delta_net_15bps_ann": float(d_15["mean"] * 12.0),
        "delta_net_15bps_t_hac": d_15["t_hac"],
        "delta_net_30bps_ann": float(d_30["mean"] * 12.0),
        "delta_net_30bps_t_hac": d_30["t_hac"],
        "delta_net_30bps_p_hac": d_30["p_hac"],
        "delta_net_50bps_ann": float(d_50["mean"] * 12.0),
        "delta_net_50bps_t_hac": d_50["t_hac"],
        "delta_net_tiered_ann": float(d_tier["mean"] * 12.0),
        "delta_net_tiered_t_hac": d_tier["t_hac"],
        "delta_net_tiered_p_hac": d_tier["p_hac"],
        "delta_net_tiered_ci_lo_ann": float(d_tier["ci_lo"] * 12.0),
        "delta_net_tiered_ci_hi_ann": float(d_tier["ci_hi"] * 12.0),
        "delta_capm_alpha_tiered_ann": capm_t["alpha_ann"],
        "delta_capm_alpha_tiered_t_hac": capm_t["alpha_t_hac"],
        "delta_ff4_alpha_30bps_ann": ff4_30["alpha_ann"],
        "delta_ff4_alpha_30bps_t_hac": ff4_30["alpha_t_hac"],
        "delta_ff4_alpha_tiered_ann": ff4_t["alpha_ann"],
        "delta_ff4_alpha_tiered_t_hac": ff4_t["alpha_t_hac"],
        "delta_ff4_alpha_tiered_p_hac": ff4_t["alpha_p_hac"],
        "incremental_tc_star_bps": inc_tc_star,
        "tc_star_note": tc_note,
    }


def _memmel_sharpe_test(ex_b: pd.Series, ex_a: pd.Series) -> tuple[float, float, float]:
    """Memmel (2003) asymptotic z-test for paired Sharpe ratio difference (Arm B - Arm A)."""
    df = pd.concat([pd.Series(ex_b).rename("b"), pd.Series(ex_a).rename("a")], axis=1).dropna()
    t = len(df)
    if t < 12:
        return np.nan, np.nan, np.nan
    b, a = df["b"].values.astype(float), df["a"].values.astype(float)
    sb_sd, sa_sd = float(np.std(b, ddof=1)), float(np.std(a, ddof=1))
    if sb_sd <= 1e-12 or sa_sd <= 1e-12:
        return np.nan, np.nan, np.nan
    sr_b = float(np.mean(b) / sb_sd)
    sr_a = float(np.mean(a) / sa_sd)
    rho = float(np.corrcoef(b, a)[0, 1])
    var_diff = (1.0 / t) * (2.0 * (1.0 - rho) + 0.5 * (sr_b ** 2 + sr_a ** 2 - 2.0 * sr_b * sr_a * (rho ** 2)))
    z = float((sr_b - sr_a) / np.sqrt(max(var_diff, 1e-12)))
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float((sr_b - sr_a) * np.sqrt(12.0)), z, p


def _block_bootstrap_mdd_p(
    r_b: pd.Series, r_a: pd.Series, block_len: int = 3, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """Centered circular block-bootstrap two-sided p-value for paired MDD difference (MDD_B - MDD_A)."""
    df = pd.concat([pd.Series(r_b).rename("b"), pd.Series(r_a).rename("a")], axis=1).dropna()
    t = len(df)
    if t < 12:
        return np.nan, np.nan
    b, a = df["b"].values.astype(float), df["a"].values.astype(float)

    def _mdd_arr(arr: np.ndarray) -> float:
        w = np.cumprod(1.0 + arr)
        peak = np.maximum.accumulate(w)
        return float(np.min(w / peak - 1.0))

    obs_diff = _mdd_arr(b) - _mdd_arr(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t / block_len))
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, n_blocks * block_len)[:, :t] % t

    diffs = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        ik = idx[k]
        diffs[k] = _mdd_arr(b[ik]) - _mdd_arr(a[ik])
    centered = diffs - obs_diff
    p_val = float((1.0 + np.sum(np.abs(centered) >= abs(obs_diff))) / (n_boot + 1.0))
    return float(obs_diff), p_val


def build_risk_management_and_avoidance_table(
    oos_a: pd.DataFrame,
    oos_b: pd.DataFrame,
    ff4_df: pd.DataFrame,
) -> pd.DataFrame:
    """Comprehensive Performance + Risk Management + Formal Risk Diff Tests (Memmel/Bootstrap) + Q1-Q5 Avoidance."""
    methods = [
        ("Non-ML Scoring Rule", "score_nonml"),
        ("Elastic Net Logistic", "score_elasticnet"),
        ("Shallow HistGBDT", "score_histgbdt"),
    ]
    rows = []
    # Reference benchmarks first (EW_UNIV and VN-Index)
    p_ref = compute_portfolio_v2(oos_a, "score_nonml", weighting="ew").merge(
        ff4_df[["formation_date", "RF", "MKT_VW_RF", "SMB", "HML", "MOM"]], on="formation_date", how="left"
    )
    bear_mask = (p_ref["formation_date"].dt.year >= 2022) & (p_ref["formation_date"].dt.year <= 2023)
    rec2_mask = (p_ref["formation_date"].dt.year >= 2024) & (p_ref["formation_date"].dt.year <= 2025)
    for b_lbl, col in [
        ("Benchmark: HOSE Non-Fin EW Universe", "ew_univ_ret"),
        ("Benchmark: VN-Index (Price-Only)", "vni_ret"),
    ]:
        rm = _risk_metrics(p_ref[col], p_ref["RF"])
        rm_b = _risk_metrics(p_ref.loc[bear_mask, col], p_ref.loc[bear_mask, "RF"])
        rm_r = _risk_metrics(p_ref.loc[rec2_mask, col], p_ref.loc[rec2_mask, "RF"])
        rows.append(
            {
                "arm": b_lbl,
                "weighting": "Benchmark",
                "method": "Passive",
                "q5_net_tiered_ann": rm["ret_ann"],
                "q5_excess_vs_ew_ann": rm["ret_ann"] - float(p_ref["ew_univ_ret"].mean() * 12.0),
                "vol_ann": rm["vol_ann"],
                "downside_vol_ann": rm["downside_vol_ann"],
                "excess_sharpe": rm["excess_sharpe"],
                "sortino": rm["sortino"],
                "mdd": rm["mdd"],
                "calmar": rm["calmar"],
                "worst_month": rm["worst_month"],
                "cvar_5pct": rm["cvar_5pct"],
                "delta_sharpe_vs_arm_a": np.nan,
                "memmel_sharpe_z": np.nan,
                "memmel_sharpe_p": np.nan,
                "delta_mdd_vs_arm_a": np.nan,
                "bootstrap_mdd_p": np.nan,
                "bear_22_23_net_ann": rm_b["ret_ann"],
                "bear_22_23_mdd": rm_b["mdd"],
                "recent_24_25_net_ann": rm_r["ret_ann"],
                "q1_gross_ann": np.nan,
                "q2_gross_ann": np.nan,
                "q3_gross_ann": np.nan,
                "q4_gross_ann": np.nan,
                "q5_gross_ann": rm["ret_ann"],
                "winner_picking_q5_minus_ew_ann": np.nan,
                "loser_avoidance_ew_minus_q1_ann": np.nan,
                "loser_avoidance_t_hac": np.nan,
                "long_short_q5_minus_q1_ann": np.nan,
                "long_short_q5_minus_q1_t_hac": np.nan,
                "top80_ex_q1_net_tiered_ann": np.nan,
                "top80_ex_q1_turnover_1way": np.nan,
                "top80_ex_q1_sharpe": np.nan,
                "top80_ex_q1_mdd": np.nan,
            }
        )

    arm_a_ports: dict[tuple[str, str], pd.DataFrame] = {}
    for w_mode, w_lbl in [("ew", "Equal-Weight (EW)"), ("vw", "Value-Weight (VW 10% Cap)")]:
        for arm_lbl, oos_x in [("Arm A (Annual-Only)", oos_a), ("Arm B (Conservative Q)", oos_b)]:
            for m_name, col in methods:
                p = compute_portfolio_v2(oos_x, col, weighting=w_mode).merge(
                    ff4_df[["formation_date", "RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
                    on="formation_date",
                    how="left",
                )
                if arm_lbl == "Arm A (Annual-Only)":
                    arm_a_ports[(w_mode, m_name)] = p
                    d_sr, mem_z, mem_p, d_mdd, boot_p = np.nan, np.nan, np.nan, np.nan, np.nan
                else:
                    pa_m = arm_a_ports[(w_mode, m_name)]
                    m_ab = p[["formation_date", "net_ret_tiered", "RF"]].merge(
                        pa_m[["formation_date", "net_ret_tiered"]],
                        on="formation_date",
                        suffixes=("_b", "_a"),
                    )
                    d_sr, mem_z, mem_p = _memmel_sharpe_test(
                        m_ab["net_ret_tiered_b"] - m_ab["RF"],
                        m_ab["net_ret_tiered_a"] - m_ab["RF"],
                    )
                    d_mdd, boot_p = _block_bootstrap_mdd_p(
                        m_ab["net_ret_tiered_b"],
                        m_ab["net_ret_tiered_a"],
                        block_len=3,
                        n_boot=2000,
                        seed=42,
                    )

                rm = _risk_metrics(p["net_ret_tiered"], p["RF"])
                bm = (p["formation_date"].dt.year >= 2022) & (p["formation_date"].dt.year <= 2023)
                r2 = (p["formation_date"].dt.year >= 2024) & (p["formation_date"].dt.year <= 2025)
                rm_b = _risk_metrics(p.loc[bm, "net_ret_tiered"], p.loc[bm, "RF"])
                rm_r = _risk_metrics(p.loc[r2, "net_ret_tiered"], p.loc[r2, "RF"])

                pick = proto.hac_mean_stats(p["q5_ret"] - p["ew_univ_ret"])
                avoid = proto.hac_mean_stats(p["ew_univ_ret"] - p["q1_ret"])
                ls = proto.hac_mean_stats(p["q5_ret"] - p["q1_ret"])
                rm80 = _risk_metrics(p["top80_net_tiered"], p["RF"])

                rows.append(
                    {
                        "arm": arm_lbl,
                        "weighting": w_lbl,
                        "method": m_name,
                        "q5_net_tiered_ann": rm["ret_ann"],
                        "q5_excess_vs_ew_ann": rm["ret_ann"] - float(p["ew_univ_ret"].mean() * 12.0),
                        "vol_ann": rm["vol_ann"],
                        "downside_vol_ann": rm["downside_vol_ann"],
                        "excess_sharpe": rm["excess_sharpe"],
                        "sortino": rm["sortino"],
                        "mdd": rm["mdd"],
                        "calmar": rm["calmar"],
                        "worst_month": rm["worst_month"],
                        "cvar_5pct": rm["cvar_5pct"],
                        "delta_sharpe_vs_arm_a": d_sr,
                        "memmel_sharpe_z": mem_z,
                        "memmel_sharpe_p": mem_p,
                        "delta_mdd_vs_arm_a": d_mdd,
                        "bootstrap_mdd_p": boot_p,
                        "bear_22_23_net_ann": rm_b["ret_ann"],
                        "bear_22_23_mdd": rm_b["mdd"],
                        "recent_24_25_net_ann": rm_r["ret_ann"],
                        "q1_gross_ann": float(p["q1_ret"].mean() * 12.0),
                        "q2_gross_ann": float(p["q2_ret"].mean() * 12.0),
                        "q3_gross_ann": float(p["q3_ret"].mean() * 12.0),
                        "q4_gross_ann": float(p["q4_ret"].mean() * 12.0),
                        "q5_gross_ann": float(p["q5_ret"].mean() * 12.0),
                        "winner_picking_q5_minus_ew_ann": float(pick["mean"] * 12.0),
                        "loser_avoidance_ew_minus_q1_ann": float(avoid["mean"] * 12.0),
                        "loser_avoidance_t_hac": avoid["t_hac"],
                        "long_short_q5_minus_q1_ann": float(ls["mean"] * 12.0),
                        "long_short_q5_minus_q1_t_hac": ls["t_hac"],
                        "top80_ex_q1_net_tiered_ann": rm80["ret_ann"],
                        "top80_ex_q1_turnover_1way": float(p["top80_turnover_1way"].mean()),
                        "top80_ex_q1_sharpe": rm80["excess_sharpe"],
                        "top80_ex_q1_mdd": rm80["mdd"],
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_risk_management_and_avoidance.csv", index=False)
    print(f"[Module 4 - Risk Management & Q1-Q5] Saved table_risk_management_and_avoidance.csv ({len(out)} rows)")
    return out


def run_h2_h3_h4_conditionals(
    oos_a: pd.DataFrame,
    oos_b: pd.DataFrame,
    ports_a: dict[str, pd.DataFrame],
    ports_b: dict[str, pd.DataFrame],
    ff4_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    methods = [
        ("Non-ML Scoring Rule", "score_nonml"),
        ("Elastic Net Logistic", "score_elasticnet"),
        ("Shallow HistGBDT", "score_histgbdt"),
    ]

    meta_b = oos_b[
        ["formation_date", "ticker", "raw_roe_novelty", "raw_margin_novelty", "raw_report_age_days"]
    ].copy()

    def _abs_z(s: pd.Series) -> pd.Series:
        med = s.median()
        x = s.fillna(med if pd.notna(med) else 0.0)
        lo, hi = x.quantile(0.01), x.quantile(0.99)
        x = x.clip(lo, hi)
        sd = x.std(ddof=0)
        return ((x - x.mean()) / sd).abs() if (sd and not np.isnan(sd)) else pd.Series(0.0, index=s.index)

    meta_b["novelty_score"] = (
        meta_b.groupby("formation_date")["raw_roe_novelty"].transform(_abs_z)
        + meta_b.groupby("formation_date")["raw_margin_novelty"].transform(_abs_z)
    )
    meta_b["high_novelty"] = meta_b["novelty_score"] >= meta_b.groupby("formation_date")["novelty_score"].transform("median")

    a_m = oos_a.merge(meta_b[["formation_date", "ticker", "novelty_score", "high_novelty"]], on=["formation_date", "ticker"], how="left")
    b_m = oos_b.merge(meta_b[["formation_date", "ticker", "novelty_score", "high_novelty"]], on=["formation_date", "ticker"], how="left")

    for df_x in (a_m, b_m):
        df_x["abs_ret_1m"] = df_x["raw_ret_1m"].abs()
        df_x["high_predrift"] = df_x["abs_ret_1m"] >= df_x.groupby("formation_date")["abs_ret_1m"].transform("median")
        df_x["high_adtv"] = df_x["adtv_60d_med"] >= df_x.groupby("formation_date")["adtv_60d_med"].transform("median")

    m_age = oos_a.groupby("formation_date")["annual_report_age_days"].median()
    stale_months = set(m_age[m_age >= 240].index)
    fresh_months = set(m_age[m_age < 240].index)

    h2_rows = []
    for m_name, col in methods:
        for seg_label, m_set in [
            ("Stale-Annual Months (M7-M14, Sep-Mar)", stale_months),
            ("Fresh-Annual Months (M3-M6, Apr-Aug)", fresh_months),
        ]:
            pa_sub = ports_a[col][ports_a[col]["formation_date"].isin(m_set)]
            pb_sub = ports_b[col][ports_b[col]["formation_date"].isin(m_set)]
            rec = _paired_spread_v2(pb_sub, pa_sub, ff4_df, seg_label, "Arm B - Arm A", m_name)
            rec["dimension"] = "H2_Staleness"
            h2_rows.append(rec)

        for seg_label, flag_val in [
            ("High Quarterly Novelty (Top 50%)", True),
            ("Low Quarterly Novelty (Bottom 50%)", False),
        ]:
            pa_sub = compute_portfolio_v2(a_m[a_m["high_novelty"] == flag_val], col)
            pb_sub = compute_portfolio_v2(b_m[b_m["high_novelty"] == flag_val], col)
            rec = _paired_spread_v2(pb_sub, pa_sub, ff4_df, seg_label, "Arm B - Arm A", m_name)
            rec["dimension"] = "H2_Novelty"
            h2_rows.append(rec)

        for seg_label, flag_val in [
            ("Low Pre-Drift |ret_1m| (Bottom 50%)", False),
            ("High Pre-Drift |ret_1m| (Top 50%)", True),
        ]:
            pa_sub = compute_portfolio_v2(a_m[a_m["high_predrift"] == flag_val], col)
            pb_sub = compute_portfolio_v2(b_m[b_m["high_predrift"] == flag_val], col)
            rec = _paired_spread_v2(pb_sub, pa_sub, ff4_df, seg_label, "Arm B - Arm A", m_name)
            rec["dimension"] = "H2_PreDrift"
            h2_rows.append(rec)

    h2_df = pd.DataFrame(h2_rows)
    h2_df["q_fdr_net_tiered"] = _bh_fdr(h2_df["delta_net_tiered_p_hac"].values)
    h2_df.to_csv(TABLE_DIR / "table_h2_conditional_splits.csv", index=False)

    h3_rows = []
    regimes = [
        ("Regime: 2020-2021 (Retail Boom)", 2020, 2021),
        ("Regime: 2022-2023 (Stress & Recovery)", 2022, 2023),
        ("Regime: 2024-2025 (Recent 2Y)", 2024, 2025),
        ("Regime: 2023-2025 (Recent 3Y)", 2023, 2025),
    ]
    for m_name, col in methods:
        for seg_label, flag_val in [
            ("High Liquidity (Top 50% ADTV)", True),
            ("Low Liquidity (Bottom 50% ADTV)", False),
        ]:
            pa_sub = compute_portfolio_v2(a_m[a_m["high_adtv"] == flag_val], col)
            pb_sub = compute_portfolio_v2(b_m[b_m["high_adtv"] == flag_val], col)
            rec = _paired_spread_v2(pb_sub, pa_sub, ff4_df, seg_label, "Arm B - Arm A", m_name)
            rec["dimension"] = "H3_Liquidity"
            sb = summarize_v2(pb_sub, ff4_df, seg_label, m_name)
            rec["arm_b_net_15bps_ann"] = sb["net_ret_15bps_ann"]
            rec["arm_b_net_30bps_ann"] = sb["net_ret_30bps_ann"]
            rec["arm_b_net_50bps_ann"] = sb["net_ret_50bps_ann"]
            rec["arm_b_net_tiered_ann"] = sb["net_ret_tiered_ann"]
            rec["arm_b_avg_tiered_bps"] = sb["mean_tiered_bps_1way"]
            rec["arm_b_ff4_alpha_tiered_ann"] = sb["ff4_alpha_tiered_ann"]
            rec["arm_b_breakeven_tc_ff4_bps"] = sb["breakeven_tc_ff4_alpha_bps"]
            h3_rows.append(rec)

        for r_label, y0, y1 in regimes:
            pa_sub = ports_a[col][(ports_a[col]["formation_date"].dt.year >= y0) & (ports_a[col]["formation_date"].dt.year <= y1)]
            pb_sub = ports_b[col][(ports_b[col]["formation_date"].dt.year >= y0) & (ports_b[col]["formation_date"].dt.year <= y1)]
            rec = _paired_spread_v2(pb_sub, pa_sub, ff4_df, r_label, "Arm B - Arm A", m_name)
            rec["dimension"] = "H3_Regime"
            sb = summarize_v2(pb_sub, ff4_df, r_label, m_name)
            rec["arm_b_net_15bps_ann"] = sb["net_ret_15bps_ann"]
            rec["arm_b_net_30bps_ann"] = sb["net_ret_30bps_ann"]
            rec["arm_b_net_50bps_ann"] = sb["net_ret_50bps_ann"]
            rec["arm_b_net_tiered_ann"] = sb["net_ret_tiered_ann"]
            rec["arm_b_avg_tiered_bps"] = sb["mean_tiered_bps_1way"]
            rec["arm_b_ff4_alpha_tiered_ann"] = sb["ff4_alpha_tiered_ann"]
            rec["arm_b_breakeven_tc_ff4_bps"] = sb["breakeven_tc_ff4_alpha_bps"]
            h3_rows.append(rec)

    h3_df = pd.DataFrame(h3_rows)
    h3_df["q_fdr_net_tiered"] = _bh_fdr(h3_df["delta_net_tiered_p_hac"].values)
    h3_df.to_csv(TABLE_DIR / "table_h3_liquidity_cost_matrix.csv", index=False)

    h4_rows = []
    for arm_label, p_dict in [("Arm A (Annual-Only)", ports_a), ("Arm B (Conservative Q)", ports_b)]:
        for comp_name, hi_col, lo_col in [
            ("Elastic Net - Non-ML", "score_elasticnet", "score_nonml"),
            ("HistGBDT - Non-ML", "score_histgbdt", "score_nonml"),
            ("HistGBDT - Elastic Net", "score_histgbdt", "score_elasticnet"),
        ]:
            rec = _paired_spread_v2(p_dict[hi_col], p_dict[lo_col], ff4_df, "Full OOS (2020-2025)", comp_name, arm_label)
            h4_rows.append(rec)

    h4_df = pd.DataFrame(h4_rows)
    h4_df["q_fdr_net_tiered"] = _bh_fdr(h4_df["delta_net_tiered_p_hac"].values)
    h4_df.to_csv(TABLE_DIR / "table_h4_model_complexity_paired.csv", index=False)
    print("[Module 4 - H2/H3/H4 v2] Saved conditional tables with Tiered TC & BH-FDR q-values.")
    return h2_df, h3_df, h4_df


# ---------------------------------------------------------------------------
# MODULE 5: CLEAN HOSE-ONLY DELISTED BACKFILL & FULL ALL-3-MODEL ROBUSTNESS
# ---------------------------------------------------------------------------
def _parse_delist_date_and_precision(note_str: str) -> tuple[pd.Timestamp, str]:
    s = str(note_str)
    m_full = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    if m_full:
        return pd.Timestamp(m_full.group(1)), "exact_date"
    m_yr = re.search(r"\b(20\d{2})\b", s)
    if m_yr:
        return pd.Timestamp(f"{m_yr.group(1)}-06-30"), "year_midpoint"
    return pd.Timestamp("2025-12-31"), "fallback_end"


def build_delisted_monthly_panel(
    vni_df: pd.DataFrame, fye_map: dict[str, int], bb_exact: pd.DataFrame, cal_sorted: np.ndarray
) -> tuple[pd.DataFrame, dict]:
    dm = pd.read_csv(RAW_FIN_DIR / "04_delisted_hose_master.csv")
    dd = pd.read_csv(RAW_FIN_DIR / "04_delisted_hose_daily.csv")
    dfin = pd.read_csv(RAW_FIN_DIR / "04_delisted_hose_fin.csv")

    dm["ticker"] = dm["ticker"].astype(str).str.strip().str.upper()
    is_fin_del = dm["icb_l2"].astype(str).str.contains("BANK|INSURANCE|FINANCIAL_SERVICES", case=False, na=False)
    excluded_fin_del = sorted(dm.loc[is_fin_del, "ticker"].tolist())
    dm_nf = dm[~is_fin_del].copy()
    parsed = dm_nf["notes"].apply(_parse_delist_date_and_precision)
    dm_nf["hose_delist_date"] = [p[0] for p in parsed]
    dm_nf["date_precision"] = [p[1] for p in parsed]
    dm_nf["is_merger_exit"] = dm_nf["notes"].astype(str).str.contains("merged", case=False, na=False)
    valid_del_tks = set(dm_nf["ticker"])

    delist_dt_map = dm_nf.set_index("ticker")["hose_delist_date"].to_dict()
    prec_map = dm_nf.set_index("ticker")["date_precision"].to_dict()
    merger_map = dm_nf.set_index("ticker")["is_merger_exit"].to_dict()

    dd["ticker"] = dd["ticker"].astype(str).str.strip().str.upper()
    dd["trade_date"] = pd.to_datetime(dd["date"])
    dd = dd[dd["ticker"].isin(valid_del_tks) & (dd["close_adj"] > 0)].copy()
    dd["hose_delist_date"] = dd["ticker"].map(delist_dt_map)
    n_before_trunc = len(dd)
    # STRICT HOSE-ONLY TRUNCATION: drop ALL post-delisting UPCoM/OTC trading sessions!
    dd = dd[dd["trade_date"] <= dd["hose_delist_date"]].sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    n_dropped_upcom_otc = n_before_trunc - len(dd)

    dd["ret_adj"] = dd.groupby("ticker")["close_adj"].pct_change()
    dd["prior_days"] = dd.groupby("ticker").cumcount() + 1

    g = dd.groupby("ticker", sort=False)
    dd["ret_1m"] = g["close_adj"].pct_change(21)
    dd["ret_3m"] = g["close_adj"].pct_change(63)
    dd["ret_6m"] = g["close_adj"].pct_change(126)
    dd["ret_12m_skip1m"] = g["close_adj"].shift(21) / g["close_adj"].shift(252) - 1.0
    dd["vol_60d"] = g["ret_adj"].transform(lambda s: s.where(s.abs() <= 0.35).rolling(60, min_periods=30).std())

    vni = vni_df[vni_df["index_code"] == "VNINDEX"].sort_values("trade_date").copy()
    vni["ym"] = vni["trade_date"].dt.to_period("M")
    month_ends = vni.groupby("ym")["trade_date"].max()
    month_ends = month_ends[(month_ends >= "2016-01-01") & (month_ends <= "2026-01-31")]
    vni_me = vni[vni["trade_date"].isin(month_ends.values)][["trade_date", "close"]].sort_values("trade_date").copy()
    vni_me["vni_ret_next_1m"] = vni_me["close"].shift(-1) / vni_me["close"] - 1.0
    vni_me["return_end_date"] = vni_me["trade_date"].shift(-1)
    vni_me = vni_me.rename(columns={"trade_date": "formation_date"})

    dd["ym"] = dd["trade_date"].dt.to_period("M")
    snap = dd.groupby(["ticker", "ym"], as_index=False).tail(1).copy()
    snap["formation_date"] = snap["ym"].map(month_ends)
    snap = snap.dropna(subset=["formation_date"]).copy()
    snap["days_stale"] = (snap["formation_date"] - snap["trade_date"]).dt.days
    # STRICT tradable month-end rule (days_stale <= 5): no already-delisted mid-month stocks can be bought at month-end!
    snap = snap[snap["days_stale"] <= 5].copy()
    last_dt_map = snap.groupby("ticker")["formation_date"].max().to_dict()
    snap["is_last_hose_month"] = snap["formation_date"] == snap["ticker"].map(last_dt_map)
    snap["date_precision"] = snap["ticker"].map(prec_map).fillna("fallback_end")
    snap = snap.merge(vni_me[["formation_date", "return_end_date", "vni_ret_next_1m"]], on="formation_date", how="inner")

    next_px = snap[["ticker", "formation_date", "close_adj"]].rename(
        columns={"formation_date": "return_end_date", "close_adj": "close_adj_next"}
    )
    snap = snap.merge(next_px, on=["ticker", "return_end_date"], how="left")
    snap["ret_next_1m_observed"] = snap["close_adj_next"] / snap["close_adj"] - 1.0
    snap["is_merger_exit"] = snap["ticker"].map(merger_map).fillna(False)

    # Terminal HOSE delisting exit = final HOSE month with no next HOSE month price (non-merger = distress exit)
    snap["is_terminal_delist_month"] = snap["ret_next_1m_observed"].isna() & (snap["formation_date"] < pd.Timestamp("2025-12-01"))
    snap["is_terminal_distress_exit"] = snap["is_terminal_delist_month"] & (~snap["is_merger_exit"])
    # For terminal observed return (0% Shumway), use 0.0 (frozen last HOSE price) so the exit month is included
    snap["ret_next_1m_exit0"] = np.where(snap["is_terminal_delist_month"], 0.0, snap["ret_next_1m_observed"])

    # Ingest delisted BCTC with exact same FYE-aware conservative rules
    dfin["ticker"] = dfin["ticker"].astype(str).str.strip().str.upper()
    dfin = dfin[dfin["ticker"].isin(valid_del_tks)].copy()
    dfin["fiscal_year"] = pd.to_numeric(dfin["fiscal_year"], errors="coerce").astype(int)
    dfin["period_end"] = pd.to_datetime(dfin["period_end"], errors="coerce")
    for c in ["net_revenue", "gross_profit", "npat", "parent_npat", "cash_equiv", "total_assets", "total_liab", "total_equity", "cfo"]:
        dfin[c] = pd.to_numeric(dfin[c], errors="coerce")

    da = dfin[dfin["period"].isin(["FY_AUD", "FY_UNAUD", "FY"])].sort_values(["ticker", "fiscal_year"]).copy()
    da["raw_available_date"] = da["period_end"] + pd.Timedelta(days=90)
    da["ann_effective_available_date"] = _next_trading_day(da["raw_available_date"], cal_sorted)
    ga = da.groupby("ticker", sort=False)
    consec_a = (da["fiscal_year"] - ga["fiscal_year"].shift(1)) == 1
    prev_ta = ga["total_assets"].shift(1).where(consec_a)
    prev_rev = ga["net_revenue"].shift(1).where(consec_a)
    prev_npat = ga["npat"].shift(1).where(consec_a)
    da["roe_ann"] = arma._safe_div(da["parent_npat"], da["total_equity"], True)
    da["roa_ann"] = arma._safe_div(da["npat"], da["total_assets"], True)
    da["gp_assets_ann"] = arma._safe_div(da["gross_profit"], da["total_assets"], True)
    da["gross_margin_ann"] = arma._safe_div(da["gross_profit"], da["net_revenue"], True)
    da["net_margin_ann"] = arma._safe_div(da["npat"], da["net_revenue"], True)
    da["cfo_assets_ann"] = arma._safe_div(da["cfo"], da["total_assets"], True)
    da["accruals_ann"] = arma._safe_div(da["npat"] - da["cfo"], da["total_assets"], True)
    da["debt_to_equity_ann"] = arma._safe_div(da["total_liab"], da["total_equity"], True)
    da["debt_to_assets_ann"] = arma._safe_div(da["total_liab"], da["total_assets"], True)
    da["asset_growth_ann"] = arma._safe_div(da["total_assets"] - prev_ta, prev_ta, True)
    da["rev_growth_ann"] = arma._safe_div(da["net_revenue"] - prev_rev, prev_rev, True)
    da["npat_change_assets_ann"] = arma._safe_div(da["npat"] - prev_npat, prev_ta, True)
    da = da.rename(columns={"period_end": "ann_period_end", "total_equity": "total_equity_ann"})

    dq = dfin[dfin["period"].isin(["Q1", "Q2", "Q3", "Q4"])].copy()
    dq["fye_month"] = dq["ticker"].map(fye_map).fillna(12).astype(int)
    dq = dq.merge(bb_exact, on=["ticker", "period_end"], how="left")
    raw_n = dq["bloomberg_event_date"].fillna(dq["period_end"] + pd.Timedelta(days=30))
    is_aud_dq = dq["audit_status"].astype(str).str.strip() == "Đã kiểm toán"
    is_fye_dq = dq["period_end"].dt.month == dq["fye_month"]
    flr = pd.Series(pd.NaT, index=dq.index, dtype="datetime64[ns]")
    flr.loc[is_aud_dq & is_fye_dq] = dq.loc[is_aud_dq & is_fye_dq, "period_end"] + pd.Timedelta(days=90)
    flr.loc[is_aud_dq & (~is_fye_dq)] = dq.loc[is_aud_dq & (~is_fye_dq), "period_end"] + pd.Timedelta(days=60)
    raw_c = raw_n.copy()
    mf = flr.notna()
    raw_c.loc[mf] = np.maximum(raw_n.loc[mf].to_numpy(dtype="datetime64[ns]"), flr.loc[mf].to_numpy(dtype="datetime64[ns]"))
    dq["q_effective_available_date"] = _next_trading_day(raw_c, cal_sorted)
    dq = _compute_quarterly_ratios(dq).rename(columns={"period_end": "q_period_end", "total_equity": "total_equity_q"})

    snap = snap[
        (snap["formation_date"] >= "2016-06-01")
        & (snap["formation_date"] <= "2025-12-31")
        & (snap["prior_days"] >= 120)
    ].sort_values(["trade_date", "ticker"]).reset_index(drop=True)

    snap = pd.merge_asof(
        snap,
        da[da["ann_effective_available_date"].notna()][
            ["ticker", "ann_period_end", "ann_effective_available_date", "total_equity_ann"] + ANNUAL_RATIO_COLS_V2
        ].sort_values(["ann_effective_available_date", "ticker"]),
        left_on="trade_date",
        right_on="ann_effective_available_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=540),
    )
    snap = pd.merge_asof(
        snap,
        dq[dq["q_effective_available_date"].notna()][
            ["ticker", "q_period_end", "q_effective_available_date", "total_equity_q"] + QUARTERLY_RATIO_COLS_V2
        ].sort_values(["q_effective_available_date", "ticker"]),
        left_on="trade_date",
        right_on="q_effective_available_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=365),
    )

    snap["neg_equity_flag_ann"] = np.where(snap["total_equity_ann"].notna() & (snap["total_equity_ann"] <= 0), 1.0, 0.0)
    snap["neg_equity_flag_q"] = np.where(snap["total_equity_q"].notna() & (snap["total_equity_q"] <= 0), 1.0, 0.0)
    snap["annual_report_age_days"] = (snap["trade_date"] - snap["ann_period_end"]).dt.days.astype(float)
    snap["report_age_days"] = (snap["trade_date"] - snap["q_period_end"]).dt.days.astype(float)
    snap["roe_novelty_q_minus_ann"] = snap["roe_ttm"] - snap["roe_ann"]
    snap["margin_novelty_q_minus_ann"] = snap["net_margin_ttm"] - snap["net_margin_ann"]
    snap["adtv_60d_med"] = 1.5e9  # conservative mid/small-cap tier cost (85 bps) for delisted stocks in tiered TC
    snap["is_delisted_firm"] = True

    assert (snap["trade_date"] <= snap["hose_delist_date"]).all(), "Post-HOSE-delisting UPCoM/OTC row leaked!"
    assert (snap["days_stale"] <= 5).all(), "Mid-month already-delisted stale stock (>5d) leaked!"
    out_path = CLEAN_DIR / "hose_delisted_clean.parquet"
    snap.to_parquet(out_path, index=False)

    oos_distress = int(snap.loc[snap["formation_date"] >= "2020-01-01", "is_terminal_distress_exit"].sum())
    meta_info = {
        "total_delisted_raw": len(dm),
        "excluded_delisted_fin": excluded_fin_del,
        "nonfin_delisted_master": len(dm_nf),
        "exact_date_firms": int((dm_nf["date_precision"] == "exact_date").sum()),
        "year_midpoint_firms": int((dm_nf["date_precision"] == "year_midpoint").sum()),
        "dropped_post_hose_upcom_otc_daily_rows": int(n_dropped_upcom_otc),
        "delisted_hose_only_stock_months": len(snap),
        "total_terminal_distress_exits": int(snap["is_terminal_distress_exit"].sum()),
        "oos_2020_2025_terminal_distress_exits": oos_distress,
    }
    print(f"[Module 5 - Clean HOSE-Only Delisted] {meta_info}")
    return snap, meta_info


def run_robustness_suite(
    hose_nf: pd.DataFrame,
    vni_df: pd.DataFrame,
    ann_df: pd.DataFrame,
    q_df: pd.DataFrame,
    pa_v2: pd.DataFrame,
    pb_v2: pd.DataFrame,
    oos_a: pd.DataFrame,
    oos_b: pd.DataFrame,
    del_panel: pd.DataFrame,
    ff4_df: pd.DataFrame,
) -> pd.DataFrame:
    rob_rows = []
    all_methods = [
        ("Non-ML Scoring Rule", "score_nonml"),
        ("Elastic Net Logistic", "score_elasticnet"),
        ("Shallow HistGBDT", "score_histgbdt"),
    ]

    def _record_pair(spec_label: str, oos_a_r: pd.DataFrame, oos_b_r: pd.DataFrame, weighting: str = "ew", buffer_q: float | None = None, methods_override=None):
        for m_name, col_a, col_b in (methods_override or [(m, c, c) for m, c in all_methods]):
            p_a = compute_portfolio_v2(oos_a_r, col_a, weighting=weighting, buffer_hold_q=buffer_q)
            p_b = compute_portfolio_v2(oos_b_r, col_b, weighting=weighting, buffer_hold_q=buffer_q)
            sa = summarize_v2(p_a, ff4_df, spec_label, m_name)
            sb = summarize_v2(p_b, ff4_df, spec_label, m_name)
            sp = _paired_spread_v2(p_b, p_a, ff4_df, spec_label, "Arm B - Arm A", m_name)
            rob_rows.append(
                {
                    "robustness_spec": spec_label,
                    "method": m_name,
                    "mean_n_elig": sb["mean_n_elig"],
                    "arm_a_rank_ic": sa["mean_rank_ic"],
                    "arm_b_rank_ic": sb["mean_rank_ic"],
                    "delta_rank_ic": sp["delta_rank_ic"],
                    "delta_rank_ic_t_hac": sp["delta_rank_ic_t_hac"],
                    "arm_a_net_tiered_ann": sa["net_ret_tiered_ann"],
                    "arm_b_net_tiered_ann": sb["net_ret_tiered_ann"],
                    "delta_net_tiered_ann": sp["delta_net_tiered_ann"],
                    "delta_net_tiered_t_hac": sp["delta_net_tiered_t_hac"],
                    "arm_a_net_30bps_ann": sa["net_ret_30bps_ann"],
                    "arm_b_net_30bps_ann": sb["net_ret_30bps_ann"],
                    "delta_net_30bps_ann": sp["delta_net_30bps_ann"],
                    "delta_net_30bps_t_hac": sp["delta_net_30bps_t_hac"],
                    "arm_a_ff4_alpha_tiered_ann": sa["ff4_alpha_tiered_ann"],
                    "arm_b_ff4_alpha_tiered_ann": sb["ff4_alpha_tiered_ann"],
                    "delta_ff4_alpha_tiered_ann": sp["delta_ff4_alpha_tiered_ann"],
                    "delta_ff4_alpha_tiered_t_hac": sp["delta_ff4_alpha_tiered_t_hac"],
                    "arm_b_mdd_tiered": sb["mdd_tiered"],
                    "arm_b_tc_star_ff4_bps": sb["breakeven_tc_ff4_alpha_bps"],
                }
            )

    def _fit_and_record(spec_label: str, pa_in: pd.DataFrame, pb_in: pd.DataFrame, feat_a=None, feat_b=None, delist_mode: bool = False):
        keys = pa_in[["formation_date", "ticker"]].merge(pb_in[["formation_date", "ticker"]], on=["formation_date", "ticker"])
        pa_m = pa_in.merge(keys, on=["formation_date", "ticker"]).sort_values(["formation_date", "ticker"]).reset_index(drop=True)
        pb_m = pb_in.merge(keys, on=["formation_date", "ticker"]).sort_values(["formation_date", "ticker"]).reset_index(drop=True)
        for df_x in (pa_m, pb_m):
            med = df_x.groupby("formation_date")["ret_next_1m"].transform("median")
            df_x["y_above_med"] = (df_x["ret_next_1m"] > med).astype(int)
        oa, _, _ = run_walkforward_v2(pa_m, feat_a or FEATURE_COLS_ARM_A, "A", delist_mode=delist_mode)
        ob, _, _ = run_walkforward_v2(pb_m, feat_b or FEATURE_COLS_ARM_B, "B", delist_mode=delist_mode)
        _record_pair(spec_label, oa, ob)
        return oa, ob

    # 1) Reuse primary OOS predictions for instant Value-Weight, Turnover Buffer, and Non-ML 15-Signal Ablation
    print("[Robustness 1/7] Value-Weighted (10% Single-Stock Cap)...")
    _record_pair("Value-Weighted (10% Cap)", oos_a, oos_b, weighting="vw")

    print("[Robustness 2/7] Turnover Buffer (Buy Top 20%, Hold Top 35%)...")
    _record_pair("Turnover Buffer (Top 20% / Hold 35%)", oos_a, oos_b, weighting="ew", buffer_q=0.35)

    print("[Robustness 3/7] Non-ML 15-Signal Ablation (+Novelty -Age)...")
    _record_pair(
        "Non-ML 15-Signal Ablation (+Novelty -Age)",
        oos_a,
        oos_b,
        methods_override=[("Non-ML 15-Signal (+Nov -Age)", "score_nonml", "score_nonml_15ablation")],
    )

    # 2) ADTV >= 0.5B VND
    print("[Robustness 4/7] Liquidity >= 0.5B VND...")
    with np.errstate(divide="ignore", invalid="ignore"):
        vni = vni_df[vni_df["index_code"] == "VNINDEX"].sort_values("trade_date").copy()
        vni["ym"] = vni["trade_date"].dt.to_period("M")
        month_ends = vni.groupby("ym")["trade_date"].max()
        month_ends = month_ends[(month_ends >= "2016-01-01") & (month_ends <= "2026-01-31")]
        vni_me = vni[vni["trade_date"].isin(month_ends.values)][["trade_date", "close"]].sort_values("trade_date").copy()
        vni_me["vni_ret_next_1m"] = vni_me["close"].shift(-1) / vni_me["close"] - 1.0
        vni_me["return_end_date"] = vni_me["trade_date"].shift(-1)
        vni_me = vni_me.rename(columns={"trade_date": "formation_date"})

        df = hose_nf.sort_values(["ticker", "trade_date"]).copy()
        df["prior_days"] = df.groupby("ticker").cumcount() + 1
        g = df.groupby("ticker", sort=False)
        df["ret_1m"] = g["close_adj"].pct_change(21)
        df["ret_3m"] = g["close_adj"].pct_change(63)
        df["ret_6m"] = g["close_adj"].pct_change(126)
        df["ret_12m_skip1m"] = g["close_adj"].shift(21) / g["close_adj"].shift(252) - 1.0
        df["vol_60d"] = g["ret_adj"].transform(lambda s: s.where(s.abs() <= 0.35).rolling(60, min_periods=30).std())
        df["adtv_60d_med"] = g["matched_val_vnd"].transform(lambda s: s.rolling(60, min_periods=30).median())
        df["vol_60d_mean"] = g["matched_vol"].transform(lambda s: s.rolling(60, min_periods=30).mean())
        df["turnover_60d"] = np.where(df["shares_outstanding"] > 0, df["vol_60d_mean"] / df["shares_outstanding"], np.nan)
        df["log_mcap"] = np.where(df["market_cap_vnd"] > 0, np.log(df["market_cap_vnd"]), np.nan)
        df["log_adtv_60d"] = np.where(df["adtv_60d_med"] > 0, np.log(df["adtv_60d_med"]), np.nan)
        df["ym"] = df["trade_date"].dt.to_period("M")
        snap05 = df.groupby(["ticker", "ym"], as_index=False).tail(1).copy()
        snap05["formation_date"] = snap05["ym"].map(month_ends)
        snap05 = snap05.dropna(subset=["formation_date"])
        snap05 = snap05[(snap05["formation_date"] - snap05["trade_date"]).dt.days <= 5].copy()
        snap05 = snap05.merge(vni_me[["formation_date", "return_end_date", "vni_ret_next_1m"]], on="formation_date", how="inner")
        next_px = snap05[["ticker", "formation_date", "close_adj"]].rename(columns={"formation_date": "return_end_date", "close_adj": "close_adj_next"})
        snap05 = snap05.merge(next_px, on=["ticker", "return_end_date"], how="left")
        snap05["ret_next_1m"] = snap05["close_adj_next"] / snap05["close_adj"] - 1.0
        snap05 = snap05[
            (snap05["formation_date"] >= "2016-01-01")
            & (snap05["formation_date"] <= "2025-12-31")
            & (snap05["prior_days"] >= 120)
            & (snap05["adtv_60d_med"] >= 0.5e9)
            & snap05["ret_next_1m"].notna()
            & (snap05["ret_next_1m"] > -0.95)
            & (snap05["ret_next_1m"] < 2.50)
        ].copy()

    ann_sub = ann_df[ann_df["effective_available_date"].notna()][
        ["ticker", "period_end", "effective_available_date", "total_equity"] + ANNUAL_RATIO_COLS_V2
    ].rename(columns={"period_end": "ann_period_end", "effective_available_date": "ann_effective_available_date", "total_equity": "total_equity_ann"})
    q_sub = q_df[q_df["eff_avail_conservative"].notna()][
        ["ticker", "period_end", "eff_avail_conservative", "total_equity"] + QUARTERLY_RATIO_COLS_V2
    ].rename(columns={"period_end": "q_period_end", "eff_avail_conservative": "q_effective_available_date", "total_equity": "total_equity_q"})

    pa_05 = pd.merge_asof(
        snap05.sort_values(["trade_date", "ticker"]),
        ann_sub.sort_values(["ann_effective_available_date", "ticker"]),
        left_on="trade_date", right_on="ann_effective_available_date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=540),
    )
    pa_05["bm_ann"] = np.where((pa_05["total_equity_ann"] > 0) & (pa_05["market_cap_vnd"] > 0), pa_05["total_equity_ann"] / pa_05["market_cap_vnd"], np.nan)
    pa_05["neg_equity_flag_ann"] = np.where(pa_05["total_equity_ann"].notna() & (pa_05["total_equity_ann"] <= 0), 1.0, 0.0)
    pa_05["annual_report_age_days"] = (pa_05["trade_date"] - pa_05["ann_period_end"]).dt.days.astype(float)

    pb_05 = pd.merge_asof(
        pa_05.sort_values(["trade_date", "ticker"]),
        q_sub.sort_values(["q_effective_available_date", "ticker"]),
        left_on="trade_date", right_on="q_effective_available_date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=365),
    )
    pb_05["bm_q"] = np.where((pb_05["total_equity_q"] > 0) & (pb_05["market_cap_vnd"] > 0), pb_05["total_equity_q"] / pb_05["market_cap_vnd"], np.nan)
    pb_05["neg_equity_flag_q"] = np.where(pb_05["total_equity_q"].notna() & (pb_05["total_equity_q"] <= 0), 1.0, 0.0)
    pb_05["report_age_days"] = (pb_05["trade_date"] - pb_05["q_period_end"]).dt.days.astype(float)
    pb_05["roe_novelty_q_minus_ann"] = pb_05["roe_ttm"] - pb_05["roe_ann"]
    pb_05["margin_novelty_q_minus_ann"] = pb_05["net_margin_ttm"] - pb_05["net_margin_ann"]
    _fit_and_record("Liquidity >= 0.5B VND", pa_05, pb_05)

    # 3) ADTV >= 3.0B VND (Institutional) & Consistent VW within ADTV >= 3.0B ($50M tier)
    print("[Robustness 5/7] Liquidity >= 3.0B VND (Institutional)...")
    oa_3b, ob_3b = _fit_and_record(
        "Liquidity >= 3.0B VND (Institutional)",
        pa_v2[pa_v2["adtv_60d_med"] >= 3.0e9].copy(),
        pb_v2[pb_v2["adtv_60d_med"] >= 3.0e9].copy(),
    )
    print("[Robustness 5b/7] VW (10% Cap) within ADTV >= 3.0B (Institutional $50M)...")
    _record_pair("VW (10% Cap) within ADTV >= 3.0B", oa_3b, ob_3b, weighting="vw")

    # 4) Strict FY_AUD-Only Annual Sensitivity
    print("[Robustness 6/7] Strict FY_AUD-Only Annual Sensitivity...")
    ann_aud = ann_df[(ann_df["period"] == "FY_AUD") & ann_df["effective_available_date"].notna()][
        ["ticker", "period_end", "effective_available_date", "total_equity"] + ANNUAL_RATIO_COLS_V2
    ].rename(columns={"period_end": "ann_period_end", "effective_available_date": "ann_effective_available_date", "total_equity": "total_equity_ann"})
    drop_ann = set(ANNUAL_RATIO_COLS_V2 + ["ann_period_end", "ann_effective_available_date", "total_equity_ann", "bm_ann", "neg_equity_flag_ann", "annual_report_age_days", "ann_fiscal_year", "ann_period"])
    base_keep = [c for c in pa_v2.columns if c not in drop_ann]
    pa_aud = pd.merge_asof(
        pa_v2[base_keep].sort_values(["trade_date", "ticker"]),
        ann_aud.sort_values(["ann_effective_available_date", "ticker"]),
        left_on="trade_date", right_on="ann_effective_available_date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=540),
    )
    pa_aud["bm_ann"] = np.where((pa_aud["total_equity_ann"] > 0) & (pa_aud["market_cap_vnd"] > 0), pa_aud["total_equity_ann"] / pa_aud["market_cap_vnd"], np.nan)
    pa_aud["neg_equity_flag_ann"] = np.where(pa_aud["total_equity_ann"].notna() & (pa_aud["total_equity_ann"] <= 0), 1.0, 0.0)
    pa_aud["annual_report_age_days"] = (pa_aud["trade_date"] - pa_aud["ann_period_end"]).dt.days.astype(float)
    pb_aud = pd.merge_asof(
        pa_aud.sort_values(["trade_date", "ticker"]),
        q_sub.sort_values(["q_effective_available_date", "ticker"]),
        left_on="trade_date", right_on="q_effective_available_date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=365),
    )
    pb_aud["bm_q"] = np.where((pb_aud["total_equity_q"] > 0) & (pb_aud["market_cap_vnd"] > 0), pb_aud["total_equity_q"] / pb_aud["market_cap_vnd"], np.nan)
    pb_aud["neg_equity_flag_q"] = np.where(pb_aud["total_equity_q"].notna() & (pb_aud["total_equity_q"] <= 0), 1.0, 0.0)
    pb_aud["report_age_days"] = (pb_aud["trade_date"] - pb_aud["q_period_end"]).dt.days.astype(float)
    pb_aud["roe_novelty_q_minus_ann"] = pb_aud["roe_ttm"] - pb_aud["roe_ann"]
    pb_aud["margin_novelty_q_minus_ann"] = pb_aud["net_margin_ttm"] - pb_aud["net_margin_ann"]
    _fit_and_record("Strict FY_AUD-Only Annual", pa_aud, pb_aud)

    # 5) Clean HOSE-Only Delisted Backfill (0%, -30%, -50% Shumway at actual HOSE delist dates, shared Price+Accounting features!)
    shared_cols = [
        "formation_date", "return_end_date", "ticker", "vni_ret_next_1m", "ret_next_1m",
        "adtv_60d_med", "annual_report_age_days",
    ] + list(dict.fromkeys(DELIST_FEATURE_COLS_A + DELIST_FEATURE_COLS_B))
    for haircut, h_lbl, exact_only in [
        (0.0, "HOSE-Only Delisted Backfill (0% Exit)", False),
        (-0.30, "HOSE-Only Delisted Backfill (-30% Shumway)", False),
        (-0.50, "HOSE-Only Delisted Backfill (-50% Shumway)", False),
        (-0.30, "HOSE-Only Delisted Exact-Date Subset (-30% Shumway)", True),
    ]:
        print(f"[Robustness 7/7] {h_lbl}...")
        d_sub = del_panel[del_panel["date_precision"] == "exact_date"].copy() if exact_only else del_panel.copy()
        d_sub["ret_next_1m"] = np.where(
            d_sub["is_terminal_distress_exit"],
            haircut,
            d_sub["ret_next_1m_exit0"],
        )
        d_sub = d_sub[d_sub["ret_next_1m"].notna() & (d_sub["ret_next_1m"] > -0.95) & (d_sub["ret_next_1m"] < 2.50)].copy()
        comb = pd.concat([pb_v2[shared_cols], d_sub[shared_cols]], ignore_index=True)
        _fit_and_record(h_lbl, comb.copy(), comb.copy(), feat_a=DELIST_FEATURE_COLS_A, feat_b=DELIST_FEATURE_COLS_B, delist_mode=True)

    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(TABLE_DIR / "table_stage2_robustness.csv", index=False)
    print(f"[Module 5 - Robustness v2] Saved table_stage2_robustness.csv ({len(rob_df)} rows across all 3 models)")
    return rob_df


# ---------------------------------------------------------------------------
# MODULE 6: CIO OPERATIONAL ECONOMICS & AUM CAPACITY-COST GOVERNANCE
# ---------------------------------------------------------------------------
def build_cio_aum_economics(
    paired_df: pd.DataFrame, rob_df: pd.DataFrame, h3_df: pd.DataFrame
) -> pd.DataFrame:
    """Explicit AUM Capacity x Fixed Infrastructure Cost x Net Operational Surplus ($5M / $20M / $50M)."""
    # Extract realized incremental net-of-tiered-TC alpha (bps/yr) for each investable tier
    p_base = paired_df[paired_df["comparison"] == "Arm B (Conservative) - Arm A"].set_index("method")
    r_3b = rob_df[rob_df["robustness_spec"] == "Liquidity >= 3.0B VND (Institutional)"].set_index("method")
    r_vw3b = rob_df[rob_df["robustness_spec"] == "VW (10% Cap) within ADTV >= 3.0B"].set_index("method")

    tiers = [
        {
            "fund_tier": "$5M Boutique (125B VND)",
            "aum_usd_m": 5.0,
            "aum_vnd_bn": 125.0,
            "avg_pos_vnd_bn": 3.5,
            "investable_universe": "ADTV >= 1.0B VND (EW)",
            "days_to_trade_at_10pct_adtv": "3.5-12 days (1B-3B tier)",
            "fixed_cost_lean_bps": 120.0,   # $60k / $5M
            "fixed_cost_full_bps": 240.0,   # $120k / $5M
            "alpha_src": p_base,
            "alpha_col": "delta_net_tiered_ann",
            "t_col": "delta_net_tiered_t_hac",
        },
        {
            "fund_tier": "$20M Mid-Cap (500B VND)",
            "aum_usd_m": 20.0,
            "aum_vnd_bn": 500.0,
            "avg_pos_vnd_bn": 14.0,
            "investable_universe": "ADTV >= 3.0B VND (Inst.)",
            "days_to_trade_at_10pct_adtv": "5-14 days (3B-10B tier)",
            "fixed_cost_lean_bps": 30.0,    # $60k / $20M
            "fixed_cost_full_bps": 60.0,    # $120k / $20M
            "alpha_src": r_3b,
            "alpha_col": "delta_net_tiered_ann",
            "t_col": "delta_net_tiered_t_hac",
        },
        {
            "fund_tier": "$50M Institutional (1,250B VND)",
            "aum_usd_m": 50.0,
            "aum_vnd_bn": 1250.0,
            "avg_pos_vnd_bn": 35.0,
            "investable_universe": "VW (10% Cap) within ADTV >= 3.0B",
            "days_to_trade_at_10pct_adtv": "3-10 days (large/liquid)",
            "fixed_cost_lean_bps": 12.0,    # $60k / $50M
            "fixed_cost_full_bps": 24.0,    # $120k / $50M
            "alpha_src": r_vw3b,
            "alpha_col": "delta_net_tiered_ann",
            "t_col": "delta_net_tiered_t_hac",
        },
    ]

    rows = []
    for t in tiers:
        for m_name in ("Non-ML Scoring Rule", "Elastic Net Logistic", "Shallow HistGBDT"):
            delta_bps = float(t["alpha_src"].loc[m_name, t["alpha_col"]] * 10000.0)
            t_stat = float(t["alpha_src"].loc[m_name, t["t_col"]])
            surplus_lean = delta_bps - t["fixed_cost_lean_bps"]
            surplus_full = delta_bps - t["fixed_cost_full_bps"]
            if surplus_full > 100.0 and t_stat >= 1.96:
                verdict = "ADOPT (Conditional)"
            elif surplus_lean > 0.0 and t_stat >= 1.28:
                verdict = "NARROW (Pilot Only)"
            else:
                verdict = "REJECT Monthly Q-ML (Stay Annual-Only; Optional Event-Driven T+2 Pilot)"
            rows.append(
                {
                    "fund_tier": t["fund_tier"],
                    "method": m_name,
                    "investable_universe": t["investable_universe"],
                    "avg_pos_vnd_bn": t["avg_pos_vnd_bn"],
                    "execution_horizon_10pct_adtv": t["days_to_trade_at_10pct_adtv"],
                    "incremental_net_tiered_bps": round(delta_bps, 1),
                    "incremental_t_hac": round(t_stat, 2),
                    "fixed_pit_cost_lean_bps": t["fixed_cost_lean_bps"],
                    "fixed_pit_cost_full_bps": t["fixed_cost_full_bps"],
                    "net_surplus_lean_bps": round(surplus_lean, 1),
                    "net_surplus_full_bps": round(surplus_full, 1),
                    "cio_verdict": verdict,
                    "governance_kill_switch": "Pause Q-overlay if 24m rolling ΔRank IC <= 0 or 12m active drawdown > 8% vs benchmark",
                }
            )
    cio_df = pd.DataFrame(rows)
    cio_df.to_csv(TABLE_DIR / "table_cio_aum_economics.csv", index=False)
    print(f"[Module 6 - CIO AUM Economics] Saved table_cio_aum_economics.csv ({len(cio_df)} rows)")
    return cio_df


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    master = pd.read_parquet(CLEAN_DIR / "hose_company_master.parquet")
    nonfin_tickers = sorted(master.loc[master["is_non_financial"], "ticker"].astype(str).str.upper().unique().tolist())
    hose_all = pd.read_parquet(CLEAN_DIR / "hose_daily_market.parquet")
    hose_all["ticker"] = hose_all["ticker"].astype(str).str.strip().str.upper()
    hose_nf = hose_all[hose_all["ticker"].isin(nonfin_tickers)].copy()

    vni_df = pd.read_parquet(CLEAN_DIR / "vn_indices_daily.parquet")
    bb_df = pd.read_parquet(CLEAN_DIR / "bloomberg_events_clean.parquet")
    ff4_df = pd.read_parquet(CLEAN_DIR / "vn_ff4_monthly.parquet")
    ann_df = pd.read_parquet(CLEAN_DIR / "hose_annual_financials.parquet")
    panel_a_orig = pd.read_parquet(CLEAN_DIR / "panel_arm_a_nonfin.parquet")

    vni_dates = vni_df.loc[vni_df["index_code"] == "VNINDEX", "trade_date"].dropna().unique()
    cal_sorted = np.sort(pd.to_datetime(vni_dates).to_numpy(dtype="datetime64[ns]"))

    # Module 1: Clean Quarterly BCTC (FYE-aware exact Bloomberg matching)
    q_df, fye_map, bb_exact = ingest_clean_quarterly_financials(bb_df, cal_sorted)

    # Module 2: Matched v2 Panels (bm_ann vs bm_q, trade_date alignment, zero pb<=0 trap)
    pa_v2, pb_v2, pb_naive = build_matched_v2_panels(panel_a_orig, ann_df, q_df)

    # Module 3a: Collinearity Verification
    compute_collinearity_diagnostics(pa_v2, pb_v2)

    # Module 3b: Orthogonal Walk-Forward (Arm A v2, Arm B Conservative, Arm B Naive)
    print("\n[Module 3] Running Clean v2 Walk-Forward: Arm A v2, Arm B (Conservative), Arm B (Naive)...")
    oos_a, fold_a, attr_a = run_walkforward_v2(
        pa_v2, FEATURE_COLS_ARM_A, "A", arm_label="Arm A (Annual-Only)", record_attribution=True
    )
    oos_b, fold_b, attr_b = run_walkforward_v2(
        pb_v2, FEATURE_COLS_ARM_B, "B", arm_label="Arm B (Conservative Q)", record_attribution=True, record_seed_preds=True
    )
    oos_bn, fold_bn, _ = run_walkforward_v2(
        pb_naive, FEATURE_COLS_ARM_B, "B", arm_label="Arm B (Naive Q)", record_seed_preds=True
    )

    oos_a.to_parquet(DIAG_DIR / "arm_a_oos_predictions.parquet", index=False)
    oos_b.to_parquet(DIAG_DIR / "arm_b_oos_predictions.parquet", index=False)
    oos_bn.to_parquet(DIAG_DIR / "arm_b_naive_oos_predictions.parquet", index=False)
    fold_a.to_csv(TABLE_DIR / "arm_a_v2_fold_audit.csv", index=False)
    fold_b.to_csv(TABLE_DIR / "arm_b_fold_audit.csv", index=False)
    fold_bn.to_csv(TABLE_DIR / "arm_b_naive_fold_audit.csv", index=False)
    pd.concat([attr_a, attr_b], ignore_index=True).to_csv(DIAG_DIR / "fold_feature_attribution_v2.csv", index=False)

    # Record 10-seed sensitivity for HistGBDT (Conservative vs Naive)
    seed_rows = []
    for sd in HISTGBDT_SEEDS:
        col_s = f"score_histgbdt_s{sd}"
        pc = compute_portfolio_v2(oos_b, col_s)
        pn = compute_portfolio_v2(oos_bn, col_s)
        sc = summarize_v2(pc, ff4_df, "Full OOS", f"Seed {sd}", "Arm B Conservative")
        sn = summarize_v2(pn, ff4_df, "Full OOS", f"Seed {sd}", "Arm B Naive")
        seed_rows.append(
            {
                "seed": sd,
                "cons_rank_ic": sc["mean_rank_ic"],
                "naive_rank_ic": sn["mean_rank_ic"],
                "cons_net_30bps_ann": sc["net_ret_30bps_ann"],
                "naive_net_30bps_ann": sn["net_ret_30bps_ann"],
                "cons_net_tiered_ann": sc["net_ret_tiered_ann"],
                "naive_net_tiered_ann": sn["net_ret_tiered_ann"],
                "cons_minus_naive_tiered_ann": sc["net_ret_tiered_ann"] - sn["net_ret_tiered_ann"],
            }
        )
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(DIAG_DIR / "histgbdt_seed_sensitivity_v2.csv", index=False)
    print(
        f"[HistGBDT 10-Seed Stability] Cons Net-Tiered: mean={100*seed_df['cons_net_tiered_ann'].mean():.2f}%, "
        f"std={100*seed_df['cons_net_tiered_ann'].std():.2f}%, "
        f"Cons-Naive mean={100*seed_df['cons_minus_naive_tiered_ann'].mean():+.2f}%"
    )

    methods = [
        ("Non-ML Scoring Rule", "score_nonml"),
        ("Elastic Net Logistic", "score_elasticnet"),
        ("Shallow HistGBDT", "score_histgbdt"),
    ]
    regimes = [
        ("2020-2021 (Retail Boom)", 2020, 2021),
        ("2022-2023 (Stress & Recovery)", 2022, 2023),
        ("2024-2025 (Recent 2Y)", 2024, 2025),
        ("2023-2025 (Recent 3Y)", 2023, 2025),
    ]

    ports_a, ports_b, ports_bn = {}, {}, {}
    full_a_rows, full_b_rows, full_bn_rows, reg_b_rows, paired_rows = [], [], [], [], []
    for m_name, col in methods:
        pa = compute_portfolio_v2(oos_a, col)
        pb = compute_portfolio_v2(oos_b, col)
        pbn = compute_portfolio_v2(oos_bn, col)
        ports_a[col], ports_b[col], ports_bn[col] = pa, pb, pbn

        pa.to_csv(TABLE_DIR / f"arm_a_v2_monthly_{col}.csv", index=False)
        pb.to_csv(TABLE_DIR / f"arm_b_monthly_{col}.csv", index=False)
        pbn.to_csv(TABLE_DIR / f"arm_b_naive_monthly_{col}.csv", index=False)

        full_a_rows.append(summarize_v2(pa, ff4_df, "Full OOS (2020-2025)", m_name, "Arm A (Market + Audited Annual)"))
        full_b_rows.append(summarize_v2(pb, ff4_df, "Full OOS (2020-2025)", m_name, "Arm B Primary (Conservative Anti-Overwrite)"))
        full_bn_rows.append(summarize_v2(pbn, ff4_df, "Full OOS (2020-2025)", m_name, "Arm B Naive (Bloomberg Initial Timing)"))
        for r_lbl, y0, y1 in regimes:
            sub = pb[(pb["formation_date"].dt.year >= y0) & (pb["formation_date"].dt.year <= y1)]
            reg_b_rows.append(summarize_v2(sub, ff4_df, r_lbl, m_name, "Arm B Primary"))

        paired_rows.append(_paired_spread_v2(pb, pa, ff4_df, "Full OOS (2020-2025)", "Arm B (Conservative) - Arm A", m_name))
        paired_rows.append(_paired_spread_v2(pbn, pa, ff4_df, "Full OOS (2020-2025)", "Arm B (Naive) - Arm A", m_name))
        paired_rows.append(_paired_spread_v2(pb, pbn, ff4_df, "Full OOS (2020-2025)", "Arm B (Conservative) - Arm B (Naive)", m_name))

    full_a_df = pd.DataFrame(full_a_rows)
    full_b_df = pd.DataFrame(full_b_rows)
    full_bn_df = pd.DataFrame(full_bn_rows)
    reg_b_df = pd.DataFrame(reg_b_rows)
    paired_df = pd.DataFrame(paired_rows)
    paired_df["q_fdr_net_tiered"] = _bh_fdr(paired_df["delta_net_tiered_p_hac"].values)

    full_a_df.to_csv(TABLE_DIR / "table_arm_a_v2_nonfin_full.csv", index=False)
    full_b_df.to_csv(TABLE_DIR / "table_arm_b_nonfin_full.csv", index=False)
    full_bn_df.to_csv(TABLE_DIR / "table_arm_b_naive_nonfin_full.csv", index=False)
    reg_b_df.to_csv(TABLE_DIR / "table_arm_b_nonfin_by_regime.csv", index=False)
    paired_df.to_csv(TABLE_DIR / "table_arm_b_vs_arm_a_paired.csv", index=False)

    # Module 4: Risk Management / Q1-Q5 Avoidance & H2/H3/H4 Conditionals
    risk_df = build_risk_management_and_avoidance_table(oos_a, oos_b, ff4_df)
    h2_df, h3_df, h4_df = run_h2_h3_h4_conditionals(oos_a, oos_b, ports_a, ports_b, ff4_df)

    # Module 5: Clean HOSE-Only Delisted Backfill & All-3-Model Robustness
    del_panel, _ = build_delisted_monthly_panel(vni_df, fye_map, bb_exact, cal_sorted)
    rob_df = run_robustness_suite(hose_nf, vni_df, ann_df, q_df, pa_v2, pb_v2, oos_a, oos_b, del_panel, ff4_df)

    # Module 6: CIO Operational Economics ($5M / $20M / $50M)
    cio_df = build_cio_aum_economics(paired_df, rob_df, h3_df)

    # Console Verification Printout
    cols_lvl = [
        "method", "mean_rank_ic", "rank_ic_t_hac", "mean_turnover_1way", "mean_tiered_bps_1way",
        "net_ret_tiered_ann", "excess_vs_ew_tiered_ann", "excess_sharpe_tiered", "sortino_tiered",
        "mdd_tiered", "ff4_alpha_tiered_ann", "ff4_alpha_tiered_t_hac", "b_smb", "breakeven_tc_ff4_alpha_bps",
    ]
    print("\n=== ARM A v2 (PURE ANNUAL bm_ann, 72m OOS 2020-2025) ===")
    print(full_a_df[cols_lvl].to_string(index=False))
    print("\n=== ARM B v2 PRIMARY (CONSERVATIVE ANTI-OVERWRITE, 72m OOS) ===")
    print(full_b_df[cols_lvl].to_string(index=False))
    print("\n=== PAIRED SPREADS: ARM B vs ARM A (TIERED TC + BH-FDR) ===")
    cols_p = [
        "comparison", "method", "delta_rank_ic", "delta_rank_ic_t_hac", "delta_turnover_1way",
        "delta_net_30bps_ann", "delta_net_tiered_ann", "delta_net_tiered_t_hac", "q_fdr_net_tiered",
        "delta_ff4_alpha_tiered_ann", "delta_ff4_alpha_tiered_t_hac", "tc_star_note",
    ]
    print(paired_df[cols_p].to_string(index=False))
    print("\n=== RISK MANAGEMENT & Q1-Q5 AVOIDANCE (EW) ===")
    print(
        risk_df[risk_df["weighting"].isin(["Benchmark", "Equal-Weight (EW)"])][
            ["arm", "method", "q5_net_tiered_ann", "sortino", "mdd", "bear_22_23_net_ann", "winner_picking_q5_minus_ew_ann", "loser_avoidance_ew_minus_q1_ann", "loser_avoidance_t_hac", "top80_ex_q1_net_tiered_ann"]
        ].to_string(index=False)
    )
    print("\n=== ROBUSTNESS SUITE (ALL 3 MODELS) ===")
    print(
        rob_df[["robustness_spec", "method", "mean_n_elig", "delta_rank_ic", "delta_net_tiered_ann", "delta_net_tiered_t_hac", "arm_b_ff4_alpha_tiered_ann"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
