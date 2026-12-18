"""Stage 2 (Arm A): Clean Annual Financial Ingestion, Circular-200 BS Audit,
Strict Anti-Look-Ahead Merge, Expanding Walk-Forward (2020-2025 = 72 OOS months),
and Paired Arm A vs. Arm 0 Comparison on 357 Active Non-Financial HOSE Common Shares.

NEVER modifies raw `data/raw_financials/02_fin_annual_fiinx.csv` (immutable raw layer).
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
RAW_FIN_DIR = ROOT / "data" / "raw_financials"
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
TABLE_DIR = ROOT / "outputs" / "tables"

CIRCULAR_200_MINORITY_RECONCILE_KEYS = {
    ("DCL", 2017),
    ("FIT", 2015),
    ("FIT", 2016),
    ("SJS", 2015),
    ("TIX", 2015),
}

SOURCE_DISCREPANCY_KEYS = {
    ("C47", 2020),
}

ANNUAL_FEATURE_COLS = [
    "roe_ann",
    "roa_ann",
    "gp_assets_ann",
    "gross_margin_ann",
    "op_margin_ann",
    "net_margin_ann",
    "cfo_assets_ann",
    "accruals_ann",
    "debt_to_equity_ann",
    "debt_to_assets_ann",
    "current_ratio_ann",
    "asset_growth_ann",
    "rev_growth_ann",
    "npat_change_assets_ann",
]


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


proto = _load_mod("proto_mod", "src/02_event_drift_and_prototype.py")
prep = _load_mod("prep_mod", "src/06_build_aux_factors_and_nonfin_baseline.py")

FEATURE_COLS_ARM_A = list(proto.FEATURE_COLS_ARM0) + ANNUAL_FEATURE_COLS


def _safe_div(num: pd.Series, den: pd.Series, require_pos_den: bool = True) -> pd.Series:
    if require_pos_den:
        valid = den.notna() & (den > 0) & num.notna()
    else:
        valid = den.notna() & (den != 0) & num.notna()
    out = pd.Series(np.nan, index=num.index, dtype=float)
    out.loc[valid] = num.loc[valid].astype(float) / den.loc[valid].astype(float)
    return out


# ---------------------------------------------------------------------------
# STEP A: CLEAN ANNUAL INGESTION & CIRCULAR-200 BALANCE-SHEET AUDIT
# ---------------------------------------------------------------------------
def ingest_clean_annual_financials(vni_dates: np.ndarray) -> pd.DataFrame:
    raw_path = RAW_FIN_DIR / "02_fin_annual_fiinx.csv"
    df = pd.read_csv(raw_path)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["fiscal_year"] = pd.to_numeric(df["fiscal_year"], errors="coerce").astype(int)
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")

    assert len(df) == 3779, f"Unexpected annual row count: {len(df)}"
    assert df["ticker"].nunique() == 357, f"Expected 357 unique tickers, got {df['ticker'].nunique()}"
    assert df.duplicated(subset=["ticker", "fiscal_year"]).sum() == 0, "Duplicate (ticker, fiscal_year)"

    vas_cols = [
        "net_revenue", "gross_profit", "ebit", "npat", "parent_npat",
        "cash_equiv", "current_assets", "total_assets", "current_liab",
        "total_liab", "total_equity", "cfo",
    ]
    for c in vas_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["total_equity_raw"] = df["total_equity"].copy()
    df["bs_diff_raw_vnd"] = df["total_assets"] - df["total_liab"] - df["total_equity_raw"]

    key_series = list(zip(df["ticker"], df["fiscal_year"]))
    df["equity_reconciled_flag"] = [k in CIRCULAR_200_MINORITY_RECONCILE_KEYS for k in key_series]
    df["source_bs_discrepancy_flag"] = [k in SOURCE_DISCREPANCY_KEYS for k in key_series]

    # Reconcile ONLY the exact 5 documented Circular-200 minority-interest rows
    rec_mask = df["equity_reconciled_flag"]
    df.loc[rec_mask, "total_equity"] = df.loc[rec_mask, "total_assets"] - df.loc[rec_mask, "total_liab"]
    df["bs_diff_clean_vnd"] = df["total_assets"] - df["total_liab"] - df["total_equity"]

    # Export 6-row balance-sheet audit table for Chapter 3 Data Governance
    audit_mask = df["bs_diff_raw_vnd"].abs() > 1.0e6
    audit_df = df.loc[
        audit_mask,
        [
            "ticker", "fiscal_year", "period", "audit_status",
            "total_assets", "total_liab", "total_equity_raw", "total_equity",
            "bs_diff_raw_vnd", "bs_diff_clean_vnd",
            "equity_reconciled_flag", "source_bs_discrepancy_flag",
        ],
    ].copy()
    audit_df["diff_raw_pct_ta"] = 100.0 * audit_df["bs_diff_raw_vnd"] / audit_df["total_assets"]
    audit_df["treatment"] = np.where(
        audit_df["equity_reconciled_flag"],
        "Reconciled in clean layer (Circular 200 minority_interests added to total_equity; raw CSV untouched)",
        "Flagged source discrepancy (0.41% of TA; raw vendor values preserved unmodified)",
    )
    audit_df = audit_df.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)
    audit_df.to_csv(DIAG_DIR / "annual_balance_sheet_audit.csv", index=False, encoding="utf-8-sig")

    n_bal_raw = int((df["bs_diff_raw_vnd"].fillna(0).abs() <= 1.0e6).sum())
    n_bal_clean = int((df["bs_diff_clean_vnd"].fillna(0).abs() <= 1.0e6).sum())
    print(
        f"[Step A - Annual Clean] {len(df):,} rows, {df['ticker'].nunique()} tickers | "
        f"BS balanced raw={n_bal_raw}/{len(df)} ({100*n_bal_raw/len(df):.2f}%), "
        f"clean={n_bal_clean}/{len(df)} ({100*n_bal_clean/len(df):.2f}%; 5 Circular-200 reconciled, 1 flagged: C47 2020)"
    )

    # Strict conservative Arm A availability: period_end + 90 calendar days (Circular 96/2020)
    # mapped strictly to NEXT HOSE trading session (> raw_available_date)
    df["raw_available_date"] = df["period_end"] + pd.Timedelta(days=90)
    cal = np.sort(pd.to_datetime(vni_dates).to_numpy(dtype="datetime64[ns]"))
    idx = np.searchsorted(cal, df["raw_available_date"].values.astype("datetime64[ns]"), side="right")
    eff = np.full(len(df), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid_idx = idx < len(cal)
    eff[valid_idx] = cal[idx[valid_idx]]
    df["effective_available_date"] = pd.to_datetime(eff)

    # Assert strict next trading day for all available years within calendar (2015-2025 -> avail 2016-2026)
    valid_eff = df["effective_available_date"].notna()
    assert (df.loc[valid_eff, "effective_available_date"] > df.loc[valid_eff, "raw_available_date"]).all()

    # Sort and compute 14 annual VAS accounting ratios (consecutive years only for YoY growth)
    df = df.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)
    g = df.groupby("ticker", sort=False)
    prev_yr = g["fiscal_year"].shift(1)
    consec = (df["fiscal_year"] - prev_yr) == 1
    prev_ta = g["total_assets"].shift(1).where(consec)
    prev_rev = g["net_revenue"].shift(1).where(consec)
    prev_npat = g["npat"].shift(1).where(consec)

    df["roe_ann"] = _safe_div(df["parent_npat"], df["total_equity"], require_pos_den=True)
    df["roa_ann"] = _safe_div(df["npat"], df["total_assets"], require_pos_den=True)
    df["gp_assets_ann"] = _safe_div(df["gross_profit"], df["total_assets"], require_pos_den=True)
    df["gross_margin_ann"] = _safe_div(df["gross_profit"], df["net_revenue"], require_pos_den=True)
    df["op_margin_ann"] = _safe_div(df["ebit"], df["net_revenue"], require_pos_den=True)
    df["net_margin_ann"] = _safe_div(df["npat"], df["net_revenue"], require_pos_den=True)
    df["cfo_assets_ann"] = _safe_div(df["cfo"], df["total_assets"], require_pos_den=True)
    df["accruals_ann"] = _safe_div(df["npat"] - df["cfo"], df["total_assets"], require_pos_den=True)
    df["debt_to_equity_ann"] = _safe_div(df["total_liab"], df["total_equity"], require_pos_den=True)
    df["debt_to_assets_ann"] = _safe_div(df["total_liab"], df["total_assets"], require_pos_den=True)
    df["current_ratio_ann"] = _safe_div(df["current_assets"], df["current_liab"], require_pos_den=True)
    df["asset_growth_ann"] = _safe_div(df["total_assets"] - prev_ta, prev_ta, require_pos_den=True)
    df["rev_growth_ann"] = _safe_div(df["net_revenue"] - prev_rev, prev_rev, require_pos_den=True)
    df["npat_change_assets_ann"] = _safe_div(df["npat"] - prev_npat, prev_ta, require_pos_den=True)

    out_path = CLEAN_DIR / "hose_annual_financials.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[Step A] Saved {out_path.name}")
    return df


# ---------------------------------------------------------------------------
# STEP B: POINT-IN-TIME BACKWARD MERGE ONTO NON-FINANCIAL MONTHLY PANEL
# ---------------------------------------------------------------------------
def build_arm_a_panel(
    hose_nf: pd.DataFrame, vni_df: pd.DataFrame, pb_df: pd.DataFrame, ann_df: pd.DataFrame
) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        panel = proto.build_monthly_market_panel(hose_nf, vni_df, pb_df)

    ann_valid = ann_df[ann_df["effective_available_date"].notna()].copy()
    keep_cols = [
        "ticker",
        "fiscal_year",
        "period",
        "period_end",
        "raw_available_date",
        "effective_available_date",
        "equity_reconciled_flag",
        "source_bs_discrepancy_flag",
    ] + ANNUAL_FEATURE_COLS
    ann_sub = ann_valid[keep_cols].rename(
        columns={
            "fiscal_year": "ann_fiscal_year",
            "period": "ann_period",
            "period_end": "ann_period_end",
            "raw_available_date": "ann_raw_available_date",
            "effective_available_date": "ann_effective_available_date",
        }
    )

    panel = panel.sort_values(["formation_date", "ticker"]).reset_index(drop=True)
    ann_sub = ann_sub.sort_values(["ann_effective_available_date", "ticker"]).reset_index(drop=True)

    merged = pd.merge_asof(
        panel,
        ann_sub,
        left_on="formation_date",
        right_on="ann_effective_available_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=540),
    )

    # STRICT ANTI-LOOK-AHEAD INVARIANTS
    matched = merged[merged["ann_effective_available_date"].notna()]
    assert (matched["ann_effective_available_date"] <= matched["formation_date"]).all(), (
        "Look-ahead violation: ann_effective_available_date > formation_date!"
    )
    assert (matched["ann_effective_available_date"] > matched["ann_period_end"] + pd.Timedelta(days=90)).all(), (
        "Statutory lag violation: ann_effective_available_date <= period_end + 90d!"
    )

    merged["annual_report_age_days"] = (merged["formation_date"] - merged["ann_period_end"]).dt.days
    merged = merged.sort_values(["formation_date", "ticker"]).reset_index(drop=True)

    out_path = CLEAN_DIR / "panel_arm_a_nonfin.parquet"
    merged.to_parquet(out_path, index=False)

    cov_17_25 = 100.0 * merged.loc[merged["formation_date"] >= "2017-01-01", "roe_ann"].notna().mean()
    cov_oos = 100.0 * merged.loc[merged["formation_date"] >= "2020-01-01", "roe_ann"].notna().mean()
    print(
        f"[Step B - Arm A Panel] {len(merged):,} stock-months | Annual BCTC coverage: "
        f"2017-2025={cov_17_25:.2f}%, OOS 2020-2025={cov_oos:.2f}% -> {out_path.name}"
    )
    return merged


# ---------------------------------------------------------------------------
# STEP C: EXPANDING WALK-FORWARD ARM A (72 OOS MONTHS) & PAIRED ARM A - ARM 0
# ---------------------------------------------------------------------------
def run_walkforward_arm_a(panel_a: pd.DataFrame, ff4_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    std_panel = proto.cross_sectional_standardize(panel_a, FEATURE_COLS_ARM_A)

    # Non-ML Transparent Scoring Rule (Arm A: 5 prespecified pillars across 13 signals)
    std_panel["score_nonml"] = (
        std_panel["ret_12m_skip1m"]
        - std_panel["ret_1m"]
        + std_panel["log_adtv_60d"]
        - std_panel["vol_60d"]
        - std_panel["pb"]
        + std_panel["roe_ann"]
        + std_panel["gp_assets_ann"]
        + std_panel["cfo_assets_ann"]
        - std_panel["accruals_ann"]
        + std_panel["rev_growth_ann"]
        + std_panel["npat_change_assets_ann"]
        - std_panel["debt_to_assets_ann"]
        - std_panel["asset_growth_ann"]
    ) / 13.0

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
            sc = proto._eval_cv_rank_ic(clf, train_df, FEATURE_COLS_ARM_A)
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
        en_final.fit(train_df[FEATURE_COLS_ARM_A].values, train_df["y_above_med"].values)
        en_converged = bool(np.all(en_final.n_iter_ < 2000))
        test_df["score_elasticnet"] = en_final.predict_proba(test_df[FEATURE_COLS_ARM_A].values)[:, 1]

        best_gb_score, best_gb_params = -999.0, (2, 0.03, 10.0)
        for d_val, lr_val, l2_val in gb_grid:
            clf = HistGradientBoostingClassifier(
                max_depth=d_val,
                learning_rate=lr_val,
                l2_regularization=l2_val,
                max_iter=150,
                random_state=42,
            )
            sc = proto._eval_cv_rank_ic(clf, train_df, FEATURE_COLS_ARM_A)
            if pd.notna(sc) and sc > best_gb_score:
                best_gb_score, best_gb_params = sc, (d_val, lr_val, l2_val)

        gb_final = HistGradientBoostingClassifier(
            max_depth=best_gb_params[0],
            learning_rate=best_gb_params[1],
            l2_regularization=best_gb_params[2],
            max_iter=150,
            random_state=42,
        )
        gb_final.fit(train_df[FEATURE_COLS_ARM_A].values, train_df["y_above_med"].values)
        test_df["score_histgbdt"] = gb_final.predict_proba(test_df[FEATURE_COLS_ARM_A].values)[:, 1]

        fold_audit_rows.append(
            {
                "oos_year": yr,
                "train_rows": len(train_df),
                "train_months": int(train_df["formation_date"].nunique()),
                "train_max_return_end_date": str(train_df["return_end_date"].max().date()),
                "test_first_formation_date": str(first_test_date.date()),
                "test_months": int(test_df["formation_date"].nunique()),
                "n_features": len(FEATURE_COLS_ARM_A),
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
    fold_audit_df = pd.DataFrame(fold_audit_rows)
    fold_audit_df.to_csv(TABLE_DIR / "arm_a_fold_audit.csv", index=False)

    full_rows = []
    regime_rows = []
    paired_rows = []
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
        port_a = proto.compute_top_quintile_portfolio(oos_df, col)
        port_a.to_csv(TABLE_DIR / f"arm_a_monthly_{col}.csv", index=False)
        full_rows.append(prep.summarize_nonfin_portfolio(port_a, ff4_df, "Full OOS (2020-2025)", method_name))

        for r_label, y0, y1 in regimes:
            sub = port_a[(port_a["formation_date"].dt.year >= y0) & (port_a["formation_date"].dt.year <= y1)]
            regime_rows.append(prep.summarize_nonfin_portfolio(sub, ff4_df, r_label, method_name))

        # Paired Arm A - Arm 0 comparison on identical 72 OOS months
        port_0 = pd.read_csv(TABLE_DIR / f"nonfin_arm0_monthly_{col}.csv")
        port_0["formation_date"] = pd.to_datetime(port_0["formation_date"])
        m = port_a.merge(port_0, on="formation_date", suffixes=("_armA", "_arm0"))
        assert len(m) == 72, f"Paired Arm A vs Arm 0 merge mismatch: {len(m)}"

        d_ic = proto.hac_mean_stats(m["rank_ic_armA"] - m["rank_ic_arm0"])
        d_to = proto.hac_mean_stats(m["turnover_one_way_armA"] - m["turnover_one_way_arm0"])
        d_gr = proto.hac_mean_stats(m["gross_ret_armA"] - m["gross_ret_arm0"])
        d_n30 = proto.hac_mean_stats(m["net_ret_30bps_armA"] - m["net_ret_30bps_arm0"])

        paired_rows.append(
            {
                "method": method_name,
                "months": len(m),
                "delta_rank_ic": d_ic["mean"],
                "delta_rank_ic_t_hac": d_ic["t_hac"],
                "delta_rank_ic_p_hac": d_ic["p_hac"],
                "delta_turnover_1way": d_to["mean"],
                "delta_gross_ret_ann": d_gr["mean"] * 12.0,
                "delta_gross_t_hac": d_gr["t_hac"],
                "delta_net_30bps_ann": d_n30["mean"] * 12.0,
                "delta_net_30bps_t_hac": d_n30["t_hac"],
                "delta_net_30bps_p_hac": d_n30["p_hac"],
                "delta_net_30bps_ci_lo_ann": d_n30["ci_lo"] * 12.0,
                "delta_net_30bps_ci_hi_ann": d_n30["ci_hi"] * 12.0,
            }
        )

    full_df = pd.DataFrame(full_rows)
    regime_df = pd.DataFrame(regime_rows)
    paired_df = pd.DataFrame(paired_rows)

    full_df.to_csv(TABLE_DIR / "table_arm_a_nonfin_full.csv", index=False)
    regime_df.to_csv(TABLE_DIR / "table_arm_a_nonfin_by_regime.csv", index=False)
    paired_df.to_csv(TABLE_DIR / "table_arm_a_vs_arm0_paired.csv", index=False)
    print("[Step C - Arm A] Saved table_arm_a_nonfin_full.csv, table_arm_a_nonfin_by_regime.csv, table_arm_a_vs_arm0_paired.csv")
    return full_df, regime_df, paired_df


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
    pb_df = pd.read_parquet(CLEAN_DIR / "hose_daily_pb.parquet")
    ff4_df = pd.read_parquet(CLEAN_DIR / "vn_ff4_monthly.parquet")

    vni_dates = vni_df.loc[vni_df["index_code"] == "VNINDEX", "trade_date"].dropna().unique()

    ann_df = ingest_clean_annual_financials(vni_dates)
    panel_a = build_arm_a_panel(hose_nf, vni_df, pb_df, ann_df)
    full_df, _regime_df, paired_df = run_walkforward_arm_a(panel_a, ff4_df)

    print("\n=== ARM A (MARKET + AUDITED ANNUAL BCTC, FULL OOS 2020-2025) ===")
    cols_show = [
        "method", "mean_rank_ic", "rank_ic_t_hac", "mean_turnover_1way",
        "gross_ret_ann", "net_ret_30bps_ann", "excess_sharpe_30bps",
        "capm_alpha_30bps_ann", "capm_alpha_30bps_t_hac",
        "ff4_alpha_30bps_ann", "ff4_alpha_30bps_t_hac",
        "breakeven_tc_vs_vni_bps", "breakeven_tc_ff4_alpha_bps",
    ]
    print(full_df[cols_show].to_string(index=False))

    print("\n=== PAIRED DELTA: ARM A (ANNUAL) MINUS ARM 0 (MARKET + P/B) ===")
    print(paired_df.to_string(index=False))


if __name__ == "__main__":
    main()
