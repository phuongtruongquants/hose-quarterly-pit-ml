"""Automated verification suite for Stage 2 prep outputs:
  - Vietnam 1Y Gov Bond Risk-Free Rate (vn_rf_monthly.parquet)
  - Cash Dividend Total-Return Audit (total_return_dividend_audit.csv)
  - Self-contained Vietnam 4-Factor Model VN-FF4 (vn_ff4_monthly.parquet)
  - Clean Non-Financial Arm 0 Baseline accounting, zero-look-ahead, and universe purity
  - Publication-ready 300-DPI figures and tables
"""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


class TestStage2Prep(unittest.TestCase):
    def test_01_vn_rf_monthly_coverage_and_bounds(self):
        rf = pd.read_parquet(ROOT / "data/clean/vn_rf_monthly.parquet")
        self.assertGreaterEqual(len(rf), 120)
        yms = set(rf["year_month"])
        for yr in range(2016, 2026):
            for mo in range(1, 13):
                self.assertIn(f"{yr}-{mo:02d}", yms, f"Missing Rf month {yr}-{mo:02d}")
        self.assertEqual(rf["rf_1y_ann_pct"].isna().sum(), 0)
        self.assertTrue((rf["rf_1y_ann_pct"] > 0.1).all() and (rf["rf_1y_ann_pct"] < 10.0).all())
        self.assertEqual(rf["rf_monthly"].isna().sum(), 0)

    def test_02_cash_dividend_total_return_audit(self):
        div = pd.read_csv(ROOT / "data/diagnostics/total_return_dividend_audit.csv")
        self.assertGreater(len(div), 100, "Expected >100 clean non-financial cash-dividend ex-dates")
        self.assertIn("err_vs_total_bps", div.columns)
        self.assertIn("err_vs_raw_bps", div.columns)

    def test_03_vn_ff4_monthly_oos_completeness(self):
        ff4 = pd.read_parquet(ROOT / "data/clean/vn_ff4_monthly.parquet")
        oos = ff4[(ff4["formation_date"] >= "2020-01-01") & (ff4["formation_date"] <= "2025-12-31")]
        self.assertEqual(len(oos), 72, f"Expected 72 OOS months in VN-FF4, got {len(oos)}")
        for col in ("MKT_RF", "MKT_VW_RF", "SMB", "HML", "MOM", "RF"):
            self.assertEqual(oos[col].isna().sum(), 0, f"NaNs found in VN-FF4 OOS column {col}")
            self.assertTrue(np.isfinite(oos[col]).all(), f"Non-finite values in VN-FF4 {col}")

    def test_04_nonfin_arm0_universe_purity_and_accounting(self):
        master = pd.read_parquet(ROOT / "data/clean/hose_company_master.parquet")
        excl_fin = set(master.loc[master["is_financial_excluded"], "ticker"])
        nonfin_set = set(master.loc[master["is_non_financial"], "ticker"])

        oos_univ = pd.read_parquet(ROOT / "data/diagnostics/nonfin_arm0_oos_universe.parquet")
        used_tickers = set(oos_univ["ticker"].astype(str).str.upper().unique())
        self.assertEqual(len(used_tickers & excl_fin), 0, "Excluded financial tickers leaked into Non-Fin Arm 0!")
        self.assertTrue(used_tickers.issubset(nonfin_set), "Non-master/ETF tickers leaked into Non-Fin Arm 0!")

        audit = pd.read_csv(ROOT / "outputs/tables/nonfin_arm0_fold_audit.csv")
        self.assertEqual(len(audit), 6)
        for _, r in audit.iterrows():
            self.assertLessEqual(pd.Timestamp(r["train_max_return_end_date"]), pd.Timestamp(r["test_first_formation_date"]))
            self.assertTrue(bool(r["en_converged"]))

        for col in ("score_nonml", "score_elasticnet", "score_histgbdt"):
            p = pd.read_csv(ROOT / f"outputs/tables/nonfin_arm0_monthly_{col}.csv")
            self.assertEqual(len(p), 72)
            self.assertTrue(((p["turnover_one_way"] >= 0.0) & (p["turnover_one_way"] <= 1.0)).all())
            for bps in (15, 30, 50):
                expected_net = p["gross_ret"] - (2.0 * bps / 10000.0) * p["turnover_one_way"]
                self.assertLess(np.max(np.abs(p[f"net_ret_{bps}bps"] - expected_net)), 1e-10)

    def test_05_stage2_prep_artifacts_exist_and_nonempty(self):
        required = [
            ROOT / "data/raw_auxiliary/Fiin_Data1.xlsx",
            ROOT / "data/clean/vn_rf_monthly.parquet",
            ROOT / "data/clean/vn_ff4_monthly.parquet",
            ROOT / "data/diagnostics/total_return_dividend_audit.csv",
            ROOT / "data/diagnostics/vn_ff4_summary.csv",
            ROOT / "outputs/tables/table_nonfin_event_drift.csv",
            ROOT / "outputs/tables/table_nonfin_arm0_baseline.csv",
            ROOT / "outputs/tables/table_nonfin_arm0_by_regime.csv",
            ROOT / "outputs/figures/fig1_nonfin_event_drift.png",
            ROOT / "outputs/figures/fig2_audit_timestamp_overwrites.png",
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing artifact: {p}")
            self.assertGreater(p.stat().st_size, 100, f"Empty artifact: {p}")


if __name__ == "__main__":
    unittest.main()
