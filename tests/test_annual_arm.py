"""Automated verification suite for Stage 2 Arm A (Audited Annual BCTC):
  - Raw `02_fin_annual_fiinx.csv` immutability
  - Clean `hose_annual_financials.parquet` Circular-200 balance-sheet reconciliation
  - Strict anti-look-ahead invariants on `panel_arm_a_nonfin.parquet`
  - Walk-forward fold audit, Elastic Net convergence, and 72m OOS accounting identity
"""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


class TestAnnualBaseline(unittest.TestCase):
    def test_01_raw_annual_csv_immutable_and_complete(self):
        raw = pd.read_csv(ROOT / "data/raw_financials/02_fin_annual_fiinx.csv")
        self.assertEqual(len(raw), 3779)
        self.assertEqual(raw["ticker"].nunique(), 357)
        diff = (raw["total_assets"] - raw["total_liab"] - raw["total_equity"]).abs()
        self.assertEqual(int((diff > 1e6).sum()), 6, "Raw CSV must remain untouched with exact 6 vendor discrepancies")

    def test_02_clean_annual_circular_200_reconciliation(self):
        clean = pd.read_parquet(ROOT / "data/clean/hose_annual_financials.parquet")
        self.assertEqual(len(clean), 3779)
        self.assertEqual(int(clean["equity_reconciled_flag"].sum()), 5)
        self.assertEqual(int(clean["source_bs_discrepancy_flag"].sum()), 1)

        flagged = clean[clean["source_bs_discrepancy_flag"]]
        self.assertEqual(flagged.iloc[0]["ticker"], "C47")
        self.assertEqual(int(flagged.iloc[0]["fiscal_year"]), 2020)

        diff_clean = (clean["total_assets"] - clean["total_liab"] - clean["total_equity"]).fillna(0).abs()
        self.assertEqual(int((diff_clean <= 1e6).sum()), 3778, "Expected 3,778/3,779 balanced rows in clean layer")

    def test_03_panel_arm_a_zero_lookahead_and_coverage(self):
        panel = pd.read_parquet(ROOT / "data/clean/panel_arm_a_nonfin.parquet")
        matched = panel[panel["ann_effective_available_date"].notna()]
        self.assertGreater(len(matched), 15_000)
        self.assertTrue((matched["ann_effective_available_date"] <= matched["formation_date"]).all())
        self.assertTrue((matched["ann_effective_available_date"] > matched["ann_period_end"] + pd.Timedelta(days=90)).all())

        oos = panel[panel["formation_date"] >= "2020-01-01"]
        cov = float(oos["roe_ann"].notna().mean())
        self.assertGreater(cov, 0.95, f"Expected >95% OOS annual accounting coverage, got {100*cov:.2f}%")

    def test_04_arm_a_walkforward_and_accounting_invariants(self):
        audit = pd.read_csv(ROOT / "outputs/tables/arm_a_fold_audit.csv")
        self.assertEqual(len(audit), 6)
        for _, r in audit.iterrows():
            self.assertLessEqual(pd.Timestamp(r["train_max_return_end_date"]), pd.Timestamp(r["test_first_formation_date"]))
            self.assertTrue(bool(r["en_converged"]), f"Elastic Net did not converge in OOS year {r['oos_year']}")

        for col in ("score_nonml", "score_elasticnet", "score_histgbdt"):
            p = pd.read_csv(ROOT / f"outputs/tables/arm_a_monthly_{col}.csv")
            self.assertEqual(len(p), 72)
            self.assertTrue(((p["turnover_one_way"] >= 0.0) & (p["turnover_one_way"] <= 1.0)).all())
            for bps in (15, 30, 50):
                expected_net = p["gross_ret"] - (2.0 * bps / 10000.0) * p["turnover_one_way"]
                self.assertLess(np.max(np.abs(p[f"net_ret_{bps}bps"] - expected_net)), 1e-10)

        paired = pd.read_csv(ROOT / "outputs/tables/table_arm_a_vs_arm0_paired.csv")
        self.assertEqual(len(paired), 3)
        self.assertTrue((paired["months"] == 72).all())


if __name__ == "__main__":
    unittest.main()
