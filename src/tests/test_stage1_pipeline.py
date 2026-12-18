"""Automated verification suite for Stage 1 pipeline, anti-look-ahead invariants, and artifacts."""

import sys
import unittest
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import importlib.util

def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


contract = _load_mod("fin_contract", "src/03_financial_schema_contract.py")
proto = _load_mod("proto_mod", "src/02_event_drift_and_prototype.py")


class TestStage1Pipeline(unittest.TestCase):
    def test_01_clean_parquets_uniqueness_and_bounds(self):
        hose = pd.read_parquet(ROOT / "data/clean/hose_daily_market.parquet")
        vni = pd.read_parquet(ROOT / "data/clean/vn_indices_daily.parquet")
        pb = pd.read_parquet(ROOT / "data/clean/hose_daily_pb.parquet")
        bb = pd.read_parquet(ROOT / "data/clean/bloomberg_events_clean.parquet")

        self.assertGreater(len(hose), 500_000)
        self.assertEqual(hose.duplicated(subset=["ticker", "trade_date"]).sum(), 0)
        self.assertLessEqual(hose["trade_date"].min(), pd.Timestamp("2016-01-10"))
        self.assertGreaterEqual(hose["trade_date"].max(), pd.Timestamp("2026-09-01"))

        self.assertEqual(vni.duplicated(subset=["index_code", "trade_date"]).sum(), 0)
        self.assertIn("VNINDEX", set(vni["index_code"].unique()))

        self.assertEqual(pb.duplicated(subset=["ticker", "trade_date"]).sum(), 0)
        self.assertGreater(pb["ticker"].nunique(), 350)

        self.assertEqual(bb.duplicated(subset=["ticker", "period_clean", "event_date"]).sum(), 0)
        self.assertTrue((bb["date_type"] == "C").all())
        self.assertTrue((bb["event_type"] == "ER").all())
        self.assertGreater(len(bb), 14_000)

    def test_02_bloomberg_strict_next_trading_day_invariant(self):
        bb = pd.read_parquet(ROOT / "data/clean/bloomberg_events_clean.parquet")
        valid = bb.dropna(subset=["effective_trade_date"])
        self.assertGreater(len(valid), 10_000)
        self.assertTrue(
            (valid["effective_trade_date"] > valid["event_date"]).all(),
            "Found Bloomberg event with effective_trade_date <= event_date!",
        )

    def test_03_walkforward_fold_zero_lookahead(self):
        audit = pd.read_csv(ROOT / "outputs/tables/arm0_fold_audit.csv")
        self.assertEqual(len(audit), 6, "Expected 6 OOS years (2020-2025)")
        for _, r in audit.iterrows():
            tr_max = pd.Timestamp(r["train_max_return_end_date"])
            te_min = pd.Timestamp(r["test_first_formation_date"])
            self.assertLessEqual(
                tr_max,
                te_min,
                f"Look-ahead leak in OOS year {r['oos_year']}: train_max={tr_max} > test_min={te_min}",
            )
            self.assertTrue(bool(r["en_converged"]), f"Elastic Net did not converge in OOS year {r['oos_year']}")

    def test_04_portfolio_accounting_invariants(self):
        for col in ["score_nonml", "score_elasticnet", "score_histgbdt"]:
            p = pd.read_csv(ROOT / f"outputs/tables/arm0_monthly_{col}.csv")
            self.assertEqual(len(p), 72, f"Expected 72 OOS months for {col}, got {len(p)}")
            self.assertTrue(((p["turnover_one_way"] >= 0.0) & (p["turnover_one_way"] <= 1.0)).all())
            for bps in (15, 30, 50):
                expected_net = p["gross_ret"] - (2.0 * bps / 10000.0) * p["turnover_one_way"]
                diff = np.max(np.abs(p[f"net_ret_{bps}bps"] - expected_net))
                self.assertLess(diff, 1e-10, f"Net return identity mismatch for {col} @ {bps}bps")

    def test_05_stage2_financial_contract_asm_q2_2019_fixture(self):
        # Synthetic ASM Q2/2019 fixture reproducing Vietcap unit mix + 03/09/2019 restated overwrite
        fin_raw = pd.DataFrame(
            [
                {
                    "ticker": "ASM",
                    "fiscal_year": 2019,
                    "period": "Q2",
                    "period_end": "2019-06-30",
                    "scope": "consolidated",
                    "audit_status": "unknown",
                    "public_date": "2019-09-03",
                    "source_vendor": "vietcap",
                    "net_revenue": 3636390739759.0,  # VND
                    "total_assets": 11500.0,         # billion VND (needs * 1e9)
                    "total_equity": 5200.0,          # billion VND
                },
                {
                    "ticker": "ASM",
                    "fiscal_year": 2019,
                    "period": "FY_AUD",
                    "period_end": "2019-12-31",
                    "scope": "consolidated",
                    "audit_status": "audited",
                    "public_date": None,             # should fallback to +90d statutory lag
                    "source_vendor": "vietcap",
                    "net_revenue": 14000000000000.0,
                    "total_assets": 12000.0,
                    "total_equity": 5500.0,
                },
            ]
        )
        norm = contract.normalize_vietcap_units(fin_raw, bs_cf_in_billions=True, is_in_billions=False)
        self.assertAlmostEqual(norm.loc[0, "total_assets"], 11500.0e9)
        self.assertAlmostEqual(norm.loc[0, "net_revenue"], 3636390739759.0)

        bb_fix = pd.DataFrame(
            [
                {"ticker": "ASM", "fiscal_year": 2019, "period_code": "Q2", "event_date": pd.Timestamp("2019-07-31")},
                {"ticker": "ASM", "fiscal_year": 2019, "period_code": "Y_PRELIM_Q4", "event_date": pd.Timestamp("2020-01-30")},
            ]
        )
        cal = pd.bdate_range("2019-07-01", "2020-05-01")
        avail = contract.compute_conservative_availability(norm, bb_fix, cal)

        # Q2 must use max(2019-07-31, 2019-09-03) = 2019-09-03 -> next trading day 2019-09-04
        self.assertEqual(avail.loc[0, "raw_available_date"], pd.Timestamp("2019-09-03"))
        self.assertGreater(avail.loc[0, "effective_available_date"], pd.Timestamp("2019-09-03"))
        self.assertTrue(bool(avail.loc[0, "probable_overwrite_flag"]))

        # FY_AUD must NOT use Bloomberg January Y_PRELIM_Q4 (2020-01-30); must fallback to 2019-12-31 + 90d = 2020-03-30
        self.assertEqual(avail.loc[1, "raw_available_date"], pd.Timestamp("2020-03-30"))
        self.assertGreater(avail.loc[1, "effective_available_date"], pd.Timestamp("2020-03-30"))

    def test_06_literature_matrix_integrity(self):
        wb = openpyxl.load_workbook(ROOT / "Literature Review Matrix.xlsx", data_only=True)
        ws = wb.active
        headers = [ws.cell(row=3, column=c).value for c in range(1, 13)]
        self.assertEqual(len([h for h in headers if h]), 12)
        rows = list(ws.iter_rows(min_row=4, values_only=True))
        non_empty = [r for r in rows if r[0] is not None]
        self.assertEqual(len(non_empty), 34)
        for r in non_empty:
            self.assertEqual(r[4], "Verify on Google Scholar", "Citation counts must not be fabricated")
            self.assertTrue(
                ("DOI:" in str(r[11])) or ("JSTOR:" in str(r[11])),
                f"Missing verified DOI/JSTOR in row for {r[0]}",
            )
        wb.close()

    def test_07_required_outputs_exist_and_nonempty(self):
        required = [
            ROOT / "data/diagnostics/stage1_coverage_report.csv",
            ROOT / "data/diagnostics/stage1_audit_summary.md",
            ROOT / "outputs/tables/table_preview_event_drift.csv",
            ROOT / "outputs/figures/fig_preview_event_drift.png",
            ROOT / "outputs/tables/table_preview_arm0_prototype.csv",
            ROOT / "outputs/tables/table_preview_arm0_by_regime.csv",
            ROOT / "outputs/audit/stratified_filing_audit_sheet.csv",
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing output artifact: {p}")
            self.assertGreater(p.stat().st_size, 100, f"Empty output artifact: {p}")

    def test_08_hose_company_master_and_nonfin_audit(self):
        master = pd.read_parquet(ROOT / "data/clean/hose_company_master.parquet")
        self.assertEqual(len(master), 413)
        self.assertEqual(master["ticker"].nunique(), 413)
        self.assertEqual(int(master["is_financial_excluded"].sum()), 49)
        self.assertEqual(int(master["is_non_financial"].sum()), 364)

        m_idx = master.set_index("ticker")
        for re_t in ("VIC", "VHM"):
            self.assertTrue(bool(m_idx.loc[re_t, "is_non_financial"]), f"{re_t} must be kept as non-financial")
            self.assertEqual(m_idx.loc[re_t, "sector_group"], "Bất động sản")
        for fin_t in ("VCB", "SSI", "BVH"):
            self.assertTrue(bool(m_idx.loc[fin_t, "is_financial_excluded"]), f"{fin_t} must be excluded as financial")

        audit = pd.read_csv(ROOT / "outputs/audit/stratified_filing_audit_sheet.csv")
        self.assertEqual(len(audit), 48)
        excl_set = set(master.loc[master["is_financial_excluded"], "ticker"])
        audit_set = set(audit["ticker"].astype(str).str.strip().str.upper())
        self.assertEqual(len(audit_set & excl_set), 0, f"Excluded financials leaked into audit sheet: {audit_set & excl_set}")
        for col in ("vendor_public_date", "vendor_net_revenue_vnd", "vendor_npat_vnd", "date_gap_days"):
            self.assertEqual(audit[col].isna().sum(), 0, f"Missing populated vendor audit values in {col}")
        self.assertTrue(pd.to_numeric(audit["date_gap_days"], errors="coerce").notna().all())


if __name__ == "__main__":
    unittest.main()
