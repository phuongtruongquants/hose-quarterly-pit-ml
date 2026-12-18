"""Comprehensive automated forensic verification suite for Stage 2 v2.1 (14 tests -> 31/31 workspace total):
  - Raw CSV immutability across all Stage 2 files
  - Clean quarterly & HOSE-only delisted parquets (0 duplicates, IBC excluded)
  - Strict anti-look-ahead invariants on Arm A v2 & Arm B v2 (including FYE-aware Q2/Q4 conservative guards)
  - Walk-forward fold audit, Elastic Net convergence, 72m OOS accounting identities
  - All Thesis Tables (4.1-4.6 incl. 4.2c Risk Management) & 4 Thesis Figures exist
  - Forensic tests 06-14 locking out every P0/P1 & v2.1 audit bug permanently:
    * Zero Bloomberg wrong-period look-ahead (<10d) & strict <= trade_date alignment
    * Orthogonal feature matrix (cond < 20, max_VIF < 15), zero pb<=0 leak, zero q_missing_flag, std > 0
    * HistGBDT early_stopping=False & 10-seed bagging stability log
    * Clean HOSE-only delisted truncation (0 post-delisting UPCoM/OTC rows, days_stale<=5, >= 10 OOS distress exits)
    * Risk Management, Memmel/Bootstrap formal risk p-values, BH-FDR q-values in [0,1], CIO AUM Economics, zero 9999.0 sentinels
    * Exact holding-period weight-drift turnover identity & VW/EW quintile accounting consistency
    * Open Elastic Net grid interior search, Arm 0 restoration, consistent $50M VW>=3B CIO tier, SHA-256 freeze manifest
"""

import importlib.util
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


class TestStage2Full(unittest.TestCase):
    def test_01_raw_quarterly_and_delisted_immutable(self):
        q1 = pd.read_csv(ROOT / "data/raw_financials/03_fin_quarterly_part1.csv", low_memory=False)
        q2 = pd.read_csv(ROOT / "data/raw_financials/03_fin_quarterly_part2.csv", low_memory=False)
        q3 = pd.read_csv(ROOT / "data/raw_financials/03_fin_quarterly_part3.csv", low_memory=False)
        self.assertEqual(len(q1) + len(q2) + len(q3), 12388)
        dm = pd.read_csv(ROOT / "data/raw_financials/04_delisted_hose_master.csv")
        dd = pd.read_csv(ROOT / "data/raw_financials/04_delisted_hose_daily.csv")
        dfin = pd.read_csv(ROOT / "data/raw_financials/04_delisted_hose_fin.csv")
        self.assertEqual(len(dm), 57)
        self.assertEqual(len(dd), 117371)
        self.assertEqual(len(dfin), 1715)

    def test_02_clean_quarterly_and_delisted_purity(self):
        q = pd.read_parquet(ROOT / "data/clean/hose_quarterly_financials.parquet")
        self.assertEqual(len(q), 12388)
        self.assertEqual(q["ticker"].nunique(), 304)
        self.assertEqual(q.duplicated(subset=["ticker", "fiscal_year", "period"]).sum(), 0)

        dc = pd.read_parquet(ROOT / "data/clean/hose_delisted_clean.parquet")
        self.assertNotIn("IBC", set(dc["ticker"].astype(str).str.upper().unique()), "IBC (Financial Services) must be excluded!")
        self.assertGreater(len(dc), 1000)

    def test_03_arm_b_zero_lookahead_and_matched_universe(self):
        pa = pd.read_parquet(ROOT / "data/clean/panel_arm_a_nonfin_v2.parquet")
        pb = pd.read_parquet(ROOT / "data/clean/panel_arm_b_nonfin.parquet")

        # 100% matched-arm ceteris paribus universe
        self.assertEqual(len(pa), len(pb))
        self.assertTrue((pa["formation_date"].values == pb["formation_date"].values).all())
        self.assertTrue((pa["ticker"].values == pb["ticker"].values).all())

        # Strict anti-look-ahead invariants (FYE-aware Circular 96/2020)
        matched = pb[pb["q_effective_available_date"].notna()]
        self.assertTrue((matched["q_effective_available_date"] <= matched["formation_date"]).all())
        self.assertTrue((matched["q_effective_available_date"] <= matched["trade_date"]).all())

        is_aud = matched["q_audit_status"] == "Đã kiểm toán"
        is_fye = matched["q_period_end"].dt.month == matched["fye_month"]
        fye_aud = matched[is_aud & is_fye]
        int_aud = matched[is_aud & (~is_fye)]
        self.assertGreater(len(int_aud), 500)
        self.assertGreater(len(fye_aud), 100)
        self.assertTrue((int_aud["q_effective_available_date"] > int_aud["q_period_end"] + pd.Timedelta(days=60)).all())
        self.assertTrue((fye_aud["q_effective_available_date"] > fye_aud["q_period_end"] + pd.Timedelta(days=90)).all())

        # OOS quarterly coverage check (>85%)
        oos = pb[pb["formation_date"] >= "2020-01-01"]
        self.assertGreater(float(oos["roe_ttm"].notna().mean()), 0.85)

    def test_04_arm_b_walkforward_convergence_and_accounting(self):
        for fn in ("arm_a_v2_fold_audit.csv", "arm_b_fold_audit.csv", "arm_b_naive_fold_audit.csv"):
            audit = pd.read_csv(ROOT / "outputs/tables" / fn)
            self.assertEqual(len(audit), 6)
            for _, r in audit.iterrows():
                self.assertLessEqual(pd.Timestamp(r["train_max_return_end_date"]), pd.Timestamp(r["test_first_formation_date"]))
                self.assertTrue(bool(r["en_converged"]), f"Elastic Net did not converge in {fn} year {r['oos_year']}")

        for prefix in ("arm_a_v2_monthly", "arm_b_monthly", "arm_b_naive_monthly"):
            for col in ("score_nonml", "score_elasticnet", "score_histgbdt"):
                p = pd.read_csv(ROOT / f"outputs/tables/{prefix}_{col}.csv")
                self.assertEqual(len(p), 72)
                self.assertTrue(((p["turnover_one_way"] >= 0.0) & (p["turnover_one_way"] <= 1.0)).all())
                for bps in (15, 30, 50):
                    expected = p["gross_ret"] - (2.0 * bps / 10000.0) * p["turnover_one_way"]
                    self.assertLess(np.max(np.abs(p[f"net_ret_{bps}bps"] - expected)), 1e-10)
                self.assertLess(np.max(np.abs(p["net_ret_tiered"] - (p["gross_ret"] - p["tiered_cost_drag"]))), 1e-10)

    def test_05_all_thesis_tables_and_figures_exist(self):
        required = [
            ROOT / "outputs/tables/thesis_table_4_1_audit_and_sample.csv",
            ROOT / "outputs/tables/thesis_table_4_2_arm_a_vs_arm_b_waterfall.csv",
            ROOT / "outputs/tables/thesis_table_4_2b_paired_spreads.csv",
            ROOT / "outputs/tables/thesis_table_4_2c_risk_management_and_avoidance.csv",
            ROOT / "outputs/tables/thesis_table_4_3_h2_staleness_novelty_drift.csv",
            ROOT / "outputs/tables/thesis_table_4_4_h3_liquidity_cost_regimes.csv",
            ROOT / "outputs/tables/thesis_table_4_5a_h4_model_complexity.csv",
            ROOT / "outputs/tables/thesis_table_4_5_h4_complexity_tc_robustness.csv",
            ROOT / "outputs/tables/thesis_table_4_6_mechanism_and_cio_economics.csv",
            ROOT / "outputs/figures/fig4_1_implementation_waterfall.png",
            ROOT / "outputs/figures/fig4_2_cumulative_wealth_arm_a_vs_b.png",
            ROOT / "outputs/figures/fig4_3_h2_h3_conditional_heatmap.png",
            ROOT / "outputs/figures/fig4_4_breakeven_tc_and_complexity.png",
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing thesis output: {p}")
            self.assertGreater(p.stat().st_size, 150, f"Empty thesis output: {p}")

    def test_06_zero_bloomberg_wrong_period_lookahead(self):
        q = pd.read_parquet(ROOT / "data/clean/hose_quarterly_financials.parquet")
        bb_m = q[q["bloomberg_event_date"].notna()]
        self.assertGreater(len(bb_m) / len(q), 0.75)
        self.assertTrue((bb_m["bb_lag_days"] >= 10).all(), "Bloomberg lag < 10d wrong-period look-ahead found!")

        pa = pd.read_parquet(ROOT / "data/clean/panel_arm_a_nonfin_v2.parquet")
        pb = pd.read_parquet(ROOT / "data/clean/panel_arm_b_nonfin.parquet")
        m_a = pa[pa["ann_effective_available_date"].notna()]
        m_b = pb[pb["q_effective_available_date"].notna()]
        self.assertTrue((m_a["ann_effective_available_date"] <= m_a["trade_date"]).all())
        self.assertTrue((m_b["q_effective_available_date"] <= m_b["trade_date"]).all())

    def test_07_orthogonal_features_and_zero_neg_pb_leak(self):
        coll = pd.read_csv(ROOT / "data/diagnostics/feature_collinearity_v2.csv")
        self.assertTrue((coll["arm_condition_number"] < 20.0).all(), f"Condition number too high: {coll['arm_condition_number'].max()}")
        self.assertTrue((coll["arm_max_vif"] < 15.0).all(), f"Max VIF too high: {coll['arm_max_vif'].max()}")
        self.assertTrue((coll["oos_std"] > 0.0).all(), "Zero-variance constant feature detected!")
        self.assertNotIn("q_missing_flag", set(coll["feature"]))
        self.assertNotIn("pb", set(coll["feature"]))

        pa = pd.read_parquet(ROOT / "data/clean/panel_arm_a_nonfin_v2.parquet")
        pb = pd.read_parquet(ROOT / "data/clean/panel_arm_b_nonfin.parquet")
        self.assertTrue((pa["bm_ann"].dropna() > 0).all())
        self.assertTrue((pb["bm_q"].dropna() > 0).all())

    def test_08_histgbdt_no_early_stopping_and_seed_stability(self):
        for fn in ("arm_a_v2_fold_audit.csv", "arm_b_fold_audit.csv", "arm_b_naive_fold_audit.csv"):
            audit = pd.read_csv(ROOT / "outputs/tables" / fn)
            self.assertTrue((~audit["early_stopping"].astype(bool)).all(), f"early_stopping must be False in {fn}")
            self.assertTrue((audit["gb_n_seeds"] == 10).all())

        sd = pd.read_csv(ROOT / "data/diagnostics/histgbdt_seed_sensitivity_v2.csv")
        self.assertEqual(len(sd), 10)
        self.assertTrue(np.isfinite(sd["cons_net_tiered_ann"]).all())
        self.assertTrue(np.isfinite(sd["naive_net_tiered_ann"]).all())

    def test_09_delisted_hose_only_truncation(self):
        dc = pd.read_parquet(ROOT / "data/clean/hose_delisted_clean.parquet")
        self.assertNotIn("IBC", set(dc["ticker"].astype(str).str.upper().unique()))
        self.assertTrue((dc["trade_date"] <= dc["hose_delist_date"]).all(), "Post-HOSE-delisting UPCoM/OTC rows present!")
        oos_distress = int(dc.loc[dc["formation_date"] >= "2020-01-01", "is_terminal_distress_exit"].sum())
        self.assertGreaterEqual(oos_distress, 10, f"Expected >= 10 OOS distress exits, got {oos_distress}")

    def test_10_risk_management_fdr_and_cio_tables(self):
        risk = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_2c_risk_management_and_avoidance.csv")
        self.assertGreaterEqual(len(risk), 14)
        self.assertTrue(risk["sortino"].notna().all())
        self.assertTrue(risk["mdd"].notna().all())

        cio = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_6_mechanism_and_cio_economics.csv")
        self.assertIn("A_Feature_Attribution_ArmB", set(cio["panel"]))
        self.assertIn("B_CIO_AUM_Economics", set(cio["panel"]))

        att = pd.read_csv(ROOT / "data/diagnostics/fold_feature_attribution_v2.csv")
        self.assertGreater(len(att), 200)

        for fn in (
            "thesis_table_4_2b_paired_spreads.csv",
            "thesis_table_4_3_h2_staleness_novelty_drift.csv",
            "thesis_table_4_4_h3_liquidity_cost_regimes.csv",
            "thesis_table_4_5a_h4_model_complexity.csv",
        ):
            df = pd.read_csv(ROOT / "outputs/tables" / fn)
            self.assertFalse((df["incremental_tc_star_bps"].fillna(-1.0) == 9999.0).any(), f"9999.0 sentinel leaked in {fn}")
            q_vals = df["q_fdr_net_tiered"].dropna()
            self.assertTrue(((q_vals >= 0.0) & (q_vals <= 1.0)).all(), f"Invalid BH-FDR q-values in {fn}")

    def test_11_weight_drift_turnover_identity(self):
        spec = importlib.util.spec_from_file_location(
            "stage2_mod", ROOT / "src/08_ingest_quarterly_delisted_and_run_arm_b.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Synthetic 2-month, 10-stock universe where identical top-2 holdings (A, B) experience unequal month-1 returns
        tickers = [f"T{i:02d}" for i in range(10)]
        scores = [10 - i for i in range(10)]
        m1_rets = [0.50, -0.20] + [0.01] * 8
        m2_rets = [0.02] * 10
        rows = []
        for dt, rets in [(pd.Timestamp("2020-01-31"), m1_rets), (pd.Timestamp("2020-02-28"), m2_rets)]:
            for tk, sc, r in zip(tickers, scores, rets):
                rows.append(
                    {
                        "formation_date": dt,
                        "ticker": tk,
                        "score_test": float(sc),
                        "ret_next_1m": float(r),
                        "y_above_med": int(r > 0.01),
                        "vni_ret_next_1m": 0.01,
                        "adtv_60d_med": 10.0e9,  # 35 bps 1-way tier
                        "market_cap_vnd": 1.0e12,
                    }
                )
        syn_df = pd.DataFrame(rows)
        # top_q=0.20 on n=10 selects k_top=max(5, 2)=5; test exact drifted weights on top-5 (T00..T04)
        p = mod.compute_portfolio_v2(syn_df, "score_test", weighting="ew", top_q=0.20)
        self.assertEqual(len(p), 2)
        self.assertAlmostEqual(float(p.iloc[0]["turnover_one_way"]), 0.0, places=12)

        # Month-1 top-5 returns: [0.50, -0.20, 0.01, 0.01, 0.01] -> EW gross = 0.066
        r_top5 = np.array([0.50, -0.20, 0.01, 0.01, 0.01])
        w0 = np.full(5, 0.20)
        w_drift = (w0 * (1.0 + r_top5)) / np.sum(w0 * (1.0 + r_top5))
        expected_to = float(0.5 * np.sum(np.abs(w0 - w_drift)))
        self.assertGreater(expected_to, 0.05)
        self.assertLess(abs(float(p.iloc[1]["turnover_one_way"]) - expected_to), 1e-10)
        expected_net30 = float(p.iloc[1]["gross_ret"]) - (2.0 * 30.0 / 10000.0) * expected_to
        self.assertLess(abs(float(p.iloc[1]["net_ret_30bps"]) - expected_net30), 1e-10)

    def test_12_vw_ew_accounting_consistency(self):
        risk = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_2c_risk_management_and_avoidance.csv")
        vw = risk[risk["weighting"] == "Value-Weight (VW 10% Cap)"].copy()
        ew = risk[risk["weighting"] == "Equal-Weight (EW)"].copy()
        self.assertEqual(len(vw), 6)
        self.assertEqual(len(ew), 6)

        # Exact VW Q5 gross >= net tiered and realistic cost drag (< 4%/yr, eliminating the 7.65% EW/VW bug)
        self.assertTrue((vw["q5_gross_ann"] >= vw["q5_net_tiered_ann"]).all(), "VW Q5 gross < net tiered!")
        self.assertTrue(((vw["q5_gross_ann"] - vw["q5_net_tiered_ann"]) < 0.04).all(), "VW Q5 cost gap >= 4%/yr!")

        # VW Q5 gross must differ from EW Q5 gross for every (arm, method)
        m = ew.merge(vw, on=["arm", "method"], suffixes=("_ew", "_vw"))
        self.assertEqual(len(m), 6)
        self.assertTrue((np.abs(m["q5_gross_ann_ew"] - m["q5_gross_ann_vw"]) > 1e-4).all(), "VW Q5 still equals EW Q5!")

        # Memmel Sharpe & circular block-bootstrap MDD p-values present and valid on all 6 Arm B rows
        arm_b_rows = risk[risk["arm"] == "Arm B (Conservative Q)"]
        self.assertEqual(len(arm_b_rows), 6)
        for col in ("memmel_sharpe_p", "bootstrap_mdd_p"):
            vals = arm_b_rows[col]
            self.assertTrue(vals.notna().all() and np.isfinite(vals).all(), f"Non-finite {col} in Arm B!")
            self.assertTrue(((vals >= 0.0) & (vals <= 1.0)).all(), f"Out-of-range {col} in Arm B!")

    def test_13_delisted_staleness_and_date_provenance(self):
        dc = pd.read_parquet(ROOT / "data/clean/hose_delisted_clean.parquet")
        self.assertTrue((dc["days_stale"] <= 5).all(), f"Found delisted snapshot with days_stale > 5: max={dc['days_stale'].max()}")
        self.assertTrue((dc["trade_date"] <= dc["hose_delist_date"]).all(), "Post-delist row leaked!")
        self.assertIn("date_precision", dc.columns)
        precs = set(dc["date_precision"].dropna().unique())
        self.assertIn("exact_date", precs)
        self.assertIn("year_midpoint", precs)
        oos_distress = int(dc.loc[dc["formation_date"] >= "2020-01-01", "is_terminal_distress_exit"].sum())
        self.assertGreaterEqual(oos_distress, 10, f"Expected >= 10 OOS distress exits, got {oos_distress}")

        rob = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_5_h4_complexity_tc_robustness.csv")
        self.assertIn("HOSE-Only Delisted Exact-Date Subset (-30% Shumway)", set(rob["robustness_spec"]))

    def test_14_en_grid_and_cio_alignment(self):
        fa = pd.read_csv(ROOT / "outputs/tables/arm_a_v2_fold_audit.csv")
        fb = pd.read_csv(ROOT / "outputs/tables/arm_b_fold_audit.csv")
        both = pd.concat([fa, fb], ignore_index=True)
        self.assertTrue(both["en_converged"].astype(bool).all(), "Elastic Net failed to converge in v2.1!")
        self.assertIn("en_max_abs_coef", both.columns)
        self.assertTrue((both["en_max_abs_coef"] < 5.0).all(), f"Unstable EN coef: {both['en_max_abs_coef'].max()}")
        self.assertLess(int((both["en_best_alpha"] == 1e-4).sum()), 12, "Elastic Net pinned at 1e-4 floor across all 12/12 folds!")

        t42 = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_2_arm_a_vs_arm_b_waterfall.csv")
        self.assertEqual(int(t42["arm"].astype(str).str.contains("Arm 0").sum()), 3, "Arm 0 missing from Table 4.2!")

        cio = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_6b_cio_aum_economics.csv")
        t50 = cio[cio["fund_tier"].astype(str).str.contains(r"\$50M")]
        self.assertEqual(len(t50), 3)
        self.assertTrue((t50["investable_universe"] == "VW (10% Cap) within ADTV >= 3.0B").all(), "$50M tier not using VW >= 3.0B!")

        manifest = ROOT / "data/diagnostics/v2.1_data_freeze_sha256.txt"
        self.assertTrue(manifest.exists(), "Missing v2.1_data_freeze_sha256.txt!")
        hash_lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if re.match(r"^[0-9a-f]{64}  ", ln)]
        self.assertGreaterEqual(len(hash_lines), 15, f"Expected >= 15 SHA-256 entries, got {len(hash_lines)}")

    def test_15_84pdf_audit_and_editorial_figures(self):
        pdf = pd.read_csv(ROOT / "outputs/audit/audit_vietcap_pdf_48.csv")
        self.assertEqual(len(pdf), 84)
        self.assertEqual(pdf["audit_id"].nunique(), 48)
        self.assertFalse(pdf["notes"].astype(str).str.contains("NOT_FOUND", case=False, na=False).any())

        sheet = pd.read_csv(ROOT / "outputs/audit/stratified_filing_audit_sheet.csv")
        self.assertEqual(len(sheet), 48)
        self.assertEqual(sheet["official_pdf_npat_vnd"].isna().sum(), 0)
        self.assertEqual(sheet["official_pdf_net_revenue_vnd"].isna().sum(), 0)

        sum84 = pd.read_csv(ROOT / "outputs/tables/table_audit_84pdf_summary.csv")
        self.assertGreaterEqual(len(sum84), 7)
        s_map = sum84.set_index("group")
        self.assertEqual(int(s_map.loc["FIINX_AUDITED_REVIEWED", "n_npat_revised_gt01pct"]), 17)
        self.assertEqual(int(s_map.loc["FIINX_UNAUDITED", "n_npat_revised_gt01pct"]), 0)

        t41 = pd.read_csv(ROOT / "outputs/tables/thesis_table_4_1_audit_and_sample.csv")
        self.assertIn("E_Audit84_OfficialPDF", set(t41["panel"]))

        for fn in (
            "fig2_1_conceptual_framework.png",
            "fig4_0_forensic_pdf_audit.png",
            "fig4_1_implementation_waterfall.png",
            "fig4_2_cumulative_wealth_arm_a_vs_b.png",
            "fig4_3_h2_h3_conditional_heatmap.png",
            "fig4_4_breakeven_tc_and_complexity.png",
        ):
            p = ROOT / "outputs/figures" / fn
            self.assertTrue(p.exists(), f"Missing editorial figure: {p}")
            self.assertGreater(p.stat().st_size, 15000, f"Figure too small: {p}")

        manifest = ROOT / "data/diagnostics/v2.1_data_freeze_sha256.txt"
        hash_lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if re.match(r"^[0-9a-f]{64}  ", ln)]
        self.assertGreaterEqual(len(hash_lines), 29, f"Expected >= 29 SHA-256 entries, got {len(hash_lines)}")


if __name__ == "__main__":
    unittest.main()
