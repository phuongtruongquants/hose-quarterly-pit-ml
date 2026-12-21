# Result Tables and Monthly Portfolio Series

All files in this directory are **strictly aggregate outputs** of the research pipeline: 72-month out-of-sample portfolio summaries, hypothesis tests, diagnostic matrices, fold hyperparameter audits, and monthly portfolio return/IC series (`results/monthly_series/`). **None of these files contain firm-level vendor financials, tickers, or licensed `FiinProX` / `Bloomberg` raw records.**

Returns are expressed in percent per year after liquidity-tiered costs unless a column name states otherwise. You can independently verify the core paired spreads, Newey–West HAC `t`-statistics, MDEs, architectural extensions, and the `Tran et al. (2026)` Top-100 bridge directly from these files by running:

```bash
python3 src/verify_public_results.py
```

## Internal Pipeline Labels vs. Manuscript Terms

| Internal label | Manuscript / README label |
|---|---|
| `Arm A`, `arm_a_v2`, `Annual-Only` | **Baseline Arm:** market data + audited annual accounts |
| `Arm B (Conservative)`, `arm_b`, `Q` | **Quarterly Arm:** point-in-time quarterly ratios with `60/90`-day statutory availability floors |
| `Arm B (Naive)`, `arm_b_naive` | **Unadjusted Timing:** next-trading-day release dates without statutory floors |
| `Non-ML Scoring Rule`, `nonml` | **Fixed Rule:** transparent equal-weight 13-signal scoring rule |
| `Elastic Net Logistic`, `elasticnet` | **Elastic Net:** L1/L2 regularised logistic classifier (expanding annual walk-forward) |
| `Shallow HistGBDT`, `histgbdt` | **Boosted Trees:** shallow histogram gradient-boosted trees (depth 2–3, 10 seeds) |

## File Groups

- **Core matched comparisons & hypotheses (`H0–H4`):** `table_arm_a_v2_nonfin_full.csv`, `table_arm_b_nonfin_full.csv`, `table_arm_b_naive_nonfin_full.csv`, `table_arm_b_nonfin_by_regime.csv`, `table_arm_b_vs_arm_a_paired.csv`, `table_h2_conditional_splits.csv`, `table_h3_liquidity_cost_matrix.csv`, `table_h4_model_complexity_paired.csv`, `table_stage2_robustness.csv`, `table_risk_management_and_avoidance.csv`, `table_nonfin_event_drift.csv`, `table_cio_aum_economics.csv`, `table_overhead_cost_build_up.csv`.
- **Archival PDF audit summaries (aggregate counts only):** `audit_revision_summary.csv`, `table_audit_84pdf_summary.csv`, `table_audit_vendor_timestamp_summary.csv`.
- **Tier-3 cross-sectional panel & ethics-form tests:** `table_tier3_panel_inference.csv`, `table_tier3_conditional.csv`, `table_tier3_portfolio_legs.csv`, `table_tier3_window_2020_2023.csv`, `table_ethics_form_tests_paired.csv`, `table_ethics_form_tests_impact.csv`, `table_ethics_form_tests_universe.csv`.
- **Post-hoc sensitivity, capacity, holdings & rebalancing checks (`table_posthoc_*`):** benchmark comparisons, square-root mandate impact (`USD 5M / 20M / 50M`), rebalancing cadence, trading budgets, `T+2` earnings-event feasibility, penalty grid, release-window overlay, and rule-vs-model weight/year comparisons.
- **Exploratory extensions & literature benchmark bridge:**
  - `table_architectural_extensions.csv` — Decoupled Freshness Gate + Ledoit–Wolf 5% shrinkage minimum-variance (`src/23_architectural_extensions.py`).
  - `table_exploratory_tran2026_bridge.csv` — Top-100 liquid HOSE benchmark-protocol reconciliation with `Tran, Ngo & Nguyen (2026)` (`src/24_tran2026_bridge_diagnostic.py`).
- **Monthly OOS portfolio series & fold audits (`results/monthly_series/`):** 72-month portfolio return, Rank IC, ROC-AUC, and turnover series for all three models across `arm_a_v2`, `arm_b`, and `arm_b_naive`, plus expanding-window hyperparameter audit records (`*_fold_audit.csv`).
