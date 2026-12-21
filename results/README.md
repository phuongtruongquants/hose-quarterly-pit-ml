# Result Tables

All CSV files in this folder are aggregate pipeline outputs: 72-month out-of-sample portfolio summaries, hypothesis tests, sensitivity matrices, fold hyperparameter audits, and monthly portfolio return series (`monthly_series/`). No firm-level vendor financials or tickers are included.

Returns are reported in percent per year after liquidity-tiered costs unless noted otherwise. Run `python3 src/verify_results.py` from the repository root to recompute headline spreads directly from these tables.

## Label Mapping

| Column / file label | Description |
|---|---|
| `Arm A`, `arm_a_v2`, `Annual-Only` | Baseline arm (market data + audited annual accounts) |
| `Arm B (Conservative)`, `arm_b`, `Q` | Quarterly arm (PIT quarterly ratios with 60/90-day floors) |
| `Arm B (Naive)`, `arm_b_naive` | Unadjusted timing (next-trading-day release dates, no floors) |
| `Non-ML Scoring Rule`, `nonml` | Equal-weight 13-signal Fixed Rule |
| `Elastic Net Logistic`, `elasticnet` | Regularised logistic classifier (expanding annual refit) |
| `Shallow HistGBDT`, `histgbdt` | Gradient-boosted decision trees (depth 2-3, 10 seeds) |
