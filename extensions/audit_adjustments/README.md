# Year-End Audit Adjustments on HOSE

This study investigates where the cross-sectional quarterly information slope originates and whether year-end audit revisions to Vietnamese financial statements are predictable and priced.

## Method

1. **Audit-status decomposition (`lookahead_by_audit_status.py`):** Splits the quarterly cross-sectional regression slope by whether a firm's latest available statement is self-prepared or reviewed/audited. The slope concentrates in reviewed half-year statements (Fixed Rule slope 58.1, t = 5.43 vs. 20.2, t = 1.85 on self-prepared rows) and persists after excluding audited Q4 rows (p = 0.006).
2. **Audit-adjustment series (`build_audit_adjustment.py`):** Because `FiinProX` stores self-prepared Q4 statements separately from audited annual totals prior to 2024, the year-end audit adjustment is recovered as `NPAT_FY_audited - (Q1 + Q2 + Q3 + Q4_self_prepared)`. Cross-checked exact to the VND against 12 hand-audited filings, covering 2,319 firm-years (2015-2023). Roughly 20.6% of firm-years have an adjustment of at least 5%, and 64% of those revise profit downward.
3. **Out-of-sample pricing tests (`test_audit_pricing.py`):**

| Test | Result |
|---|---|
| Downward audit adjustment predictability (expanding logistic, 2018-2023) | Pass (AUC 0.731, Brier skill 0.086) |
| Realised adjustment priced from end-February to end-April | Pass (slope 1.84, t = 3.07; positive in 8 of 9 years) |
| Predicted adjustment priced ex ante (mispricing test) | Fail (t = 0.24) |

Audit risk is forecastable and matters when realised, but the predictable component is already incorporated into prices. It functions as a data-risk screening signal rather than an alpha source.

*Note:* `results/audit_pricing_tests.csv` records `auc_prior_only = 0.466` due to a tie-break artefact on constant prior predictions; the corrected baseline AUC is `0.603`.
