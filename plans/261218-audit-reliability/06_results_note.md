# Results: year-end audit adjustments on HOSE (18 Dec 2026)

The plan in `04_analysis_plan_audit_adjustment.md` was hashed in `LOCK.txt` before the tests ran. Anything not in that plan is marked EXPLORATORY.

## Measurement (`03_*`)
- `audit_adj` = audited FY profit − (Q1 + Q2 + Q3 + self-prepared Q4), all from vendor data.
- Validated exact to the VND on 12 of 12 hand-audited Q4 cases.
- Coverage: 2,319 firm-years with a self-prepared Q4. 2,223 have Feb–Apr returns (calendar fiscal years, 2015–2023).
- 20.6% of firm-years have |adj| ≥ 5% of 12M self-prepared profit; 64% of those are income-decreasing.
- From 2024 the vendor stores the audited Q4 for almost every firm (11 and 9 usable firm-years). The method therefore cannot be run forward on vendor data.

## T1, predictability: PASS
- Expanding-window logistic, tested 2018–2023: out-of-sample AUC **0.731**, Brier skill 0.086. Yearly AUC 0.69–0.81.
- Single-variable baselines: 12M self-prepared ROA alone gives AUC 0.724; the prior-year flag alone gives 0.603.
- Full-sample standardised coefficients (descriptive):
  - ROA −0.61
  - prior down5 +0.35
  - log assets −0.22
  - leverage +0.21
  - accruals +0.21
  - Q4 spike ≈ 0
  - loss ≈ 0
- Plainly: low-profit, smaller, more levered firms with high accruals and a history of downward audit adjustments get cut by the auditor again.

## T2, realised adjustment priced end-Feb to end-Apr: PASS
- Fama–MacBeth slope **1.84** (t 3.07), positive in 8 of 9 years.
- Pooled with year fixed effects: 1.72 (t 3.08, 9 year clusters).
- EXPLORATORY: no pricing before the window (end-Jan to end-Feb: 0.30, t 0.31) and no drift after it (end-Apr to end-Jun: 0.85, t 0.56). The price moves in the audit season itself.

## T3, predicted adjustment priced: FAIL
- Pooled 0.011 (t 0.24). Negative in 3 of 6 years. Top tercile minus the rest: +0.63 pp on average.
- EXPLORATORY: the predicted rank is not priced in Jan–Feb (t −0.71) or Apr–Jun (t −0.20) either.
- Within Feb–Apr, the surprise part of the adjustment is priced (1.81, t 2.10); the predicted part is not (t 0.07).
- No ex-ante trading signal was found. The predictable component is either too small in return terms or already in the price.

## Where this stands in the literature
- **Vietnam.** Determinants of pre- versus post-audit profit gaps have been estimated in-sample on hand-collected samples:
  - HNX, 150 firms, 2017–2021: size, leverage, auditor and ROE matter.
  - A 2015 event study on 31 firms.
- **China.** Lennox, Wu and Zhang (2016, JAE) use regulator data on pre-audit earnings.
- **New here:**
  1. A market-wide audit-adjustment series built from a vendor's vintage gap, with no PDFs and no regulator data, validated exactly.
  2. A genuinely out-of-sample risk score (AUC 0.73).
  3. Nine years of price evidence with timing: priced in the audit season, nothing before, nothing after.
  4. A clean null on ex-ante mispricing.
- **Not new:** which firm characteristics predict adjustments.
