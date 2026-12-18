# Analysis plan: year-end audit adjustments (written 18 Dec 2026, before any test below was run)

**Seen so far (descriptive only):**
- Construction of `audit_adj` validated: exact to the VND on 12/12 hand-audited Q4 cases.
- 2,319 firm-years have a self-prepared Q4.
- 20.6% have |adj| ≥ 5% of the 12-month self-prepared profit.
- 64% of those material adjustments are income-decreasing.
- No relation to returns or predictors has been looked at.

**Sample:**
- Calendar fiscal years (`fye_month == 12`), 2015–2023.
- Q4 still self-prepared.
- Firm has adjusted prices.

**Target (T1):**
- `down5` = adjustment ≤ −5% of max(|12M self-prepared profit|, 1% of assets).

**Ex-ante features, all known when the self-prepared Q4 is out (late January), before the audit:**
1. `roa_sp` = 12M self-prepared profit / assets.
2. `loss_sp` = 12M self-prepared profit < 0.
3. `q4_spike` = (Q4 − mean(Q1..Q3)) / assets.
4. `accruals_ttm` and `debt_to_assets_q` from the Q4 row.
5. `log_assets`.
6. `prior_down5`: the firm's own `down5` in the previous year, known since that year's audit.

**T1, predictability:**
- Logistic regression with the six features. No tuning.
- Expanding window: train on years < y, test on year y, for y = 2018–2023.
- Report pooled out-of-sample AUC, and Brier skill against the training base rate.
- Compare with `prior_down5` alone.
- **Pass if:** AUC ≥ 0.65 and Brier skill > 0.

**T2, does the market price the realised adjustment?**
- Window: from the last trading day of February to the last trading day of April. Self-prepared Q4 is public by then; the audited annual report is due by 31 March.
- Return in excess of the equal-weighted return of the same sample that year.
- One cross-sectional OLS slope a year on `adj_to_assets` (winsorised at 1%/99%), averaged over the years.
- Also a pooled regression with year fixed effects and errors clustered by year.
- **Expected sign:** positive.

**T3, does the market price the PREDICTED adjustment (ex-ante mispricing)?**
- Same window and returns as T2.
- Regressor: T1 out-of-sample P(down5), ranked within year.
- Report the same estimators as T2, plus the top-tercile minus rest return by year.
- **Expected sign:** negative.
- **Pass if:** negative with p < 0.05 in the pooled year-clustered test, and negative in at least 4 of 6 test years.

**Known limitation:**
- The data hold no actual release date for the audited annual report; the stored date is always period end + 90 days.
- A firm whose audit appeared before the end of February is therefore inside the window already informed. This biases T2 and T3 towards zero.

**Discipline:**
- These three tests only. Any other cut is labelled exploratory.
- At most 6 test years, so T3 can show direction, not size.
