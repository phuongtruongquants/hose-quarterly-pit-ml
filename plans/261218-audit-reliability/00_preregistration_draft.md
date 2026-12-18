# Pre-registration (draft v0.1, 18 December 2026)

**Working title:** Verified, not fast: audit events and the value of quarterly information on HOSE

**Status:** DRAFT. Not locked. It becomes binding only when the author signs the lock line at the end and the file's SHA-256 is recorded in `LOCK.txt`. Nothing below has been run on the holdout.

---

## 1. Why this study (what is already known, and seen)

Everything in this section was observed **before** this plan was written. It motivates the design and is not evidence for it.

1. **Study 1 (MBA dissertation, 2020–2025).** Holding the annual-only score fixed, the change to a quarterly score predicts next-month returns (Fixed Rule slope 27.07, p = 0.004; Elastic Net 22.75, p = 0.006). Portfolio gains are not reliable.
2. **Where that slope lives (post-hoc, `01_lookahead_check.csv`).** It is concentrated in rows whose latest quarter is a **reviewed half-year (Q2)** statement, formed in August–October:
   - Fixed Rule: reviewed rows 58.1 (t 5.43), self-prepared rows 20.2 (t 1.85).
   - Self-prepared Q3 rows carry nothing: Fixed Rule 1.5, Elastic Net 7.5, both t < 0.6.
   - Q1 rows (Fixed Rule) and Q4 self-prepared rows (Elastic Net) also show slopes, so the pattern is not purely about review.
3. **Look-ahead.**
   - Reviewed Q2 rows entered the model at day 61 after period end (median).
   - In the stratified PDF audit, 17 of the 17 reviewed Q2 reports with valid calendar dates were public by day 60. Three non-calendar fiscal years could not be dated this way.
   - 15 of 16 audited Q4 reports were public by day 90; SMC 2024-Q4 was the exception, at day 118.
   - Dropping audited Q4 rows leaves the slope unchanged (p = 0.006).
   - Look-ahead is therefore an unlikely explanation, but it is not excluded for late filers.
4. **The vendor keeps one vintage.**
   - FiinQuantX returns only the audited figure for SMC 2024-Q4 (−24.7 bn VND). The first-filed −293.5 bn is gone.
   - First-published figures must be rebuilt from filings.
5. **Pilot on 77 reviewed/audited filings, 48 of them revised (`02_pilot_*.csv`, descriptive, post-hoc).**
   - Revised filings had a lower prior TTM ROA (median 4.1% vs 7.4%, p = 0.0008) and a thinner first-filed profit relative to assets (0.8% vs 1.9%, p = 0.011).
   - All 5 first-filed losses were revised.
   - Size and accruals did not separate the groups.
   - Downward revisions came from lower-ROA firms (2.8% vs 5.4%, p = 0.03).

## 2. Research questions and hypotheses

**RQ-A (reliability):** Does reviewed or audited status, rather than report staleness or season, carry the incremental cross-sectional information in quarterly statements?
- **H-A:** For the same firm-quarter, the **reviewed** Q2 figure predicts returns after its release better than the **first-filed (self-prepared)** Q2 figure did after its own release.
- Test: compare the two slopes in the paired same-firm design (section 4).

**RQ-B (predictable revisions):** Can observables available before the review or audit predict (i) whether a self-prepared profit is revised by ≥ 5% or flips sign, and (ii) the direction?
- **H-B1:** P(revision) falls with prior TTM ROA and with |first-filed profit| / assets, and rises for first-filed losses and for Q4 relative to Q2.
- **H-B2:** Revisions are downward more often for firms in the lowest prior-ROA tercile.

**RQ-C (pricing):** Do prices move at the release of the reviewed or audited statement in the direction of the revision?
- **H-C:** The release-window return (day 0 to +5) is lower for firms with a high *predicted* downward revision, net of the realised surprise.
- If this holds, the market under-prices revision risk that was forecastable ex ante.

**RQ-D (filtration):** Does down-weighting or abstaining on signals that rest on self-prepared figures with high predicted revision risk improve a fixed long-only signal after costs?
- **H-D:** At the same coverage, the filtered top-quintile portfolio has a higher net Sharpe ratio and a shallower drawdown than the unfiltered one.
- The filter is judged against a placebo filter that removes the same number of stocks at random within the same months.

## 3. Data

- **Development set:** HOSE non-financial firms, 2018–2025.
  - The 198 hand-audited filings (48 stratified + 150 random), extended with first-filed and reviewed/audited figures transcribed from filing PDFs.
  - Target: every reviewed Q2 and audited Q4 filing of the 2020–2025 OOS panel firms (about 1,700 firm-periods).
  - Source: PDF archives (HOSE, Vietstock, CafeF) via the author's own crawler. Not reachable from the analysis machine.
- **Holdout set (untouched):** HOSE disclosures from January 2025 onward, read through the exchange-announcement feed:
  - FY2025 audited (March–April 2026);
  - H1-2026 reviewed (August 2026).
  - The feed flags *"Giải trình KQKD … sau kiểm toán/soát xét"*, *"ý kiến ngoại trừ"* (qualified opinion) and *"Nhắc nhở chậm CBTT"* (late-filing reminder).
  - **Rule:** no 2026 returns or revision outcomes may be inspected before lock.
  - **Note:** 2026 data lie outside the 2014–2025 window of the signed ethics form; inform the supervisor before results are submitted.
- **Labels:**
  - `revised5` = |reviewed − first| / max(|first|, 1% of assets) ≥ 5%, or a sign flip.
  - `direction` = sign(reviewed − first) in VND.
- **Features (ex ante, dated before the reviewed/audited release):**
  - prior-quarter TTM ROA, CFO/assets, accruals, leverage;
  - first-filed profit / assets, first-filed loss flag, Q2/Q4 flag;
  - size, ADTV;
  - the firm's own past revision count;
  - late-filing reminders and qualified opinions in the prior 24 months.

## 4. Tests, fixed in advance

1. **H-A.** Paired firm-quarter design. Monthly cross-sectional slopes of next-month return on the first-filed versus the reviewed signal, each dated at its own release plus one session, within the same months. HAC t-test on the difference.
2. **H-B.** Logistic regression with the listed features (no ML first).
   - Then one pre-chosen gradient-boosted model, depth 2.
   - Score both by out-of-sample AUC and Brier skill score against the base rate.
   - The development set uses grouped cross-validation by year.
3. **H-C.** Event study around the reviewed/audited release.
   - Regress CAR[0,+5] on predicted revision and realised revision.
   - Errors clustered by date.
4. **H-D.** Fixed signal: the dissertation's Fixed Rule, Quarterly arm, top quintile, tiered costs.
   - Filter: drop names whose latest quarterly input is self-prepared and whose predicted P(downward revised5) is in the top 30%.
   - Compare with the unfiltered portfolio and with 1,000 random placebo filters.
5. **Multiple testing.** One family of four primary tests (H-A, H-B1, H-C, H-D), Benjamini–Hochberg, q < 0.10.

## 5. Decision rules and kill criteria

- **H-B is dead** if holdout AUC is below 0.60, or the Brier skill score is ≤ 0. RQ-C and RQ-D are then reported as descriptive only.
- **H-A is dead** if the reviewed-minus-first slope difference is ≤ 0 in development. The study is then reframed as "speed versus verification: no difference".
- **H-D is dead** if the filtered portfolio fails to beat 90% of the placebo filters on net Sharpe in the holdout.
- **Power.**
  - The holdout covers two release seasons. It can confirm a direction, not size an effect.
  - This is stated in every write-up, and no holdout result is described as "proof".

## 6. Honesty log

- Already seen: everything in section 1. Thresholds in section 5 were chosen after seeing section 1 but before any holdout data.
- Any change to this plan after lock is appended here with a date and a reason. Nothing is overwritten.

---

**Lock:** ______ (author, date). SHA-256 recorded in `LOCK.txt`.
