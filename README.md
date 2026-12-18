# Do timely quarterly statements improve ML stock selection? Evidence from HOSE, Vietnam

![status](https://img.shields.io/badge/status-research%20in%20progress-orange) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![data](https://img.shields.io/badge/data-licensed%2C%20not%20included-lightgrey)

The question: if a fund already uses market data and audited annual accounts, does adding **point-in-time (PIT) quarterly financial statements** improve monthly stock selection and risk control, after trading costs? And does more flexible machine learning help?

| Item | Value |
|---|---|
| Market | Ho Chi Minh Stock Exchange (HOSE), non-financial firms |
| Panel | 2016–2025; 18,249 firm-months |
| Out-of-sample test | 2020–2025, 72 months, 13,074 firm-months (about 181 firms a month) |
| Models | Fixed equal-weight scoring rule, Elastic Net logistic, shallow boosted trees |
| Portfolio | Long-only top quintile, monthly rebalancing, liquidity-tiered costs of 20–120 bps |
| Inference | Newey–West HAC paired spreads, VN four-factor alpha, Fama–MacBeth and two-way clustered panels, Benjamini–Hochberg FDR, minimum detectable effect |

The project began as an MBA dissertation (in progress, under supervision). Data come from a licensed vendor and are **not included**.

---

## 1. Design

```mermaid
flowchart LR
    M[Market data<br/>price, size, liquidity] --> B[Baseline arm<br/>+ audited annual accounts]
    M --> Q[Quarterly arm<br/>+ PIT quarterly ratios<br/>60/90-day availability floors]
    M --> R[Market-only reference]
    B & Q & R --> E[Expanding walk-forward<br/>annual refit, 2020–2025]
    E --> P[Top-quintile long-only portfolios<br/>tiered costs]
    P --> T[Paired Quarterly − Baseline tests]
    A[Archival audit<br/>vendor vs. first-filed PDFs] -.validates.-> Q
```

The arms share the same universe, dates, labels and portfolio rule. The only difference is where the accounting inputs come from: annual accounts in one arm, quarterly in the other. The quarterly arm uses each figure only after its review or audit could have been public: 60 days after the half-year, 90 days after the year-end.

![What each arm knows](figures/design_what_each_arm_knows.png)

---

## 2. Main findings

### 2.1 The vendor database rewrites history

The study compared vendor figures with the profit that each company first filed.
- In a **random sample of 150 quarterly filings**, the vendor had replaced 31 (20.7%, 95% CI 15.0–27.8%).
- Every replaced figure was a reviewed or audited one (31 of 54). None of the 96 unaudited figures had changed.
- An earlier stratified sample of 48 filings showed the same split: 17/23 against 0/25.

Backtests on raw vendor history therefore carry information from the future.

![Database rewrites](figures/audit_database_rewrites.png)

### 2.2 Quarterly data: information, but no reliable money

Quarterly minus Baseline, 72 months, after tiered costs (`results/table_arm_b_vs_arm_a_paired.csv`, `results/table_posthoc_model_design_checks.csv`):

| Model | ΔRank IC (t) | ΔNet return, pp/yr (t) | p | 95% CI | ΔVN-FF4 α, pp/yr (t) |
|---|---:|---:|---:|---|---:|
| Fixed rule | +0.016 (2.41) | +3.76 (1.83) | 0.067 | [−0.26, +7.79] | +3.93 (2.11) |
| **Elastic Net** | +0.007 (0.90) | **+2.56 (1.04)** | 0.297 | [−2.25, +7.37] | +1.93 (0.89) |
| Boosted trees | −0.007 (−0.97) | −2.15 (−1.05) | 0.295 | [−6.18, +1.87] | −1.50 (−0.65) |

- Net levels for Elastic Net: 23.82% (Quarterly) against 21.26% (Baseline). VN-Index (price only): 13.90%.
- Sharpe 0.79 → 0.84 (Memmel p = 0.61). Maximum drawdown −46.99% → −42.83% (bootstrap p = 0.45).
- Power: with 72 months the test can detect about **6.87 pp/yr** at 80% power. Confirming +2.56 would take roughly 43 years of data.

**Is there information at all? Yes.** Hold the Baseline score fixed: the change in score from quarterly data still predicts next-month returns across all 13,074 firm-months (`results/table_tier3_panel_inference.csv`).

| Model | Slope (t) | Fama–MacBeth p | Two-way clustered p |
|---|---:|---:|---:|
| Fixed rule | 27.07 (2.90) | 0.004 | 0.002 |
| Elastic Net | 22.75 (2.74) | 0.006 | 0.029 |
| Boosted trees | 2.77 (0.48) | 0.633 | 0.726 |

So the information is there, but a long-only top-quintile portfolio could not turn it into a reliable gain. The likely reasons are low power, the long-only constraint (no short selling on HOSE) and trading costs.

![Gain by model](figures/gain_by_model.png)
![Wealth and drawdowns](figures/wealth_and_drawdowns.png)

### 2.3 Flexible ML did not beat a fixed rule

Quarterly arm (`results/table_h4_model_complexity_paired.csv`):

| Comparison | ΔRank IC | ΔNet, pp/yr | p | q (FDR) |
|---|---:|---:|---:|---:|
| Elastic Net − rule | −0.009 | +2.89 | 0.60 | 0.60 |
| Trees − rule | −0.023 | −3.46 | 0.41 | 0.60 |
| Trees − Elastic Net | −0.015 | −6.35 | 0.03 | 0.18 |

Elastic Net's lead over the rule came almost entirely from one year (2021). It also came from a style tilt towards cheap, indebted firms rather than from better ranking.

![Model flexibility](figures/model_flexibility.png)
![Rule vs model by year](figures/rule_vs_model_by_year.png)

### 2.4 Analyst choices moved the answer more than the data did

Elastic Net, Quarterly minus Baseline, under routine design choices:

| Choice | ΔNet, pp/yr |
|---|---:|
| Main design (beat-median label, annual refit) | +2.56 (p = 0.30) |
| Return label (as in the ethics form) | −2.56 |
| Monthly refit *(post-hoc)* | +4.70 (p = 0.024; q = 0.26) |
| 15 valid penalty settings *(post-hoc)* | +1.71 to +6.34 |
| Liquid shares only (ADTV ≥ VND 3bn), refitted | −4.86 (t = −1.96) |
| Liquid shares only, original model *(post-hoc)* | +5.19 (t = 1.64) |

![Design sensitivity](figures/design_sensitivity.png)

### 2.5 For larger funds, trading frequency mattered most *(post-hoc)*

With price impact at the fund's own size and the Fixed-rule scores unchanged, revising the portfolio yearly instead of monthly gave (`results/table_posthoc_rebalancing.csv`):

| Fund | Monthly | Yearly (range by start month) | Hold every share in the tier, yearly |
|---|---:|---:|---:|
| USD 20M | 5.38% | 16.93% (13.95–19.40) | 18.83% |
| USD 50M | 2.94% | 12.97% (9.51–16.62) | 15.16% |

No model reliably beat an equal holding of all eligible shares: Elastic Net +3.99 pp/yr, t = 0.92, against an 80%-power minimum detectable effect of about 12 pp.

![Trading frequency](figures/trading_frequency.png)

---

## 3. Follow-up study: audit reliability *(exploratory, Dec 2026)*

Folder: `plans/261218-audit-reliability/`. The pre-registration draft and the analysis plan were SHA-256-hashed in `LOCK.txt` **before** the tests ran.

1. **Where the information slope sits.**
   - It is concentrated in rows whose latest quarter is a *reviewed* half-year statement. Fixed rule: 58.1 (t = 5.43) on those rows, against 20.2 (t = 1.85) on self-prepared rows.
   - Self-prepared Q3 rows carry essentially none.
   - Look-ahead from late filers is unlikely: dropping audited Q4 rows leaves p = 0.006.
2. **A market-wide audit-adjustment series without PDFs.**
   - The vendor keeps the self-prepared Q4 and the audited annual figure separately. Audited FY profit minus (Q1 + Q2 + Q3 + self-prepared Q4) recovers the year-end audit adjustment.
   - Validated exact to the VND on 12/12 hand-audited cases. Covers 2,319 firm-years (2015–2023).
   - 20.6% of firm-years have an adjustment of at least 5%; 64% of those reduce profit.
3. **Tests fixed in advance:**

| Test | Result |
|---|---|
| T1: downward adjustments predictable out of sample (logistic, 2018–2023) | **Pass.** AUC 0.731, Brier skill 0.086 |
| T2: realised adjustment priced from end-February to end-April | **Pass.** Slope 1.84 (t = 3.07), positive in 8 of 9 years |
| T3: predicted adjustment priced (ex-ante mispricing) | **Fail.** t = 0.24 |

Audit risk is forecastable and matters for prices, but the predictable part is not mispriced. It is therefore a data-risk tool, not an alpha source.

---

## 4. Limitations

- Only 72 out-of-sample months, so power is low. Results cover HOSE non-financial firms only: no banks, no HNX, no foreign-ownership limits.
- The vendor keeps a single vintage of each figure, and the hand audits cover only 198 filings. From 2024 the vendor stores audited Q4 figures, so the audit-adjustment method cannot be run forward.
- The price-impact model is not calibrated to HOSE.
- The Fixed rule's inputs were revised once, after an early trial run. The main label differs from the one in the signed ethics form.
- Post-hoc and exploratory results are labelled as such and are hypothesis-generating only.

## 5. Open questions for discussion

1. **Primary label.** The main design uses a beat-median label; the ethics form specified a return regression. Which should be primary in the write-up?
2. **Holdout.** Could the 2026 audit seasons be used as an untouched holdout for the follow-up study? The data fall outside the 2014–2025 window of the ethics form.
3. **Scaling the audit.** Should first-published versus revised filings be built at full scale from the vendor's filing archive (both versions and their PDFs are indexed)?
4. **Publication.** Is the audit-adjustment measure plus the "information is in verified numbers" result worth a short paper?

---

## Repository layout

| Path | Content |
|---|---|
| `src/01_`–`08_` | Pipeline: ingest, schema contract and anti-look-ahead joiner, audit sample, both arms, walk-forward models, portfolios, attribution, risk tests |
| `src/10_`–`10e_`, `16_`, `19_`, `20_` | Archival audit integration and post-hoc checks |
| `src/12_`, `18_`, `panel_inference_estimators.py` | Cross-sectional inference and the tests named in the ethics form |
| `src/13_` | Data-pipeline overhead cost build-up |
| `src/tests/` | Unit tests (`python3 -m unittest discover -s src/tests -v`). They need the private data; 32/32 pass locally |
| `results/` | Aggregate result tables (see `results/README.md`) |
| `figures/` | Selected figures |
| `plans/261218-audit-reliability/` | Follow-up study |

Run order follows the numeric prefixes: `01` → `08`, then `10`, then the post-hoc scripts. Python 3.10+; see `requirements.txt`.

> `plans/261218-audit-reliability/05_results.csv` reports `auc_prior_only = 0.466` from a mis-specified tie-break. The correct value is 0.603; see `06_results_note.md`.
