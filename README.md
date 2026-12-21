# The Value of Timely Quarterly Financial Information for ML Stock Selection: Evidence from Vietnam

![status](https://img.shields.io/badge/status-completed%20study-black) ![python](https://img.shields.io/badge/python-3.10%2B-black) ![tests](https://img.shields.io/badge/unit%20tests-32%2F32%20passing-crimson) ![data](https://img.shields.io/badge/raw%20data-licensed%2C%20excluded-lightgrey)

**Core research question:** Once a Vietnamese equity fund already uses market data and audited annual accounts, do **point-in-time (PIT) quarterly financial statements** improve monthly stock selection and portfolio risk control after realistic trading costs and price impact? And does flexible machine learning earn its keep over a transparent fixed rule?

| Dimension | Specification |
|---|---|
| **Market & Universe** | Ho Chi Minh Stock Exchange (HOSE), non-financial firms (`288` active + `51` clean delisted in survivorship checks) |
| **Panel & OOS Window** | `2016–2025` (`18,249` firm-months); `72` out-of-sample months (`2020–2025`, `13,074` firm-months, ~`181` firms/month) |
| **Archival Data Audit** | `198` filings verified directly against original corporate PDFs (`48` stratified / `84` PDFs + `150` market-wide random) |
| **Models** | Transparent equal-weight **Fixed Rule**, regularised **Elastic Net** logistic, shallow **Boosted Trees** (HistGBDT, 10 seeds) |
| **Portfolio & Costs** | Long-only top quintile, liquidity-tiered one-way spreads (`20–120 bps`) + square-root price impact (`USD 5M / 20M / 50M`) |
| **Inference** | Newey–West HAC paired spreads, `VN-FF4` four-factor alpha, Fama–MacBeth & two-way clustered panels, Benjamini–Hochberg (1995) FDR, `80%`-power MDE |

> **Data Licensing & Public Verification:** Raw firm-level inputs (`FiinProX` financials, `Bloomberg EVTS` timestamps) are licensed and **excluded** from this repository. All **41 aggregate result tables**, **12 monthly 72-month OOS portfolio series / fold audits** (`results/monthly_series/`), and **21 figures** are included so anyone can independently verify headline statistics immediately:
>
> ```bash
> python3 src/verify_public_results.py
> ```

---

## 1. Research Design & Matched Information Arms

```mermaid
flowchart LR
    M[Market data<br/>price, size, liquidity] --> B[Baseline Arm<br/>+ audited annual accounts]
    M --> Q[Quarterly Arm<br/>+ PIT quarterly ratios<br/>60/90-day statutory floors]
    M --> R[Market-Only Reference]
    B & Q & R --> E[Expanding walk-forward<br/>annual refit, 2020–2025]
    E --> P[Top-quintile long-only portfolios<br/>tiered spreads + price impact]
    P --> T[Paired Quarterly − Baseline tests<br/>HAC, VN-FF4, Panel, FDR, MDE]
    A[198-Filing Archival PDF Audit<br/>vendor vs. first-filed PDFs] -.validates.-> Q
```

Both matched arms share the exact same investable universe, rebalance dates, prediction target, and portfolio rules—only the accounting source differs. To prevent silent look-ahead bias from vendor overwrites, conservative `60`-day (Q2 semi-annual review) and `90`-day (Q4 annual audit) statutory availability floors are enforced alongside an Unadjusted Timing check.

![What each arm knows](figures/fig3_1_what_each_arm_knows.png)

---

## 2. Core Empirical Findings

### 2.1 Vendor Database Forensics: History Is Overwritten After Audit

Comparing `FiinProX` historical net profits against original first-filed corporate PDFs across **198 filings** (`results/audit_revision_summary.csv`, `results/table_audit_84pdf_summary.csv`):

- **Market-wide random sample (`150` filings):** `31` of `150` (`20.67%`, Wilson `95% CI: 14.96%–27.84%`) had their first-filed net profit replaced by later reviewed/audited figures.
- **Deterministic split:** Every single overwrite occurred on reviewed/audited records (**`31/54 = 57.41%`**) versus **`0/96` (`0.00%`)** on unaudited self-prepared quarters. The earlier `48`-filing stratified audit (`84` PDFs) showed the exact same pattern (**`17/23 = 73.91%`** vs **`0/25`**).
- **Implication:** Standard vendor backtests on Vietnamese equities embed unflagged look-ahead information whenever reviewed or audited quarters are dated to first-filing timestamps.

![Database rewrites](figures/fig4_1_database_rewrites_history.png)

---

### 2.2 Quarterly Information Exists Cross-Sectionally, But Portfolio Gains Remain Unproven

Paired **Quarterly − Baseline** spreads over `72` OOS months (`2020–2025`, liquidity-tiered costs; `results/table_arm_b_vs_arm_a_paired.csv`):

| Model | `ΔRank IC` (`t_HAC`) | `ΔNet Return` pp/yr (`t_HAC`) | `p`-value | `95% CI` | `ΔVN-FF4 α` pp/yr (`t_HAC`) |
|---|---:|---:|---:|---|---:|
| **Fixed Rule** | `+0.016 (2.41)` | `+3.76 (1.83)` | `0.067` | `[-0.26, +7.79]` | `+3.93 (2.11)` |
| **Elastic Net** *(Primary)* | `+0.007 (0.90)` | **`+2.56 (1.04)`** | `0.297` | `[-2.25, +7.37]` | `+1.93 (0.89)` |
| **Boosted Trees** | `-0.007 (-0.97)` | `-2.15 (-1.05)` | `0.295` | `[-6.18, +1.87]` | `-1.50 (-0.65)` |

- **Statistical power (`MDE`):** At `SE = 2.45 pp/yr`, the `72`-month portfolio test has an `80%`-power Minimum Detectable Effect of **`6.87 pp/yr`**. Confirming a `+2.56 pp/yr` spread reliably would require ~`43` years of OOS data. The portfolio result is therefore **inconclusive**, not proof of zero signal.
- **Tier-3 Panel Inference (`13,074` firm-months, `results/table_tier3_panel_inference.csv`):** Holding the Baseline score fixed, the incremental quarterly score (`z_Qtr − z_Base`) significantly predicts next-month returns for both the **Fixed Rule** (`slope = +27.07`, Fama–MacBeth `p = 0.004`, two-way clustered `p = 0.002`) and **Elastic Net** (`+22.75`, `p = 0.006` / `0.029`), though not Boosted Trees (`+2.77`, `p = 0.633`). Short-sale bans, long-only concentration, and trading costs prevent that cross-sectional signal from clearing institutional hurdles.

![Gain by model](figures/fig4_2_gain_by_model.png)
![Wealth and drawdowns](figures/fig4_3_wealth_and_falls.png)

---

### 2.3 Flexible ML Did Not Beat a Transparent Fixed Rule

Within the Quarterly Arm (`results/table_h4_model_complexity_paired.csv`), both ML models recorded lower mean `Rank IC` than the equal-weight **Fixed Rule** (`0.050` vs `0.041` Elastic Net and `0.027` Boosted Trees; descriptive comparison) with no statistically reliable net return gain (`q_FDR ≥ 0.18`). Elastic Net's `+2.89 pp/yr` nominal lead over the Fixed Rule came entirely from a single calendar year (`2021`) driven by heavier value/leverage tilt (`β_HML = 0.40, t = 5.99` vs `0.15, t = 3.30`); excluding `2021`, Elastic Net trailed the Fixed Rule by `2.16 pp/yr`.

![Model flexibility](figures/fig4_5_flexibility.png)
![Rule vs model by year](figures/fig5_2_lead_came_from_one_year.png)

---

### 2.4 Model Risk & Trading Cadence Dominated Data Frequency

Routine specification choices moved Elastic Net's estimated quarterly gain from **`-4.86` to `+6.34 pp/yr`** (`results/table_posthoc_model_design_checks.csv`): switching to continuous-return regression flipped the spread to **`-2.56 pp/yr`**, monthly refitting lifted it to **`+4.70 pp/yr`** (`q_FDR = 0.26`), and restricting to liquid shares (`ADTV ≥ VND 3B`) swung from **`-4.86 pp/yr`** (refitted) to **`+5.19 pp/yr`** (original model, investment-restricted).

Once square-root price impact is charged (`results/table_posthoc_mandate_impact.csv`, `results/table_posthoc_rebalancing.csv`), **every monthly portfolio trailed holding its liquidity tier** by `11.50` to `26.57 pp/yr` at `USD 20M–50M`. Switching the Fixed Rule from monthly to **annual** rebalancing recovered **`+11.54 pp/yr`** at `USD 20M` (`5.38% → 16.93%`) and **`+10.03 pp/yr`** at `USD 50M` (`2.94% → 12.97%`), though still trailing simple annual holding (`18.83%` and `15.16%`).

![Design sensitivity](figures/fig5_2_one_question_many_answers.png)
![Trading less](figures/fig5_4_trading_less.png)

---

## 3. Exploratory Architectural Extensions (`src/23_architectural_extensions.py`)

Testing two zero-retraining architectural levers on the exact same frozen OOS scores (`results/table_architectural_extensions.csv`):

1. **Decoupled Freshness Gate:** Anchor on audited annual scores and weight quarterly scores strictly by filing age (`75%` at `≤ 45d`, `50%` at `46–90d`, `25%` beyond `90d`).
2. **Quarterly Ledoit–Wolf Shrinkage Minimum-Variance (`5%` cap):** Replace equal weighting with covariance-regularised weights rebalanced quarterly.

| Model & Architecture | Rebalance | Net Tiered | Impact `USD 20M` | Vol | Sharpe (`LW p`) | Max DD | `VN-FF4 α` (`t`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Elastic Net** — Quarterly EW *(Official)* | Monthly | `23.82%` | `-3.55%` | `26.28%` | `0.84` | `-42.83%` | `+8.34% (1.93)` |
| **Elastic Net** — Decoupled Freshness EW | Monthly | `26.33%` | `+0.53%` | `24.87%` | `0.98 (0.036)` | `-41.64%` | `+11.77% (2.70)` |
| **Elastic Net** — Freshness + Min-Var `5%` | Quarterly | `23.18%` | `+4.70%` | `20.37%` | **`1.05 (0.054)`** | **`-34.15%`** | `+12.02% (2.76)` |
| **Fixed Rule** — Quarterly Min-Var `5%` | Quarterly | `19.32%` | `+4.87%` | `22.47%` | `0.78 (0.427)` | **`-25.58%`** | `+10.19% (2.66)` |
| **Boosted Trees** — Decoupled 50/50 EW | Monthly | `21.36%` | `-10.20%` | `25.47%` | `0.77 (0.006)` | `-41.31%` | `+7.61% (1.80)` |

*Note:* All results in Section 3 are **exploratory** (hypothesis-generating). Under `USD 20M` price impact, unconstrained minimum-variance trailed equal-weighted quarterly rebalancing (`+1.56%` vs `+8.30%` for Elastic Net) by tilting into thinly traded defensive shares—confirming that liquidity constraints must enter the optimiser directly.

![Architecture and risk frontier](figures/fig5_5_architecture_and_risk_frontier.png)

---

## 4. Exploratory Literature Benchmark Bridge: Reconciling `Tran et al. (2026)` (`src/24_tran2026_bridge_diagnostic.py`)

Recent Vietnamese ML studies report high Sharpe ratios on Top-100 liquid HOSE stocks over `2020–2023` under frictionless or simplified timing assumptions. Evaluating our frozen predictions on the `100` most liquid non-financial HOSE shares across five progressive friction steps (`results/table_exploratory_tran2026_bridge.csv`) shows how reported backtest performance bridges to institutional reality:

| Model | Step 1: `2020–23` Unadj. `0 bps` | Step 2: `2020–25` Unadj. `0 bps` | Step 3: `2020–25` PIT + Tiered Net | Step 4: `USD 5M` Impact | Step 5: `USD 20M` Impact | `Qtr − Ann` Tiered (`t`) |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed Rule** | `33.30% (SR 0.89)` | `26.77%` | `24.21%` | `17.17%` | `9.71%` | `+6.28 (1.86)` |
| **Elastic Net** | `30.11% (SR 0.93)` | `27.54%` | `28.00%` | `19.37%` | `10.23%` | `+6.08 (1.77)` |
| **Boosted Trees** | `31.40% (SR 0.91)` | `25.28%` | `22.02%` | `11.35%` | `0.07%` | `-3.93 (-1.24)` |
| *Top-100 EW Benchmark* | *`24.07%`* | *`20.87%`* | — | — | *`18.16%`* | — |

Once extended through `2024–2025`, subjected to conservative PIT dating and tiered spreads, and charged `USD 20M` square-root impact, **every monthly model falls well below simply holding the Top-100 equal-weight benchmark (`18.16%/yr`)**, and none achieves a confirmed paired spread over the matched annual-only baseline (`all |t| < 2`).

![Tran et al. 2026 bridge](figures/fig5_6_tran2026_bridge.png)

---

## 5. Governance Playbook: One Model-Risk Gate, Three Layers

Translating the empirical findings into an investment-committee governance workflow aligned with Federal Reserve SR 26-2 principles and Vietnam Circulars 98/2020 & 136/2025 open-ended fund caps:

![CIO Decision Flowchart](figures/fig6_1_cio_decision_flowchart.png)

---

## 6. Follow-Up Study: Audit Reliability & Restatement Risk (`plans/261218-audit-reliability/`)

Pre-registered follow-up study (`LOCK.txt` SHA-256 hashed prior to testing) reconstructing a market-wide year-end audit-adjustment series (`2,319` firm-years, `2015–2023`, validated exact to the VND on `12/12` hand-audited cases):

| Pre-Registered Test | Verdict |
|---|---|
| **T1:** Downward audit adjustments predictable OOS (`2018–2023` logistic) | **Pass** — `AUC 0.731`, Brier skill `0.086` |
| **T2:** Realised audit adjustment priced from end-Feb to end-Apr | **Pass** — slope `1.84` (`t = 3.07`), positive in `8/9` years |
| **T3:** Predicted adjustment priced ex-ante (mispricing alpha) | **Fail** — `t = 0.24` (risk-monitoring signal, not standalone alpha) |

*(Note: `05_results.csv` records `auc_prior_only = 0.466` from a tie-break artefact; the corrected value is `0.603`, documented in `06_results_note.md`.)*

---

## 7. Post-Dissertation Research Extensions (`experiments/`)

Beyond the submitted MBA study, the [`experiments/`](experiments/README.md) directory houses two standalone zero-lookahead extensions targeting peer-reviewed publication and doctoral work:

1. **Small-N Tabular ML Benchmark ([`exp1_small_n_mlp_vs_monotonic_gbdt.py`](experiments/exp1_small_n_mlp_vs_monotonic_gbdt.py)):** Benchmarks a `Gu, Kelly & Xiu (2020)` NN2-style **MLP-2 (`32 → 16` ReLU, 5-seed)** and an economically constrained **Monotonic HistGBDT (10-seed)** against the dissertation's models on the exact `72`-month HOSE PIT panel. Economic monotonicity lifts tree `Rank IC` from `0.027 → 0.038` and Quarterly net return by `+3.34 pp/yr` (`17.47% → 20.81%`, `VN-FF4 α = +7.74%`, `t = 2.01`), while `MLP-2` achieves `Sharpe 0.94` (`VN-FF4 α = +11.43%`, `t = 2.85`)—yet **no ML model beats the Fixed Rule on `Rank IC` (`0.050`)** or achieves significance on paired Quarterly − Baseline net returns (`all p ≥ 0.067`).
2. **Liquidity- & Impact-Aware Portfolio Optimisation ([`exp2_impact_aware_portfolio_opt.py`](experiments/exp2_impact_aware_portfolio_opt.py)):** Directly solves the `USD 20M–50M` unconstrained Min-Var liquidity trap by embedding dynamic `5`-day `10%`-ADTV caps and a smooth convex square-root impact + turnover penalty (`Jensen et al., 2026` style) inside the quarterly Ledoit–Wolf optimiser. Impact drag drops **65%–75%**, rescuing Elastic Net post-impact returns from `+1.56% → +15.51%/yr` at `USD 20M` (`+13.95 pp/yr`, `t = 3.41`) and from `-10.90% → +11.40%/yr` at `USD 50M` (`+22.29 pp/yr`, `t = 5.24`; Fixed Rule `+13.97%/yr`, `t = 5.45`).

![Impact-Aware Portfolio Optimisation Frontier](experiments/figures/exp2_impact_aware_frontier.png)

---

## 8. Repository Structure & Reproducibility

| Path | Description |
|---|---|
| `src/verify_public_results.py` | **Public verification script (runs without private data)** directly against `results/` |
| `src/01_`–`08_` | Core PIT pipeline: ingestion, schema contract, anti-look-ahead joiner, matched arms, walk-forward ML, portfolio accounting, risk & FDR tests |
| `src/09_`–`10e_`, `12_`–`13_`, `16_`, `18_`–`20_` | Archival PDF audit integration, Tier-3 panel inference, ethics-form tests, cost build-up, capacity, rebalancing & sensitivity checks |
| `src/14_`, `15_`, `17_`, `21_`, `22_`, `story_figure_style.py` | Publication-grade B&W + Red figure generation scripts |
| `src/23_architectural_extensions.py` | Exploratory Decoupled Freshness Gate + Ledoit–Wolf 5% Min-Var diagnostic |
| `src/24_tran2026_bridge_diagnostic.py` | Exploratory Top-100 benchmark-protocol bridge (`Tran, Ngo & Nguyen, 2026`) |
| `src/tests/` | `32` automated pipeline unit tests (`python3 -m unittest discover -s src/tests -v`; `32/32` pass locally with private data) |
| `results/` & `results/monthly_series/` | `41` aggregate result CSVs + `12` monthly 72-month OOS portfolio series & fold audits (zero firm-level data) |
| `figures/` | `21` final B&W + Red thesis figures |
| `plans/261218-audit-reliability/` | Pre-registered follow-up study on year-end audit adjustments |
| `experiments/` | Post-dissertation PhD/journal benchmarks: Small-N MLP vs Monotonic HistGBDT & Impact-Aware Portfolio Optimisation (code, aggregate CSVs, figures & README) |

### Environment Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify published aggregate tables & monthly OOS portfolio series (no private data needed)
python3 src/verify_public_results.py

# 2. Run full 32-test verification suite (requires local licensed data/ directory)
python3 -m unittest discover -s src/tests -v
```
