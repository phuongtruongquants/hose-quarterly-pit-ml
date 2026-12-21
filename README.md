# Point-in-Time Quarterly Financials and ML Stock Selection on HOSE

This repository contains the code, aggregate results, and figures for an empirical study of Vietnamese equities on the Ho Chi Minh Stock Exchange (HOSE).

The main question is straightforward: if a long-only equity fund already uses market data and audited annual financial statements, does adding point-in-time (PIT) quarterly financial statements improve monthly stock selection and risk control once trading costs and price impact are charged? And do regularised or non-linear machine learning models improve on a simple equal-weight scoring rule?

Raw firm-level datasets come from licensed sources (`FiinProX` financials and `Bloomberg EVTS` announcement dates) and are excluded from this repository. All aggregate summary tables (`results/`), 72-month out-of-sample portfolio return series (`results/monthly_series/`), follow-up extension outputs (`extensions/results/`), and figures (`figures/`) are included so headline numbers can be checked directly:

```bash
python3 src/verify_results.py
```

## Study Setup

- **Sample:** Active non-financial HOSE stocks from 2016 to 2025 (18,249 firm-months), evaluated over 72 out-of-sample months from January 2020 to December 2025 (13,074 firm-months, ~181 firms per month). Separate survivorship checks add 51 delisted non-financial HOSE firms with clean exit prices.
- **Matched arms:** Both arms share the same investable universe, rebalance dates, above-median classification target, and top-quintile long-only portfolio construction. The Baseline Arm pairs market variables with audited annual ratios; the Quarterly Arm replaces those annual ratios with PIT quarterly figures subject to 60-day (half-year review) and 90-day (annual audit) availability floors, alongside an unadjusted next-trading-day timing check.
- **Models:** An equal-weight 13-signal Fixed Rule, Elastic Net logistic regression, and shallow gradient-boosted trees (HistGBDT, averaged across 10 seeds), re-estimated annually on an expanding window.
- **Frictions and inference:** Liquidity-tiered one-way spreads (20 to 120 bps by 60-day median ADTV), square-root market impact at USD 5M, 20M, and 50M, Vietnam four-factor (`VN-FF4`) alpha, Fama-MacBeth and two-way clustered cross-sectional regressions, Benjamini-Hochberg (1995) FDR adjustment, and 80%-power minimum detectable effect (MDE) calculations.

![Matched arm design](figures/arm_comparison_design.png)

## Summary of Main Results

### 1. Vendor database overwrites

Comparing `FiinProX` historical net profit against original corporate PDF filings across 198 firm-quarters (48 stratified filings / 84 PDFs, followed by a 150-filing market-wide random draw) shows that the vendor stores a single latest vintage rather than the first-published number:

- In the 150-filing random sample, 31 filings (20.67%, Wilson 95% CI 14.96% to 27.84%) differed from the first-filed net profit.
- Every overwrite occurred on a reviewed or audited quarter: 31 of 54 reviewed/audited records changed (57.41%), compared with 0 of 96 unaudited self-prepared records. The earlier stratified audit showed the same split (17 of 23 vs. 0 of 25).

Backtesting on raw vendor timestamps without accounting for audit revisions therefore leaks future profit adjustments into historical signals.

![Vendor database overwrites](figures/vendor_rewrites.png)

### 2. Quarterly information vs. net portfolio returns

Paired Quarterly minus Baseline performance over 2020-2025 (72 months, liquidity-tiered spreads; `results/table_arm_b_vs_arm_a_paired.csv`):

| Model | dRank IC (t) | dNet Return, pp/yr (t) | p-value | 95% CI | dVN-FF4 alpha (t) |
|---|---:|---:|---:|---|---:|
| Fixed Rule | +0.016 (2.41) | +3.76 (1.83) | 0.067 | [-0.26, +7.79] | +3.93 (2.11) |
| Elastic Net | +0.007 (0.90) | +2.56 (1.04) | 0.297 | [-2.25, +7.37] | +1.93 (0.89) |
| Boosted Trees | -0.007 (-0.97) | -2.15 (-1.05) | 0.295 | [-6.18, +1.87] | -1.50 (-0.65) |

With 72 out-of-sample months, the Elastic Net paired test has an 80%-power MDE of 6.87 pp/yr (confirming +2.56 pp/yr would take roughly 43 years of data). The portfolio result is inconclusive rather than proof of zero value.

In cross-sectional panel regressions across all 13,074 firm-months (`results/table_tier3_panel_inference.csv`), the quarterly score change (`z_Qtr - z_Base`) does carry significant predictive power when holding the annual score fixed: slope +27.07 for the Fixed Rule (Fama-MacBeth p = 0.004, two-way clustered p = 0.002) and +22.75 for Elastic Net (p = 0.006 / 0.029), though not for Boosted Trees (+2.77, p = 0.633). Short-sale restrictions, long-only concentration, and trading costs prevent that cross-sectional signal from clearing institutional hurdles in a monthly top-quintile portfolio.

![Quarterly gain by model](figures/quarterly_gain_by_model.png)
![Cumulative wealth and drawdowns](figures/cumulative_wealth_drawdowns.png)

### 3. Model complexity and specification sensitivity

Within the Quarterly Arm (`results/table_h4_model_complexity_paired.csv`), neither Elastic Net (mean Rank IC 0.041) nor Boosted Trees (0.027) matched the equal-weight Fixed Rule (0.050), and neither produced a statistically reliable net return gain over it (`q_FDR >= 0.18`). Elastic Net's nominal +2.89 pp/yr lead came from a single year (2021) and a heavier value/leverage tilt (`beta_HML = 0.40, t = 5.99` vs. `0.15, t = 3.30`); excluding 2021, it trailed the Fixed Rule by 2.16 pp/yr.

Routine modelling choices moved Elastic Net's estimated quarterly spread from -4.86 to +6.34 pp/yr (`results/table_posthoc_model_design_checks.csv`): switching to a continuous-return target flipped the spread to -2.56 pp/yr, monthly refitting raised it to +4.70 pp/yr (`q_FDR = 0.26`), and restricting to liquid shares (ADTV >= VND 3B) swung from -4.86 pp/yr when refitted to +5.19 pp/yr when holding the full-universe model fixed.

![Model flexibility](figures/model_flexibility.png)
![Design sensitivity](figures/design_sensitivity.png)

### 4. Price impact, rebalancing cadence, and portfolio architecture

Once square-root price impact is charged (`results/table_posthoc_mandate_impact.csv`), every monthly top-quintile strategy trailed simply holding its eligible tier by 11.50 to 26.57 pp/yr at USD 20M and USD 50M. Rebalancing the Fixed Rule annually instead of monthly recovered +11.54 pp/yr at USD 20M (5.38% to 16.93%) and +10.03 pp/yr at USD 50M (2.94% to 12.97%), though still slightly behind passive annual holding (18.83% and 15.16%).

Two zero-retraining portfolio diagnostics (`src/analysis/portfolio_extensions.py`) proved more impactful than switching accounting frequencies: anchoring on audited annual scores with a filing-age Freshness Gate, and replacing equal weighting with quarterly Ledoit-Wolf shrinkage minimum-variance (5% cap). Combined, they cut Elastic Net drawdown from -42.83% to -34.15% and lifted its pre-impact Sharpe ratio from 0.84 to 1.05 (`VN-FF4` alpha +12.02%, t = 2.76). At USD 20M under price impact, however, unconstrained minimum-variance trailed equal-weighted quarterly rebalancing (+1.56% vs. +8.30%) by tilting into thinly traded defensive shares.

![Rebalancing cadence](figures/rebalancing_frequency.png)
![Architecture and risk frontier](figures/architecture_risk_frontier.png)

### 5. Top-100 liquid protocol bridge (`Tran et al., 2026` comparison)

Evaluating the same frozen predictions on the 100 most liquid non-financial HOSE shares (`src/analysis/tran2026_bridge.py`, `results/table_exploratory_tran2026_bridge.csv`) shows how frictionless pre-2024 backtests reconcile with institutional reality:

| Model | 2020-23 Unadj. 0 bps | 2020-25 Unadj. 0 bps | 2020-25 PIT Tiered Net | USD 5M Impact | USD 20M Impact | Qtr - Ann Tiered (t) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed Rule | 33.30% (SR 0.89) | 26.77% | 24.21% | 17.17% | 9.71% | +6.28 (1.86) |
| Elastic Net | 30.11% (SR 0.93) | 27.54% | 28.00% | 19.37% | 10.23% | +6.08 (1.77) |
| Boosted Trees | 31.40% (SR 0.91) | 25.28% | 22.02% | 11.35% | 0.07% | -3.93 (-1.24) |
| Top-100 EW Benchmark | 24.07% | 20.87% | — | — | 18.16% | — |

![Top-100 protocol bridge](figures/tran2026_protocol_bridge.png)

## Follow-Up Research Extensions (`extensions/`)

Three standalone extensions build on the same HOSE PIT dataset and are documented in [`extensions/README.md`](extensions/README.md):

1. **Small-N ML benchmark** ([`extensions/small_n_ml_benchmark.py`](extensions/small_n_ml_benchmark.py)): compares a regularised 2-layer neural network (`MLP-2`, 32-16 ReLU, 5 seeds) and an economically constrained `Monotonic HistGBDT` (10 seeds) against the core models. Monotonicity constraints lift Quarterly tree Rank IC from 0.027 to 0.038 and net return from 17.47% to 20.81% (`VN-FF4` alpha +7.74%, t = 2.01), while `MLP-2` reaches Sharpe 0.94; none beats the Fixed Rule on Rank IC (0.050) or reaches significance on paired Quarterly minus Baseline net returns.
2. **Impact-aware portfolio optimisation** ([`extensions/impact_aware_optimizer.py`](extensions/impact_aware_optimizer.py)): embeds dynamic 5-day 10%-ADTV participation caps and a smooth convex square-root impact penalty inside the quarterly Ledoit-Wolf optimiser. This cuts price-impact drag by 65% to 75%, raising Elastic Net net post-impact return from +1.56% to +15.51%/yr at USD 20M (t = 3.41) and from -10.90% to +11.40%/yr at USD 50M (t = 5.24; Fixed Rule +13.97%/yr, t = 5.45).
3. **Year-end audit adjustments** ([`extensions/audit_adjustments/`](extensions/audit_adjustments/README.md)): reconstructs annual audit adjustments across 2,319 firm-years (2015-2023) from audited full-year NPAT minus self-prepared quarterly sums. Downward adjustments are predictable out of sample (AUC 0.731) and priced when realised (slope 1.84, t = 3.07), but predicted adjustments are not mispriced ex ante (t = 0.24).

![Impact-aware optimisation frontier](extensions/figures/impact_aware_frontier.png)

## Repository Layout

```text
src/
  data/          Market ingestion, PIT schema rules, audit sampling and PDF reconciliation
  models/        Vietnam four-factor construction, Baseline Arm and Quarterly walk-forward engine
  analysis/      Panel regressions, sensitivity checks, mandate impact, rebalancing, extensions and Tran (2026) bridge
  plotting/      Shared matplotlib style and figure scripts
  verify_results.py
extensions/
  small_n_ml_benchmark.py
  impact_aware_optimizer.py
  audit_adjustments/
tests/           32 unit tests covering PIT boundaries, accounting identities and outputs (require local data/)
results/         Aggregate tables and 72-month OOS portfolio series
figures/         Published figures
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Verify published tables and monthly portfolio series (no private data required)
python3 src/verify_results.py

# Run full unit-test suite (requires licensed local data/ directory)
python3 -m unittest discover -s tests -v
```
