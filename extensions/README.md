# Follow-Up Extensions

These scripts extend the main HOSE point-in-time study across three directions using the same 2020-2025 out-of-sample panel (72 months, 13,074 firm-months). All CSV outputs in `extensions/results/` and `extensions/audit_adjustments/results/` are aggregate portfolio summaries or monthly return series with no firm-level vendor records.

## 1. Small-N Tabular ML Benchmark (`small_n_ml_benchmark.py`)

Evaluates two additional model families under the exact same expanding annual walk-forward schedule:

- **Monotonic HistGBDT (10-seed average):** identical hyperparameter grid and 3-block validation to unconstrained HistGBDT, adding textbook economic sign constraints (`+1` for momentum, liquidity, book-to-market, profitability, cash flow, earnings surprise; `-1` for 1-month reversal, volatility, accruals, leverage, negative equity).
- **MLP-2 (`32 -> 16` ReLU, 5-seed average):** small-sample neural network with L2 weight decay tuned strictly on prior validation months.

### Quarterly Arm Standalone Results (72 Months, Tiered Costs)

| Model | Mean Rank IC (t) | Net Tiered (%/yr) | Turnover (1w/yr) | Vol (%) | Sharpe | Max DD (%) | VN-FF4 alpha (t) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Rule | 0.050 (2.34) | 20.93% | 345.5% | 27.67% | 0.69 | -38.30% | +8.31% (2.23) |
| Elastic Net | 0.041 (2.29) | 23.82% | 412.5% | 26.28% | 0.84 | -42.83% | +8.34% (1.93) |
| Monotonic HistGBDT | 0.038 (2.05) | 20.81% | 451.6% | 26.23% | 0.72 | -40.42% | +7.74% (2.01) |
| MLP-2 (32-16 ReLU) | 0.032 (1.68) | 23.46% | 461.4% | 23.00% | 0.94 | -37.82% | +11.43% (2.85) |
| Unconstrained HistGBDT | 0.027 (1.50) | 17.47% | 496.7% | 25.76% | 0.61 | -42.29% | +3.66% (0.90) |

### Paired Quarterly minus Baseline Spread

| Model | dRank IC (t) | dNet Return, pp/yr (t) | p-value | MDE (pp/yr) | dSharpe (LW p) |
|---|---:|---:|---:|---:|---:|
| Fixed Rule | +0.016 (2.41) | +3.76 (1.83) | 0.067 | 5.76 | +0.12 (0.116) |
| Elastic Net | +0.007 (0.90) | +2.56 (1.04) | 0.297 | 6.87 | +0.05 (0.591) |
| Unconstrained HistGBDT | -0.007 (-0.97) | -2.15 (-1.05) | 0.295 | 5.75 | -0.09 (0.300) |
| Monotonic HistGBDT | +0.006 (0.90) | -2.44 (-0.80) | 0.423 | 8.52 | -0.12 (0.282) |
| MLP-2 (32-16 ReLU) | +0.000 (0.02) | +4.54 (1.39) | 0.164 | 9.15 | +0.27 (0.015) |

Economic monotonicity constraints substantially improve tree performance in both arms (+3.34 pp/yr Quarterly, +3.62 pp/yr Baseline) while lowering turnover. Even so, none of the ML models beats the equal-weight Fixed Rule on cross-sectional Rank IC, and paired Quarterly minus Baseline spreads remain statistically unconfirmed across all five models.

![Small-N ML benchmark](figures/small_n_ml_benchmark.png)

## 2. Impact-Aware Portfolio Optimisation (`impact_aware_optimizer.py`)

Unconstrained 5%-capped Ledoit-Wolf minimum-variance improved pre-impact Sharpe ratios but tilted into thinly traded defensive stocks, dropping Elastic Net post-impact returns to +1.56%/yr at USD 20M and -10.90%/yr at USD 50M.

This extension tests two institutional fixes on the exact same frozen OOS scores under quarterly rebalancing (offset-averaged across `k = 3` schedules):

1. **ADTV-Capped Min-Var:** caps each stock at `min(5%, 5 days x 10% ADTV / AUM)` subject to Circular 98/2020 single-issuer limits.
2. **Impact-Aware Optimiser:** adds a smooth convex penalty matching explicit spreads and square-root market impact from drifted holdings directly into the Ledoit-Wolf objective.

| Signal and Constructor | USD 20M Net | USD 20M Drag | USD 20M Sharpe | USD 50M Net | USD 50M Sharpe | USD 50M vs. Uncon. Min-Var (t) |
|---|---:|---:|---:|---:|---:|---:|
| Elastic Net (Qtr) — Monthly EW | -3.55% | 31.15 pp | -0.20 | -20.70% | -0.84 | -9.80 pp (-1.85) |
| Elastic Net (Qtr) — Unconstrained Min-Var | +1.56% | 22.36 pp | -0.01 | -10.90% | -0.57 | — |
| Elastic Net (Qtr) — Quarterly EW | +8.30% | 16.24 pp | 0.25 | -0.63% | -0.09 | +10.26 pp (2.73) |
| Elastic Net (Qtr) — ADTV-Capped Min-Var | +14.03% | 10.43 pp | 0.51 | -5.57% | -0.33 | +5.33 pp (1.05) |
| Elastic Net (Qtr) — Impact-Aware Opt | +15.51% | 7.72 pp | 0.54 | +11.40% | 0.39 | +22.29 pp (5.24) |
| Elastic Net (Freshness) — Impact-Aware Opt | +15.51% | 7.53 pp | 0.55 | +11.52% | 0.40 | +21.75 pp (5.14) |
| Fixed Rule (Qtr) — Impact-Aware Opt | +16.15% | 4.10 pp | 0.53 | +13.97% | 0.46 | +18.08 pp (5.45) |

Static ADTV bounds alone break down at USD 50M (-5.57%) because they do not penalise rebalancing turnover against drifted weights. Penalising square-root impact directly cuts drag by 65% to 75% and lifts USD 50M post-impact returns by +18.1 to +22.3 pp/yr (`t = 5.14` to `5.45`).

![Impact-aware optimisation frontier](figures/impact_aware_frontier.png)

## 3. Year-End Audit Adjustments (`audit_adjustments/`)

See [`audit_adjustments/README.md`](audit_adjustments/README.md) for the audit-adjustment reconstruction and pricing tests across 2,319 HOSE firm-years.
