# Post-Dissertation Research Extensions (`experiments/`)

This folder houses **follow-up empirical benchmarks and architectural extensions** built directly on top of the frozen HOSE Point-in-Time (PIT) dataset (`2020–2025`, `72` OOS months, `13,074` firm-months, zero look-ahead). These experiments are strictly separated from the submitted MBA dissertation manuscript and serve as ongoing research prototypes toward peer-reviewed publication and doctoral work.

All CSV outputs in `experiments/results/` are **strictly aggregate** (portfolio summaries, paired tests, and monthly OOS return/IC series — zero tickers or licensed vendor records).

---

## Experiment 1: Small-N Tabular ML Benchmark (`exp1_small_n_mlp_vs_monotonic_gbdt.py`)

**Motivation:** Inspired by Gu, Kelly & Xiu (2020) and Leippold, Wang & Zhou (2022), we test whether (a) imposing textbook economic monotonicity constraints on tree splits (`Monotonic HistGBDT`) fixes unconstrained tree overfitting on small cross-sections (`N ≈ 181` firms/month), and (b) how a regularised 2-hidden-layer neural network (`MLP-2: 32 → 16 ReLU`, 5-seed ensemble, L2 tuned strictly on past 3-block validation `Rank IC`) behaves under strict Vietnamese PIT rules.

### Quarterly Arm Standalone Performance (`72` OOS Months, Liquidity-Tiered Costs)

| Model | Mean `Rank IC` (`t_HAC`) | Net Tiered (%/yr) | Turnover (1w/yr) | Vol (%) | Sharpe | Max DD (%) | `VN-FF4 α` (`t`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Rule** *(Ref.)* | **`0.050 (2.34)`** | `20.93%` | `345.5%` | `27.67%` | `0.69` | `-38.30%` | `+8.31% (2.23)` |
| **Elastic Net** *(Ref.)* | `0.041 (2.29)` | `23.82%` | `412.5%` | `26.28%` | `0.84` | `-42.83%` | `+8.34% (1.93)` |
| **Monotonic HistGBDT** *(New)* | `0.038 (2.05)` | `20.81%` | `451.6%` | `26.23%` | `0.72` | `-40.42%` | `+7.74% (2.01)` |
| **MLP-2 (32–16 ReLU)** *(New)* | `0.032 (1.68)` | `23.46%` | `461.4%` | `23.00%` | **`0.94`** | `-37.82%` | `+11.43% (2.85)` |
| **Unconstrained HistGBDT** *(Ref.)* | `0.027 (1.50)` | `17.47%` | `496.7%` | `25.76%` | `0.61` | `-42.29%` | `+3.66% (0.90)` |

### Paired Quarterly − Baseline Spread (`72` OOS Months)

| Model | `ΔRank IC` (`t`) | `ΔNet Return` pp/yr (`t_HAC`) | `p`-value | `MDE_80` (pp/yr) | `ΔSharpe` (`LW p`) |
|---|---:|---:|---:|---:|---:|
| **Fixed Rule** | `+0.016 (2.41)` | `+3.76 (1.83)` | `0.067` | `5.76` | `+0.12 (0.116)` |
| **Elastic Net** | `+0.007 (0.90)` | `+2.56 (1.04)` | `0.297` | `6.87` | `+0.05 (0.591)` |
| **Unconstrained HistGBDT** | `-0.007 (-0.97)` | `-2.15 (-1.05)` | `0.295` | `5.75` | `-0.09 (0.300)` |
| **Monotonic HistGBDT** | `+0.006 (0.90)` | `-2.44 (-0.80)` | `0.423` | `8.52` | `-0.12 (0.282)` |
| **MLP-2 (32–16 ReLU)** | `+0.000 (0.02)` | `+4.54 (1.39)` | `0.164` | `9.15` | `+0.27 (0.015)` |

**Key Takeaway:**
1. **Economic monotonicity rescues tree learners:** Imposing textbook sign priors lifts `HistGBDT`'s Quarterly `Rank IC` from `0.027` → `0.038`, net return by `+3.34 pp/yr` (`17.47% → 20.81%`), `VN-FF4` alpha from `+3.66%` → `+7.74% (t = 2.01)`, and cuts turnover by `45 pp/yr` (and lifts Baseline net return by `+3.62 pp/yr` to `23.24%`).
2. **Core small-N conclusion holds:** Even with monotonic constraints or multi-seed neural ensembles, **no ML architecture beats the transparent Fixed Rule on cross-sectional `Rank IC` (`0.050`)**, and **no model clears statistical significance on paired Quarterly − Baseline net returns (`all p ≥ 0.067`)** because estimation variance remains wide (`MDE_80 = 5.75–9.15 pp/yr`).

![Small-N Tabular ML Benchmark](figures/exp1_small_n_ml_benchmark.png)

---

## Experiment 2: Liquidity- & Impact-Aware Portfolio Optimisation (`exp2_impact_aware_portfolio_opt.py`)

**Motivation:** In `src/23_architectural_extensions.py`, unconstrained `5%`-capped Ledoit–Wolf Minimum-Variance improved pre-impact Sharpe and drawdown but fell into a severe **institutional liquidity trap** at `USD 20M` (`+1.56%/yr` vs `+8.30%/yr` for Quarterly EW) by tilting into thinly traded defensive stocks. Inspired by Jensen et al. (2026), we embed two institutional controls directly inside the quarterly optimiser:
1. **Dynamic ADTV Participation Caps:** Upper weight bound `u_i = min(5%, 5 days × 10% ADTV_i / AUM)` respecting Circular 98/2020 & 136/2025 limits.
2. **Direct Smooth Convex Square-Root Impact & Turnover Penalty:** Minimising annualised Ledoit–Wolf portfolio variance jointly with the smooth convex surrogate of explicit + square-root price impact from drifted prior holdings.

### Institutional Post-Impact Results (`USD 20M` and `USD 50M`, `k = 3` Offset-Averaged Quarterly Rebalancing)

| Signal & Constructor | `USD 20M` Net Impact | `USD 20M` Drag | `USD 20M` Sharpe | `USD 50M` Net Impact | `USD 50M` Sharpe | `USD 50M` Gain vs Uncon. Min-Var (`t_HAC`) |
|---|---:|---:|---:|---:|---:|---:|
| **Elastic Net (Qtr)** — Monthly EW *(Official)* | `-3.55%` | `31.15 pp` | `-0.20` | `-20.70%` | `-0.84` | `-9.80 pp (-1.85)` |
| **Elastic Net (Qtr)** — Quarterly Unconstrained Min-Var | `+1.56%` | `22.36 pp` | `-0.01` | `-10.90%` | `-0.57` | *Reference* |
| **Elastic Net (Qtr)** — Quarterly EW | `+8.30%` | `16.24 pp` | `0.25` | `-0.63%` | `-0.09` | `+10.26 pp (2.73)` |
| **Elastic Net (Qtr)** — ADTV-Capped Min-Var | `+14.03%` | `10.43 pp` | `0.51` | `-5.57%` | `-0.33` | `+5.33 pp (1.05)` |
| **Elastic Net (Qtr)** — **Impact-Aware Optimiser** | **`+15.51%`** | **`7.72 pp`** | **`0.54`** | **`+11.40%`** | **`0.39`** | **`+22.29 pp (5.24)`** |
| **Elastic Net (Freshness)** — **Impact-Aware Optimiser** | **`+15.51%`** | **`7.53 pp`** | **`0.55`** | **`+11.52%`** | **`0.40`** | **`+21.75 pp (5.14)`** |
| **Fixed Rule (Qtr)** — **Impact-Aware Optimiser** | **`+16.15%`** | **`4.10 pp`** | **`0.53`** | **`+13.97%`** | **`0.46`** | **`+18.08 pp (5.45)`** |

**Key Takeaway:**
1. **Liquidity caps alone fail at `USD 50M` (`-5.57%`):** Static per-stock weight bounds stop the worst illiquidity concentration at `USD 20M` (`+14.03%`, `t = 3.22`), but without a turnover/impact penalty against drifted holdings, rebalancing friction still erodes `29.4 pp/yr` at `USD 50M`.
2. **Joint impact-aware optimisation rescues institutional scale (`t = 3.27–5.45`):** Embedding the exact square-root impact geometry inside the optimiser cuts impact drag by **65%–75%**, lifting `USD 20M` post-impact returns by **`+11.3` to `+14.0 pp/yr`** and `USD 50M` returns by **`+18.1` to `+22.3 pp/yr`** (`+11.40%` to `+13.97%/yr` net after impact), turning deeply negative institutional backtests decisively positive without retraining any prediction model.

![Impact-Aware Portfolio Optimisation Frontier](figures/exp2_impact_aware_frontier.png)
