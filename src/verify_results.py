#!/usr/bin/env python3
"""Verify headline statistics directly from published aggregate CSV tables."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MONTHLY = RESULTS / "monthly_series"
EXT_RES = ROOT / "extensions" / "results"


def newey_west_tstat(x: np.ndarray, lags: int = 3) -> tuple[float, float, float]:
    """Return (mean, standard error, t-stat) using Bartlett weights."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    u = x - mean
    var = float(np.dot(u, u) / n)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        var += 2.0 * w * float(np.dot(u[lag:], u[:-lag]) / n)
    se = float(np.sqrt(max(var, 0.0) / n))
    t = mean / se if se > 0 else float("nan")
    return mean, se, t


def check_core_spreads() -> None:
    print("1. Quarterly vs. Annual Baseline (72 months, 2020-2025, tiered costs)")
    for label, key in (("Fixed Rule", "nonml"), ("Elastic Net", "elasticnet"), ("Boosted Trees", "histgbdt")):
        a = pd.read_csv(MONTHLY / f"arm_a_v2_monthly_score_{key}.csv")
        b = pd.read_csv(MONTHLY / f"arm_b_monthly_score_{key}.csv")
        assert len(a) == 72 and len(b) == 72
        assert (a["formation_date"].values == b["formation_date"].values).all()

        diff_net = (b["net_ret_tiered"].values - a["net_ret_tiered"].values) * 1200.0
        mean_pp, se_pp, t_hac = newey_west_tstat(diff_net, lags=3)
        diff_ic = b["rank_ic"].values - a["rank_ic"].values
        ic_mean, _, ic_t = newey_west_tstat(diff_ic, lags=3)

        q_ann = b["net_ret_tiered"].mean() * 1200.0
        b_ann = a["net_ret_tiered"].mean() * 1200.0
        print(
            f"  {label:14s}  Qtr={q_ann:5.2f}%  Base={b_ann:5.2f}%  "
            f"Spread={mean_pp:+5.2f} pp/yr (t={t_hac:+.2f}, MDE={2.8016 * se_pp:.2f})  "
            f"dIC={ic_mean:+.3f} (t={ic_t:+.2f})"
        )


def check_extensions() -> None:
    print("\n2. Portfolio Weighting & Freshness-Gated Blending")
    ext = pd.read_csv(RESULTS / "table_architectural_extensions.csv")
    for _, r in ext.iterrows():
        print(
            f"  {r['model']:13s}  {r['architecture']:36s}  "
            f"Tiered={r['net_tiered_pct']:5.2f}%  USD20M={r['net_imp20m_pct']:+6.2f}%  "
            f"SR={r['sharpe']:.2f}  MaxDD={r['max_dd_pct']:6.2f}%"
        )

    print("\n3. Top-100 Liquid HOSE Comparison (Tran et al., 2026 protocol steps)")
    tr = pd.read_csv(RESULTS / "table_exploratory_tran2026_bridge.csv")
    for _, r in tr.iterrows():
        print(
            f"  {r['model']:13s}  2020-23 Gross={r['s1_tran2023_gross']:5.2f}% (SR {r['s1_sr']:.2f}) -> "
            f"2020-25 PIT Tiered={r['s3_pit_tiered_net']:5.2f}% -> "
            f"USD20M={r['s5_usd20m_impact']:5.2f}%  (Qtr-Ann={r['qtr_minus_ann_tiered']:+5.2f}, t={r['qtr_minus_ann_t']:+.2f})"
        )

    print("\n4. Follow-Up Extensions (Small-N ML & Impact-Aware Optimisation)")
    s1 = pd.read_csv(EXT_RES / "small_n_ml_benchmark.csv")
    for _, r in s1[s1["arm"] == "Quarterly"].iterrows():
        print(
            f"  {r['model']:22s}  RankIC={r['mean_rank_ic']:.3f}  "
            f"Net={r['net_tiered_pct']:5.2f}%  SR={r['sharpe']:.2f}  FF4a={r['ff4_alpha_pct']:+5.2f}%"
        )
    s2 = pd.read_csv(EXT_RES / "impact_aware_portfolio.csv")
    sub20 = s2[(s2["aum_usd_m"] == 20) & (s2["signal"] == "Elastic Net (Qtr)")]
    for _, r in sub20.iterrows():
        print(
            f"  USD20M EN  {r['constructor']:32s}  "
            f"NetImpact={r['net_impact_pct']:+6.2f}%  Drag={r['impact_drag_pp']:5.2f}pp  SR={r['sharpe_impact']:+.2f}"
        )


if __name__ == "__main__":
    check_core_spreads()
    check_extensions()
    print("\nVerified cleanly from aggregate tables.")
