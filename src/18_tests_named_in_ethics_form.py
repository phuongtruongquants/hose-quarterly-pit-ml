"""Tests named in the signed ethics form (8 December 2026) that earlier passes left out or ran in a reduced form.

1. Diebold-Mariano test on monthly ranking loss (loss = -Rank IC), with the Harvey-Leybourne-Newbold correction.
2. Ledoit-Wolf (2008) test of the Sharpe-ratio difference: HAC version and studentised circular block bootstrap.
3. Block-bootstrap 95% interval for the paired net gain.
4. Liquidity floors of VND 3bn and 5bn, every model refitted on the narrower universe (3bn is the replica check).
5. Equal-dimension check: the Quarterly Arm without its three extra inputs, so each arm has 20.
6. Square-root price impact by fund size: 20 bps explicit cost one way plus
   Y x daily volatility x sqrt(order / daily traded value), with Y = 1.

Reads frozen files only. Imports the frozen pipeline as a library; its main() is never called.
Writes outputs/tables/table_ethics_form_tests_{paired,universe,impact}.csv
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN, DIAG, TABLES = ROOT / "data" / "clean", ROOT / "data" / "diagnostics", ROOT / "outputs" / "tables"
MODELS = {"score_nonml": "Fixed Rule", "score_elasticnet": "Elastic Net", "score_histgbdt": "Boosted Trees"}
EXTRA = ["roe_novelty_q_minus_ann", "margin_novelty_q_minus_ann", "report_age_days"]
BLOCK, DRAWS, SEED, LAGS = 3, 4999, 20261216, 3
VND_PER_USD, EXPLICIT_BPS, Y = 25_000.0, 20.0, 1.0


def load_engine():
    warnings.filterwarnings("ignore")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("engine", ROOT / "src" / "08_ingest_quarterly_delisted_and_run_arm_b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def circular_blocks(t: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, t, size=(DRAWS, int(np.ceil(t / BLOCK))))
    return (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(DRAWS, -1)[:, :t] % t


def long_run_cov(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(0)
    s = x.T @ x / len(x)
    for lag in range(1, LAGS + 1):
        g = x[lag:].T @ x[:-lag] / len(x)
        s += (1 - lag / (LAGS + 1)) * (g + g.T)
    return s


def sharpe_gap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Monthly Sharpe ratio of a minus that of b, and its HAC standard error (Ledoit and Wolf, 2008, Section 3.1)."""
    ma, mb, ga, gb = a.mean(), b.mean(), (a ** 2).mean(), (b ** 2).mean()
    va, vb = ga - ma ** 2, gb - mb ** 2
    grad = np.array([ga / va ** 1.5, -gb / vb ** 1.5, -0.5 * ma / va ** 1.5, 0.5 * mb / vb ** 1.5])
    psi = long_run_cov(np.column_stack([a, b, a ** 2, b ** 2]))
    return float(ma / np.sqrt(va) - mb / np.sqrt(vb)), float(np.sqrt(grad @ psi @ grad / len(a)))


def paired_tests(q: pd.DataFrame, b: pd.DataFrame, rf: np.ndarray, rng: np.random.Generator) -> dict:
    ic = (q["rank_ic"] - b["rank_ic"]).to_numpy()
    t = len(ic)
    dm = ic.mean() / (ic.std(ddof=1) / np.sqrt(t))  # equals DM x sqrt((T-1)/T) for one-step-ahead forecasts
    gap = (q["net_ret_tiered"] - b["net_ret_tiered"]).to_numpy()
    eq, eb = q["net_ret_tiered"].to_numpy() - rf, b["net_ret_tiered"].to_numpy() - rf
    d, se = sharpe_gap(eq, eb)
    idx = circular_blocks(t, rng)
    boot = np.array([sharpe_gap(eq[i], eb[i]) for i in idx])
    p_boot = (1 + np.sum(np.abs(boot[:, 0] - d) / boot[:, 1] >= abs(d) / se)) / (DRAWS + 1)
    lo, hi = np.percentile(gap[idx].mean(1) * 1200, [2.5, 97.5])
    return {
        "rank_ic_gap": ic.mean(), "dm_hln": dm, "dm_p": 2 * stats.t.sf(abs(dm), t - 1),
        "sharpe_gap_ann": d * np.sqrt(12), "lw_z_hac": d / se, "lw_p_hac": 2 * stats.norm.sf(abs(d / se)), "lw_p_bootstrap": p_boot,
        "net_gap": gap.mean() * 1200, "boot_ci_low": lo, "boot_ci_high": hi,
    }


def impact_series(pred: pd.DataFrame, score: str, aum_vnd: float, m, top_q: float = 0.20) -> pd.DataFrame:
    """Top fifth (or every share when top_q = 1), equal weight, drifted weights as in the frozen engine. Costs: frozen tiers (replica) and explicit + impact."""
    rows, prev, last = [], {}, {}
    for dt, g in pred.groupby("formation_date", sort=True):
        g = g.dropna(subset=[score, "ret_next_1m"]).sort_values([score, "ticker"], ascending=[False, True])
        sel = g.head(max(5, int(np.floor(len(g) * top_q))))
        curr, gross = dict.fromkeys(sel["ticker"], 1.0 / len(sel)), float(sel["ret_next_1m"].mean())
        last.update(zip(g["ticker"], zip(g["adtv_60d_med"], g["vol_raw"])))
        tier = dict(zip(g["ticker"], m._tiered_one_way_bps(g["adtv_60d_med"].to_numpy())))
        tiered = cost = impact = 0.0
        ratios = []
        if prev:
            for tk in set(prev) | set(curr):
                dw = abs(curr.get(tk, 0.0) - prev.get(tk, 0.0))
                if dw < 1e-12:
                    continue
                adtv, vol = last[tk]
                ratio = dw * aum_vnd / adtv
                tiered += dw * tier.get(tk, 50.0) / 1e4
                impact += dw * Y * vol * np.sqrt(ratio)
                cost += dw * EXPLICIT_BPS / 1e4
                ratios.append(ratio)
        drift = {tk: w * max(1 + r, 0.0) / max(1 + gross, 1e-6) for tk, w, r in zip(sel["ticker"], curr.values(), sel["ret_next_1m"])}
        prev = {tk: v / sum(drift.values()) for tk, v in drift.items()}
        rows.append({"formation_date": dt, "gross": gross, "net_tiered": gross - tiered, "net_impact": gross - cost - impact,
                     "impact": impact, "ratios": ratios})
    return pd.DataFrame(rows)


def main() -> None:
    m = load_engine()
    hac, port, rng = m.proto.hac_mean_stats, m.compute_portfolio_v2, np.random.default_rng(SEED)
    frozen = {"B": pd.read_parquet(DIAG / "arm_a_oos_predictions.parquet"), "Q": pd.read_parquet(DIAG / "arm_b_oos_predictions.parquet")}
    panels = {"B": pd.read_parquet(CLEAN / "panel_arm_a_nonfin_v2.parquet"), "Q": pd.read_parquet(CLEAN / "panel_arm_b_nonfin.parquet")}
    cols = {"B": m.FEATURE_COLS_ARM_A, "Q": m.FEATURE_COLS_ARM_B}
    annual = {a: {s: port(frozen[a], s) for s in MODELS} for a in frozen}
    dates = annual["Q"]["score_elasticnet"]["formation_date"]
    rf = pd.read_parquet(CLEAN / "vn_ff4_monthly.parquet").set_index("formation_date")["RF"].reindex(dates).to_numpy()
    if len(dates) != 72 or np.isnan(rf).any():
        raise ValueError("Expected 72 months with a risk-free rate for each.")

    # 1-3. Paired tests on the frozen monthly series.
    paired = pd.DataFrame([{"model": MODELS[s], **paired_tests(annual["Q"][s], annual["B"][s], rf, rng)} for s in MODELS])

    def gap_row(check: str, model: str, weighting: str, q: pd.DataFrame, b: pd.DataFrame) -> dict:
        d, ic = hac(q["net_ret_tiered"] - b["net_ret_tiered"]), hac(q["rank_ic"] - b["rank_ic"])
        return {"check": check, "model": model, "weighting": weighting, "firms_per_month": q["n_eligible"].mean(),
                "net_baseline": b["net_ret_tiered"].mean() * 1200, "net_quarterly": q["net_ret_tiered"].mean() * 1200,
                "net_gap": d["mean"] * 1200, "t": d["t_hac"], "p": d["p_hac"], "rank_ic_gap": ic["mean"], "rank_ic_t": ic["t_hac"]}

    # 4. Liquidity floors, every model refitted on the narrower universe.
    universe = []
    for floor in (3.0e9, 5.0e9):
        fit = {}
        for a, arm in (("B", "A"), ("Q", "B")):
            sub = panels[a][panels[a]["adtv_60d_med"] >= floor].sort_values(["formation_date", "ticker"]).reset_index(drop=True)
            sub["y_above_med"] = (sub["ret_next_1m"] > sub.groupby("formation_date")["ret_next_1m"].transform("median")).astype(int)
            fit[a] = m.run_walkforward_v2(sub, cols[a], arm)[0]
        for s in MODELS:
            for wt in ("ew", "vw"):
                universe.append(gap_row(f"ADTV >= {floor / 1e9:.0f}bn, refitted", MODELS[s], wt, port(fit["Q"], s, weighting=wt), port(fit["B"], s, weighting=wt)))

    # 5. Equal dimension: 20 inputs in each arm.
    equal = m.run_walkforward_v2(panels["Q"], [c for c in cols["Q"] if c not in EXTRA], "B", run_models=("elasticnet", "histgbdt"))[0]
    for s in ("score_elasticnet", "score_histgbdt"):
        universe.append(gap_row("Equal dimension (20 inputs each)", MODELS[s], "ew", port(equal, s), annual["B"][s]))
    universe = pd.DataFrame(universe)

    # 6. Square-root price impact by fund size.
    vol = panels["Q"][["ticker", "formation_date", "vol_60d"]].rename(columns={"vol_60d": "vol_raw"})
    impact = []
    for usd_m in (5.0, 20.0, 50.0):
        for s in MODELS:
            run = {a: impact_series(frozen[a].merge(vol, on=["ticker", "formation_date"], how="left", validate="one_to_one"), s, usd_m * 1e6 * VND_PER_USD, m) for a in frozen}
            for a in run:
                if abs(run[a]["net_tiered"].mean() - annual[a][s]["net_ret_tiered"].mean()) > 1e-10:
                    raise ValueError("Rebuilt holdings no longer match the frozen net return.")
            d = hac(run["Q"]["net_impact"] - run["B"]["net_impact"])
            orders = np.concatenate([np.asarray(r) for r in run["Q"]["ratios"]])
            impact.append({"fund_usd_m": usd_m, "model": MODELS[s], "net_baseline": run["B"]["net_impact"].mean() * 1200,
                           "net_quarterly": run["Q"]["net_impact"].mean() * 1200, "net_gap": d["mean"] * 1200, "t": d["t_hac"],
                           "impact_cost_baseline": run["B"]["impact"].mean() * 1200, "impact_cost_quarterly": run["Q"]["impact"].mean() * 1200,
                           "median_order_pct_of_day": np.median(orders) * 100, "orders_above_one_day_pct": (orders > 1).mean() * 100})
        # Benchmark: every eligible share, equally weighted, under the same cost rule.
        every = impact_series(frozen["Q"].merge(vol, on=["ticker", "formation_date"], how="left", validate="one_to_one"), "score_elasticnet", usd_m * 1e6 * VND_PER_USD, m, top_q=1.0)
        if abs(every["net_tiered"].mean() - port(frozen["Q"], "score_elasticnet", top_q=1.0)["net_ret_tiered"].mean()) > 1e-10:
            raise ValueError("Rebuilt all-share holdings no longer match the frozen engine.")
        orders = np.concatenate([np.asarray(r) for r in every["ratios"]])
        impact.append({"fund_usd_m": usd_m, "model": "All eligible shares", "net_quarterly": every["net_impact"].mean() * 1200,
                       "impact_cost_quarterly": every["impact"].mean() * 1200, "median_order_pct_of_day": np.median(orders) * 100,
                       "orders_above_one_day_pct": (orders > 1).mean() * 100})
    impact = pd.DataFrame(impact)
    tiered = {MODELS[s]: (annual["Q"][s]["gross_ret"] - annual["Q"][s]["net_ret_tiered"]).mean() * 1200 for s in MODELS}
    print("Tiered cost of the main run, Quarterly Arm, points a year:", {k: round(v, 2) for k, v in tiered.items()})

    for frame, name in ((paired, "paired"), (universe, "universe"), (impact, "impact")):
        frame.to_csv(TABLES / f"table_ethics_form_tests_{name}.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(paired.round(4).to_string(index=False), universe.round(3).to_string(index=False), impact.round(3).to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
