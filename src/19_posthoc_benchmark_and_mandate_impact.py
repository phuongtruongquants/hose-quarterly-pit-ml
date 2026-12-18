"""Post-hoc checks raised by a fund-side reading of the dissertation (17 December 2026).

1. How firm is the benchmark? Equal holding of every eligible share against the VN-Index, by window;
   the power of the model-versus-benchmark test; and the effect of adding delisted shares.
2. Square-root price impact on the portfolios that Table 6.2 assigns to the USD 20m and USD 50m funds
   (shares >= VND 3bn, models refitted; equal weight and 10%-capped value weight), and how long each position takes to buy.
3. Trading budget: what a fund of each size pays a year at a given monthly turnover, on the 25 most liquid
   eligible shares. Costs only; no return is calculated.

Reads frozen files only and imports the frozen pipeline as a library.
Writes outputs/tables/table_posthoc_{benchmark,mandate_impact,position_sessions,trading_budget}.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("forms", ROOT / "src" / "18_tests_named_in_ethics_form.py")
forms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(forms)
CLEAN, DIAG, TABLES, MODELS = forms.CLEAN, forms.DIAG, forms.TABLES, forms.MODELS
Z_POWER = 1.959964 + 0.841621  # two-sided 5% test, 80% power


def weights(sel: pd.DataFrame, weighting: str, m) -> np.ndarray:
    if weighting == "vw":
        cap = sel["market_cap_vnd"].fillna(sel["market_cap_vnd"].median()).clip(lower=1.0).to_numpy()
        return m._cap_weights(cap, cap=0.10)
    return np.full(len(sel), 1.0 / len(sel))


def impact_run(pred: pd.DataFrame, score: str, weighting: str, aum_vnd: float, m, top_q: float) -> pd.DataFrame:
    rows, prev, last = [], {}, {}
    for dt, g in pred.groupby("formation_date", sort=True):
        g = g.dropna(subset=[score, "ret_next_1m"]).sort_values([score, "ticker"], ascending=[False, True])
        sel = g.head(max(5, int(np.floor(len(g) * top_q))))
        w, r = weights(sel, weighting, m), sel["ret_next_1m"].to_numpy()
        curr, gross = dict(zip(sel["ticker"], w)), float(w @ r)
        last.update(zip(g["ticker"], zip(g["adtv_60d_med"], g["vol_raw"])))
        tier = dict(zip(g["ticker"], m._tiered_one_way_bps(g["adtv_60d_med"].to_numpy())))
        tiered = explicit = impact = 0.0
        ratios = []
        for tk in (set(prev) | set(curr)) if prev else ():
            dw = abs(curr.get(tk, 0.0) - prev.get(tk, 0.0))
            if dw < 1e-12:
                continue
            ratio = dw * aum_vnd / last[tk][0]
            tiered += dw * tier.get(tk, 50.0) / 1e4
            explicit += dw * forms.EXPLICIT_BPS / 1e4
            impact += dw * forms.Y * last[tk][1] * np.sqrt(ratio)
            ratios.append(ratio)
        drift = dict(zip(sel["ticker"], w * np.maximum(1 + r, 0.0) / max(1 + gross, 1e-6)))
        total = sum(drift.values())
        prev = {tk: v / total for tk, v in drift.items()}
        rows.append({"formation_date": dt, "net_tiered": gross - tiered, "net_impact": gross - explicit - impact,
                     "net_half": gross - explicit - impact / 2, "impact": impact, "ratios": ratios})
    return pd.DataFrame(rows)


def benchmark(m, hac) -> pd.DataFrame:
    pred = pd.read_parquet(DIAG / "arm_b_oos_predictions.parquet")
    every = m.compute_portfolio_v2(pred, "score_elasticnet", top_q=1.0)
    model = {MODELS[s]: m.compute_portfolio_v2(pred, s)["net_ret_tiered"] for s in MODELS}
    ew, vni = every["net_ret_tiered"], every["vni_ret"]
    rows = []

    def add(label: str, a: pd.Series, b: pd.Series, last: int = 72) -> None:
        d = (a - b).tail(last)
        h = hac(d)
        rows.append({"comparison": label, "months": last, "gap": h["mean"] * 1200, "t": h["t_hac"], "p": h["p_hac"],
                     "mde_80": Z_POWER * h["se_hac"] * 1200, "tracking_error": d.std(ddof=1) * np.sqrt(12) * 100})

    for n in (72, 48, 24):
        add("All eligible shares - VN-Index", ew, vni, n)
    for name, r in model.items():
        add(f"{name} - all eligible shares", r, ew)
        add(f"{name} - VN-Index", r, vni)
    out = pd.DataFrame(rows)

    # Delisted shares have no traded-value record, so they cannot be screened for liquidity: every one is added.
    dead = pd.read_parquet(CLEAN / "hose_delisted_clean.parquet")
    dead = dead[dead["formation_date"].isin(pred["formation_date"].unique())]
    if len(dead.merge(pred, on=["formation_date", "ticker"])):
        raise ValueError("A delisted share is already in the main panel.")
    for loss in (0.0, -0.30):
        ret = np.where(dead["is_terminal_distress_exit"], loss, dead["ret_next_1m_exit0"])
        both = pd.concat([pred[["formation_date", "ret_next_1m"]], pd.DataFrame({"formation_date": dead["formation_date"], "ret_next_1m": ret})])
        g = both.groupby("formation_date")["ret_next_1m"].mean()
        print(f"Gross return, all eligible shares plus {dead['ticker'].nunique()} delisted, exit loss {loss:.0%}: {g.mean() * 1200:.2f} (main panel {every['gross_ret'].mean() * 1200:.2f})")
    grow = lambda r: (np.prod(1 + r) ** (12 / len(r)) - 1) * 100
    print("Compounded a year:", {k: round(grow(v), 1) for k, v in {"all eligible, net": ew, "VN-Index": vni, **model}.items()})
    base = pd.read_parquet(DIAG / "arm_a_oos_predictions.parquet")
    print("Compounded a year, Baseline Arm:", {MODELS[s]: round(grow(m.compute_portfolio_v2(base, s)["net_ret_tiered"]), 1) for s in MODELS})
    return out


def mandates(m, hac) -> pd.DataFrame:
    panels = {"B": pd.read_parquet(CLEAN / "panel_arm_a_nonfin_v2.parquet"), "Q": pd.read_parquet(CLEAN / "panel_arm_b_nonfin.parquet")}
    vol = panels["Q"][["ticker", "formation_date", "vol_60d"]].rename(columns={"vol_60d": "vol_raw"})
    cols, fit = {"B": ("A", m.FEATURE_COLS_ARM_A), "Q": ("B", m.FEATURE_COLS_ARM_B)}, {}
    for a, p in panels.items():
        sub = p[p["adtv_60d_med"] >= 3.0e9].sort_values(["formation_date", "ticker"]).reset_index(drop=True)
        sub["y_above_med"] = (sub["ret_next_1m"] > sub.groupby("formation_date")["ret_next_1m"].transform("median")).astype(int)
        fit[a] = m.run_walkforward_v2(sub, cols[a][1], cols[a][0])[0].merge(vol, on=["ticker", "formation_date"], how="left", validate="one_to_one")
    rows = []
    for usd_m, wt in ((20.0, "ew"), (50.0, "vw")):
        aum, every = usd_m * 1e6 * forms.VND_PER_USD, None
        for s, top_q in [(s, 0.20) for s in MODELS] + [("score_elasticnet", 1.0)]:
            run = {a: impact_run(fit[a], s, wt, aum, m, top_q) for a in fit}
            for a in fit:
                frozen = m.compute_portfolio_v2(fit[a], s, weighting=wt, top_q=top_q)["net_ret_tiered"]
                if abs(run[a]["net_tiered"].mean() - frozen.mean()) > 1e-10:
                    raise ValueError("Rebuilt holdings no longer match the frozen engine.")
            d = hac(run["Q"]["net_impact"] - run["B"]["net_impact"])
            o = np.concatenate([np.asarray(x) for x in run["Q"]["ratios"]])
            rows.append({"fund_usd_m": usd_m, "weighting": wt, "portfolio": MODELS[s] if top_q < 1 else "All shares in the tier",
                         "net_tiered_quarterly": run["Q"]["net_tiered"].mean() * 1200,
                         "net_baseline": run["B"]["net_impact"].mean() * 1200, "net_quarterly": run["Q"]["net_impact"].mean() * 1200,
                         "net_gap": d["mean"] * 1200, "t": d["t_hac"], "impact_quarterly": run["Q"]["impact"].mean() * 1200,
                         "net_quarterly_half": run["Q"]["net_half"].mean() * 1200, "net_baseline_half": run["B"]["net_half"].mean() * 1200,
                         "median_order_pct_of_day": np.median(o) * 100, "orders_above_one_day_pct": (o > 1).mean() * 100})
    return pd.DataFrame(rows)


def position_sessions(m) -> pd.DataFrame:
    """Sessions needed to buy each held position while trading 10% of daily value (Quarterly Arm, weights actually held)."""
    panel = pd.read_parquet(CLEAN / "panel_arm_b_nonfin.parquet")
    sub = panel[panel["adtv_60d_med"] >= 3.0e9].sort_values(["formation_date", "ticker"]).reset_index(drop=True)
    sub["y_above_med"] = (sub["ret_next_1m"] > sub.groupby("formation_date")["ret_next_1m"].transform("median")).astype(int)
    tier = m.run_walkforward_v2(sub, m.FEATURE_COLS_ARM_B, "B")[0]
    rows = []
    for usd_m, wt, pred in ((5.0, "ew", pd.read_parquet(DIAG / "arm_b_oos_predictions.parquet")), (20.0, "ew", tier), (50.0, "vw", tier)):
        for s in MODELS:
            out = []
            for _, g in pred.groupby("formation_date"):
                g = g.dropna(subset=[s, "ret_next_1m"]).sort_values([s, "ticker"], ascending=[False, True])
                sel = g.head(max(5, int(np.floor(len(g) * 0.2))))
                out.append(weights(sel, wt, m) * usd_m * 1e6 * forms.VND_PER_USD / (0.10 * sel["adtv_60d_med"].to_numpy()))
            x = np.concatenate(out)
            rows.append({"fund_usd_m": usd_m, "weighting": wt, "model": MODELS[s], "median": np.median(x), "p90": np.quantile(x, 0.9), "max": x.max(), "share_within_5": (x <= 5).mean() * 100})
    return pd.DataFrame(rows)


def trading_budget(n_names: int = 25) -> pd.DataFrame:
    pred = pd.read_parquet(DIAG / "arm_b_oos_predictions.parquet", columns=["ticker", "formation_date", "adtv_60d_med"])
    vol = pd.read_parquet(CLEAN / "panel_arm_b_nonfin.parquet", columns=["ticker", "formation_date", "vol_60d"])
    d = pred.merge(vol, on=["ticker", "formation_date"], how="left", validate="one_to_one")
    d = d.sort_values(["formation_date", "adtv_60d_med"], ascending=[True, False]).groupby("formation_date").head(n_names)
    rows = []
    for usd_m in (5.0, 20.0, 50.0):
        ratio = usd_m * 1e6 * forms.VND_PER_USD / n_names / d["adtv_60d_med"]
        one_way = (forms.EXPLICIT_BPS / 1e4 + forms.Y * d["vol_60d"] * np.sqrt(ratio)).groupby(d["formation_date"]).mean().mean()
        half = (forms.EXPLICIT_BPS / 1e4 + forms.Y / 2 * d["vol_60d"] * np.sqrt(ratio)).groupby(d["formation_date"]).mean().mean()
        row = {"fund_usd_m": usd_m, "first_purchase_pct": one_way * 100, "first_purchase_usd_k": one_way * usd_m * 1000}
        for turn in (0.05, 0.10, 0.20, 0.30):  # one-way monthly turnover; each unit is one sale and one purchase
            row[f"cost_at_{turn:.0%}"] = 2 * one_way * turn * 1200
        rows.append({**row, "cap_for_2_points": 2 / (2 * one_way * 1200) * 100, "cap_for_2_points_half_impact": 2 / (2 * half * 1200) * 100})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    engine = forms.load_engine()
    pd.set_option("display.width", 260, "display.max_columns", 30)
    for frame, name in ((benchmark(engine, engine.proto.hac_mean_stats), "benchmark"), (mandates(engine, engine.proto.hac_mean_stats), "mandate_impact"),
                        (position_sessions(engine), "position_sessions"), (trading_budget(), "trading_budget")):
        frame.to_csv(TABLES / f"table_posthoc_{name}.csv", index=False)
        print(frame.round(3).to_string(index=False), "\n")
