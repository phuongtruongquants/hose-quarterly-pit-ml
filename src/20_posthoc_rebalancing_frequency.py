"""Post-hoc check (17 December 2026): what does a larger fund keep if it rebalances less often?

Portfolios of Table 6.2: shares >= VND 3bn, models refitted on that tier, top fifth; equal weight at USD 20m and
10%-capped value weight at USD 50m. Holding periods of 1, 3, 6 and 12 months. For a period of k months the result is the
average of k runs, one for each possible rebalancing month, so no start date is picked. Costs follow Appendix E.14:
20 bps plus square-root impact (coefficient 1; half shown as well). A held share that leaves the eligible list keeps
earning its own return until the next rebalance; a month without a price earns zero.

Reads frozen files only. Writes outputs/tables/table_posthoc_rebalancing.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench", ROOT / "src" / "19_posthoc_benchmark_and_mandate_impact.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
forms, CLEAN, MODELS = bench.forms, bench.CLEAN, bench.MODELS


def monthly_returns(dates: pd.DatetimeIndex, ends: pd.Series) -> pd.DataFrame:
    """Return of every listed share from each formation date to the next, whether or not it is still eligible."""
    d = pd.read_parquet(CLEAN / "hose_daily_market.parquet", columns=["ticker", "trade_date", "close_adj"])
    px = d.pivot_table(index="trade_date", columns="ticker", values="close_adj").ffill(limit=5)
    start, stop = px.reindex(dates, method="ffill"), px.reindex(pd.DatetimeIndex(ends), method="ffill")
    return pd.DataFrame(stop.to_numpy() / start.to_numpy() - 1, index=dates, columns=px.columns)


def run(pred, score, weighting, aum, m, top_q, every, offset, rets) -> pd.DataFrame:
    rows, w, last, gaps = [], {}, {}, 0
    for i, (dt, g) in enumerate(pred.groupby("formation_date", sort=True)):
        g = g.dropna(subset=[score, "ret_next_1m"]).sort_values([score, "ticker"], ascending=[False, True])
        last.update(zip(g["ticker"], zip(g["adtv_60d_med"], g["vol_raw"])))
        explicit = impact = turn = 0.0
        if i == 0 or i % every == offset:
            sel = g.head(max(5, int(np.floor(len(g) * top_q))))
            new = dict(zip(sel["ticker"], bench.weights(sel, weighting, m)))
            for tk in (set(w) | set(new)) if w else ():
                dw = abs(new.get(tk, 0.0) - w.get(tk, 0.0))
                explicit += dw * forms.EXPLICIT_BPS / 1e4
                impact += dw * forms.Y * last[tk][1] * np.sqrt(dw * aum / last[tk][0])
                turn += dw / 2
            w = new
        own = dict(zip(g["ticker"], g["ret_next_1m"]))
        r = {}
        for tk in w:
            v = own.get(tk, rets.at[dt, tk] if tk in rets.columns else np.nan)
            gaps += int(pd.isna(v))
            r[tk] = 0.0 if pd.isna(v) else float(v)
        gross = sum(w[tk] * r[tk] for tk in w)
        w = {tk: w[tk] * (1 + r[tk]) / (1 + gross) for tk in w}
        rows.append((dt, gross, gross - explicit - impact, gross - explicit - impact / 2, turn))
    out = pd.DataFrame(rows, columns=["formation_date", "gross", "net", "net_half", "turnover"]).set_index("formation_date")
    out.attrs["gaps"] = gaps
    return out


def main() -> None:
    m = forms.load_engine()
    hac = m.proto.hac_mean_stats
    panels = {"B": pd.read_parquet(CLEAN / "panel_arm_a_nonfin_v2.parquet"), "Q": pd.read_parquet(CLEAN / "panel_arm_b_nonfin.parquet")}
    vol = panels["Q"][["ticker", "formation_date", "vol_60d"]].rename(columns={"vol_60d": "vol_raw"})
    cols, fit = {"B": ("A", m.FEATURE_COLS_ARM_A), "Q": ("B", m.FEATURE_COLS_ARM_B)}, {}
    for a, p in panels.items():
        sub = p[p["adtv_60d_med"] >= 3.0e9].sort_values(["formation_date", "ticker"]).reset_index(drop=True)
        sub["y_above_med"] = (sub["ret_next_1m"] > sub.groupby("formation_date")["ret_next_1m"].transform("median")).astype(int)
        fit[a] = m.run_walkforward_v2(sub, cols[a][1], cols[a][0])[0].merge(vol, on=["ticker", "formation_date"], how="left", validate="one_to_one")
    cal = fit["Q"].groupby("formation_date")["return_end_date"].first()
    rets = monthly_returns(cal.index, cal)
    chk = fit["Q"][["formation_date", "ticker", "ret_next_1m"]].copy()
    chk["rebuilt"] = [rets.at[d, t] if t in rets.columns else np.nan for d, t in zip(chk["formation_date"], chk["ticker"])]
    print("Rebuilt monthly returns against the panel: correlation %.5f, median gap %.6f, missing %d of %d" % (chk["ret_next_1m"].corr(chk["rebuilt"]), (chk["ret_next_1m"] - chk["rebuilt"]).abs().median(), chk["rebuilt"].isna().sum(), len(chk)))
    old = pd.read_csv(forms.TABLES / "table_posthoc_mandate_impact.csv").set_index(["fund_usd_m", "portfolio"])
    rows = []
    for usd_m, wt in ((20.0, "ew"), (50.0, "vw")):
        aum = usd_m * 1e6 * forms.VND_PER_USD
        tier = {k: np.mean([run(fit["Q"], "score_elasticnet", wt, aum, m, 1.0, k, o, rets)["net"].to_numpy() for o in range(k)], axis=0) for k in (1, 3, 6, 12)}
        for s, top_q in [(s, 0.20) for s in MODELS] + [("score_elasticnet", 1.0)]:
            name = MODELS[s] if top_q < 1 else "All shares in the tier"
            first, first_half, base = None, None, None
            for k in (1, 3, 6, 12):
                for a in ("B", "Q") if top_q < 1 else ("Q",):
                    sims = [run(fit[a], s, wt, aum, m, top_q, k, o, rets) for o in range(k)]
                    net = np.mean([x["net"].to_numpy() for x in sims], axis=0)
                    half = np.mean([x["net_half"].to_numpy() for x in sims], axis=0)
                    if k == 1 and abs(net.mean() * 1200 - old.loc[(usd_m, name), "net_quarterly" if a == "Q" else "net_baseline"]) > 1e-6:
                        raise ValueError("Monthly run does not reproduce Table E.15b.")
                    if a == "B":
                        base = net
                    if a == "Q" and k == 1:
                        first, first_half = net, half
                    # Net return is linear in the impact coefficient Y: find the Y at which trading every k months ties with monthly.
                    tie = np.nan
                    if a == "Q" and k > 1:
                        at_one, at_half = (net - first).mean(), (half - first_half).mean()
                        slope = 2 * (at_one - at_half)
                        tie = max(0.0, 1 - at_one / slope)
                    arms = hac(pd.Series(net - base)) if a == "Q" and base is not None else None
                    gain = hac(pd.Series(net - first)) if a == "Q" and k > 1 else None
                    lag = hac(pd.Series(net - tier[k]))
                    ends = [x["net"].mean() * 1200 for x in sims]
                    rows.append({"fund_usd_m": usd_m, "portfolio": name, "arm": a, "months_held": k, "gross": np.mean([x["gross"].mean() for x in sims]) * 1200,
                                 "net": net.mean() * 1200, "net_half": half.mean() * 1200, "net_low": min(ends), "net_high": max(ends),
                                 "turnover_per_year": np.mean([x["turnover"].sum() for x in sims]) / 6 * 100,
                                 "gain_vs_monthly": gain["mean"] * 1200 if gain else np.nan, "t_gain": gain["t_hac"] if gain else np.nan,
                                 "vs_tier": lag["mean"] * 1200 if top_q < 1 else np.nan, "t_vs_tier": lag["t_hac"] if top_q < 1 else np.nan,
                                 "quarterly_minus_baseline": arms["mean"] * 1200 if arms else np.nan, "t_arms": arms["t_hac"] if arms else np.nan, "tie_coefficient": tie,
                                 "months_without_price": sum(x.attrs["gaps"] for x in sims) / k})
    out = pd.DataFrame(rows)
    out.to_csv(forms.TABLES / "table_posthoc_rebalancing.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_rows", 100)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
