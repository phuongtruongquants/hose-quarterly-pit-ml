"""Exploratory Benchmark-Protocol Bridge (Tran, Ngo & Nguyen, 2026 sensitivity check).

Evaluates how headline gross returns under a Tran et al. (2026)-style protocol
(top-100 liquid stocks, 2020-2023 end date, unadjusted timing, 0 bps gross,
no annual-only baseline) step down as each empirical control from this
dissertation is switched on using frozen out-of-sample predictions.

Reads frozen files only. Writes:
  - outputs/tables/table_exploratory_tran2026_bridge.csv
  - outputs/figures/fig5_6_tran2026_bridge.png
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from story_figure_style import (
    ROOT, TABLES, FIGS,
    ACCENT, INK, GREY, PALE, HAIR,
    canvas, quiet, panel_title, save,
)

CLEAN = ROOT / "data" / "clean"
DIAG = ROOT / "data" / "diagnostics"


def tiered_bps(adtv: float) -> float:
    b = adtv / 1e9
    if b >= 20.0:
        return 20.0
    if b >= 5.0:
        return 35.0
    if b >= 3.0:
        return 50.0
    if b >= 1.0:
        return 85.0
    return 120.0


def nw_t(x: np.ndarray, lags: int = 3) -> float:
    x = np.asarray(x, dtype=float)
    m = x.mean()
    e = x - m
    t_n = len(x)
    s = float(np.sum(e ** 2))
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        s += 2.0 * w * float(np.sum(e[l:] * e[:-l]))
    se = np.sqrt((t_n / (t_n - 1.0)) * max(s, 1e-18)) / t_n
    return float(m / se)


def run_top100_portfolio(
    df: pd.DataFrame,
    score_col: str | None,
    end_year: int = 2025,
    fund_usd_m: float = 20.0,
) -> pd.DataFrame:
    """Monthly top-20% (or full Top-100 EW if score_col is None) on Top-100 liquid shares."""
    sub = df[df["formation_date"].dt.year <= end_year].copy()
    dates = sorted(sub["formation_date"].unique())
    rows, prev_w, last = [], {}, {}
    aum = fund_usd_m * 25e9

    for dt in dates:
        g = sub[sub["formation_date"] == dt].nlargest(100, "adtv_60d_med").copy()
        for tk, ad, vr in zip(g["ticker"], g["adtv_60d_med"], g["vol_raw"]):
            last[tk] = (ad, vr)

        if score_col is None:
            sel = g
        else:
            n_sel = max(5, int(np.floor(0.20 * len(g))))
            sel = g.sort_values([score_col, "ticker"], ascending=[False, True]).head(n_sel)

        new_w = {t: 1.0 / len(sel) for t in sel["ticker"]}
        t_cost = imp_cost = to_1w = 0.0
        g_set = set(g["ticker"])
        if prev_w:
            for t in (set(prev_w) | set(new_w)):
                dw = abs(new_w.get(t, 0.0) - prev_w.get(t, 0.0))
                if dw == 0.0:
                    continue
                to_1w += dw / 2.0
                ad, vr = last.get(t, (3e9, 0.025))
                if pd.isna(ad) or ad <= 0:
                    ad = 3e9
                if pd.isna(vr):
                    vr = 0.025
                bps = 50.0 if t not in g_set else tiered_bps(ad)
                t_cost += dw * (bps / 1e4)
                imp_cost += dw * (0.0020 + 1.0 * vr * np.sqrt(dw * aum / ad))

        gross = float(sel["ret_next_1m"].mean())
        rf = float(sel["RF"].iloc[0])
        r_map = dict(zip(sel["ticker"], sel["ret_next_1m"]))
        tot = sum(w * (1.0 + r_map[t]) for t, w in new_w.items())
        prev_w = {t: w * (1.0 + r_map[t]) / tot for t, w in new_w.items()}
        rows.append((dt, gross, gross - t_cost, gross - imp_cost, rf, to_1w))

    return pd.DataFrame(rows, columns=["dt", "gross", "net_tiered", "net_imp", "rf", "to"])


def ann_and_sharpe(series: pd.Series, rf: pd.Series) -> tuple[float, float]:
    ann = float(series.mean() * 1200.0)
    ex = series - rf
    sr = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(12.0))
    return ann, sr


def main() -> None:
    pa = pd.read_parquet(DIAG / "arm_a_oos_predictions.parquet")
    pb = pd.read_parquet(DIAG / "arm_b_oos_predictions.parquet")
    pbn = pd.read_parquet(DIAG / "arm_b_naive_oos_predictions.parquet")
    pan = pd.read_parquet(CLEAN / "panel_arm_b_nonfin.parquet")[["formation_date", "ticker", "vol_60d"]].rename(columns={"vol_60d": "vol_raw"})
    rf_df = pd.read_parquet(CLEAN / "vn_ff4_monthly.parquet")[["formation_date", "RF"]]

    for d in (pa, pb, pbn, pan, rf_df):
        d["formation_date"] = pd.to_datetime(d["formation_date"])

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        return df.merge(pan, on=["formation_date", "ticker"], how="left").merge(rf_df, on="formation_date", how="left")

    pa, pb, pbn = prep(pa), prep(pb), prep(pbn)

    # Benchmark: simply holding Top-100 liquid shares EW
    bm_23 = run_top100_portfolio(pbn, None, end_year=2023, fund_usd_m=20.0)
    bm_25 = run_top100_portfolio(pb, None, end_year=2025, fund_usd_m=20.0)
    bm_23_gross, _ = ann_and_sharpe(bm_23["gross"], bm_23["rf"])
    bm_25_gross, _ = ann_and_sharpe(bm_25["gross"], bm_25["rf"])
    bm_25_imp20, bm_25_sr20 = ann_and_sharpe(bm_25["net_imp"], bm_25["rf"])

    models = [
        ("score_nonml", "Fixed Rule"),
        ("score_elasticnet", "Elastic Net"),
        ("score_histgbdt", "Boosted Trees"),
    ]

    records = []
    for sc, label in models:
        r23 = run_top100_portfolio(pbn, sc, end_year=2023, fund_usd_m=20.0)
        r25 = run_top100_portfolio(pbn, sc, end_year=2025, fund_usd_m=20.0)
        rpit5 = run_top100_portfolio(pb, sc, end_year=2025, fund_usd_m=5.0)
        rpit20 = run_top100_portfolio(pb, sc, end_year=2025, fund_usd_m=20.0)
        rann20 = run_top100_portfolio(pa, sc, end_year=2025, fund_usd_m=20.0)

        a1, s1 = ann_and_sharpe(r23["gross"], r23["rf"])
        a2, s2 = ann_and_sharpe(r25["gross"], r25["rf"])
        a3, s3 = ann_and_sharpe(rpit20["net_tiered"], rpit20["rf"])
        a4, s4 = ann_and_sharpe(rpit5["net_imp"], rpit5["rf"])
        a5, s5 = ann_and_sharpe(rpit20["net_imp"], rpit20["rf"])
        a_ann_tiered, _ = ann_and_sharpe(rann20["net_tiered"], rann20["rf"])

        diff_series = (rpit20["net_tiered"] - rann20["net_tiered"]).to_numpy()
        diff_ann = float(diff_series.mean() * 1200.0)
        diff_t = nw_t(diff_series)

        records.append({
            "model": label,
            "s1_tran2023_gross": a1, "s1_sr": s1,
            "s2_ext2025_gross": a2, "s2_sr": s2,
            "s3_pit_tiered_net": a3, "s3_sr": s3,
            "s4_usd5m_impact": a4, "s4_sr": s4,
            "s5_usd20m_impact": a5, "s5_sr": s5,
            "annual_baseline_tiered": a_ann_tiered,
            "qtr_minus_ann_tiered": diff_ann,
            "qtr_minus_ann_t": diff_t,
            "top100_ew_2023_gross": bm_23_gross,
            "top100_ew_2025_gross": bm_25_gross,
            "top100_ew_2025_imp20": bm_25_imp20,
        })

    out_df = pd.DataFrame(records)
    out_csv = TABLES / "table_exploratory_tran2026_bridge.csv"
    out_df.to_csv(out_csv, index=False)
    print(out_df[["model", "s1_tran2023_gross", "s2_ext2025_gross", "s3_pit_tiered_net", "s4_usd5m_impact", "s5_usd20m_impact", "qtr_minus_ann_tiered", "qtr_minus_ann_t", "top100_ew_2025_imp20"]].to_string(index=False))

    # --- Plot Figure 5.6 (Two-panel editorial bridge: B&W + Red #B91C1C, sharp 90 deg) ---
    fig, (ax1, ax2) = canvas(3.15, 1, 2, gridspec_kw={"width_ratios": [1.52, 1.0], "wspace": 0.30})
    fig.subplots_adjust(left=0.08, right=0.975, top=0.85, bottom=0.22)

    # Panel A: Step-down line trajectory across 5 protocol layers (Top-100 liquid shares)
    x_steps = np.arange(5)
    x_labels = [
        "1. Pre-2024\nGross (0 bps)\nUnadj. timing",
        "2. Extend\nthrough\n2024–2025",
        "3. Add PIT\nfloors +\ntiered costs",
        "4. USD 5M\nsquare-root\nimpact",
        "5. USD 20M\nsquare-root\nimpact",
    ]

    styles = {
        "Fixed Rule":    {"color": "#595959", "ls": "--", "marker": "s", "lw": 1.6, "ms": 4.8},
        "Elastic Net":   {"color": INK,       "ls": "-",  "marker": "o", "lw": 2.1, "ms": 5.2},
        "Boosted Trees": {"color": ACCENT,    "ls": "-",  "marker": "D", "lw": 1.9, "ms": 4.8},
    }

    # Horizontal benchmark: simply holding Top-100 EW after USD 20M impact
    ax1.axhline(bm_25_imp20, color="#7A7A7A", lw=1.0, ls=":", zorder=1)
    ax1.text(4.68, bm_25_imp20 + 1.1, f"Hold Top-100 EW:\n{bm_25_imp20:.1f}% (USD 20M)",
             fontsize=6.7, color=GREY, ha="right", va="bottom", style="italic", linespacing=1.15)

    ax1.axhline(0.0, color=HAIR, lw=0.8, zorder=0)

    for _, r in out_df.iterrows():
        m = r["model"]
        ys = [r["s1_tran2023_gross"], r["s2_ext2025_gross"], r["s3_pit_tiered_net"], r["s4_usd5m_impact"], r["s5_usd20m_impact"]]
        st = styles[m]
        ax1.plot(x_steps, ys, label=m, zorder=3, **st)

    # Direct end-point annotations (clean, non-overlapping)
    en_r = out_df[out_df["model"] == "Elastic Net"].iloc[0]
    fr_r = out_df[out_df["model"] == "Fixed Rule"].iloc[0]
    bt_r = out_df[out_df["model"] == "Boosted Trees"].iloc[0]

    # Start annotations
    ax1.text(0.0, fr_r["s1_tran2023_gross"] + 1.3, f"{fr_r['s1_tran2023_gross']:.1f}%", fontsize=7.0, color="#595959", ha="center", va="bottom", fontweight="bold")
    ax1.text(0.0, en_r["s1_tran2023_gross"] - 2.3, f"{en_r['s1_tran2023_gross']:.1f}%", fontsize=7.0, color=INK, ha="center", va="top", fontweight="bold")

    # End annotations (Step 5: USD 20M)
    ax1.text(4.10, en_r["s5_usd20m_impact"] + 1.2, f"{en_r['s5_usd20m_impact']:.1f}%", fontsize=7.2, color=INK, ha="left", va="center", fontweight="bold")
    ax1.text(4.10, fr_r["s5_usd20m_impact"] - 1.4, f"{fr_r['s5_usd20m_impact']:.1f}%", fontsize=7.0, color="#595959", ha="left", va="center")
    ax1.text(4.10, bt_r["s5_usd20m_impact"] + 0.3, f"{bt_r['s5_usd20m_impact']:.1f}%", fontsize=7.2, color=ACCENT, ha="left", va="center", fontweight="bold")

    ax1.set_xticks(x_steps)
    ax1.set_xticklabels(x_labels, fontsize=7.0, color=INK)
    ax1.set_xlim(-0.35, 4.78)
    ax1.set_ylim(-4, 38)
    ax1.set_ylabel("Annualised return (%/yr)", fontsize=8.0, color=INK)
    quiet(ax1, grid="y", left=True)
    panel_title(ax1, "A. Step-down on Top-100 liquid shares", x=0.0)
    ax1.legend(frameon=False, loc="lower left", fontsize=7.2, handlelength=2.0, borderaxespad=0.2)

    # Panel B: Total Net Return vs Actual Quarterly-Minus-Annual Increment (Top-100, Tiered)
    y_pos = np.arange(3)
    h = 0.34
    totals = out_df["s3_pit_tiered_net"].to_numpy()
    incrs = out_df["qtr_minus_ann_tiered"].to_numpy()
    ts = out_df["qtr_minus_ann_t"].to_numpy()
    m_names = out_df["model"].tolist()

    ax2.axvline(0.0, color=INK, lw=0.8, zorder=2)
    ax2.barh(y_pos + h / 2, totals, height=h, color="#D0D0D0", edgecolor="#595959", linewidth=0.7, label="Total Quarterly net", zorder=2)
    inc_cols = [INK if v >= 0 else ACCENT for v in incrs]
    ax2.barh(y_pos - h / 2, incrs, height=h, color=inc_cols, edgecolor="none", label="Quarterly − Annual (all |t|<2)", zorder=3)

    for idx, (tot, inc, tv) in enumerate(zip(totals, incrs, ts)):
        ax2.text(tot + 0.7, idx + h / 2, f"{tot:.1f}%", fontsize=7.0, color=GREY, ha="left", va="center")
        if inc >= 0:
            ax2.text(inc + 0.7, idx - h / 2, f"{inc:+.1f} (t={tv:.2f})", fontsize=7.0, color=INK, ha="left", va="center", fontweight="bold")
        else:
            ax2.text(inc + 0.7, idx - h / 2, f"{inc:+.1f} (t={tv:.2f})", fontsize=7.0, color=ACCENT, ha="left", va="center", fontweight="bold")

    # Adjust Boosted Trees negative bar label to right of 0 so it never clips left edge
    ax2.texts[-1].set_position((0.7, 2 - h / 2))
    ax2.texts[-1].set_ha("left")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m_names, fontsize=7.6, color=INK)
    ax2.set_ylim(3.05, -0.55)
    ax2.set_xlim(-7.0, 38.5)
    ax2.set_xlabel("Annual return / spread (%/yr or pts)", fontsize=7.4, color=INK)
    quiet(ax2, grid="x", left=False)
    ax2.spines["bottom"].set_color(PALE)
    panel_title(ax2, "B. Total net vs. quarterly spread", x=0.0)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.01), fontsize=6.7, borderaxespad=0.1)

    save(
        fig,
        "fig5_6_tran2026_bridge.png",
        "exploratory benchmark bridge on frozen HOSE OOS predictions (2020–2025; Tran et al., 2026 protocol check).",
    )
    print("Generated fig5_6_tran2026_bridge.png")


if __name__ == "__main__":
    main()
