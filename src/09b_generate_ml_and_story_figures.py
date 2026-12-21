"""Generate two high-impact editorial figures in matching Economist / FT palette:
  1. Figure 3.1 (fig3_1_ml_feature_architecture.png):
     Four Input Groups and the Portfolio Scoring Pipeline
  2. Figure 4.6 (fig4_5_ml_drivers_and_t2_reality.png):
     Panel A: Average Elastic Net weights (mean and range across six annual fits)
     Panel B: Post-hoc check of buying two sessions after release
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

NAVY = "#1B365D"
STEEL = "#4A7FB5"
TERRACOTTA = "#C85A3F"
TEAL = "#2A8C82"
SLATE_DARK = "#1F2937"
SLATE_MID = "#4B5563"
SLATE_LIGHT = "#CBD5E1"
BG_SOFT = "#F8FAFC"


def _add_footer(fig, text: str) -> None:
    fig.text(0.02, 0.015, text, fontsize=7.6, color=SLATE_MID, ha="left", style="italic")


def plot_fig3_1_ml_feature_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    fig.suptitle(
        "Figure 3.1: Four Input Groups and the Portfolio Scoring Pipeline",
        fontsize=12.4, fontweight="bold", color=NAVY, x=0.025, y=0.965, ha="left",
    )
    fig.text(
        0.025, 0.915,
        "How market trading data and financial statements enter the Market-Only (9), Baseline Annual (20), and Quarterly (+PIT, 23) arms",
        fontsize=9.1, color=SLATE_MID, ha="left",
    )

    pillars = [
        (
            2.0, "1. Price Momentum & Risk", "(5 Market Signals)", NAVY, "#F3F6FA",
            "• 1-, 3-, 6- & 12-month returns\n• 60-day daily price volatility\n\nUsed in:\n✓ Market-Only   ✓ Baseline   ✓ Quarterly",
        ),
        (
            26.5, "2. Size, Liquidity & Value", "(4–5 Signals)", STEEL, "#F4F8FC",
            "• Market capitalisation (log)\n• 60-day traded value (ADTV)\n• 60-day share turnover\n• Book-to-Market (P/B) & neg.-equity flag*\n\nUsed in: ✓ All 3 Arms (*not Market-Only)",
        ),
        (
            51.0, "3. Profitability & Health", "(10 Accounting Ratios)", TEAL, "#F2FAF9",
            "• ROE, Net Margin, Gross Profit/Assets\n• Operating Cash Flow/Assets & Accruals\n• Debt/Assets, Asset & Revenue Growth\n• Earnings Surprise (SUE/Assets)\n\nBaseline: Audited Annual | Quarterly: PIT TTM",
        ),
        (
            75.5, "4. Timeliness & Novelty", "(3 Quarterly-Only Signals)", TERRACOTTA, "#FFF8F6",
            "• Quarterly minus Annual ROE gap\n• Quarterly minus Annual Margin gap\n• Report Age (days since period end)\n\nUsed in:\n✗ Market-Only   ✗ Baseline   ✓ Quarterly Only",
        ),
    ]

    for x0, title, sub, edge, bg, body in pillars:
        box = FancyBboxPatch(
            (x0, 50), 22.5, 36,
            boxstyle="round,pad=0.6,rounding_size=1.8",
            linewidth=1.6, edgecolor=edge, facecolor=bg,
        )
        ax.add_patch(box)
        ax.text(x0 + 11.25, 83.8, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=edge)
        ax.text(x0 + 11.25, 79.4, sub, ha="center", va="top", fontsize=7.8, fontweight="bold", color=SLATE_MID)
        ax.plot([x0 + 1.5, x0 + 21.0], [76.2, 76.2], color=SLATE_LIGHT, lw=0.9)
        ax.text(x0 + 1.3, 74.0, body, ha="left", va="top", fontsize=7.6, color=SLATE_DARK, linespacing=1.45)
        ax.annotate("", xy=(x0 + 11.25, 42.5), xytext=(x0 + 11.25, 49.4),
                    arrowprops=dict(arrowstyle="-|>", color=edge, lw=1.4))

    # Middle standardisation bar
    std_box = FancyBboxPatch(
        (2.0, 32.5), 96.0, 9.2,
        boxstyle="round,pad=0.5,rounding_size=1.4",
        linewidth=1.4, edgecolor=NAVY, facecolor="#EEF2F7",
    )
    ax.add_patch(std_box)
    ax.text(
        50.0, 37.1,
        "Month-End Cross-Sectional Standardisation:  Every continuous criterion is converted into a centred percentile rank [-1, +1] across eligible HOSE firms (removing outliers)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY,
    )

    # Bottom 3 scoring engines -> Portfolio box
    engines = [
        (2.0, "Engine 1: Fixed Scoring Rule", "Equal weights set by the researcher:\nvalue, quality, momentum & low volatility", SLATE_MID),
        (27.0, "Engine 2: Elastic Net (Primary ML)", "Learns penalised linear weights from past data;\ncan shrink weak or overlapping ratios", NAVY),
        (52.0, "Engine 3: Shallow Boosted Trees", "Depth 2–3 nonlinear split interactions\n(averaged across 10 seeds; tests H4 complexity)", TERRACOTTA),
    ]
    for x0, etitle, edesc, ec in engines:
        ax.annotate("", xy=(x0 + 11.5, 25.0), xytext=(x0 + 11.5, 31.8),
                    arrowprops=dict(arrowstyle="-|>", color=ec, lw=1.3))
        ebox = FancyBboxPatch(
            (x0, 9.5), 23.0, 15.0,
            boxstyle="round,pad=0.5,rounding_size=1.5",
            linewidth=1.5, edgecolor=ec, facecolor="white",
        )
        ax.add_patch(ebox)
        ax.text(x0 + 11.5, 22.3, etitle, ha="center", va="top", fontsize=8.2, fontweight="bold", color=ec)
        ax.text(x0 + 11.5, 16.5, edesc, ha="center", va="center", fontsize=7.4, color=SLATE_DARK, linespacing=1.35)

    # Arrow from engines into final Portfolio Box
    # All three engines feed the same portfolio rule: a collector line runs beneath the engine boxes.
    for x0, _, _, ec in engines:
        ax.plot([x0 + 11.5, x0 + 11.5], [5.6, 8.9], color=ec, lw=1.3)
    ax.plot([13.5, 88.25], [5.6, 5.6], color=NAVY, lw=1.5)
    ax.annotate("", xy=(88.25, 9.0), xytext=(88.25, 5.6), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
    pbox = FancyBboxPatch(
        (78.5, 9.5), 19.5, 15.0,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        linewidth=1.8, edgecolor=NAVY, facecolor=NAVY,
    )
    ax.add_patch(pbox)
    ax.text(88.25, 21.8, "Portfolio Output", ha="center", va="top", fontsize=8.8, fontweight="bold", color="white")
    ax.text(
        88.25, 15.2,
        "Score every share monthly\nBuy Top 20% (Q5)\nEqual weight",
        ha="center", va="center", fontsize=7.7, color="#E2E8F0", linespacing=1.4,
    )

    _add_footer(fig, "Source: Author's methodological design (full technical variable identifiers and econometric formulas documented in Appendix D).")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.05)
    fig.savefig(FIG_DIR / "fig3_1_ml_feature_architecture.png", dpi=300, facecolor="white")
    plt.close(fig)


def plot_fig4_5_ml_drivers_and_t2_reality() -> None:
    att = pd.read_csv(TABLE_DIR / "thesis_table_4_6a_feature_attribution.csv")
    t2 = pd.read_csv(TABLE_DIR / "table_posthoc_t2_feasibility.csv")

    en = att[att["model"] == "Elastic Net Logistic"].copy()
    name_map = {
        "bm_q": "Book-to-Market (Value)",
        "turnover_60d": "Share Turnover (60d)",
        "neg_equity_flag_q": "Negative-Equity Flag (mostly 2020)",
        "debt_to_assets_q": "Debt / Total Assets",
        "net_margin_ttm": "Net Profit Margin (TTM)",
        "cfo_assets_ttm": "Operating Cash Flow / Assets",
        "log_adtv_60d": "Daily Liquidity (Log ADTV)",
        "vol_60d": "60-Day Price Volatility",
        "gp_assets_ttm": "Gross Profit / Assets (TTM)",
        "roe_ttm": "Residual ROE (TTM)",
    }
    en["label"] = en["feature"].map(name_map).fillna(en["feature"])
    en = en.sort_values("mean_val", ascending=True).reset_index(drop=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Elastic Net Top 10 Learned Feature Weights (Buy vs Avoid)
    for ax in (ax0, ax1):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D1D5DB")
        ax.spines["bottom"].set_color("#D1D5DB")
        ax.set_axisbelow(True)

    ax0.grid(axis="x", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.7)
    y = np.arange(len(en))
    vals = en["mean_val"].values
    clrs = [NAVY if v > 0 else TERRACOTTA for v in vals]

    ax0.axvline(0, color=SLATE_DARK, linewidth=1.0)
    ax0.barh(y, vals, height=0.62, color=clrs, alpha=0.92)
    folds = pd.read_csv(ROOT / "data" / "diagnostics" / "fold_feature_attribution_v2.csv")
    folds = folds[folds["arm"].str.startswith("Arm B") & (folds["metric"] == "standardized_rank_coef")]
    span = folds.groupby("feature")["value"].agg(["min", "max"])
    x_left = -0.47
    for i, (feat, v) in enumerate(zip(en["feature"], vals)):
        lo, hi = span.loc[feat, "min"], span.loc[feat, "max"]
        ax0.plot([max(lo, x_left), hi], [i, i], color=SLATE_DARK, lw=1.3, solid_capstyle="butt")
        if lo < x_left:
            ax0.annotate("", xy=(x_left, i), xytext=(x_left + 0.03, i), arrowprops=dict(arrowstyle="-|>", color=SLATE_DARK, lw=1.3))
            ax0.text(x_left + 0.005, i + 0.36, f"{lo:+.2f} in 2020", fontsize=7.2, color=SLATE_MID, ha="left", va="bottom")
        clr = NAVY if v > 0 else TERRACOTTA
        ax0.text(max(hi, 0) + 0.012, i, f"{v:+.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=clr)

    ax0.set_yticks(y)
    ax0.set_yticklabels(en["label"], fontsize=8.3)
    ax0.set_xlim(-0.49, 0.36)
    ax0.set_xlabel("Standardised Elastic Net Coefficient (6-Fold Mean, 2020–2025)", fontsize=8.4, color=SLATE_DARK)
    ax0.set_title("A. Average Elastic Net Weights, with Range Across Six Annual Fits", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=8)

    ax0.text(0.985, 0.20, "Right of zero raises a score;\nleft lowers it. Lines: lowest to\nhighest year. Association,\nnot cause.",
             transform=ax0.transAxes, ha="right", va="bottom", fontsize=7.4, color=SLATE_DARK,
             bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_SOFT, edgecolor=SLATE_LIGHT, lw=0.9))

    # Panel B: Post-Hoc Long-Only T+2 Event-Driven Feasibility Check
    ax1.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.7)
    # All five slices in Appendix E.2
    keep = [0, 1, 2, 3, 4]
    sub = t2.iloc[keep].reset_index(drop=True)
    x_lbls = [
        "2017–25\n(>=1B)\nRT: 91 bps",
        "2020–25\n(>=1B)\nRT: 87 bps",
        "2020–25\n(>=3B)\nRT: 64 bps",
        f"2024–25\n(>=1B)\nRT: {t2.iloc[3]['mean_rt_tiered_bps']:.0f} bps",
        "2024–25\n(>=3B)\nRT: 61 bps",
    ]
    xb = np.arange(len(sub))
    w = 0.34
    gross = sub["q5_gross_vs_ew_pct"].values
    net_t = sub["q5_net_tiered_pct"].values
    t_vals = sub["month_cluster_t_tiered"].values

    ax1.axhline(0, color=SLATE_DARK, linewidth=1.0)
    ax1.bar(xb - w / 2, gross, width=w, color=STEEL, alpha=0.85, label="Long-Only Q5 Gross vs. Market")
    net_clrs = [TERRACOTTA if v < 0 else "#94A3B8" for v in net_t]
    nb = ax1.bar(xb + w / 2, net_t, width=w, color=net_clrs, edgecolor=SLATE_DARK, linewidth=0.7, label="Net After Tiered Round-Trip Costs")
    for idx_b, v in enumerate(net_t):
        if v >= 0:
            nb[idx_b].set_hatch("//")

    for i in range(len(sub)):
        g_v, n_v, tv = gross[i], net_t[i], t_vals[i]
        if g_v >= 0:
            ax1.text(xb[i] - w / 2, g_v + 0.04, f"{g_v:+.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=STEEL)
        else:
            ax1.text(xb[i] - w / 2 - 0.08, g_v - 0.04, f"{g_v:+.2f}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color=STEEL)

        if n_v >= 0:
            ax1.text(xb[i] + w / 2 + 0.19, n_v + 0.02, f"{n_v:+.2f}%\n(NS)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=SLATE_MID)
        else:
            ax1.text(xb[i] + w / 2, n_v - 0.05, f"{n_v:+.2f}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color=TERRACOTTA)

    ax1.text(
        0.03, 0.04,
        "No slice shows a reliable net gain.\nMuch of the drift sits in low-surprise shares\nthat cannot be shorted (-0.50% to -0.88%).",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=7.3, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F6", edgecolor=TERRACOTTA, lw=0.9),
    )

    ax1.set_xticks(xb)
    ax1.set_xticklabels(x_lbls, fontsize=8.0)
    ax1.set_ylim(-1.15, 1.48)
    ax1.set_ylabel("20-Day Holding Return vs. HOSE Non-Fin Market (%)", fontsize=8.4, color=SLATE_DARK)
    ax1.set_title("B. Post-Hoc Check: Buying Two Sessions After Release", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Figure 4.6: Elastic Net Weights and the Post-Hoc T+2 Check",
        fontsize=12.4, fontweight="bold", color=NAVY, x=0.025, y=0.97, ha="left",
    )
    fig.text(
        0.025, 0.915,
        "Left: Standardised Elastic Net feature weights across 6 walk-forward folds. Right: Post-hoc Long-Only Q5 [+2, +20] excess return before & after round-trip costs.",
        fontsize=9.0, color=SLATE_MID, ha="left",
    )
    _add_footer(fig, "Source: Author's HOSE non-financial panel (2017–2025; Appendix E.2 post-hoc feasibility check, run after results were known).")
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.89])
    fig.savefig(FIG_DIR / "fig4_5_ml_drivers_and_t2_reality.png", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    plot_fig3_1_ml_feature_architecture()
    plot_fig4_5_ml_drivers_and_t2_reality()
    print("Generated fig3_1_ml_feature_architecture.png and fig4_5_ml_drivers_and_t2_reality.png cleanly!")


if __name__ == "__main__":
    main()
