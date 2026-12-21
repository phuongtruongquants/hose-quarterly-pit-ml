"""Figures 4.6, 4.7 and 5.2: the analyst's fixed rule against the learning model (Quarterly Arm).

In these three figures the accent colour marks Elastic Net and dark grey marks the Fixed Rule.
Reads the tables written by src/16_posthoc_rule_versus_model_holdings.py; computes nothing new.
"""
import pandas as pd
from matplotlib.patches import Rectangle

from story_figure_style import ACCENT, GREY, HAIR, INK, PALE, TABLES, canvas, quiet, save, signed

RULE = "#4D4D4D"
SIGNALS = [  # (input, what the rule rewards)
    ("roe_ttm", "Higher return on equity"), ("gp_assets_ttm", "Higher gross profit to assets"), ("net_margin_ttm", "Higher net margin"),
    ("cfo_assets_ttm", "More operating cash flow"), ("accruals_ttm", "Profit backed by cash"), ("debt_to_assets_q", "Lower liabilities"),
    ("npat_sue_assets_q", "Profit up on a year earlier"), ("bm_q", "Cheap against book value"),
    ("ret_6m", "Price up over 6 months"), ("ret_12m_skip1m", "Price up over 12 months"), ("ret_1m", "Price down last month"),
    ("vol_60d", "Calmer price"), ("log_adtv_60d", "More money traded"),
]


def fig4_6():
    """Learned weight measured in the rule's own direction: right of zero agrees, left contradicts."""
    w = pd.read_csv(TABLES / "table_posthoc_rule_versus_model_weights.csv", index_col="feature")
    years = [c for c in w.columns if c.isdigit()]
    fig, ax = canvas(4.1)
    y = 14.6
    for i, (k, label) in enumerate(SIGNALS):
        if i in (0, 8):
            y -= 0.75
            ax.text(-0.80, y, "From the financial statements" if i == 0 else "From the share price", color=GREY, fontsize=8.8, va="center")
            y -= 0.85
        v = w.loc[k, years].astype(float) * w.loc[k, "rule_sign"]
        against = bool((v < 0).all())
        ax.plot([v.min(), v.max()], [y, y], color=PALE, lw=4, solid_capstyle="butt")
        ax.plot(v.mean(), y, "o", ms=7.5, color=ACCENT if against else RULE)
        ax.text(-0.77, y, label, va="center", fontweight="bold" if against else "normal")
        ax.text(0.395, y, signed(v.mean(), 2), va="center", ha="right", fontweight="bold" if against else "normal")
        y -= 1.0
    ax.axvline(0, color=INK, lw=0.8, ymax=0.93)
    ax.text(-0.012, 14.75, "contradicts the rule", ha="right", color=GREY); ax.text(0.012, 14.75, "agrees with the rule", ha="left", color=GREY)
    ax.set(xlim=(-0.805, 0.40), ylim=(y + 0.4, 15.3), yticks=[], xticks=[]); quiet(ax); ax.spines["bottom"].set_visible(False)
    save(fig, "fig4_6_rule_versus_learned_weights.png", "author's calculations. Dot: average of six yearly fits; bar: lowest to highest. Red: against the rule in every fit.")


def fig4_7():
    """How many shares the two lists share, and what the unshared ones look like."""
    h = pd.read_csv(TABLES / "table_posthoc_rule_versus_model_holdings.csv", index_col=0)
    o = pd.read_csv(TABLES / "table_posthoc_rule_versus_model_overlap.csv", index_col=0)["value"]
    names = pd.read_csv(TABLES / "table_posthoc_rule_versus_model_names.csv")
    both = o["n_both"]; only = o["n_selected"] - both
    fig, (top, ax) = canvas(3.7, 2, 1, gridspec_kw={"height_ratios": [1, 4.6], "hspace": 0.0})
    for x0, wd, col in ((0, only, RULE), (only + 0.25, both - 0.5, PALE), (only + both, only, ACCENT)):
        top.add_patch(Rectangle((x0, 0), wd, 0.5, facecolor=col, edgecolor="none"))
    top.text(0, 0.72, f"Only on the rule's list: {only:.0f} shares", fontweight="bold", va="bottom")
    top.text(only + both / 2, 0.72, f"On both: {both:.0f}", ha="center", va="bottom")
    top.text(2 * only + both, 0.72, f"Only on the model's list: {only:.0f} shares", fontweight="bold", ha="right", va="bottom")
    top.text(0, -0.2, "most often " + ", ".join(names["rule_only"]), color=GREY, fontsize=8.8, va="top")
    top.text(2 * only + both, -0.2, "most often " + ", ".join(names["en_only"]), color=GREY, fontsize=8.8, va="top", ha="right")
    top.set(xlim=(0, 2 * only + both), ylim=(-0.75, 1.3)); top.axis("off")
    rows = [("roe_ttm", "Return on equity"), ("cfo_assets_ttm", "Operating cash flow"), ("debt_to_assets_q", "Liabilities to assets"),
            ("bm_q", "Cheapness (book to market)"), ("log_mcap", "Company size"), ("log_adtv_60d", "Money traded each day")]
    for y, (k, label) in zip(range(len(rows), 0, -1), rows):
        a, b = h.loc[k, "rule_only"], h.loc[k, "en_only"]
        ax.plot([a, b], [y, y], color=PALE, lw=2.2, zorder=1)
        ax.plot(a, y, "o", ms=8, color=RULE, zorder=2); ax.plot(b, y, "o", ms=8, color=ACCENT, zorder=2)
        ax.text(-1.52, y, label, va="center")
        if y == len(rows):
            for x, t in ((a, "rule only"), (b, "model only")):
                ax.text(x, y + 0.34, t, ha="center", color=GREY, fontsize=8.8, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.axvline(0, color=INK, lw=0.8)
    ax.set(xlim=(-1.53, 0.86), ylim=(0.4, len(rows) + 0.75), yticks=[], xticks=[-0.5, 0, 0.5]); ax.set_xticklabels(["lower than most", "the typical share", "higher than most"])
    quiet(ax, grid="x"); ax.spines["bottom"].set_visible(False)
    save(fig, "fig4_7_two_lists.png", "author's calculations, average month, post-hoc. Grey dot: shares only the rule chose; red: only the model.")


def fig5_2():
    """Net return of each list by formation year (returns run February to January)."""
    t = pd.read_csv(TABLES / "table_posthoc_rule_versus_model_by_year.csv", index_col="year")
    fig, ax = canvas(2.9)
    for i, (yr, r) in enumerate(t.iterrows()):
        for dx, v, col in ((-0.2, r["rule_net"], RULE), (0.2, r["en_net"], ACCENT)):
            ax.bar(i + dx, v, width=0.36, color=col)
            ax.text(i + dx, v + (3 if v >= 0 else -3), signed(v, 0), ha="center", va="bottom" if v >= 0 else "top", fontweight="bold" if (yr == 2021 and col == ACCENT) else "normal")
    ax.axhline(0, color=INK, lw=0.8)
    ax.add_patch(Rectangle((2.55, 96), 0.13, 7, facecolor=RULE)); ax.text(2.74, 99.5, "Fixed Rule", va="center")
    ax.add_patch(Rectangle((2.55, 82), 0.13, 7, facecolor=ACCENT)); ax.text(2.74, 85.5, "Elastic Net", va="center")
    ax.set(xlim=(-0.6, 5.6), ylim=(-42, 124), xticks=range(len(t)), yticks=[]); ax.set_xticklabels(t.index)
    quiet(ax); ax.spines["bottom"].set_visible(False)
    save(fig, "fig5_2_lead_came_from_one_year.png", "author's calculations, Quarterly Arm, % return after trading costs. Each year's portfolios earn from February to January.")


if __name__ == "__main__":
    fig4_6(); fig4_7(); fig5_2()
    print("saved Figures 4.6, 4.7 and 5.2")
