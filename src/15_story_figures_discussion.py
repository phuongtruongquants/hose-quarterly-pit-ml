"""Figures 4.4 to 5.2, redrawn so that each shows one idea. Reads frozen outputs only; recomputes no result."""
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from story_figure_style import ACCENT, DIAG, GREY, HAIR, INK, PALE, TABLES, canvas, panel_title, quiet, save, signed

MINUS = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))
CHECKS = pd.read_csv(TABLES / "table_posthoc_model_design_checks.csv")


def _primary():
    r = CHECKS[CHECKS["check"].eq("Annual refit (primary)") & CHECKS["model"].eq("Elastic Net")].iloc[0]
    return r.net_gap, r.ci_low, r.ci_high


def fig4_4():
    """Elastic Net gain by condition, with intervals."""
    d = pd.concat([pd.read_csv(TABLES / f) for f in ("table_h2_conditional_splits.csv", "table_h3_liquidity_cost_matrix.csv")])
    d = d[d["method"].str.contains("Elastic")]
    pick = [("Report age", "Stale-Annual", "Old annual report"), ("", "Fresh-Annual", "Fresh annual report"), ("News content", "High Quarterly Nov", "Far from the annual"), ("", "Low Quarterly Nov", "Close to the annual"),
            ("Earlier price move", "High Pre-Drift", "Large"), ("", "Low Pre-Drift", "Small"), ("Liquidity", "Low Liquidity", "Less traded half"), ("", "High Liquidity", "More traded half"),
            ("Period", "2020-2021", "2020–21"), ("", "2022-2023", "2022–23"), ("", "2024-2025", "2024–25")]
    fig, ax = canvas(3.9)
    y, ticks = 0, []
    m, lo, hi = _primary()
    ax.axvspan(lo, hi, color=ACCENT, alpha=0.08, lw=0); ax.text(m, 0.85, f"All months: {signed(m)}", ha="center", va="bottom", color=INK)
    ax.plot([m, m], [0.7, -14.6], color=ACCENT, lw=1, ls=(0, (5, 3)))
    for group, key, label in pick:
        r = d[d["window"].str.contains(key, regex=False)].iloc[0]
        y -= 1.45 if group and ticks else 1
        ax.plot([r.delta_net_tiered_ci_lo_ann * 100, r.delta_net_tiered_ci_hi_ann * 100], [y, y], color=GREY, lw=1.4, solid_capstyle="butt")
        ax.plot(r.delta_net_tiered_ann * 100, y, "o", ms=7, color=INK)
        ax.text(-22.6, y, label, va="center")
        if group:
            ax.text(-34, y, group, va="center", fontweight="bold")
        ax.text(20.2, y, signed(r.delta_net_tiered_ann * 100), va="center", ha="right")
        ticks.append(y)
    ax.axvline(0, color=INK, lw=0.8, ymax=0.9)
    ax.set(xlim=(-34.2, 20.5), ylim=(y - 0.8, 2), yticks=[], xticks=[-10, -5, 0, 5, 10, 15]); ax.xaxis.set_major_formatter(MINUS)
    quiet(ax, "x"); ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Gain from quarterly data, points a year (95% interval)", x=0.68)
    save(fig, "fig4_4_gain_by_condition.png", "author's calculations, Elastic Net (Table 4.3). Shaded band: interval for all months.")


def fig4_5():
    """Ranking skill and net return as the model gets more flexible."""
    q = pd.read_csv(TABLES / "table_arm_b_nonfin_full.csv")
    a = pd.read_csv(TABLES / "table_arm_a_v2_nonfin_full.csv")
    fig, axes = canvas(2.6, 1, 2); fig.subplots_adjust(wspace=0.16, top=0.88, bottom=0.14)
    names = ["Fixed\nRule", "Elastic\nNet", "Boosted\nTrees"]
    for ax, col, k, fmt, title, lim in ((axes[0], "mean_rank_ic", 1, "{:.3f}", "Ranking skill (Rank IC)", (0, 0.062)), (axes[1], "net_ret_tiered_ann", 100, "{:.1f}", "Net return, % a year", (12, 26.5))):
        for d, c, lw, dy in ((a, GREY, 1.4, -13), (q, ACCENT, 2, 9)):
            v = d[col].to_numpy() * k
            ax.plot([0, 1, 2], v, "-o", color=c, lw=lw, ms=7)
            if c == ACCENT:
                for x, z in enumerate(v):
                    ax.annotate(fmt.format(z), (x, z), (0, -15 if (x == 2) else dy), textcoords="offset points", ha="center", fontweight="bold")
        ax.set(xlim=(-0.35, 2.35 if k == 1 else 2.65), ylim=lim, xticks=[0, 1, 2], xticklabels=names, yticks=[]); quiet(ax); ax.tick_params(axis="x", colors=INK); panel_title(ax, title)
    axes[1].axhline(19.83, color=GREY, lw=1, ls=(0, (5, 3))); axes[1].text(1.16, 19.55, "All shares: 19.8", ha="center", va="top", color=GREY)
    axes[0].annotate("", (2.2, 0.004), (-0.2, 0.004), arrowprops=dict(arrowstyle="-|>", color=PALE, lw=0.9)); axes[0].text(1, 0.006, "more flexible", ha="center", color=GREY)
    axes[1].plot(-0.22, 13.4, "o", ms=6, color=ACCENT); axes[1].text(-0.1, 13.4, "Quarterly", va="center"); axes[1].plot(0.85, 13.4, "o", ms=6, color=GREY); axes[1].text(0.97, 13.4, "Annual accounts", va="center")
    save(fig, "fig4_5_flexibility.png", "author's calculations, 2020–2025 (Table 4.2). None of these gaps is reliable after adjustment.")


def fig5_1():
    """Elastic Net's gain followed from shares to budget, for a USD 5 million fund."""
    net, lo, hi = _primary()
    legs = pd.read_csv(TABLES / "table_tier3_portfolio_legs.csv").query("model == 'Elastic Net'").set_index("leg")["ann_pct"]
    gross, weak = legs["top_fifth_gross"], legs["bottom_fifth_avoided_gross"]
    full, lean = net - 2.4, net - 1.2
    fig, ax = canvas(3.0)
    rows = [(4, weak, "Weak shares it flags", "cannot be sold short"), (3, gross, "Strong shares it buys", "before costs"), (2, net, "After trading costs", ""), (1, lean, "After data costs", "USD 5 million fund, lean to full")]
    for y, v, name, sub in rows:
        ax.text(-11.4, y + (0.14 if sub else 0), name, va="center", fontweight="bold")
        if sub:
            ax.text(-11.4, y - 0.23, sub, va="center", color=GREY, fontsize=8.8)
    ax.add_patch(Rectangle((0, 3.76), weak, 0.48, facecolor="white", edgecolor=GREY, lw=1, ls=(0, (3, 2)))); ax.text(weak + 0.2, 4, signed(weak), va="center", color=GREY)
    for y, v in ((3, gross), (2, net)):
        ax.barh(y, v, height=0.48, color=ACCENT)
    ax.text(gross + 0.2, 3, signed(gross), va="center", fontweight="bold")
    ax.plot([lo, hi], [2, 2], color=INK, lw=1.4); [ax.plot([x, x], [1.88, 2.12], color=INK, lw=1.4) for x in (lo, hi)]
    ax.text(net + 0.15, 2.36, signed(net), va="bottom", ha="center", fontweight="bold"); ax.text(hi + 0.25, 2, "the doubt: " + signed(lo, 2) + " to " + signed(hi, 2), va="center")
    ax.barh(1, lean, height=0.48, color=ACCENT, alpha=0.35); ax.barh(1, full, height=0.48, color=ACCENT); ax.text(lean + 0.2, 1, f"{signed(full)} to {signed(lean)}", va="center", fontweight="bold")
    ax.axvline(0, color=INK, lw=0.8, ymin=0.02, ymax=0.95); ax.set(xlim=(-11.5, 14.6), ylim=(0.45, 4.55)); ax.axis("off")
    save(fig, "fig5_1_where_the_value_goes.png", "author's calculations, Elastic Net, points a year, quarterly minus annual (Tables 4.2 and 6.2).")


def fig5_2():
    """Every Elastic Net set-up tried, as one dot each."""
    grid = pd.read_csv(TABLES / "table_posthoc_penalty_grid.csv"); grid = np.sort(grid.loc[grid["valid"], "net_gap"].to_numpy()); assert len(grid) == 15
    g = lambda c: float(CHECKS[CHECKS["check"].eq(c) & CHECKS["comparison"].eq("Quarterly - Baseline") & CHECKS["model"].eq("Elastic Net")]["net_gap"].iloc[0])
    main, monthly, orig, refit = g("Annual refit (primary)"), g("Monthly refit"), g("ADTV >= 3bn, original model"), g("ADTV >= 3bn, refitted model")
    labels = pd.read_csv(TABLES.parents[1] / "diagnostics_rank_regression" / "results" / "03_regression_target_comparison.csv")
    labels = np.sort(labels.loc[labels["model"].eq("ElasticNet Reg"), "delta_net_ann_pct"].to_numpy()); assert len(labels) == 4
    fig, ax = canvas(3.3)
    rows = [(4, [main], "The main test"), (3, list(labels), "Model predicts the return or its rank"), (2, [monthly], "Model refitted monthly, not yearly"), (1, list(grid), "15 settings of the model's penalty"), (0, [refit, orig], "Only well-traded shares")]
    for y, vals, name in rows:
        ax.plot([-5.6, 7], [y, y], color=HAIR, lw=0.7, zorder=0); ax.text(-15.6, y, name, va="center", fontweight="bold" if y == 4 else "normal")
        ax.plot(vals, [y] * len(vals), "o", ms=8, mfc=ACCENT, mec="white", mew=0.8, alpha=0.8 if len(vals) > 2 else 1)
    ax.text(main, 4.2, signed(main), ha="center", va="bottom", fontweight="bold"); ax.text(labels[0], 3.2, signed(labels[0]), ha="center", va="bottom"); ax.text(labels[-1], 3.2, signed(labels[-1]), ha="center", va="bottom"); ax.text(monthly, 2.2, signed(monthly), ha="center", va="bottom")
    ax.text(grid[0], 1.2, signed(grid[0]), ha="center", va="bottom"); ax.text(grid[-1], 1.2, signed(grid[-1]), ha="center", va="bottom")
    ax.text(refit, 0.2, signed(refit), ha="center", va="bottom"); ax.text(orig, 0.2, signed(orig), ha="center", va="bottom")
    ax.text(refit, -0.22, "model relearns\non them alone", ha="center", va="top", color=GREY, fontsize=8.8, linespacing=1.1); ax.text(orig, -0.22, "model learns\nfrom all shares", ha="center", va="top", color=GREY, fontsize=8.8, linespacing=1.1)
    ax.axvline(0, color=INK, lw=0.8, ymin=0.17, ymax=0.94); ax.text(0, -0.75, "no gain", ha="center", va="top", color=GREY)
    ax.set(xlim=(-15.7, 7.4), ylim=(-1.1, 4.7)); ax.axis("off")
    save(fig, "fig5_2_one_question_many_answers.png", "author's calculations, Elastic Net, points a year after costs (Tables 4.2 and 4.5).")


if __name__ == "__main__":
    for f in (fig4_4, fig4_5, fig5_1, fig5_2):
        f()
        print("drawn", f.__name__)
