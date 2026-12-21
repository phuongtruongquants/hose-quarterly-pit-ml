"""Figures 2.1 to 4.3, redrawn so that each shows one idea. Reads frozen outputs only; recomputes no result."""
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from story_figure_style import ACCENT, GREY, HAIR, INK, PALE, ROOT, TABLES, canvas, panel_title, quiet, save, signed

MINUS = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))


def fig2_1():
    """The path a quarterly figure must survive, as five graphic-header questions."""
    import matplotlib.patches as mpatches

    fig, ax = canvas(2.05)
    ax.set(xlim=(0, 100), ylim=(0, 38))
    ax.axis("off")

    ax.text(
        0.5, 37.2,
        "Conceptual framework: five sequential tests from corporate filing to CIO budget decision",
        fontsize=9.3, fontweight="bold", color=INK, ha="left", va="top",
    )

    steps = [
        ("01", "INPUTS",    "Same shares and\ndates; only the\naccounts differ.",         "Matched design", False),
        ("02", "RANKING",   "Do quarterly\naccounts order\nshares better?",              "H1, H4",         False),
        ("03", "FRICTIONS", "Do timing,\nliquidity or regimes\nchange the edge?",        "H2, H3",         False),
        ("04", "VALUE",     "Is anything left\nafter costs and\nfactor risk?",           "H0, H1",         False),
        ("05", "DECISION",  "Should a fund\npay for it, and\nat what scale?",            "CIO Playbook",   True),
    ]

    w = 17.6
    gap = 2.75
    y_bot, y_top = 8.0, 32.0
    hdr_h = 6.2
    hy = y_top - hdr_h
    y_mid = (y_bot + y_top) / 2.0

    for i, (num, head, body, tag, accent) in enumerate(steps):
        x = 0.5 + i * (w + gap)
        hdr_bg = ACCENT if accent else "#1A1A1A"
        badge_bg = "#7F1D1D" if accent else "#000000"
        edge = ACCENT if accent else "#262626"
        tint = "#FDF5F5" if accent else "white"
        lw = 1.2 if accent else 0.9

        # Card body + bold solid graphic header band
        ax.add_patch(mpatches.Rectangle((x, y_bot), w, y_top - y_bot, facecolor=tint, edgecolor=edge, linewidth=lw, zorder=1))
        ax.add_patch(mpatches.Rectangle((x, hy), w, hdr_h, facecolor=hdr_bg, edgecolor=edge, linewidth=lw, zorder=2))

        badge_w = 4.2
        ax.add_patch(mpatches.Rectangle((x, hy), badge_w, hdr_h, facecolor=badge_bg, edgecolor="none", zorder=3))
        hdr_cy = hy + hdr_h * 0.5
        ax.text(x + badge_w / 2.0, hdr_cy, num, fontsize=8.8, fontweight="bold", color="white", ha="center", va="center", zorder=4)
        ax.text(x + badge_w + 0.9, hdr_cy, head, fontsize=7.6, fontweight="bold", color="white", ha="left", va="center", zorder=4)

        # Body text centred cleanly between header and tag divider
        ax.text(x + 1.0, (hy + y_bot + 5.0) / 2.0, body, fontsize=7.1, color=INK, ha="left", va="center", linespacing=1.35, zorder=4)

        # Bottom hypothesis/tag strip inside card
        ax.plot([x + 0.9, x + w - 0.9], [y_bot + 5.0, y_bot + 5.0], color=HAIR, lw=0.65, zorder=2)
        tag_col = ACCENT if accent else GREY
        ax.text(x + 1.0, y_bot + 2.5, tag, fontsize=6.9, fontweight="bold" if accent or tag.startswith("H") else "normal",
                color=tag_col, ha="left", va="center", zorder=4)

        # Sharp arrow between cards
        if i < 4:
            arr_col = ACCENT if i == 3 else INK
            ax.annotate("", xy=(x + w + gap - 0.15, y_mid), xytext=(x + w + 0.15, y_mid),
                        arrowprops=dict(arrowstyle="-|>", color=arr_col, lw=1.2 if i == 3 else 1.0, mutation_scale=8.2))

    # Bottom verification bar
    ax.add_patch(mpatches.Rectangle((0.5, 0.8), 99.0, 4.8, facecolor="#F3F3F3", edgecolor=HAIR, linewidth=0.8, zorder=1))
    ax.plot([0.5, 0.5], [0.8, 5.6], color=INK, lw=2.6, solid_capstyle="butt", zorder=3)
    ax.text(
        1.8, 3.2,
        "Beneath every step:   Is the profit stored in the database the figure investors first saw?   Verified across 198 original filings.",
        fontsize=7.1, color="#262626", ha="left", va="center", zorder=4,
    )
    save(fig, "fig2_1_path_tested.png", "author's conceptual framework (Chapter 2).")


def fig3_1():
    """One square per input: the arms differ only in the accounting squares."""
    fig, ax = canvas(2.35)
    rows = [("Market-Only Reference", [(8, "none"), (1, PALE)]), ("Baseline Arm", [(8, "none"), (12, GREY)]), ("Quarterly Arm", [(8, "none"), (12, ACCENT), (3, ACCENT)])]
    for y, (name, groups) in zip((2, 1, 0), rows):
        ax.text(-0.5, y, name, ha="right", va="center", fontweight="bold" if y < 2 else "normal")
        x = 0
        for k, (n, col) in enumerate(groups):
            for _ in range(n):
                ax.add_patch(__import__("matplotlib").patches.Rectangle((x, y - 0.27), 0.78, 0.54, facecolor="white" if col == "none" or k == 2 else col, edgecolor=GREY if col == "none" else col, lw=1.1))
                x += 1
            x += 0.5
        ax.text(x + 0.1, y, f"{sum(n for n, _ in groups)}", va="center", fontweight="bold")
    for x0, txt, col in ((0, "8 price, size and\nliquidity measures", INK), (8.5, "12 accounting ratios:\nannual or quarterly", INK), (21, "3 on timing\nand novelty", INK)):
        ax.text(x0, 2.62, txt, va="bottom", color=col, linespacing=1.15)
    ax.set(xlim=(-7.8, 26.0), ylim=(-0.5, 3.5)); ax.axis("off")
    save(fig, "fig3_1_what_each_arm_knows.png", "author's design (Table 3.1). The Market-Only Reference uses one valuation ratio.")


def fig4_1():
    """150 randomly drawn filings as dots, then the case where a profit became a loss."""
    a = pd.read_csv(TABLES / "table_posthoc_random_audit_150.csv")
    fig, (ax, bx) = canvas(3.5, 2, 1, height_ratios=[1.5, 1]); fig.subplots_adjust(hspace=0.5)
    for top, name in ((7.2, "Reviewed or audited"), (3, "Unaudited")):
        g = a[a["tag"].eq(name)]; k, m = int(g["revised"].sum()), len(g)
        for i in range(m):
            ax.plot(i // 3, top - i % 3, "o", ms=6.6, mfc=ACCENT if i < k else "white", mec=ACCENT if i < k else INK, mew=0.8)
        ax.text(-1, top - 1, name, ha="right", va="center"); ax.text((m + 2) // 3 + 0.3, top - 1, f"{k} of {m}", va="center", fontweight="bold", color=ACCENT if k else INK)
    ax.set(xlim=(-11.5, 38), ylim=(0.3, 8)); ax.axis("off")
    panel_title(ax, "150 filings drawn at random: red dots are profits the database has since replaced")
    r = a[a["ticker"].eq("ANV") & a["quarter"].eq("2024-Q2")].iloc[0]; first = r.first_filing_npat_vnd / 1e9; now = first * (1 + r.difference_pct / 100)
    for y, v, label in ((1, first, "First filing, July 2024"), (0, now, "In the database, after the review")):
        bx.barh(y, v, height=0.42, color=INK if y else ACCENT); bx.text(v + (0.4 if v > 0 else -0.4), y, signed(v), va="center", ha="left" if v > 0 else "right", fontweight="bold", color=INK if y else ACCENT)
        bx.text(-21.5, y, label, va="center")
    bx.axvline(0, color=GREY, lw=0.8); bx.set(xlim=(-21.7, 22), ylim=(-0.6, 1.6)); bx.axis("off")
    panel_title(bx, "One of them: ANV's profit for the second quarter of 2024, billion VND")
    save(fig, "fig4_1_database_rewrites_history.png", "author's random audit, fiscal 2018\u20132025 (Table 4.1, Appendix E.5).")


def fig4_2():
    """Net return by arm, and the gain with its interval, on shared rows."""
    d = pd.read_csv(TABLES / "table_posthoc_model_design_checks.csv")
    d = d[d["check"].eq("Annual refit (primary)")].set_index("model")
    base = pd.read_csv(TABLES / "table_arm_a_v2_nonfin_full.csv")["net_ret_tiered_ann"].to_numpy() * 100
    qtr = pd.read_csv(TABLES / "table_arm_b_nonfin_full.csv")["net_ret_tiered_ann"].to_numpy() * 100
    names = ["Fixed Rule", "Elastic Net", "Boosted Trees"]
    assert np.allclose(qtr - base, [d.loc[m, "net_gap"] for m in names], atol=0.01)
    fig, (ax, bx) = canvas(2.75, 1, 2, width_ratios=[1.15, 1]); fig.subplots_adjust(left=0.145, wspace=0.1, top=0.9)
    for y, m, b, q in zip((2, 1, 0), names, base, qtr):
        ax.plot([b, q], [y, y], color=PALE, lw=2, zorder=1)
        ax.plot(b, y, "o", ms=8, color=GREY); ax.plot(q, y, "o", ms=8, color=ACCENT)
        lo, hi = sorted(((b, "right"), (q, "right")))[0][0], max(b, q)
        ax.text(lo - 0.35, y, f"{lo:.1f}", ha="right", va="center"); ax.text(hi + 0.35, y, f"{hi:.1f}", ha="left", va="center")
        r = d.loc[m]
        bx.plot([r.ci_low, r.ci_high], [y, y], color=ACCENT, lw=1.8, solid_capstyle="butt"); bx.plot(r.net_gap, y, "o", ms=8, color=ACCENT)
        bx.text(r.net_gap, y + 0.2, signed(r.net_gap), ha="center", va="bottom", fontweight="bold")
    ax.axvline(19.83, color=GREY, lw=1, ls=(0, (5, 3)), ymax=0.9); ax.text(19.83, -0.72, "All shares held equally: 19.8", ha="center", va="top", color=GREY)
    ax.plot(16.2, 2.68, "o", ms=6, color=GREY); ax.text(16.45, 2.68, "Annual accounts", va="center"); ax.plot(20.4, 2.68, "o", ms=6, color=ACCENT); ax.text(20.65, 2.68, "Quarterly", va="center")
    ax.set(xlim=(15.6, 25.2), ylim=(-0.6, 2.95), yticks=[2, 1, 0], yticklabels=names, xticks=[]); bx.set(xlim=(-8, 10), ylim=(-0.6, 2.95), yticks=[], xticks=[-5, 0, 5])
    bx.xaxis.set_major_formatter(MINUS); bx.axvline(0, color=INK, lw=0.8)
    quiet(ax); quiet(bx, "x"); ax.spines["bottom"].set_visible(False); bx.spines["bottom"].set_visible(False)
    panel_title(ax, "Net return, % a year"); panel_title(bx, "Gain, points (95% interval)")
    save(fig, "fig4_2_gain_by_model.png", "author's calculations, 72 months, 2020–2025, after tiered costs.")


def fig4_3():
    """Wealth and drawdown for four holdings only."""
    q = pd.read_csv(TABLES / "arm_b_monthly_score_elasticnet.csv", parse_dates=["formation_date"])
    b = pd.read_csv(TABLES / "arm_a_v2_monthly_score_elasticnet.csv")
    u = pd.read_csv(TABLES / "table_posthoc_universe_net_monthly.csv")
    ends_m = (q.formation_date.dt.to_period("M") + 1).dt.to_timestamp("M")
    dates = [q.formation_date[0]] + list(ends_m)
    lines = [("VN-Index", q.vni_ret, PALE, 1.6), ("All shares", u.net_ret_tiered, GREY, 1.4), ("Annual accounts", b.net_ret_tiered, INK, 1.6), ("Quarterly accounts", q.net_ret_tiered, ACCENT, 2.2)]
    fig, (ax, bx) = canvas(4.0, 2, 1, sharex=True, height_ratios=[1.7, 1]); fig.subplots_adjust(left=0.05, right=0.765, top=0.93, hspace=0.3)
    ends = {}
    for name, r, col, lw in lines:
        w = np.r_[1, np.cumprod(1 + r.to_numpy())]; dd = (w / np.maximum.accumulate(w) - 1) * 100
        ax.plot(dates, w, color=col, lw=lw); ends[name] = w[-1]
        if name != "All shares":
            bx.plot(dates, dd, color=col, lw=lw)
    for name, _, col, _ in lines:
        ax.plot([dates[-1]], [ends[name]], "o", ms=4.5, color=col)
        ax.annotate(f"{name}  {ends[name]:.2f}", (dates[-1], ends[name]), (8, 0), textcoords="offset points", va="center", fontweight="bold" if col == ACCENT else "normal")
    ax.set(ylim=(0.5, 3.8), yticks=[1, 2, 3]); bx.set(ylim=(-52, 2), yticks=[0, -20, -40]); bx.yaxis.set_major_formatter(MINUS)
    quiet(ax, "y"); quiet(bx, "y"); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="y", colors=GREY); bx.tick_params(axis="y", colors=GREY)
    panel_title(ax, "Value of 1 dong invested at the end of January 2020"); panel_title(bx, "Fall from the previous peak, %")
    save(fig, "fig4_3_wealth_and_falls.png", "author's calculations, Elastic Net, after tiered costs; VN-Index excludes dividends.")


if __name__ == "__main__":
    for f in (fig2_1, fig3_1, fig4_1, fig4_2, fig4_3):
        f()
        print("drawn", f.__name__)
