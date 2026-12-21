"""Figure 5.4: net return after price impact, portfolio revised monthly against once a year (Appendix E.16)."""
import pandas as pd

from story_figure_style import ACCENT, GREY, HAIR, INK, TABLES, canvas, quiet, save, signed

ROWS = (("Fixed Rule", "Fixed Rule"), ("Elastic Net", "Elastic Net"), ("Boosted Trees", "Boosted Trees"), ("All shares in the tier", "Hold every share"))


def fig5_4():
    t = pd.read_csv(TABLES / "table_posthoc_rebalancing.csv")
    t = t[t["arm"].eq("Q")].set_index(["fund_usd_m", "portfolio", "months_held"])["net"]
    fig, axes = canvas(2.7, 1, 2, sharey=True, gridspec_kw={"width_ratios": [67, 44]})  # both panels share one scale
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.05, wspace=0.04)
    for ax, usd in zip(axes, (20.0, 50.0)):
        left = -41 if usd == 20.0 else -18
        for i, (key, label) in enumerate(ROWS):
            y, month, year = -i, t[(usd, key, 1)], t[(usd, key, 12)]
            ax.plot([month, year], [y, y], color=HAIR, lw=5, solid_capstyle="butt", zorder=1)
            ax.plot(month, y, "o", color=GREY, ms=8, mec="white", mew=1, zorder=3)
            ax.plot(year, y, "o", color=ACCENT, ms=8, mec="white", mew=1, zorder=4)
            ax.text(month - 1.5, y, signed(month, 0), ha="right", va="center", color=GREY, zorder=2, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.text(year + 1.5, y, signed(year, 0), ha="left", va="center", color=ACCENT, fontweight="bold")
            if usd == 20.0:
                ax.text(left, y, label, ha="left", va="center")
        ax.plot([0, 0], [-3.4, 0.35], color=INK, lw=0.7, zorder=0)
        if usd == 20.0:
            ax.text(t[(usd, "Fixed Rule", 1)] + 4, 0.42, "every month", ha="right", va="bottom", color=GREY)
            ax.text(t[(usd, "Fixed Rule", 12)] - 5, 0.42, "once a year", ha="left", va="bottom", color=ACCENT)
        ax.set(xlim=(left, 26), ylim=(-3.5, 0.95), xticks=[], yticks=[])
        ax.text(-16 if usd == 20.0 else -17, 1.22, f"USD {usd:.0f} million fund", fontweight="bold", ha="left", va="bottom")
        quiet(ax)
        ax.spines["bottom"].set_visible(False)
    save(fig, "fig5_4_trading_less.png", "author's calculations, Quarterly Arm, % a year after price impact (Section 4.5, Table 6.2).")


if __name__ == "__main__":
    fig5_4()
    print("drawn")
