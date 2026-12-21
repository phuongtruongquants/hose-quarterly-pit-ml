"""Generate six new 300-DPI editorial figures matching story_figure_style.py.

Figures produced in outputs/figures/:
  1. fig1_1_research_roadmap.png       (Chapter 1, Figure 1.1)
  2. fig3_2_hose_universe_anatomy.png  (Chapter 3, Figure 3.1)
  3. fig3_3_filing_lag_vs_circular96.png (Chapter 3, Figure 3.2)
  4. fig4_8_yearly_oos_heatmap.png     (Chapter 4, Figure 4.4)
  5. fig4_4_event_time_pead_curve.png  (Chapter 4, Figure 4.5)
  6. fig6_1_cio_decision_flowchart.png (Chapter 6, Figure 6.1)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm

from story_figure_style import (
    ROOT, TABLES, FIGS, WIDTH,
    ACCENT, INK, GREY, PALE, HAIR,
    canvas, quiet, panel_title, save, signed,
)

SOFT_RED = "#FBF0F0"
SOFT_GREY = "#F5F5F5"
RED_INK = "#B91C1C"
DARK_RED = "#7F1D1D"
MID_GREY = "#7A7A7A"
LIGHT_GREY = "#D6D6D6"


# ---------------------------------------------------------------------------
# 1. Figure 1.1 — Research Roadmap (Chapter 1)
# ---------------------------------------------------------------------------
def make_fig1_1_roadmap() -> None:
    fig, ax = canvas(2.85)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 49)
    ax.axis("off")

    ax.text(
        0.5, 48.2,
        "Research architecture: two empirical tracks converging on a scale-gated CIO decision",
        fontsize=9.6, fontweight="bold", color=INK, ha="left", va="top",
    )

    y_bot, y_top = 8.4, 42.4
    y_mid = (y_bot + y_top) / 2.0

    def draw_card(x: float, y: float, w: float, h: float, step: str, title: str, ch: str,
                  lines: list[str], accent: bool = False, tint: str = "white",
                  header_h: float = 6.6) -> None:
        hdr_bg = ACCENT if accent else "#1A1A1A"
        edge = ACCENT if accent else "#262626"
        lw = 1.2 if accent else 0.9

        # Card body
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=tint, edgecolor=edge, linewidth=lw, zorder=1))
        # Bold solid graphic header band
        hy = y + h - header_h
        ax.add_patch(mpatches.Rectangle((x, hy), w, header_h, facecolor=hdr_bg, edgecolor=edge, linewidth=lw, zorder=2))

        # Oversized graphic step number + crisp title inside header band
        hdr_cy = hy + header_h * 0.50
        # Subtle step badge block on left of header
        badge_w = 4.4 if len(step) == 2 else 3.8
        badge_bg = DARK_RED if accent else "#000000"
        ax.add_patch(mpatches.Rectangle((x, hy), badge_w, header_h, facecolor=badge_bg, edgecolor="none", zorder=3))
        ax.text(x + badge_w / 2.0, hdr_cy, step, fontsize=9.2, fontweight="bold", color="white",
                ha="center", va="center", zorder=4)

        ax.text(x + badge_w + 1.0, hdr_cy + (0.9 if header_h > 5.8 else 0.0), title,
                fontsize=8.3 if header_h > 5.8 else 8.1, fontweight="bold", color="white",
                ha="left", va="center", zorder=4)
        if header_h > 5.8:
            ax.text(x + badge_w + 1.0, hy + 1.45, ch, fontsize=6.6, color="#E5E5E5" if not accent else "#FAD4D4",
                    ha="left", va="center", zorder=4)
        else:
            ax.text(x + w - 0.9, hdr_cy, ch, fontsize=6.8, color="#D8D8D8",
                    ha="right", va="center", zorder=4)

        # Body bullets spaced cleanly inside remaining area
        body_top = hy - 1.7
        body_bot = y + 1.8
        ys = [(body_top + body_bot) / 2.0] if len(lines) == 1 else np.linspace(body_top - 0.5, body_bot + 0.6, len(lines))
        for yi, ln in zip(ys, lines):
            ax.text(x + 1.0, yi, ln, fontsize=6.7, color=INK, ha="left", va="center", zorder=4)

    # 1. Framing (left column)
    draw_card(
        0.5, y_bot, 18.8, y_top - y_bot,
        "01", "FRAMING", "Chapters 1–2",
        [
            "• HOSE upgrade context",
            "• 34 scholarly studies",
            "• 3 Miles (2017) gaps",
            "• Hypotheses H0–H4",
            "• PIT budget: USD 67–91k",
        ],
        accent=False, tint="white", header_h=7.2,
    )

    # 2A & 2B. Two parallel empirical tracks (centre)
    track_h = 15.6
    y_a = y_top - track_h
    y_b = y_bot
    draw_card(
        22.7, y_a, 32.6, track_h,
        "2A", "TWO-STAGE PDF AUDIT", "Ch. 3–4",
        [
            "• 48 stratified + 150 random filings (198 total)",
            "• Checks FiinProX profits vs Circular 96 PDFs",
        ],
        accent=False, tint="#F8F8F8", header_h=5.2,
    )
    draw_card(
        22.7, y_b, 32.6, track_h,
        "2B", "MATCHED BACKTEST", "Ch. 3–4",
        [
            "• Annual Baseline vs +PIT Quarterly (2020–25)",
            "• 288 active + 51 delisted · Rule, EN & Trees",
        ],
        accent=False, tint="white", header_h=5.2,
    )

    # 3. Evaluation & Model Risk
    draw_card(
        58.7, y_bot, 19.0, y_top - y_bot,
        "03", "EVALUATION", "Chapters 4–5",
        [
            "• 3-tier inference & FDR",
            "• Tiered & impact costs",
            "• Local VN-FF4 alpha",
            "• Model-risk sensitivity",
            "• Cadence & risk design",
        ],
        accent=False, tint="white", header_h=7.2,
    )

    # 4. CIO Playbook (sole red accent block)
    draw_card(
        80.8, y_bot, 18.7, y_top - y_bot,
        "04", "PLAYBOOK", "Chapter 6",
        [
            "• Step 0: Model-Risk Gate",
            "• 3-Layer governance",
            "• USD 5M / 20M / 50M",
            "• Build-vs-buy verdicts",
            "• Prioritised agenda",
        ],
        accent=True, tint="#FDF5F5", header_h=7.2,
    )

    # Orthogonal connectors: 1 -> split to 2A & 2B
    ya_mid = y_a + track_h / 2.0
    yb_mid = y_b + track_h / 2.0
    x_s1 = 21.0
    ax.plot([19.3, x_s1], [y_mid, y_mid], color=INK, lw=1.05)
    ax.plot([x_s1, x_s1], [yb_mid, ya_mid], color=INK, lw=1.05)
    for yt in (ya_mid, yb_mid):
        ax.annotate("", xy=(22.6, yt), xytext=(x_s1, yt),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.05, mutation_scale=8.2))

    # Orthogonal connectors: 2A & 2B -> converge to 3
    x_s2 = 57.0
    ax.plot([55.3, x_s2], [ya_mid, ya_mid], color=INK, lw=1.05)
    ax.plot([55.3, x_s2], [yb_mid, yb_mid], color=INK, lw=1.05)
    ax.plot([x_s2, x_s2], [yb_mid, ya_mid], color=INK, lw=1.05)
    ax.annotate("", xy=(58.6, y_mid), xytext=(x_s2, y_mid),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.05, mutation_scale=8.2))

    # Connector: 3 -> 4 (editorial red into final decision)
    ax.annotate("", xy=(80.7, y_mid), xytext=(77.7, y_mid),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.35, mutation_scale=9.0))

    # Bottom verification foundation strip
    ax.add_patch(mpatches.Rectangle((0.5, 1.0), 99.0, 4.8, facecolor="#F3F3F3", edgecolor=HAIR, linewidth=0.8, zorder=1))
    ax.plot([0.5, 0.5], [1.0, 5.8], color=INK, lw=2.6, solid_capstyle="butt", zorder=3)
    ax.text(
        1.8, 3.4,
        "Verification foundation:   Proportionate ethics cleared (8 & 16 Dec 2026)   ·   32 automated zero-lookahead tests   ·   198 original filings audited",
        fontsize=7.0, color="#333333", ha="left", va="center", zorder=4,
    )

    save(fig, "fig1_1_research_roadmap.png", "author's research design aligned with Chapters 1–6.")


# ---------------------------------------------------------------------------
# 2. Figure 3.1 (file fig3_2_hose_universe_anatomy.png) — HOSE Universe & Sectors
# ---------------------------------------------------------------------------
def make_fig3_2_universe_anatomy() -> None:
    pa = pd.read_parquet(ROOT / "data/clean/panel_arm_a_nonfin_v2.parquet")
    mc = pd.read_parquet(ROOT / "data/clean/hose_company_master.parquet")
    dl = pd.read_parquet(ROOT / "data/clean/hose_delisted_clean.parquet")

    pa["yr"] = pd.to_datetime(pa["formation_date"]).dt.year
    dl["yr"] = pd.to_datetime(dl["formation_date"]).dt.year

    years = sorted(pa["yr"].unique())
    n_1b = [pa[pa["yr"] == y].groupby("formation_date")["ticker"].nunique().mean() for y in years]
    n_3b = [pa[(pa["yr"] == y) & (pa["adtv_60d_med"] >= 3e9)].groupby("formation_date")["ticker"].nunique().mean() for y in years]
    n_dl = [dl[(dl["yr"] == y) & (dl["adtv_60d_med"] >= 1e9)].groupby("formation_date")["ticker"].nunique().mean() for y in years]

    nf = mc[(mc["is_non_financial"] == True) & (mc["in_hose_market_parquet"] == True)].copy()
    en_map = {
        "Công nghiệp": "Industrials",
        "Hàng Tiêu dùng": "Consumer Goods",
        "Bất động sản": "Real Estate",
        "Nguyên vật liệu": "Basic Materials",
        "Tiện ích Cộng đồng": "Utilities",
        "Dịch vụ Tiêu dùng": "Consumer Services",
        "Dược phẩm và Y tế": "Health Care",
        "Công nghệ Thông tin": "Technology",
        "Dầu khí": "Oil & Gas",
    }
    nf["sector_en"] = nf["sector_group"].map(en_map).fillna(nf["sector_group"])
    sec_counts = nf["sector_en"].value_counts()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.96, top=0.84, bottom=0.14, wspace=0.46)

    # Left panel: investable count over time
    ax1.axvspan(2019.5, 2025.4, color=SOFT_GREY, zorder=0)
    ax1.text(2022.45, 245, "OOS test (2020–2025)", fontsize=7.5, color=GREY, ha="center", va="top")

    ax1.bar(years, n_dl, width=0.55, color=LIGHT_GREY, label="Delisted ≥ 1B", zorder=1)
    ax1.plot(years, n_1b, color=ACCENT, lw=2.0, marker="o", markersize=3.8, label="Active ≥ 1B", zorder=3)
    ax1.plot(years, n_3b, color=INK, lw=1.4, ls="--", marker="s", markersize=3.2, label="Active ≥ 3B", zorder=3)

    # Direct end labels
    ax1.text(2025.25, n_1b[-1] + 2, f"{n_1b[-1]:.0f}", fontsize=8.0, fontweight="bold", color=ACCENT, ha="left", va="center")
    ax1.text(2025.25, n_3b[-1] - 1, f"{n_3b[-1]:.0f}", fontsize=8.0, color=INK, ha="left", va="center")
    ax1.text(2021.0, n_1b[5] + 7, f"Peak {n_1b[5]:.0f}", fontsize=7.4, fontweight="bold", color=ACCENT, ha="center", va="bottom")

    ax1.set_xlim(2015.4, 2026.2)
    ax1.set_ylim(0, 255)
    ax1.set_xticks([2016, 2018, 2020, 2022, 2024])
    ax1.set_ylabel("Average firms per month", fontsize=8.5, color=GREY)
    quiet(ax1, grid="y")
    panel_title(ax1, "Eligible firms per month (2016–2025)")
    ax1.legend(frameon=False, fontsize=7.3, loc="upper left", bbox_to_anchor=(0.0, 0.99), handlelength=1.4, labelspacing=0.35)

    # Right panel: sector breakdown of 357 active non-financial firms
    secs = sec_counts.index[::-1]
    vals = sec_counts.values[::-1]
    colors = [ACCENT if s == "Real Estate" else MID_GREY for s in secs]
    y_pos = np.arange(len(secs))
    ax2.barh(y_pos, vals, height=0.64, color=colors)
    for y, v, s in zip(y_pos, vals, secs):
        ax2.text(v + 1.8, y, f"{v}", fontsize=8.0,
                 fontweight="bold" if s == "Real Estate" else "normal",
                 color=ACCENT if s == "Real Estate" else INK, va="center", ha="left")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(secs, fontsize=8.0)
    ax2.set_xlim(0, max(vals) + 18)
    ax2.set_xticks([0, 30, 60, 90])
    ax2.set_xlabel("Active non-financial firms", fontsize=8.5, color=GREY)
    quiet(ax2, grid="x")
    panel_title(ax2, f"Sector mix ({int(sec_counts.sum())} active firms)")

    save(fig, "fig3_2_hose_universe_anatomy.png",
         f"FiinProX and HOSE company master ({int(sec_counts.sum())} active non-financial firms; 288 entering ≥ VND 1B panel; 51 delisted).")


# ---------------------------------------------------------------------------
# 3. Figure 3.2 (file fig3_3_filing_lag_vs_circular96.png) — Filing Lag vs Circular 96
# ---------------------------------------------------------------------------
def make_fig3_3_filing_lag() -> None:
    qf = pd.read_parquet(ROOT / "data/clean/hose_quarterly_financials.parquet")
    bb = pd.read_parquet(ROOT / "data/clean/bloomberg_events_clean.parquet")
    qf["quarter_key"] = qf["fiscal_year"].astype(str) + "-" + qf["period"].astype(str)
    m = qf.merge(
        bb[["ticker", "quarter_key", "event_date"]].drop_duplicates(["ticker", "quarter_key"]),
        on=["ticker", "quarter_key"], how="inner",
    )
    m["lag"] = (pd.to_datetime(m["event_date"]) - pd.to_datetime(m["period_end"])).dt.days
    m = m[(m["lag"] >= 10) & (m["lag"] <= 120)].copy()

    quarters = ["Q4", "Q3", "Q2", "Q1"]
    fig, ax = canvas(2.85)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.83, bottom=0.16)

    # Statutory Circular 96 reference lines
    for d, lbl, col in [
        (30, "30d unaudited\nlimit", GREY),
        (60, "60d reviewed\nQ2 floor", ACCENT),
        (90, "90d audited\nQ4/FY floor", INK),
    ]:
        ax.axvline(d, color=col, ls="--", lw=1.0, zorder=1)
        ax.text(d + 1.2, 3.68, lbl, fontsize=7.6, color=col, fontweight="bold" if d >= 60 else "normal",
                ha="left", va="top")

    for idx, q in enumerate(quarters):
        s = m[m["period"] == q]["lag"]
        p10, p25, med, p75, p90 = s.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
        # 10th-90th range
        ax.plot([p10, p90], [idx, idx], color=PALE, lw=2.8, solid_capstyle="butt", zorder=2)
        # IQR 25th-75th
        ax.plot([p25, p75], [idx, idx], color=MID_GREY, lw=6.5, solid_capstyle="butt", zorder=3)
        # Median dot
        ax.scatter([med], [idx], color=ACCENT, s=48, zorder=4, edgecolors="white", linewidths=0.7)
        note = f"med {med:.0f}d (p90: {p90:.0f}d)"
        if q == "Q2":
            note += "  ·  95.99% held to ≥60d floor"
        elif q == "Q4":
            note += "  ·  18.81% audited held to ≥90d"
        ax.text(
            max(p90, med) + 2.2, idx, note, fontsize=7.7, color=INK, va="center", ha="left",
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        )

    ax.set_yticks(range(len(quarters)))
    ax.set_yticklabels(["Q4 (FYE)", "Q3", "Q2 (H1)", "Q1"], fontsize=8.8, fontweight="bold")
    ax.set_xlim(10, 132)
    ax.set_ylim(-0.55, 3.85)
    ax.set_xticks([15, 30, 45, 60, 75, 90, 105, 120])
    ax.set_xlabel("Calendar days from quarter-end to recorded release date", fontsize=8.5, color=GREY)
    quiet(ax, grid="x")
    panel_title(ax, "Recorded release lags (10th–90th, IQR, median) vs. Circular 96 statutory guardrails")

    save(fig, "fig3_3_filing_lag_vs_circular96.png",
         f"Bloomberg EVTS matched to FiinProX quarterly records ({len(m):,} matched lags, 10–120 days) and Circular 96/2020/TT-BTC.")


# ---------------------------------------------------------------------------
# 4. Figure 4.4 (file fig4_8_yearly_oos_heatmap.png) — Calendar-Year OOS Heatmap
# ---------------------------------------------------------------------------
def make_fig4_8_yearly_heatmap() -> None:
    series_specs = [
        ("VN-Index (price)", None),
        ("All eligible shares (net)", "outputs/tables/table_posthoc_universe_net_monthly.csv"),
        ("Baseline — Fixed Rule", "outputs/tables/arm_a_v2_monthly_score_nonml.csv"),
        ("Quarterly — Fixed Rule", "outputs/tables/arm_b_monthly_score_nonml.csv"),
        ("Baseline — Elastic Net", "outputs/tables/arm_a_v2_monthly_score_elasticnet.csv"),
        ("Quarterly — Elastic Net", "outputs/tables/arm_b_monthly_score_elasticnet.csv"),
        ("Baseline — Boosted Trees", "outputs/tables/arm_a_v2_monthly_score_histgbdt.csv"),
        ("Quarterly — Boosted Trees", "outputs/tables/arm_b_monthly_score_histgbdt.csv"),
    ]
    years = [2020, 2021, 2022, 2023, 2024, 2025]
    pa = pd.read_parquet(ROOT / "data/clean/panel_arm_a_nonfin_v2.parquet")
    vni = pa[["formation_date", "vni_ret_next_1m"]].drop_duplicates().sort_values("formation_date")
    vni = vni[pd.to_datetime(vni["formation_date"]).dt.year >= 2020].copy()
    vni["yr"] = pd.to_datetime(vni["formation_date"]).dt.year

    mat = []
    labels = []
    for lbl, rel in series_specs:
        labels.append(lbl)
        if rel is None:
            yr_map = vni.groupby("yr")["vni_ret_next_1m"].apply(lambda s: (np.prod(1 + s) - 1) * 100)
            cagr = (np.prod(1 + vni["vni_ret_next_1m"]) ** (12 / len(vni)) - 1) * 100
        else:
            df = pd.read_csv(ROOT / rel)
            df["yr"] = pd.to_datetime(df["formation_date"]).dt.year
            yr_map = df.groupby("yr")["net_ret_tiered"].apply(lambda s: (np.prod(1 + s) - 1) * 100)
            cagr = (np.prod(1 + df["net_ret_tiered"]) ** (12 / len(df)) - 1) * 100
        row = [float(yr_map[y]) for y in years] + [float(cagr)]
        mat.append(row)

    # Assert exact reconciliation against Table E.13c for Qtr Rule & Qtr EN
    assert abs(mat[3][0] - 47.8) < 0.1 and abs(mat[3][1] - 61.2) < 0.1
    assert abs(mat[5][1] - 108.8) < 0.1 and abs(mat[5][2] - (-27.7)) < 0.1

    data = np.array(mat)
    fig, ax = canvas(3.15)
    fig.subplots_adjust(left=0.31, right=0.985, top=0.84, bottom=0.06)

    # Editorial monochrome + crimson diverging palette: crimson red for negative, white at 0, charcoal for positive
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("bw_red_div", ["#B91C1C", "#F2D7D5", "#FFFFFF", "#D9D9D9", "#333333"])
    norm = TwoSlopeNorm(vmin=-45, vcenter=0, vmax=95)
    ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    # White gridlines + separator before CAGR column and after benchmarks
    for r in range(len(labels) + 1):
        lw = 1.8 if r == 2 else 0.8
        ax.axhline(r - 0.5, color="white", lw=lw)
    for c in range(len(years) + 2):
        lw = 2.0 if c == 6 else 0.8
        ax.axvline(c - 0.5, color="white", lw=lw)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_col = "white" if (val > 62 or val < -28) else INK
            weight = "bold" if (j == 6 or i == 5) else "normal"
            ax.text(j, i, f"{val:+.1f}%".replace("-", "−"), ha="center", va="center",
                    fontsize=8.0, fontweight=weight, color=txt_col)

    col_labels = [str(y) for y in years] + ["6-yr\nCAGR"]
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8.4, fontweight="bold", color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.3)
    for tick_lbl in ax.get_yticklabels():
        if tick_lbl.get_text().startswith("Quarterly"):
            tick_lbl.set_color(ACCENT)
            tick_lbl.set_fontweight("bold")
    ax.tick_params(length=0, pad=5)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    fig.text(0.01, 0.96, "Calendar-year compounded net returns across models and benchmarks (2020–2025)",
             fontsize=9.8, fontweight="bold", color=INK, ha="left", va="top")

    save(fig, "fig4_8_yearly_oos_heatmap.png",
         "author's calculations, compounded net returns after tiered costs (2020–2025); VN-Index excludes dividends.")


# ---------------------------------------------------------------------------
# 5. Figure 4.5 (file fig4_4_event_time_pead_curve.png) — Event-Time PEAD Curve
# ---------------------------------------------------------------------------
def make_fig4_4_pead_curve() -> None:
    # Reproduce exact event paths from src/06_build_aux_factors_and_nonfin_baseline.py
    hose_mkt = pd.read_parquet(ROOT / "data/clean/hose_daily_market.parquet")
    mc = pd.read_parquet(ROOT / "data/clean/hose_company_master.parquet")
    nf_tickers = set(mc[mc["is_non_financial"] == True]["ticker"])
    hose_nf = hose_mkt[hose_mkt["ticker"].isin(nf_tickers)].copy()
    vni_df = pd.read_parquet(ROOT / "data/clean/vn_indices_daily.parquet")
    bb_df = pd.read_parquet(ROOT / "data/clean/bloomberg_events_clean.parquet")

    vni = vni_df[vni_df["index_code"] == "VNINDEX"][["trade_date", "ret_index"]].rename(
        columns={"ret_index": "vni_ret"}
    )
    mkt = hose_nf[["ticker", "trade_date", "close_raw", "close_adj", "matched_val_vnd", "ret_adj"]].copy()
    mkt = mkt.sort_values(["ticker", "trade_date"])
    mkt["prior_days"] = mkt.groupby("ticker").cumcount() + 1
    mkt["adtv_60d_med"] = mkt.groupby("ticker")["matched_val_vnd"].transform(
        lambda s: s.rolling(60, min_periods=30).median()
    )
    mkt = mkt.merge(vni, on="trade_date", how="inner")
    mkt["abn_ret"] = np.where(mkt["ret_adj"].abs() <= 0.35, mkt["ret_adj"] - mkt["vni_ret"], np.nan)

    ticker_panels = {}
    for tk, g in mkt.groupby("ticker", sort=False):
        g = g.sort_values("trade_date").reset_index(drop=True)
        ticker_panels[tk] = {
            "dates": g["trade_date"].values,
            "abn_ret": g["abn_ret"].values,
            "close_raw": g["close_raw"].values,
            "prior_days": g["prior_days"].values,
            "adtv_60d_med": g["adtv_60d_med"].values,
        }

    ev = bb_df[
        bb_df["ticker"].isin(ticker_panels)
        & bb_df["period_code"].isin(["Q1", "Q2", "Q3", "Q4", "Y_PRELIM_Q4"])
        & bb_df["fiscal_year"].notna()
        & bb_df["actual_eps"].notna()
    ].copy()
    ev["event_year"] = ev["event_date"].dt.year
    ev = ev.sort_values(["ticker", "fiscal_year", "period_code", "event_date"]).drop_duplicates(
        subset=["ticker", "fiscal_year", "period_code"], keep="first"
    )
    lag = ev[["ticker", "fiscal_year", "period_code", "actual_eps"]].copy()
    lag["fiscal_year"] = lag["fiscal_year"] + 1
    lag = lag.rename(columns={"actual_eps": "actual_eps_lag4"})
    ev = ev.merge(lag, on=["ticker", "fiscal_year", "period_code"], how="left")
    ev["delta_eps"] = ev["actual_eps"] - ev["actual_eps_lag4"]
    ev = ev[(ev["event_year"] >= 2016) & (ev["event_year"] <= 2025)].copy()

    event_rows, car_paths = [], []
    for row in ev.itertuples(index=False):
        panel = ticker_panels.get(row.ticker)
        if panel is None or pd.isna(row.effective_trade_date):
            continue
        dates = panel["dates"]
        pos = int(np.searchsorted(dates, np.datetime64(row.effective_trade_date), side="left"))
        if pos < 21 or pos + 20 >= len(dates):
            continue
        if (pd.Timestamp(dates[pos]) - pd.Timestamp(row.effective_trade_date)).days > 5:
            continue
        pre_idx = pos - 21
        if panel["prior_days"][pre_idx] < 120:
            continue
        adtv_pre = panel["adtv_60d_med"][pre_idx]
        if np.isnan(adtv_pre) or adtv_pre < 1.0e9:
            continue
        price_pre = panel["close_raw"][pre_idx]
        if np.isnan(price_pre) or price_pre <= 0:
            continue
        win_abn = panel["abn_ret"][pos - 20 : pos + 21]
        if np.isnan(win_abn).sum() > 3:
            continue
        w = np.nan_to_num(win_abn, nan=0.0)
        event_rows.append({
            "event_year": row.event_year,
            "sue_price": row.delta_eps / price_pre if pd.notna(row.delta_eps) else np.nan,
            "car_pre": float(w[0:20].sum()),
            "car_react": float(w[20:22].sum()),
            "car_post": float(w[22:41].sum()),
        })
        car_paths.append(np.cumsum(w))

    edf = pd.DataFrame(event_rows)
    car_matrix = np.vstack(car_paths)
    edf["sue_quintile"] = np.nan
    for yr, idx in edf.groupby("event_year").groups.items():
        sub = edf.loc[idx, "sue_price"].dropna()
        if len(sub) >= 25:
            lo, hi = sub.quantile(0.01), sub.quantile(0.99)
            q = pd.qcut(sub.clip(lo, hi).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(float)
            edf.loc[q.index, "sue_quintile"] = q

    q5_mask = (edf["sue_quintile"] == 5).values
    q1_mask = (edf["sue_quintile"] == 1).values

    # Assert exact match to table_nonfin_event_drift.csv
    pre_sp = (edf.loc[q5_mask, "car_pre"].mean() - edf.loc[q1_mask, "car_pre"].mean()) * 100
    react_sp = (edf.loc[q5_mask, "car_react"].mean() - edf.loc[q1_mask, "car_react"].mean()) * 100
    post_sp = (edf.loc[q5_mask, "car_post"].mean() - edf.loc[q1_mask, "car_post"].mean()) * 100
    assert abs(pre_sp - 2.62) < 0.02, f"pre_sp={pre_sp:.3f}"
    assert abs(react_sp - 1.12) < 0.02, f"react_sp={react_sp:.3f}"
    assert abs(post_sp - 1.60) < 0.02, f"post_sp={post_sp:.3f}"

    days = np.arange(-20, 21)
    q5_path = car_matrix[q5_mask].mean(axis=0) * 100
    q1_path = car_matrix[q1_mask].mean(axis=0) * 100
    sp_path = q5_path - q1_path

    fig, ax = canvas(3.0)
    fig.subplots_adjust(left=0.09, right=0.84, top=0.83, bottom=0.16)

    # Shaded windows
    ax.axvspan(-20, -0.5, color=SOFT_GREY, zorder=0)
    ax.axvspan(1.5, 20, color=SOFT_RED, alpha=0.75, zorder=0)
    ax.axvline(0, color=INK, ls="--", lw=1.0, zorder=2)
    ax.axhline(0, color=PALE, lw=0.8, zorder=1)

    ax.plot(days, sp_path, color=ACCENT, lw=2.2, label="Q5 − Q1 spread", zorder=4)
    ax.plot(days, q5_path, color=INK, lw=1.6, ls="-", label="Highest surprise (Q5)", zorder=3)
    ax.plot(days, q1_path, color=GREY, lw=1.5, ls="--", label="Lowest surprise (Q1)", zorder=3)

    # Direct right-edge labels
    ax.text(20.6, sp_path[-1], f"Q5 − Q1\n{sp_path[-1]:+.2f}%", fontsize=8.0, fontweight="bold", color=ACCENT, va="center")
    ax.text(20.6, q5_path[-1], f"Top fifth (Q5)\n{q5_path[-1]:+.2f}%", fontsize=7.8, color=INK, va="center")
    ax.text(20.6, q1_path[-1], f"Bottom fifth (Q1)\n{q1_path[-1]:+.2f}%".replace("-", "−"), fontsize=7.8, color=GREY, va="center")

    # Window annotations at top
    top_y = max(sp_path.max(), q5_path.max()) + 1.45
    ax.text(-10.5, top_y, f"Pre-release [−20, −1]\n+{pre_sp:.2f}% (t = 4.98)", fontsize=7.6, color=INK, ha="center", va="top")
    ax.text(0.0, top_y, f"[0, +1]\n+{react_sp:.2f}%", fontsize=7.3, color=INK, ha="center", va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.text(11.0, top_y, f"Post-release [+2, +20]\n+{post_sp:.2f}% (t = 3.37)", fontsize=7.6, fontweight="bold", color=ACCENT, ha="center", va="top")

    ax.set_xlim(-20.5, 20.5)
    ax.set_ylim(min(q1_path.min(), -1.5) - 0.6, top_y + 0.35)
    ax.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
    ax.set_xlabel("Trading sessions relative to earnings release (day 0)", fontsize=8.5, color=GREY)
    ax.set_ylabel("Cumulative abnormal return (%)", fontsize=8.5, color=GREY)
    quiet(ax, grid="y")
    panel_title(ax, "Cumulative abnormal returns around 5,535 HOSE earnings releases (2016–2025)")

    save(fig, "fig4_4_event_time_pead_curve.png",
         "author's event study on 5,535 HOSE non-financial earnings releases (Q5 n = 1,109; Q1 n = 1,111; Table 4.3).")


# ---------------------------------------------------------------------------
# 6. Figure 6.1 (file fig6_1_cio_decision_flowchart.png) — CIO Decision Flowchart
# ---------------------------------------------------------------------------
def make_fig6_1_cio_flowchart() -> None:
    """One Gate, Three Layers: architectural CIO playbook (strict red = STOP/REJECT only)."""
    fig, ax = canvas(3.65)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    ax.text(0.4, 63.0, "One Gate, Three Layers: operational playbook for Vietnamese investment committees",
            fontsize=10, fontweight="bold", color=INK, ha="left", va="top")

    # --- LEFT PILLAR: STEP 0 MODEL-RISK GATE (x = 0.4..30.6) ---
    gx0, gw = 0.4, 30.2
    ax.add_patch(mpatches.Rectangle((gx0, 16.0), gw, 41.5, facecolor=SOFT_GREY, edgecolor=PALE, linewidth=0.7, zorder=0))
    ax.plot([gx0, gx0 + gw], [57.5, 57.5], color=INK, lw=2.4, solid_capstyle="butt", zorder=2)
    ax.text(gx0 + 1.4, 55.3, "STEP 0: MODEL-RISK GATE", fontsize=8.4, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(gx0 + 1.4, 51.3, "Mandatory before capital (SR 26-2)", fontsize=7.2, color=GREY, ha="left", va="top")

    checks = [
        "1  Spec & grid locked in writing",
        "2  Full sensitivity range shown",
        "3  Consistent economic sign",
        "4  Independent team rerun",
        "5  Net of impact + delisted",
    ]
    for k, chk in enumerate(checks):
        yy = 45.2 - k * 5.6
        ax.plot([gx0 + 1.4, gx0 + gw - 1.4], [yy + 2.3, yy + 2.3], color=HAIR, lw=0.6)
        ax.text(gx0 + 1.6, yy, chk, fontsize=7.6, color=INK, ha="left", va="center")

    # Fail arrow -> STOP bar (Red = STOP ONLY)
    ax.annotate("", xy=(gx0 + gw / 2, 11.4), xytext=(gx0 + gw / 2, 15.8),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.3, mutation_scale=9.5))
    ax.text(gx0 + gw / 2 + 1.2, 13.7, "Fail any", fontsize=7.2, fontweight="bold", color=ACCENT, ha="left", va="center")

    ax.add_patch(mpatches.Rectangle((gx0, 2.0), gw, 9.2, facecolor=SOFT_RED, edgecolor="none", zorder=0))
    ax.plot([gx0, gx0], [2.0, 11.2], color=ACCENT, lw=3.0, solid_capstyle="butt", zorder=2)
    ax.text(gx0 + 1.6, 9.7, "STOP: RESEARCH ONLY", fontsize=8.1, fontweight="bold", color=ACCENT, ha="left", va="top")
    ax.text(gx0 + 1.6, 5.8, "Zero client capital or vendor spend.", fontsize=7.3, color=INK, ha="left", va="top")

    # --- HORIZONTAL PASS CONNECTOR (Step 0 -> Three Layers) ---
    ax.annotate("", xy=(36.8, 36.8), xytext=(30.9, 36.8),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=10))
    ax.text(33.8, 38.7, "Pass\nall 5", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="bottom", linespacing=1.05)

    # --- RIGHT STACK: THREE HORIZONTAL LAYERS (x = 37.2..99.6) ---
    rx0, rw = 37.2, 62.4

    # Layer 1 (Top band)
    ax.add_patch(mpatches.Rectangle((rx0, 44.0), rw, 13.5, facecolor="white", edgecolor=PALE, linewidth=0.7, zorder=0))
    ax.plot([rx0, rx0 + rw], [57.5, 57.5], color=INK, lw=2.2, solid_capstyle="butt", zorder=2)
    ax.text(rx0 + 1.4, 55.4, "LAYER 1  |  CORE & TRADING BUDGET FIRST", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(rx0 + 1.4, 51.4,
            "• Cap turnover ≤ 5%/mo at USD 20M–50M (rebalance quarterly/yearly).\n"
            "• Anchor on annuals + Fixed Rule; use ADTV-capped Min-Var (5%).",
            fontsize=7.3, color=INK, ha="left", va="top", linespacing=1.38)

    # Layer 2 (Middle band)
    ax.add_patch(mpatches.Rectangle((rx0, 27.5), rw, 14.0, facecolor=SOFT_GREY, edgecolor=PALE, linewidth=0.7, zorder=0))
    ax.plot([rx0, rx0 + rw], [41.5, 41.5], color=INK, lw=1.6, solid_capstyle="butt", zorder=2)
    ax.text(rx0 + 1.4, 39.4, "LAYER 2  |  WATCHLIST & DECOUPLED ANCHOR", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(rx0 + 1.4, 35.4,
            "• Archive release-day PDFs & verify reviewed profits (~USD 6.3k/yr).\n"
            "• Optional ≤ 45d Freshness Gate; separate cash/macro crash overlay.",
            fontsize=7.3, color=INK, ha="left", va="top", linespacing=1.38)

    # Layer 3 (Bottom band: split cleanly into 2 scale cards — Black = Pilot, Red = REJECT)
    ax.text(rx0, 24.8, "LAYER 3  |  SCALE VERDICT (Circulars 98/2020 & 136/2025: 10/20/30% caps)",
            fontsize=7.4, fontweight="bold", color=INK, ha="left", va="top")

    # Left card: USD 5M (Black/White — NOT red!)
    c_w = 29.8
    ax.add_patch(mpatches.Rectangle((rx0, 2.0), c_w, 19.6, facecolor="white", edgecolor=INK, linewidth=0.9, zorder=0))
    ax.plot([rx0, rx0], [2.0, 21.6], color=INK, lw=2.8, solid_capstyle="butt", zorder=2)
    ax.text(rx0 + 1.5, 19.9, "USD 5M BOUTIQUE (≥ 1B)", fontsize=7.6, fontweight="bold", color=GREY, ha="left", va="top")
    ax.text(rx0 + 1.5, 16.1, "PAPER PILOT ONLY", fontsize=8.4, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(rx0 + 1.5, 11.8,
            "Unfunded Fixed-Rule pilot.\nKill-Switch: pause if 24m\naccuracy ≤ 0 or 12m DD > 8%.",
            fontsize=7.2, color=INK, ha="left", va="top", linespacing=1.32)

    # Right card: USD 20M-50M (Red left accent bar — REJECT!)
    rx2 = rx0 + c_w + 2.8
    ax.add_patch(mpatches.Rectangle((rx2, 2.0), c_w, 19.6, facecolor=SOFT_RED, edgecolor="none", zorder=0))
    ax.plot([rx2, rx2], [2.0, 21.6], color=ACCENT, lw=3.0, solid_capstyle="butt", zorder=2)
    ax.text(rx2 + 1.5, 19.9, "USD 20M–50M INST. (≥ 3B)", fontsize=7.6, fontweight="bold", color=GREY, ha="left", va="top")
    ax.text(rx2 + 1.5, 16.1, "REJECT MONTHLY PIT ML", fontsize=8.4, fontweight="bold", color=ACCENT, ha="left", va="top")
    ax.text(rx2 + 1.5, 11.8,
            "Impact outweighs alpha.\nBuild = Reject; Buy = Trial.\nWatchlist & low-TO core only.",
            fontsize=7.2, color=INK, ha="left", va="top", linespacing=1.32)

    save(fig, "fig6_1_cio_decision_flowchart.png",
         "author's governance framework (Section 6.3; Federal Reserve, 2026; Circulars 98/2020 & 136/2025).")


def main() -> None:
    make_fig1_1_roadmap()
    print("Generated fig1_1_research_roadmap.png")
    make_fig3_2_universe_anatomy()
    print("Generated fig3_2_hose_universe_anatomy.png")
    make_fig3_3_filing_lag()
    print("Generated fig3_3_filing_lag_vs_circular96.png")
    make_fig4_8_yearly_heatmap()
    print("Generated fig4_8_yearly_oos_heatmap.png")
    make_fig4_4_pead_curve()
    print("Generated fig4_4_event_time_pead_curve.png")
    make_fig6_1_cio_flowchart()
    print("Generated fig6_1_cio_decision_flowchart.png")
    print("ALL 6 NEW VISUALS GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
