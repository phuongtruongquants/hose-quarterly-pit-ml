"""Compile all frozen v2.1 + 84-PDF Thesis Tables and generate 6 Publication-Grade 300-DPI
Data-Analyst Editorial Figures (Storytelling with Data / The Economist style).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
AUDIT_DIR = ROOT / "outputs" / "audit"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

# Cohesive Editorial Palette
NAVY = "#1B365D"
STEEL = "#4A7FB5"
TERRACOTTA = "#C84B31"
TEAL = "#2A9D8F"
SLATE_DARK = "#374151"
SLATE_MID = "#6B7280"
SLATE_LIGHT = "#D1D5DB"
BG_SOFT = "#F8FAFC"


def _apply_editorial_style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(colors=SLATE_DARK, labelsize=8.8)
    ax.grid(axis="x", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)


def _add_footer(fig: plt.Figure, text: str) -> None:
    fig.text(
        0.015,
        0.012,
        text,
        fontsize=7.6,
        color=SLATE_MID,
        ha="left",
        va="bottom",
    )


def compile_thesis_tables() -> None:
    div_aud = pd.read_csv(DIAG_DIR / "total_return_dividend_audit.csv")
    q_aud = pd.read_csv(DIAG_DIR / "quarterly_audit_summary.csv")
    f48_aud = pd.read_csv(TABLE_DIR / "table_audit_vendor_timestamp_summary.csv")
    pdf84_sum = pd.read_csv(TABLE_DIR / "table_audit_84pdf_summary.csv")
    ff4_sum = pd.read_csv(DIAG_DIR / "vn_ff4_summary.csv")
    del_clean = pd.read_parquet(CLEAN_DIR / "hose_delisted_clean.parquet")
    ann_clean = pd.read_parquet(CLEAN_DIR / "hose_annual_financials.parquet")
    coll = pd.read_csv(DIAG_DIR / "feature_collinearity_v2.csv")

    oos_distress = int(del_clean.loc[del_clean["formation_date"] >= "2020-01-01", "is_terminal_distress_exit"].sum())
    n_exact_del = int(del_clean.loc[del_clean["date_precision"] == "exact_date", "ticker"].nunique()) if "date_precision" in del_clean.columns else 0
    n_mid_del = int(del_clean.loc[del_clean["date_precision"] == "year_midpoint", "ticker"].nunique()) if "date_precision" in del_clean.columns else 0
    armb_coll = coll[coll["arm"].str.contains("Arm B")]

    t41_rows = [
        {"panel": "A_Universe", "item": "Raw P/HOSE active daily universe (2016-2026)", "value": 430, "unit": "tickers", "note": "998,463 valid daily rows; 0.000000% parse failure"},
        {"panel": "A_Universe", "item": "Less: ETFs & closed-end funds excluded", "value": -24, "unit": "tickers", "note": "E1VFVN30, FUCVREIT, FUCTVGF4/5, FUE*"},
        {"panel": "A_Universe", "item": "Less: ICB L2 Financials excluded (Banks/Ins/FinServ)", "value": -49, "unit": "tickers", "note": "22 Banks, 5 Insurance, 22 FinServ; 58 Real Estate RETAINED"},
        {"panel": "A_Universe", "item": "Active Non-Financial HOSE Common Shares", "value": 357, "unit": "tickers", "note": "0 unclassified; 290 pass ADTV>=1B, 304 pass ADTV>=0.5B"},
        {"panel": "A_Universe", "item": "Historically Delisted Non-Financial HOSE (2016-2025)", "value": 56, "unit": "tickers", "note": f"57 raw minus 1 Financial Services (IBC); strictly truncated at HOSE delist date & days_stale<=5 ({n_exact_del} exact-date, {n_mid_del} year-midpoint firms)"},
        {"panel": "A_Universe", "item": "HOSE-Only Delisted Stock-Months & OOS Distress Exits", "value": int(len(del_clean)), "unit": "stock-months", "note": f"{oos_distress} OOS (2020-2025) / {int(del_clean['is_terminal_distress_exit'].sum())} total terminal distress exits"},
        {"panel": "B_Return_Rf", "item": "Cash-Dividend Total Return Audit (clean ex-dates)", "value": int(len(div_aud)), "unit": "events", "note": f"Median |ret_adj - ret_total_div| = {div_aud['err_vs_total_bps'].median():.2f} bps vs {div_aud['err_vs_raw_bps'].median():.2f} bps raw"},
        {"panel": "B_Return_Rf", "item": "Annual BCTC Balance-Sheet Integrity (Clean Layer)", "value": round(100.0 * ((ann_clean['total_assets'] - ann_clean['total_liab'] - ann_clean['total_equity']).fillna(0).abs() <= 1e6).mean(), 2), "unit": "% balanced", "note": "3,773/3,779 raw -> 3,778/3,779 after 5 Circular-200 minority-interest reconciliations; C47 2020 flagged (0.41% TA)"},
        {"panel": "B_Return_Rf", "item": "Stage 2 v2 Feature Orthogonality (Arm B 23 features)", "value": round(float(armb_coll['arm_max_vif'].iloc[0]), 2), "unit": "max VIF", "note": f"Condition number = {armb_coll['arm_condition_number'].iloc[0]:.2f}; pure bm_ann vs bm_q (0 pb<=0 leak); trade_date alignment"},
    ]
    for _, r in ff4_sum[ff4_sum["window"] == "OOS Window (2020-2025)"].iterrows():
        note_extra = " [Primary Total-Return Market Factor]" if r["factor"] == "MKT_VW_RF" else ""
        t41_rows.append(
            {
                "panel": "B_VN_FF4_OOS",
                "item": f"VN-FF4 Factor {r['factor']} (2020-2025 OOS, 72m)",
                "value": round(float(r["mean_ann_pct"]), 2),
                "unit": "%/yr",
                "note": f"Vol={r['vol_ann_pct']:.2f}%/yr, HAC t={r['t_hac']:.2f}{note_extra}",
            }
        )
    for _, r in q_aud.iterrows():
        t41_rows.append(
            {
                "panel": "C_FullPop_12388Q",
                "item": f"Full-Pop Quarterly Audited/Reviewed Share ({r['period']})",
                "value": float(r["pct_audited_or_reviewed"]),
                "unit": "% of rows",
                "note": f"n={int(r['n_rows'])}, exact-period BB match={r['pct_bb_matched']:.1f}%, med lag={r['median_bb_lag_days']:.1f}d, min lag={r['min_bb_lag_days']:.0f}d",
            }
        )
    for _, r in f48_aud[f48_aud["panel"] == "by_quarter"].iterrows():
        t41_rows.append(
            {
                "panel": "D_Audit48_Timestamp",
                "item": f"48-Filing Audit Vendor Overwrite >+20d ({r['group']})",
                "value": float(r["pct_gt_20d"]),
                "unit": "% of filings",
                "note": f"n={int(r['n'])}, med gap={r['median_gap_days']:.1f}d, within +-3d={r['pct_within_3d']:.1f}%",
            }
        )
    p84_map = pdf84_sum.set_index("group")
    for grp_key, label in [
        ("ALL_48", "All 48 Stratified Filings (84 Official PDFs)"),
        ("FIINX_AUDITED_REVIEWED", "Reviewed / Audited Filings (n=23)"),
        ("FIINX_UNAUDITED", "Unaudited Filings (n=25)"),
        ("DATE_OVERWRITTEN_GT20D", "Vendor Date Overwritten >+20d (n=17)"),
        ("Q2_SEMIANNUAL", "Q2 Semi-Annual Filings (n=20)"),
        ("Q4_YEAREND", "Q4 Year-End Filings (n=16)"),
    ]:
        row = p84_map.loc[grp_key]
        t41_rows.append(
            {
                "panel": "E_Audit84_OfficialPDF",
                "item": f"Official PDF vs. Vendor NPAT Revision: {label}",
                "value": float(row["pct_npat_revised"]),
                "unit": "% filings revised",
                "note": (
                    f"{int(row['n_npat_revised_gt01pct'])}/{int(row['n_filings'])} (>0.1%), "
                    f">=5%: {int(row['n_npat_ge5pct'])} ({row['pct_npat_ge5pct']:.1f}%), "
                    f">=10%: {int(row['n_npat_ge10pct'])} ({row['pct_npat_ge10pct']:.1f}%), "
                    f"med |Δ|={row['median_abs_npat_pct']:.2f}%, mean |Δ|={row['mean_abs_npat_pct']:.2f}%, "
                    f"BB>=signed={row['bb_ge_signed_pct']:.1f}% (med +{row['median_bb_minus_signed_days']:.1f}d)"
                ),
            }
        )
    pd.DataFrame(t41_rows).to_csv(TABLE_DIR / "thesis_table_4_1_audit_and_sample.csv", index=False, encoding="utf-8-sig")

    # --- THESIS TABLE 4.2: Clean v2.1 Waterfall ---
    arm0 = pd.read_csv(TABLE_DIR / "table_nonfin_arm0_baseline.csv")
    arm0["arm"] = "Arm 0 (Market + P/B Reference)"
    arma = pd.read_csv(TABLE_DIR / "table_arm_a_v2_nonfin_full.csv")
    armb_n = pd.read_csv(TABLE_DIR / "table_arm_b_naive_nonfin_full.csv")
    armb = pd.read_csv(TABLE_DIR / "table_arm_b_nonfin_full.csv")
    paired = pd.read_csv(TABLE_DIR / "table_arm_b_vs_arm_a_paired.csv")

    cols_keep = [
        "arm", "method", "months", "mean_rank_ic", "rank_ic_t_hac", "mean_roc_auc",
        "mean_turnover_1way", "mean_tiered_bps_1way", "gross_ret_ann",
        "net_ret_15bps_ann", "net_ret_30bps_ann", "net_ret_50bps_ann", "net_ret_tiered_ann",
        "excess_vs_ew_tiered_ann", "excess_vs_vni_tiered_ann",
        "excess_sharpe_30bps", "excess_sharpe_tiered", "sortino_tiered", "mdd_tiered", "calmar_tiered",
        "capm_alpha_tiered_ann", "capm_alpha_tiered_t_hac",
        "ff4_alpha_30bps_ann", "ff4_alpha_30bps_t_hac",
        "ff4_alpha_tiered_ann", "ff4_alpha_tiered_t_hac",
        "b_mkt_vw", "b_smb", "b_hml", "b_mom", "ff4_r2",
        "breakeven_tc_ff4_alpha_bps", "breakeven_tc_vs_ew_bps", "deflated_sharpe_prob",
    ]
    arm0_aligned = arm0.reindex(columns=cols_keep)
    t42_levels = pd.concat([arm0_aligned, arma[cols_keep], armb_n[cols_keep], armb[cols_keep]], ignore_index=True)
    t42_levels.to_csv(TABLE_DIR / "thesis_table_4_2_arm_a_vs_arm_b_waterfall.csv", index=False)
    paired.to_csv(TABLE_DIR / "thesis_table_4_2b_paired_spreads.csv", index=False)

    risk = pd.read_csv(TABLE_DIR / "table_risk_management_and_avoidance.csv")
    risk.to_csv(TABLE_DIR / "thesis_table_4_2c_risk_management_and_avoidance.csv", index=False)

    pd.read_csv(TABLE_DIR / "table_h2_conditional_splits.csv").to_csv(
        TABLE_DIR / "thesis_table_4_3_h2_staleness_novelty_drift.csv", index=False
    )
    pd.read_csv(TABLE_DIR / "table_h3_liquidity_cost_matrix.csv").to_csv(
        TABLE_DIR / "thesis_table_4_4_h3_liquidity_cost_regimes.csv", index=False
    )
    pd.read_csv(TABLE_DIR / "table_h4_model_complexity_paired.csv").to_csv(
        TABLE_DIR / "thesis_table_4_5a_h4_model_complexity.csv", index=False
    )
    pd.read_csv(TABLE_DIR / "table_stage2_robustness.csv").to_csv(
        TABLE_DIR / "thesis_table_4_5_h4_complexity_tc_robustness.csv", index=False
    )

    att = pd.read_csv(DIAG_DIR / "fold_feature_attribution_v2.csv")
    cio = pd.read_csv(TABLE_DIR / "table_cio_aum_economics.csv")
    att_sum = (
        att[att["arm"] == "Arm B (Conservative Q)"]
        .groupby(["model", "metric", "feature"], as_index=False)["value"]
        .agg(mean_val="mean", std_val="std", n_folds="count")
    )
    att_sum["abs_mean"] = att_sum["mean_val"].abs()
    top_att = pd.concat(
        [
            att_sum[att_sum["model"] == "Elastic Net Logistic"].sort_values("abs_mean", ascending=False).head(10),
            att_sum[att_sum["model"].str.contains("HistGBDT")].sort_values("mean_val", ascending=False).head(10),
        ],
        ignore_index=True,
    )
    top_att.to_csv(TABLE_DIR / "thesis_table_4_6a_feature_attribution.csv", index=False)
    cio.to_csv(TABLE_DIR / "thesis_table_4_6b_cio_aum_economics.csv", index=False)

    u_rows = []
    for _, r in top_att.iterrows():
        u_rows.append(
            {
                "panel": "A_Feature_Attribution_ArmB",
                "group": r["model"],
                "item": r["feature"],
                "primary_metric": round(float(r["mean_val"]), 5),
                "secondary_metric": round(float(r["std_val"]), 5),
                "verdict_or_note": r["metric"],
            }
        )
    for _, r in cio.iterrows():
        u_rows.append(
            {
                "panel": "B_CIO_AUM_Economics",
                "group": f"{r['fund_tier']} | {r['method']}",
                "item": r["investable_universe"],
                "primary_metric": float(r["net_surplus_lean_bps"]),
                "secondary_metric": float(r["net_surplus_full_bps"]),
                "verdict_or_note": f"{r['cio_verdict']} (ΔNet={r['incremental_net_tiered_bps']:+.1f} bps, t={r['incremental_t_hac']:.2f}; Fixed={r['fixed_pit_cost_lean_bps']:.0f}-{r['fixed_pit_cost_full_bps']:.0f} bps)",
            }
        )
    pd.DataFrame(u_rows).to_csv(TABLE_DIR / "thesis_table_4_6_mechanism_and_cio_economics.csv", index=False)
    print("[Tables] Compiled thesis_table_4_1 through thesis_table_4_6 (with 84-PDF Panel E) cleanly.")


# ---------------------------------------------------------------------------
# EDITORIAL FIGURE 2.1: CONCEPTUAL FRAMEWORK
# ---------------------------------------------------------------------------
def plot_fig2_1_conceptual_framework() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Action Title & Subtitle
    fig.text(
        0.025, 0.94,
        "Figure 2.1: Conceptual Framework from Raw Data to Fund Decisions",
        fontsize=12.8, fontweight="bold", color=NAVY, ha="left",
    )
    fig.text(
        0.025, 0.895,
        "Holding the active HOSE universe, dates, and rules constant while auditing data revisions, frictions, and fund scale",
        fontsize=9.3, color=SLATE_MID, ha="left",
    )

    def _card(x, y, w, h, title, lines, edge_clr, fill_clr="white", title_clr=NAVY, lw=1.6):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.8",
            linewidth=lw, edgecolor=edge_clr, facecolor=fill_clr,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 3.6, title, ha="center", va="top", fontsize=9.1, fontweight="bold", color=title_clr)
        ax.plot([x + 1.5, x + w - 1.5], [y + h - 7.8, y + h - 7.8], color=edge_clr, lw=0.7, alpha=0.35)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + h - 10.0, body, ha="center", va="top", fontsize=7.9, color=SLATE_DARK, linespacing=1.45)

    def _arrow(x0, y0, x1, y1, clr=NAVY):
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=6,head_width=3.5", lw=1.6, color=clr)
        ax.add_patch(arr)

    # Row 1 main flow (y=40..84)
    _card(
        1.5, 42, 20.5, 38,
        "1. Matched Inputs",
        [
            "Baseline Arm (Annual-Only):",
            "• Daily prices, liquidity &",
            "  audited annual accounts",
            "",
            "Quarterly Arm (+PIT Q1–Q4):",
            "• Same stocks & dates +",
            "  point-in-time Q1–Q4 filings",
            "• Strict conservative dating",
        ],
        edge_clr=NAVY, fill_clr="#F3F6FA",
    )
    _card(
        26.0, 42, 20.5, 38,
        "2. Selection Engines",
        [
            "Identical 2020–2025",
            "Walk-Forward Design:",
            "",
            "• Fixed Scoring Rule",
            "  (Transparent Benchmark)",
            "• Linear Elastic Net (Primary)",
            "• Shallow Boosted Trees",
            "  (Nonlinear Check)",
        ],
        edge_clr=STEEL, fill_clr="white",
    )
    _card(
        50.5, 42, 22.0, 38,
        "3. Market Frictions (H2–H4)",
        [
            "• Staleness & Novelty (H2):",
            "  Old annual vs. big earnings",
            "  surprises; pre-leakage",
            "• Liquidity & Costs (H3):",
            "  Lower-liquidity segments, higher",
            "  costs & market regimes (20–25)",
            "• Complexity Risk (H4):",
            "  Tree overfitting vs. turnover",
        ],
        edge_clr=TERRACOTTA, fill_clr="#FFF8F6", title_clr=TERRACOTTA,
    )
    _card(
        76.5, 42, 22.0, 38,
        "4. Investment & Risk Value",
        [
            "Does Signal Become Return?",
            "• Ranking Gain (Rank IC)",
            "• Net Return after Tiered Costs",
            "• Risk-Adjusted Alpha (VN-FF4)",
            "",
            "Risk Management:",
            "• Drawdown (MDD) & Sharpe",
            "• Avoiding Weakest Stocks (Q1)",
        ],
        edge_clr=TEAL, fill_clr="#F2FBF9", title_clr="#1A6B62",
    )

    for (x0, x1) in [(22.6, 25.4), (47.1, 49.9), (73.1, 75.9)]:
        _arrow(x0, 61, x1, 61, NAVY)

    # Bottom governance bar: Forensic Data Audit -> CIO Playbook
    box_audit = FancyBboxPatch(
        (1.5, 11), 45.0, 22,
        boxstyle="round,pad=0.6,rounding_size=1.8",
        linewidth=1.5, linestyle="--", edgecolor=TERRACOTTA, facecolor="#FFF9F7",
    )
    ax.add_patch(box_audit)
    ax.text(24.0, 30.2, "Foundation Layer: Forensic Data-Governance Audit (84 Official PDFs, 48 Filings)",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color=TERRACOTTA)
    ax.text(24.0, 23.8,
            "Verifies whether commercial vendor feeds overwrite initial unaudited reports\n"
            "with later reviewed or audited statements.",
            ha="center", va="center", fontsize=7.9, color=SLATE_DARK, linespacing=1.45)

    box_cio = FancyBboxPatch(
        (50.5, 11), 48.0, 22,
        boxstyle="round,pad=0.6,rounding_size=1.8",
        linewidth=1.8, edgecolor=NAVY, facecolor="#F3F6FA",
    )
    ax.add_patch(box_cio)
    ax.text(74.5, 30.2, "5. Managerial Decision: Three-Layer Fund Playbook (USD 5M / 20M / 50M)",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(74.5, 22.8,
            "Translates empirical spread & break-even cost bounds (TC*) into actionable rules:\n"
            "• Layer 1: Core Equity Model   • Layer 2: Quality/Risk Screen   • Layer 3: Event-Time Pilot & Kill-Switch",
            ha="center", va="center", fontsize=7.9, color=SLATE_DARK, linespacing=1.45)

    _arrow(12.0, 33.8, 12.0, 41.2, TERRACOTTA)
    _arrow(87.5, 41.2, 87.5, 33.8, NAVY)
    _arrow(47.2, 22.0, 49.9, 22.0, SLATE_MID)

    _add_footer(fig, "Source: Author's synthesis bridging Ljungqvist et al. (2009), Avramov et al. (2023), Farboodi & Veldkamp (2020), and Jensen et al. (2026).")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.06)
    fig.savefig(FIG_DIR / "fig2_1_conceptual_framework.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDITORIAL FIGURE 4.1 (fig4_0): THE HIDDEN DATA TRAP (84 OFFICIAL PDFs)
# ---------------------------------------------------------------------------
def plot_fig4_0_forensic_pdf_audit() -> None:
    s84 = pd.read_csv(TABLE_DIR / "table_audit_84pdf_summary.csv").set_index("group")
    rec = pd.read_csv(AUDIT_DIR / "audit_84pdf_reconciliation.csv")
    rec["abs_npat_pct"] = rec["npat_discrepancy_pct"].abs()
    top10 = rec.sort_values("abs_npat_pct", ascending=False).head(10).iloc[::-1].copy()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("white")

    # Panel A: Incidence by Audit Status & Horizon
    _apply_editorial_style(ax0)
    cats = [
        ("FIINX_UNAUDITED", "Unaudited Filings\n(Q1, Q3, self-reported Q4 | n=25)", SLATE_LIGHT),
        ("Q4_YEAREND", "Year-End Q4 Filings\n(Mix self-reported & audited | n=16)", "#93C5FD"),
        ("Q2_SEMIANNUAL", "Q2 Semi-Annual Filings\n(Mandatory review | n=20)", STEEL),
        ("FIINX_AUDITED_REVIEWED", "Reviewed / Audited Filings\n(Verified final status | n=23)", NAVY),
        ("DATE_OVERWRITTEN_GT20D", "Vendor Date Overwritten >+20d\n(Late-stamped records | n=17)", TERRACOTTA),
    ]
    y_pos = np.arange(len(cats))
    vals = [float(s84.loc[k, "pct_npat_revised"]) for k, _, _ in cats]
    ge10 = [float(s84.loc[k, "pct_npat_ge10pct"]) for k, _, _ in cats]
    ns_rev = [int(s84.loc[k, "n_npat_revised_gt01pct"]) for k, _, _ in cats]
    ns_tot = [int(s84.loc[k, "n_filings"]) for k, _, _ in cats]
    clrs = [c for _, _, c in cats]

    bars = ax0.barh(y_pos, vals, height=0.56, color=clrs, alpha=0.92, edgecolor="none")
    # Overlay darker inner bar for severe >=10% revisions
    ax0.barh(y_pos, ge10, height=0.24, color="#7F1D1D", alpha=0.45, label="Severe revision (>=10% NPAT)")
    for i, (v, g10, nr, nt) in enumerate(zip(vals, ge10, ns_rev, ns_tot)):
        lbl = f"{100 * nr / nt:.1f}%  ({nr}/{nt})" + (f"  |  {g10:.0f}% severe" if g10 > 0 else "  — none found")
        ax0.text(v + 1.8, i, lbl, va="center", ha="left", fontsize=8.3, fontweight="bold" if v > 50 else "normal",
                 color=NAVY if v > 0 else SLATE_MID)

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([lbl for _, lbl, _ in cats], fontsize=8.4)
    ax0.set_xlim(0, 160)
    ax0.set_ylim(-1.35, 4.55)
    ax0.set_xlabel("% of Filings Where Commercial Feed Differs from Initial PDF (>0.1% NPAT)", fontsize=8.5, color=SLATE_DARK)
    ax0.set_title("A. Revisions Found Only in Reviewed or Audited Filings", fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Callout badge cleanly in negative-y tray inside Panel A right edge (never spills into Panel B)
    ax0.text(
        0.99, 0.02,
        "Timestamp Check: 48/48 (100%) Bloomberg dates follow CEO sign-off\n(med +2d); overwritten vendor dates trail by +35d median.",
        transform=ax0.transAxes, ha="right", va="bottom", fontsize=7.4, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_SOFT, edgecolor=SLATE_LIGHT, lw=1.0),
    )

    # Panel B: Top 10 Largest Profit Adjustments (Lollipop)
    _apply_editorial_style(ax1)
    y10 = np.arange(len(top10))
    pcts = top10["npat_discrepancy_pct"].values
    bn_diffs = (top10["npat_diff_vnd"] / 1e9).values
    labels10 = [f"{r['ticker']}  ({r['quarter_key']})" for _, r in top10.iterrows()]
    dot_clrs = [TEAL if p > 0 else TERRACOTTA for p in pcts]

    ax1.axvline(0, color=SLATE_DARK, linewidth=1.0)
    for idx, (p, bnd, c) in enumerate(zip(pcts, bn_diffs, dot_clrs)):
        ax1.hlines(idx, 0, p, color=c, linewidth=2.4, alpha=0.85)
        ax1.scatter(p, idx, color=c, s=55, zorder=4)
        txt = f"{p:+.1f}% ({bnd:+.1f}B)"
        if p >= 0:
            if p > 60:
                ax1.text(p - 3.0, idx + 0.28, txt, ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=c)
            else:
                ax1.text(p + 3.2, idx, txt, ha="left", va="center", fontsize=8.0, fontweight="bold", color=c)
        else:
            ax1.text(p - 3.2, idx, txt, ha="right", va="center", fontsize=8.0, fontweight="bold", color=c)

    ax1.set_yticks(y10)
    ax1.set_yticklabels(labels10, fontsize=8.5, fontweight="bold")
    ax1.set_xlim(-108, 120)
    ax1.set_ylim(-0.65, 9.85)
    ax1.set_xlabel("Retroactive Profit Revision: (Vendor Feed − Initial Unaudited PDF) %", fontsize=8.5, color=SLATE_DARK)
    ax1.set_title("B. Ten Largest Profit Revisions in the Sample", fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Top-left quadrant of Panel B (x < 0, y >= 7.6) is completely empty above QCG/CRC
    ax1.text(
        0.02, 0.96,
        "Case example — SMC 2024-Q4:\nInitial unaudited loss (-293.5B)\nnarrowed to -24.7B in Apr 2025 audit;\nfeeds backfilled +268.8B into Q4.",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.5, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF8F6", edgecolor=TERRACOTTA, lw=0.9),
    )

    fig.suptitle(
        "Figure 4.1: Vendor Overwrites in the Stratified Filing Sample",
        fontsize=12.6, fontweight="bold", color=NAVY, x=0.025, y=0.97, ha="left",
    )
    fig.text(
        0.025, 0.915,
        "Stratified sample, not market-wide rates: 84 original corporate PDFs (48 initial filings + 36 audited/reviewed versions) against FiinProX commercial feeds, 2018–2025",
        fontsize=9.1, color=SLATE_MID, ha="left",
    )
    _add_footer(fig, "Source: Author's 84-PDF archival audit matching Bloomberg EVTS, FiinProX, and archived corporate financial statements (2018–2025).")
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.89])
    fig.savefig(FIG_DIR / "fig4_0_forensic_pdf_audit.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDITORIAL FIGURE 4.2 (fig4_1): FROM PAPER SIGNAL TO REAL-WORLD RETURN
# ---------------------------------------------------------------------------
def plot_fig4_1_waterfall() -> None:
    paired = pd.read_csv(TABLE_DIR / "table_arm_b_vs_arm_a_paired.csv")
    rob = pd.read_csv(TABLE_DIR / "table_stage2_robustness.csv")
    arma = pd.read_csv(TABLE_DIR / "table_arm_a_v2_nonfin_full.csv").set_index("method")
    armb = pd.read_csv(TABLE_DIR / "table_arm_b_nonfin_full.csv").set_index("method")
    h4 = pd.read_csv(TABLE_DIR / "thesis_table_4_5a_h4_model_complexity.csv")
    drift = pd.read_csv(TABLE_DIR / "table_nonfin_event_drift.csv").set_index("group")

    p_en = paired[(paired["comparison"] == "Arm B (Conservative) - Arm A") & (paired["method"] == "Elastic Net Logistic")].iloc[0]
    r_vw = rob[(rob["robustness_spec"] == "Value-Weighted (10% Cap)") & (rob["method"] == "Elastic Net Logistic")].iloc[0]
    r_delex = rob[(rob["robustness_spec"] == "HOSE-Only Delisted Exact-Date Subset (-30% Shumway)") & (rob["method"] == "Elastic Net Logistic")].iloc[0]
    r_vw3b = rob[(rob["robustness_spec"] == "VW (10% Cap) within ADTV >= 3.0B") & (rob["method"] == "Elastic Net Logistic")].iloc[0]
    r_3b = rob[(rob["robustness_spec"] == "Liquidity >= 3.0B VND (Institutional)") & (rob["method"] == "Elastic Net Logistic")].iloc[0]
    h4_en = h4[(h4["method"] == "Arm B (Conservative Q)") & (h4["comparison"] == "HistGBDT - Elastic Net")].iloc[0]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Erosion Bridge (Top-to-Bottom across real-world hurdles)
    _apply_editorial_style(ax0)
    steps = [
        ("7. ADTV >= 3B, EN re-fitted (EW)", float(r_3b["delta_net_tiered_ann"]) * 100, float(r_3b["delta_net_tiered_t_hac"]), TERRACOTTA),
        ("6. ADTV >= 3B, EN re-fitted (VW)", float(r_vw3b["delta_net_tiered_ann"]) * 100, float(r_vw3b["delta_net_tiered_t_hac"]), TERRACOTTA),
        ("5. With Delisted Exits (Exact -30%)", float(r_delex["delta_net_tiered_ann"]) * 100, float(r_delex["delta_net_tiered_t_hac"]), SLATE_MID),
        ("4. Value-Weighted (10% Cap)", float(r_vw["delta_net_tiered_ann"]) * 100, float(r_vw["delta_net_tiered_t_hac"]), STEEL),
        ("3. Factor-Adj. Alpha (VN-FF4)", float(p_en["delta_ff4_alpha_tiered_ann"]) * 100, float(p_en["delta_ff4_alpha_tiered_t_hac"]), STEEL),
        ("2. Net Return (Tiered Trading Cost)", float(p_en["delta_net_tiered_ann"]) * 100, float(p_en["delta_net_tiered_t_hac"]), NAVY),
        ("1. Gross Return Spread (Unadjusted)", float(p_en["delta_gross_ann"]) * 100, float(p_en["delta_gross_t_hac"]), NAVY),
    ]
    y_st = np.arange(len(steps))
    vals_a = [s[1] for s in steps]
    ax0.axvline(0, color=SLATE_DARK, linewidth=1.0)
    ax0.barh(y_st, vals_a, height=0.56, color=[s[3] for s in steps], alpha=0.90)
    for idx, (_, v, tstat, c) in enumerate(steps):
        lbl = f"{v:+.2f}%/yr  (t = {tstat:.2f})"
        if v >= 0:
            ax0.text(v + 0.18, idx, lbl, ha="left", va="center", fontsize=8.2, fontweight="bold", color=c)
        else:
            ax0.text(v - 0.18, idx, lbl, ha="right", va="center", fontsize=8.2, fontweight="bold", color=c)

    ax0.set_yticks(y_st)
    ax0.set_yticklabels([s[0] for s in steps], fontsize=8.5)
    ax0.set_xlim(-10.2, 6.6)
    ax0.set_ylim(-0.6, 6.6)
    ax0.set_xlabel("Incremental Return from Adding Quarterly Reports: Quarterly Arm − Baseline Arm (%/yr)", fontsize=8.3, color=SLATE_DARK)
    ax0.set_title("A. Elastic Net: Quarterly Gain Under Each Specification", fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=8)

    d_full = drift.loc["Full Sample (2016-2025)"]
    # Event-study box sits top-left, where rows 1-4 have no negative bars
    ax0.text(
        0.02, 0.96,
        f"Event study (2,220 extreme of 5,535 events):\n"
        f"• Before release [-20,-1]: {d_full['spread_pre_m20_m1']*100:+.2f}% (t={d_full['t_pre_m20_m1']:.2f})\n"
        f"• After release [+2,+20]: {d_full['spread_post_p2_p20']*100:+.2f}% (t={d_full['t_post_p2_p20']:.2f})",
        transform=ax0.transAxes, ha="left", va="top", fontsize=7.5, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_SOFT, edgecolor=SLATE_LIGHT, lw=1.0),
    )

    # Panel B: 3 Model Architectures (Annual-Only vs +Quarterly)
    ax1.set_facecolor("white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#D1D5DB")
    ax1.spines["bottom"].set_color("#D1D5DB")
    ax1.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.6)
    ax1.set_axisbelow(True)

    methods = [
        ("Non-ML Scoring Rule", "Simple Rule\n(Fixed Weights)"),
        ("Elastic Net Logistic", "Elastic Net\n(Linear ML Primary)"),
        ("Shallow HistGBDT", "Boosted Trees\n(Nonlinear ML)"),
    ]
    x = np.arange(len(methods))
    w = 0.35
    a_vals = [float(arma.loc[m, "net_ret_tiered_ann"]) * 100 for m, _ in methods]
    b_vals = [float(armb.loc[m, "net_ret_tiered_ann"]) * 100 for m, _ in methods]

    ax1.bar(x - w / 2, a_vals, width=w, color=SLATE_LIGHT, label="Baseline Arm (Annual-Only)")
    b_clrs = [STEEL, NAVY, TERRACOTTA]
    ax1.bar(x + w / 2, b_vals, width=w, color=b_clrs, label="Quarterly Arm (+PIT Quarterly)")

    # Portfolio bars are net of costs, so the universe line must be net as well.
    ew_ann = float(pd.read_csv(TABLE_DIR / "table_posthoc_universe_net_monthly.csv")["net_ret_tiered"].mean()) * 1200
    for i, (va, vb, bc) in enumerate(zip(a_vals, b_vals, b_clrs)):
        if abs(va - ew_ann) < 1.5 and va < ew_ann:
            ax1.text(x[i] - w / 2, va - 0.7, f"{va:.1f}%", ha="center", va="top", fontsize=8.1, color=SLATE_DARK, fontweight="bold")
        else:
            ax1.text(x[i] - w / 2, va + 0.55, f"{va:.1f}%", ha="center", va="bottom", fontsize=8.1, color=SLATE_MID, fontweight="bold")
        ax1.text(x[i] + w / 2, vb + 0.55, f"{vb:.1f}%", ha="center", va="bottom", fontsize=8.4, color=bc, fontweight="bold")

    ax1.axhline(ew_ann, color=SLATE_DARK, linestyle="--", linewidth=1.1, label=f"All eligible shares, net ({ew_ann:.1f}%)")

    h4_diff = float(h4_en["delta_net_tiered_ann"]) * 100
    h4_t = float(h4_en["delta_net_tiered_t_hac"])
    ax1.annotate(
        f"Trees − Elastic Net = {h4_diff:+.2f}%/yr\n(p = {float(h4_en['delta_net_tiered_p_hac']):.2f}; q_FDR = {float(h4_en['q_fdr_net_tiered']):.2f}, unconfirmed)",
        xy=(2 + w / 2, b_vals[2] + 2.1),
        xytext=(1.82, 26.8),
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TERRACOTTA,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F6", edgecolor=TERRACOTTA, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods], fontsize=8.7)
    ax1.set_ylim(0, 34.5)
    ax1.set_ylabel("Annualised Net Return after Tiered Costs (%/yr)", fontsize=8.5, color=SLATE_DARK)
    ax1.set_title("B. Net Return by Model and Arm", fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=7.9, loc="upper left")

    fig.suptitle(
        "Figure 4.2: Quarterly Gains Are Small and Statistically Unreliable",
        fontsize=12.6, fontweight="bold", color=NAVY, x=0.025, y=0.97, ha="left",
    )
    fig.text(
        0.025, 0.915,
        "Out-of-sample HOSE portfolio performance (72 months, 2020–2025) deducting liquidity-tiered costs (20–120 bps one-way)",
        fontsize=9.1, color=SLATE_MID, ha="left",
    )
    _add_footer(fig, "Source: Author's HOSE non-financial panel (13,074 company-months; 72 out-of-sample months, 2020–2025; Newey-West HAC t-stats, 3 lags).")
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.89])
    fig.savefig(FIG_DIR / "fig4_1_implementation_waterfall.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDITORIAL FIGURE 4.3 (fig4_2): INVESTMENT PERFORMANCE & RISK CONTROL DASHBOARD
# ---------------------------------------------------------------------------
def plot_fig4_2_cumulative_wealth_and_drawdown() -> None:
    pa_en = pd.read_csv(TABLE_DIR / "arm_a_v2_monthly_score_elasticnet.csv", parse_dates=["formation_date"])
    pb_en = pd.read_csv(TABLE_DIR / "arm_b_monthly_score_elasticnet.csv", parse_dates=["formation_date"])
    pb_nm = pd.read_csv(TABLE_DIR / "arm_b_monthly_score_nonml.csv", parse_dates=["formation_date"])
    pb_gb = pd.read_csv(TABLE_DIR / "arm_b_monthly_score_histgbdt.csv", parse_dates=["formation_date"])
    risk = pd.read_csv(TABLE_DIR / "table_risk_management_and_avoidance.csv")

    fig = plt.figure(figsize=(13.6, 6.6), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.45, 1.0], hspace=0.22, wspace=0.24)
    ax_w = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[1, 0], sharex=ax_w)
    ax_q = fig.add_subplot(gs[:, 1])

    dates = pa_en["formation_date"]

    def _w(r):
        return (1.0 + r).cumprod()

    def _dd(r):
        w = _w(r)
        return (w / w.cummax() - 1.0) * 100.0

    # Top Left: Cumulative Net Wealth (VND 1 Initial)
    for ax in (ax_w, ax_d):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D1D5DB")
        ax.spines["bottom"].set_color("#D1D5DB")
        ax.tick_params(colors=SLATE_DARK, labelsize=8.4)
        ax.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31"), color=TERRACOTTA, alpha=0.06)

    w_vni = _w(pa_en["vni_ret"])
    ew_net = pd.read_csv(TABLE_DIR / "table_posthoc_universe_net_monthly.csv", parse_dates=["formation_date"])
    if not ew_net["formation_date"].equals(dates):
        raise ValueError("Net universe months do not match the portfolio months.")
    ew_net = ew_net["net_ret_tiered"]
    w_ew = _w(ew_net)
    w_gb = _w(pb_gb["net_ret_tiered"])
    w_nm = _w(pb_nm["net_ret_tiered"])
    w_ena = _w(pa_en["net_ret_tiered"])
    w_enb = _w(pb_en["net_ret_tiered"])

    ax_w.plot(dates, w_vni, color="#CBD5E1", linewidth=1.5, linestyle=":", label="VN-Index (price only)")
    ax_w.plot(dates, w_ew, color="#9CA3AF", linewidth=1.6, linestyle="-.", label="All eligible shares (net)")
    ax_w.plot(dates, w_gb, color=TERRACOTTA, linewidth=1.3, alpha=0.55, linestyle="-", label="Trees Quarterly Arm")
    ax_w.plot(dates, w_nm, color="#94A3B8", linewidth=1.4, linestyle="-", label="Rule Quarterly Arm")
    ax_w.plot(dates, w_ena, color=STEEL, linewidth=1.9, linestyle="--", label="Elastic Net Baseline Arm")
    ax_w.plot(dates, w_enb, color=NAVY, linewidth=2.6, label="Elastic Net Quarterly Arm")

    last_x = dates.iloc[-1] + pd.Timedelta(days=25)
    # Place non-overlapping direct end labels at exact final values with small y offsets if close
    end_pts = [
        (float(w_enb.iloc[-1]), f"EN Quarterly ({w_enb.iloc[-1]:.2f}x)", NAVY, 0.08),
        (float(w_ena.iloc[-1]), f"EN Baseline ({w_ena.iloc[-1]:.2f}x)", STEEL, 0.14),
        (float(w_nm.iloc[-1]), f"Rule Quart. ({w_nm.iloc[-1]:.2f}x)", SLATE_MID, -0.05),
        (float(w_ew.iloc[-1]), f"All shares ({w_ew.iloc[-1]:.2f}x)", SLATE_MID, 0.0),
        (float(w_gb.iloc[-1]), f"Trees Quart. ({w_gb.iloc[-1]:.2f}x)", TERRACOTTA, -0.04),
        (float(w_vni.iloc[-1]), f"VN-Index ({w_vni.iloc[-1]:.2f}x)", SLATE_MID, -0.06),
    ]
    for y_v, txt, c, dy in end_pts:
        ax_w.text(last_x, y_v + dy, txt, fontsize=7.4, fontweight="bold" if c in (NAVY, STEEL) else "normal", color=c, va="center")

    ax_w.text(pd.Timestamp("2022-12-31"), ax_w.get_ylim()[1] * 0.92, "2022–23 Bear/Stress", ha="center", va="top", fontsize=7.8, color=TERRACOTTA, fontweight="bold")
    ax_w.set_xlim(dates.iloc[0], dates.iloc[-1] + pd.Timedelta(days=540))
    ax_w.set_ylabel("Wealth (VND 1 Initial)", fontsize=8.6, color=SLATE_DARK)
    ax_w.set_title("A. Cumulative Net Wealth & Drawdown Profile (Tiered Costs)", fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=6)
    plt.setp(ax_w.get_xticklabels(), visible=False)

    # Bottom Left: Drawdown (%)
    dd_ew = _dd(ew_net)
    dd_ena = _dd(pa_en["net_ret_tiered"])
    dd_enb = _dd(pb_en["net_ret_tiered"])
    ax_d.plot(dates, dd_ew, color="#9CA3AF", linewidth=1.4, linestyle="-.", label=f"All eligible, net (MDD {dd_ew.min():.1f}%)")
    ax_d.plot(dates, dd_ena, color=STEEL, linewidth=1.7, linestyle="--", label=f"EN Baseline (MDD {dd_ena.min():.1f}%)")
    ax_d.plot(dates, dd_enb, color=NAVY, linewidth=2.2, label=f"EN Quarterly (MDD {dd_enb.min():.1f}%)")
    ax_d.axhline(0, color=SLATE_DARK, linewidth=0.7)
    ax_d.set_ylabel("Drawdown (%)", fontsize=8.6, color=SLATE_DARK)
    ax_d.set_ylim(-55, 4)
    ax_d.legend(frameon=False, fontsize=7.5, loc="lower left")

    en_b_risk = risk[(risk["weighting"] == "Equal-Weight (EW)") & (risk["arm"] == "Arm B (Conservative Q)") & (risk["method"] == "Elastic Net Logistic")].iloc[0]
    ax_d.text(
        0.98, 0.08,
        f"Risk Tests (EN Quarterly vs. Baseline):\n"
        f"• Sharpe 0.79 -> 0.84 (Memmel p={en_b_risk['memmel_sharpe_p']:.2f})\n"
        f"• MDD -47.0% -> -42.8% (Bootstrap p={en_b_risk['bootstrap_mdd_p']:.2f})\n"
        f"• Tail CVaR 5%: -13.6% -> -14.8%\n"
        f"→ No reliable difference",
        transform=ax_d.transAxes, ha="right", va="bottom", fontsize=7.3, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_SOFT, edgecolor=SLATE_LIGHT, lw=0.9),
    )

    # Right Panel: Quintile Picking vs Loser Avoidance (Q1 to Q5)
    ax_q.set_facecolor("white")
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)
    ax_q.spines["left"].set_color("#D1D5DB")
    ax_q.spines["bottom"].set_color("#D1D5DB")
    ax_q.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.6)
    ax_q.set_axisbelow(True)

    ew_risk = risk[risk["weighting"] == "Equal-Weight (EW)"]
    r_a = ew_risk[(ew_risk["arm"] == "Arm A (Annual-Only)") & (ew_risk["method"] == "Elastic Net Logistic")].iloc[0]
    r_b = ew_risk[(ew_risk["arm"] == "Arm B (Conservative Q)") & (ew_risk["method"] == "Elastic Net Logistic")].iloc[0]
    q_cols = ["q1_gross_ann", "q2_gross_ann", "q3_gross_ann", "q4_gross_ann", "q5_gross_ann"]
    q_lbls = ["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Bought)"]
    xq = np.arange(5)
    w = 0.37
    va_q = [float(r_a[c]) * 100 for c in q_cols]
    vb_q = [float(r_b[c]) * 100 for c in q_cols]
    ew_bm = float(risk[risk["arm"].str.contains("EW Universe")]["q5_net_tiered_ann"].iloc[0]) * 100

    ax_q.bar(xq - w / 2, va_q, width=w, color=SLATE_LIGHT, label="EN Baseline Arm (Annual-Only)")
    q_clrs = [TERRACOTTA, STEEL, STEEL, STEEL, NAVY]
    ax_q.bar(xq + w / 2, vb_q, width=w, color=q_clrs, alpha=0.92, label="EN Quarterly Arm (+PIT Quarterly)")

    for i, (va, vb) in enumerate(zip(va_q, vb_q)):
        if abs(va - ew_bm) < 1.4:
            ax_q.text(xq[i] - w / 2 - 0.02, va - 0.8, f"{va:.1f}%", ha="center", va="top", fontsize=7.4, color=SLATE_DARK, fontweight="bold")
        else:
            ax_q.text(xq[i] - w / 2 - 0.02, va + 0.45, f"{va:.1f}%", ha="center", va="bottom", fontsize=7.4, color=SLATE_MID, fontweight="bold")
        ax_q.text(xq[i] + w / 2 + 0.02, vb + 0.45, f"{vb:.1f}%", ha="center", va="bottom", fontsize=7.6, color=TERRACOTTA if i == 0 else NAVY, fontweight="bold")

    ax_q.axhline(ew_bm, color=SLATE_DARK, linestyle="--", linewidth=1.1, label=f"All eligible shares, gross ({ew_bm:.1f}%)")

    avoid_ann = float(r_b["loser_avoidance_ew_minus_q1_ann"]) * 100
    posthoc = pd.read_csv(TABLE_DIR / "table_posthoc_model_design_checks.csv")
    q1_t = float(posthoc[(posthoc["check"] == "Bottom-fifth shortfall (gross)") & (posthoc["model"] == "Elastic Net")]["t"].iloc[0])
    ax_q.annotate(
        f"Lowest fifth trails the average share by\n"
        f"{float(r_a['loser_avoidance_ew_minus_q1_ann']) * 100:.1f} points (Baseline) and {avoid_ann:.1f} (Quarterly);\n"
        f"the difference is not reliable (t = {q1_t:.2f})",
        xy=(0 + w / 2, vb_q[0] + 1.85),
        xytext=(1.75, 29.8),
        ha="center", va="top", fontsize=7.8, color=TERRACOTTA, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF8F6", edgecolor=TERRACOTTA, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=1.2, connectionstyle="arc3,rad=0.14"),
    )

    ax_q.set_xticks(xq)
    ax_q.set_xticklabels(q_lbls, fontsize=8.8)
    ax_q.set_ylim(0, 35.0)
    ax_q.set_ylabel("Annualised Gross Return by Quintile (%/yr)", fontsize=8.6, color=SLATE_DARK)
    ax_q.set_title("B. Gross Return by Score Quintile", fontsize=10.1, fontweight="bold", color=NAVY, loc="left", pad=6)
    ax_q.legend(frameon=False, fontsize=7.8, loc="upper left")

    fig.suptitle(
        "Figure 4.3: Wealth, Drawdown and Quintile Returns by Arm",
        fontsize=12.6, fontweight="bold", color=NAVY, x=0.025, y=0.97, ha="left",
    )
    fig.text(
        0.025, 0.918,
        "Left: Cumulative net wealth & peak-to-trough drawdown (Tiered TC, 2020–2025). Right: Equal-weight quintile returns (Q1 bottom 20% to Q5 top 20%).",
        fontsize=9.1, color=SLATE_MID, ha="left",
    )
    _add_footer(fig, "Source: Author's HOSE non-financial panel, 2020–2025 (Memmel 2003 Sharpe z-test & circular block-bootstrap MDD test, block length=3, B=2,000).")
    plt.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.085)
    fig.savefig(FIG_DIR / "fig4_2_cumulative_wealth_arm_a_vs_b.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDITORIAL FIGURE 4.4 (fig4_3): WHEN DOES IT WORK & FOR WHOM (CIO AUM)?
# ---------------------------------------------------------------------------
def plot_fig4_3_h2_h3_heatmap() -> None:
    paired = pd.read_csv(TABLE_DIR / "table_arm_b_vs_arm_a_paired.csv")
    h2 = pd.read_csv(TABLE_DIR / "table_h2_conditional_splits.csv")
    h3 = pd.read_csv(TABLE_DIR / "table_h3_liquidity_cost_matrix.csv")
    cio = pd.read_csv(TABLE_DIR / "table_cio_aum_economics.csv")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Forest / 95% CI Plot for Elastic Net Arm B - Arm A
    _apply_editorial_style(ax0)
    en_full = paired[(paired["comparison"] == "Arm B (Conservative) - Arm A") & (paired["method"] == "Elastic Net Logistic")].iloc[0]
    en_h2 = h2[h2["method"] == "Elastic Net Logistic"].set_index("window")
    en_h3 = h3[h3["method"] == "Elastic Net Logistic"].set_index("window")

    rows_ci = [
        ("Full Test Period (72m)", en_full),
        ("H2: Stale Annual (Aug–Mar)", en_h2.loc["Stale-Annual Months (M7-M14, Sep-Mar)"]),
        ("H2: Fresh Annual (Mar–Jul)", en_h2.loc["Fresh-Annual Months (M3-M6, Apr-Aug)"]),
        ("H2: High Accounting Novelty", en_h2.loc["High Quarterly Novelty (Top 50%)"]),
        ("H2: Low Accounting Novelty", en_h2.loc["Low Quarterly Novelty (Bottom 50%)"]),
        ("H2: Small One-Month Price Move", en_h2.loc["Low Pre-Drift |ret_1m| (Bottom 50%)"]),
        ("H2: Large One-Month Price Move", en_h2.loc["High Pre-Drift |ret_1m| (Top 50%)"]),
        ("H3: 2020–21 Retail Boom", en_h3.loc["Regime: 2020-2021 (Retail Boom)"]),
        ("H3: 2022–23 Credit Stress", en_h3.loc["Regime: 2022-2023 (Stress & Recovery)"]),
        ("H3: 2024–25 Pre-Upgrade 2Y", en_h3.loc["Regime: 2024-2025 (Recent 2Y)"]),
    ][::-1]

    y = np.arange(len(rows_ci))
    ax0.axvline(0, color=SLATE_DARK, linestyle="--", linewidth=1.1)
    for idx, (lbl, r) in enumerate(rows_ci):
        est = float(r["delta_net_tiered_ann"]) * 100
        lo = float(r["delta_net_tiered_ci_lo_ann"]) * 100
        hi = float(r["delta_net_tiered_ci_hi_ann"]) * 100
        if "2024–25" in lbl:
            c = TERRACOTTA
        elif est >= 0 and lo > 0:
            c = TEAL
        elif "Full OOS" in lbl:
            c = NAVY
        else:
            c = STEEL
        ax0.hlines(idx, lo, hi, color=c, linewidth=2.0, alpha=0.65)
        ax0.scatter(est, idx, color=c, s=55, zorder=4)
        ax0.text(hi + 0.35, idx, f"{est:+.1f}%  [{lo:+.1f}%, {hi:+.1f}%]", va="center", ha="left", fontsize=7.6, color=SLATE_DARK)

    ax0.set_yticks(y)
    ax0.set_yticklabels([r[0] for r in rows_ci], fontsize=8.4)
    ax0.set_xlim(-12.0, 26.5)
    ax0.set_xlabel("Quarterly Arm − Baseline Arm Net Return Spread & 95% HAC CI (%/yr)", fontsize=8.4, color=SLATE_DARK)
    ax0.set_title("A. Elastic Net: No Condition Passes Multiple-Test Control", fontsize=10.0, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Panel B: Clean Grouped Bar Chart of CIO Net Surplus After Full USD 120k/yr PIT Cost
    ax1.set_facecolor("white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#D1D5DB")
    ax1.spines["bottom"].set_color("#D1D5DB")
    ax1.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.6)
    ax1.set_axisbelow(True)

    tiers = ["$5M Boutique (125B VND)", "$20M Mid-Cap (500B VND)", "$50M Institutional (1,250B VND)"]
    x_lbls = [
        "USD 5M Boutique\n(ADTV >= 1B EW)\nPIT Cost: 240 bps",
        "USD 20M Mid-Cap\n(ADTV >= 3B EW,\nre-fitted)\nPIT Cost: 60 bps",
        "USD 50M Inst.\n(ADTV >= 3B VW,\nre-fitted)\nPIT Cost: 24 bps",
    ]
    xt = np.arange(len(tiers))
    w = 0.34

    en_cio = cio[cio["method"] == "Elastic Net Logistic"].set_index("fund_tier")
    nm_cio = cio[cio["method"] == "Non-ML Scoring Rule"].set_index("fund_tier")

    en_surp = [float(en_cio.loc[t, "net_surplus_full_bps"]) for t in tiers]
    en_t    = [float(en_cio.loc[t, "incremental_t_hac"]) for t in tiers]
    nm_surp = [float(nm_cio.loc[t, "net_surplus_full_bps"]) for t in tiers]
    nm_t    = [float(nm_cio.loc[t, "incremental_t_hac"]) for t in tiers]

    ax1.axhline(0, color=SLATE_DARK, linewidth=1.1)

    # Elastic Net bars: muted slate for NS positive (+16 bps), bold terracotta for negative institutional cliff
    en_colors = ["#94A3B8", TERRACOTTA, TERRACOTTA]
    en_bars = ax1.bar(xt - w / 2, en_surp, width=w, color=en_colors, edgecolor=NAVY, linewidth=0.8, label="Elastic Net (Primary ML)")

    # Fixed Rule bars: solid teal for borderline USD 5M pilot (+136, t=1.83), hatched pale steel for statistically noisy (NS)
    nm_colors = [TEAL, "#CBD5E1", "#CBD5E1"]
    nm_bars = ax1.bar(xt + w / 2, nm_surp, width=w, color=nm_colors, edgecolor=STEEL, linewidth=0.8, label="Fixed Rule (Non-ML)")
    nm_bars[1].set_hatch("//")
    nm_bars[2].set_hatch("//")
    en_bars[0].set_hatch("//")

    # Direct clean labels with clear CIO verdict tags (zero overlap!)
    en_tags = [f"{en_surp[0]:+.1f}\n(NS,\nt={en_t[0]:.2f})", f"{en_surp[1]:.1f}\n(t={en_t[1]:.2f})\nREJECT", f"{en_surp[2]:.1f} bps\n(t={en_t[2]:.2f})\nREJECT"]
    nm_tags = [f"{nm_surp[0]:+.1f} bps\n(t={nm_t[0]:.2f})\nPAPER PILOT", f"{nm_surp[1]:+.1f}\n(NS, t={nm_t[1]:.2f})\nREJECT", f"{nm_surp[2]:+.1f}\n(NS, t={nm_t[2]:.2f})\nREJECT"]

    for i in range(3):
        x_en = xt[i] - w / 2 - (0.06 if i == 0 else 0.0)
        if en_surp[i] >= 0:
            ax1.text(x_en, en_surp[i] + 18, en_tags[i], ha="center", va="bottom", fontsize=7.4, color=SLATE_MID, fontweight="bold")
        elif i == 1:
            # Place -546 bps cleanly inside the tall crimson bar in bold white text
            ax1.text(x_en, en_surp[i] * 0.5, en_tags[i], ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")
        else:
            ax1.text(x_en, en_surp[i] - 20, en_tags[i], ha="center", va="top", fontsize=7.6, color=TERRACOTTA, fontweight="bold")
        c_nm = TEAL if i == 0 else SLATE_MID
        ax1.text(xt[i] + w / 2, nm_surp[i] + 18, nm_tags[i], ha="center", va="bottom", fontsize=7.4, color=c_nm, fontweight="bold")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=TERRACOTTA, edgecolor=NAVY, label="Elastic Net, negative estimate (REJECT)"),
        Patch(facecolor=TEAL, edgecolor=STEEL, label="Fixed Rule, paper pilot only (USD 5M)"),
        Patch(facecolor="#CBD5E1", edgecolor=STEEL, hatch="//", label="Statistically Noisy (NS, REJECT)"),
    ]
    ax1.set_xticks(xt)
    ax1.set_xticklabels(x_lbls, fontsize=8.0)
    ax1.set_xlim(-0.58, 2.58)
    ax1.set_ylim(-640, 560)
    ax1.set_ylabel("Net Surplus After Full USD 120k/yr PIT Cost (bps/yr)", fontsize=8.4, color=SLATE_DARK)
    ax1.set_title("B. Net Surplus After PIT Cost by Fund Scale", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.legend(handles=legend_handles, frameon=False, fontsize=7.6, loc="upper left", ncol=1)

    fig.suptitle(
        "Figure 4.4: Conditional Uncertainty and Fund-Scale Hurdles",
        fontsize=12.6, fontweight="bold", color=NAVY, x=0.025, y=0.97, ha="left",
    )
    fig.text(
        0.025, 0.915,
        "Left: Sub-period & condition 95% confidence intervals (Elastic Net Quarterly Arm − Baseline Arm). Right: Net surplus after USD 120k/yr PIT overhead.",
        fontsize=9.1, color=SLATE_MID, ha="left",
    )
    _add_footer(fig, "Source: Author's HOSE non-financial panel (Tables 4.3 and 6.2). Note: Hatched bars indicate statistically insignificant spreads (NS); USD 120k/yr is full PIT scenario cost.")
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.89])
    fig.savefig(FIG_DIR / "fig4_3_h2_h3_conditional_heatmap.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDITORIAL FIGURE 4.5 (fig4_4): MODEL COMPLEXITY (H4) & Q5 VS Q1 QUALITY PROFILE
# ---------------------------------------------------------------------------
def plot_fig4_4_breakeven_tc_and_complexity() -> None:
    h4 = pd.read_csv(TABLE_DIR / "thesis_table_4_5a_h4_model_complexity.csv")
    pb = pd.read_parquet(DIAG_DIR / "arm_b_oos_predictions.parquet")
    panel_b = pd.read_parquet(CLEAN_DIR / "panel_arm_b_nonfin.parquet")

    merged = pb[["formation_date", "ticker", "score_elasticnet", "ret_next_1m"]].merge(
        panel_b[["formation_date", "ticker", "roe_ttm", "cfo_assets_ttm", "gp_assets_ttm", "net_margin_ttm", "vol_60d", "debt_to_assets_q"]],
        on=["formation_date", "ticker"], how="left",
    )
    med_rows = []
    for _, grp in merged.groupby("formation_date"):
        g = grp.dropna(subset=["score_elasticnet", "ret_next_1m"]).sort_values(["score_elasticnet", "ticker"], ascending=[False, True])
        n = len(g)
        k = max(5, int(n * 0.20))
        q5, q1 = g.iloc[:k], g.iloc[-k:]
        med_rows.append(
            {
                "q5_roe": q5["roe_ttm"].median() * 100, "q1_roe": q1["roe_ttm"].median() * 100,
                "q5_cfo": q5["cfo_assets_ttm"].median() * 100, "q1_cfo": q1["cfo_assets_ttm"].median() * 100,
                "q5_gpa": q5["gp_assets_ttm"].median() * 100, "q1_gpa": q1["gp_assets_ttm"].median() * 100,
                "q5_nm": q5["net_margin_ttm"].median() * 100, "q1_nm": q1["net_margin_ttm"].median() * 100,
                "q5_vol": q5["vol_60d"].median() * 100, "q1_vol": q1["vol_60d"].median() * 100,
                "q5_debt": q5["debt_to_assets_q"].median() * 100, "q1_debt": q1["debt_to_assets_q"].median() * 100,
            }
        )
    prof = pd.DataFrame(med_rows).median()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.patch.set_facecolor("white")

    # Panel A: H4 Model Complexity Paired Comparisons (with 95% CIs)
    _apply_editorial_style(ax0)
    h4_rev = h4.iloc[::-1].reset_index(drop=True)
    y0 = np.arange(len(h4_rev))
    ax0.axvline(0, color=SLATE_DARK, linestyle="--", linewidth=1.1)
    for idx, r in h4_rev.iterrows():
        est = float(r["delta_net_tiered_ann"]) * 100
        lo = float(r["delta_net_tiered_ci_lo_ann"]) * 100
        hi = float(r["delta_net_tiered_ci_hi_ann"]) * 100
        pval = float(r["delta_net_tiered_p_hac"])
        c = TERRACOTTA if (est < 0 and hi < 0) else (NAVY if "Elastic Net" in r["comparison"] and est > 0 else SLATE_MID)
        ax0.hlines(idx, lo, hi, color=c, linewidth=2.2, alpha=0.75)
        ax0.scatter(est, idx, color=c, s=60, zorder=4)
        x_txt = max(hi + 0.45, 0.55)
        ax0.text(x_txt, idx, f"{est:+.2f}%  (p={pval:.2f}, q={float(r['q_fdr_net_tiered']):.2f})", va="center", ha="left", fontsize=8.0,
                 fontweight="bold" if c == TERRACOTTA else "normal", color=c)

    y_lbls = [
        f"{r['method'].replace('Arm B (Conservative Q)', 'Quarterly Arm (+PIT)').replace('Arm A (Annual-Only)', 'Baseline Arm (Annual)')}\n"
        f"{r['comparison'].replace('HistGBDT', 'Boosted Trees')}"
        for _, r in h4_rev.iterrows()
    ]
    ax0.set_yticks(y0)
    ax0.set_yticklabels(y_lbls, fontsize=8.2)
    ax0.set_xlim(-14.5, 22.5)
    ax0.set_xlabel("Paired Net Return Difference & 95% HAC CI (%/yr)", fontsize=8.5, color=SLATE_DARK)
    ax0.set_title("A. H4: No Comparison Passes Multiple-Test Control", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Panel B: Actual Fundamental Profile Selected (Q5 Top 20% vs Q1 Bottom 20%)
    ax1.set_facecolor("white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#D1D5DB")
    ax1.spines["bottom"].set_color("#D1D5DB")
    ax1.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6, alpha=0.6)
    ax1.set_axisbelow(True)

    metrics = [
        ("ROE\n(TTM %)", "q5_roe", "q1_roe"),
        ("Cash Flow /\nAssets (%)", "q5_cfo", "q1_cfo"),
        ("Gross Profit /\nAssets (%)", "q5_gpa", "q1_gpa"),
        ("Net Margin\n(TTM %)", "q5_nm", "q1_nm"),
        ("Daily Vol\n(60d %)", "q5_vol", "q1_vol"),
    ]
    xm = np.arange(len(metrics))
    w = 0.35
    v5 = [float(prof[k5]) for _, k5, _ in metrics]
    v1 = [float(prof[k1]) for _, _, k1 in metrics]

    ax1.axhline(0, color=SLATE_DARK, linewidth=0.8)
    ax1.bar(xm - w / 2, v5, width=w, color=NAVY, label="Highest-scored 20% (bought)")
    ax1.bar(xm + w / 2, v1, width=w, color=TERRACOTTA, alpha=0.80, label="Lowest-scored 20%")

    for i, (a5, a1) in enumerate(zip(v5, v1)):
        ax1.text(xm[i] - w / 2, a5 + 0.35, f"{a5:.1f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=NAVY)
        if a1 >= 0:
            ax1.text(xm[i] + w / 2, a1 + 0.35, f"{a1:.1f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=TERRACOTTA)
        else:
            ax1.text(xm[i] + w / 2, a1 - 0.35, f"{a1:.2f}%", ha="center", va="top", fontsize=8.1, fontweight="bold", color=TERRACOTTA)

    ax1.text(
        0.02, 0.98, f"Debt to assets (off scale):\n{prof['q5_debt']:.1f}% highest vs. {prof['q1_debt']:.1f}% lowest.\nThese are model inputs, not independent proof.",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.6, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_SOFT, edgecolor=SLATE_LIGHT, lw=0.9),
    )
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax1.set_ylim(-3.5, 18.5)
    ax1.set_ylabel("72-Month Median Fundamental / Risk Metric (%)", fontsize=8.5, color=SLATE_DARK)
    ax1.set_title("B. Profile of Highest- and Lowest-Scored Firms", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.suptitle(
        "Figure 4.5: Added Complexity Earned No Reliable Reward",
        fontsize=12.4, fontweight="bold", color=NAVY, x=0.025, y=0.97, ha="left",
    )
    fig.text(
        0.025, 0.915,
        "Left: Paired complexity spreads (H4, Table 4.4). Right: Realised median financials & volatility of Elastic Net Quarterly Arm top vs. bottom quintiles.",
        fontsize=9.1, color=SLATE_MID, ha="left",
    )
    _add_footer(fig, "Source: Author's HOSE non-financial panel across 72 out-of-sample months (2020–2025).")
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.89])
    fig.savefig(FIG_DIR / "fig4_4_breakeven_tc_and_complexity.png", dpi=300, facecolor="white")
    plt.close(fig)


def write_data_freeze_manifest() -> None:
    """Write deterministic SHA-256 manifest locking all clean parquets, 84-PDF audit sheets & thesis tables."""
    targets = (
        sorted(CLEAN_DIR.glob("*.parquet"))
        + sorted(TABLE_DIR.glob("thesis_table_*.csv"))
        + [
            TABLE_DIR / "table_audit_84pdf_summary.csv",
            AUDIT_DIR / "audit_fiinx_48.csv",
            AUDIT_DIR / "audit_vietcap_pdf_48.csv",
            AUDIT_DIR / "stratified_filing_audit_sheet.csv",
        ]
    )
    lines = ["# Stage 2 v2.1 + 84-PDF Official Audit Hard Data Freeze — SHA-256 Manifest"]
    for p in targets:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(ROOT).as_posix()
        lines.append(f"{h}  {rel}")
    manifest_path = DIAG_DIR / "v2.1_data_freeze_sha256.txt"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Freeze] Wrote SHA-256 manifest ({len(targets)} files) -> {manifest_path}")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    compile_thesis_tables()
    plot_fig2_1_conceptual_framework()
    plot_fig4_0_forensic_pdf_audit()
    plot_fig4_1_waterfall()
    plot_fig4_2_cumulative_wealth_and_drawdown()
    plot_fig4_3_h2_h3_heatmap()
    plot_fig4_4_breakeven_tc_and_complexity()
    write_data_freeze_manifest()
    print("[Figures] Saved all 6 Editorial 300-DPI figures cleanly.")


if __name__ == "__main__":
    main()
