#!/usr/bin/env python3
"""
Experiment 1 (Post-Dissertation Research Extension):
Small-N Tabular ML Benchmark on HOSE Point-in-Time Data
(Gu, Kelly & Xiu, 2020 NN2-style MLP vs. Economic Monotonic-Constrained HistGBDT
 vs. Unconstrained HistGBDT, Elastic Net, and Fixed Rule).

Read-only on frozen local panels (`data/clean/panel_arm_a_nonfin_v2.parquet`,
`data/clean/panel_arm_b_nonfin.parquet`, `data/clean/vn_ff4_monthly.parquet`).
Does NOT touch any frozen dissertation tables, drafts, or DOCX files.

Outputs (strictly aggregate; zero firm-level tickers or vendor financials):
  - experiments/results/exp1_small_n_ml_benchmark.csv
  - experiments/results/exp1_paired_quarterly_vs_baseline.csv
  - experiments/results/exp1_monthly_series.csv
  - experiments/figures/exp1_small_n_ml_benchmark.png
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
OUT_RES = ROOT / "experiments" / "results"
OUT_FIG = ROOT / "experiments" / "figures"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

MLP_SEEDS = [42, 7, 101, 2024, 13]

# Textbook economic monotonicity constraints aligned strictly with the pre-specified Fixed Rule
# (+1 = higher feature predicts higher return; -1 = lower predicts higher; 0 = unconstrained)
MONOTONIC_SIGN_MAP = {
    "ret_1m": -1,
    "ret_3m": 0,
    "ret_6m": 1,
    "ret_12m_skip1m": 1,
    "vol_60d": -1,
    "log_mcap": 0,
    "log_adtv_60d": 1,
    "turnover_60d": 0,
    "bm_ann": 1,
    "bm_q": 1,
    "neg_equity_flag_ann": -1,
    "neg_equity_flag_q": -1,
    "roe_ann": 1,
    "roe_ttm": 1,
    "gp_assets_ann": 1,
    "gp_assets_ttm": 1,
    "gross_margin_ann": 0,
    "gross_margin_ttm": 0,
    "net_margin_ann": 1,
    "net_margin_ttm": 1,
    "cfo_assets_ann": 1,
    "cfo_assets_ttm": 1,
    "accruals_ann": -1,
    "accruals_ttm": -1,
    "debt_to_assets_ann": -1,
    "debt_to_assets_q": -1,
    "asset_growth_ann": 0,
    "asset_growth_q_yoy": 0,
    "rev_growth_ann": 0,
    "rev_growth_q_yoy": 0,
    "npat_change_assets_ann": 1,
    "npat_sue_assets_q": 1,
    "roe_novelty_q_minus_ann": 0,
    "margin_novelty_q_minus_ann": 0,
    "report_age_days": 0,
}


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_new_models_walkforward(
    panel: pd.DataFrame,
    feature_cols: list[str],
    engine,
    arm_label: str,
    train_start: str = "2017-01-01",
    oos_years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025),
) -> pd.DataFrame:
    """Expanding annual walk-forward for Monotonic HistGBDT (10 seeds) and Small-N MLP-2 (5 seeds)."""
    std_panel = engine.rank_standardize_cross_section(panel, feature_cols)
    mono_cst = [MONOTONIC_SIGN_MAP[c] for c in feature_cols]

    gb_grid = [(d, l2) for d in (2, 3) for l2 in (5.0, 25.0, 100.0)]
    mlp_grid = [0.01, 0.1, 1.0, 5.0]

    chunks = []
    for yr in oos_years:
        test_df = std_panel[std_panel["formation_date"].dt.year == yr].copy()
        first_test_date = test_df["formation_date"].min()
        train_df = std_panel[
            (std_panel["formation_date"] >= train_start)
            & (std_panel["return_end_date"] <= first_test_date)
        ].copy()
        assert train_df["return_end_date"].max() <= first_test_date, f"Leak detected in {yr}!"

        X_tr = train_df[feature_cols].to_numpy(dtype=float)
        y_tr = train_df["y_above_med"].to_numpy(dtype=int)
        X_te = test_df[feature_cols].to_numpy(dtype=float)

        # 1. Monotonic-Constrained HistGBDT (exact same grid & 10-seed bagging as official HistGBDT)
        best_sc, best_gb = -999.0, (2, 25.0)
        for d_val, l2_val in gb_grid:
            sc = engine._eval_cv_rank_ic_factory(
                lambda _n, dv=d_val, l2v=l2_val: HistGradientBoostingClassifier(
                    max_depth=dv,
                    learning_rate=0.03,
                    l2_regularization=l2v,
                    max_iter=100,
                    min_samples_leaf=50,
                    max_bins=63,
                    max_features=0.8,
                    monotonic_cst=mono_cst,
                    early_stopping=False,
                    random_state=42,
                ),
                train_df,
                feature_cols,
            )
            if pd.notna(sc) and sc > best_sc:
                best_sc, best_gb = sc, (d_val, l2_val)

        mono_preds = []
        for sd in engine.HISTGBDT_SEEDS:
            clf = HistGradientBoostingClassifier(
                max_depth=best_gb[0],
                learning_rate=0.03,
                l2_regularization=best_gb[1],
                max_iter=100,
                min_samples_leaf=50,
                max_bins=63,
                max_features=0.8,
                monotonic_cst=mono_cst,
                early_stopping=False,
                random_state=sd,
            )
            clf.fit(X_tr, y_tr)
            mono_preds.append(clf.predict_proba(X_te)[:, 1])
        test_df["score_mono_gbdt"] = np.mean(mono_preds, axis=0)

        # 2. Small-N MLP-2 (Gu, Kelly & Xiu 2020 NN2-style: 32 -> 16 ReLU, L2 tuned via past 3-block CV)
        best_mlp_sc, best_alpha = -999.0, 1.0
        for a_val in mlp_grid:
            sc = engine._eval_cv_rank_ic_factory(
                lambda _n, av=a_val: MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=av,
                    batch_size=256,
                    learning_rate_init=1e-3,
                    max_iter=120,
                    early_stopping=True,
                    n_iter_no_change=10,
                    validation_fraction=0.15,
                    random_state=42,
                ),
                train_df,
                feature_cols,
            )
            if pd.notna(sc) and sc > best_mlp_sc:
                best_mlp_sc, best_alpha = sc, a_val

        mlp_preds = []
        for sd in MLP_SEEDS:
            mlp = MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="adam",
                alpha=best_alpha,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=120,
                early_stopping=True,
                n_iter_no_change=10,
                validation_fraction=0.15,
                random_state=sd,
            )
            mlp.fit(X_tr, y_tr)
            mlp_preds.append(mlp.predict_proba(X_te)[:, 1])
        test_df["score_mlp2"] = np.mean(mlp_preds, axis=0)

        print(f"  [{arm_label}] {yr}: MonoGBDT={best_gb} | MLP-2 alpha={best_alpha}")
        chunks.append(test_df)

    return pd.concat(chunks, ignore_index=True)


def summarize_portfolio(port_df: pd.DataFrame, ff4: pd.DataFrame, engine, arm: str, model: str) -> dict:
    m = port_df.merge(
        ff4[["formation_date", "RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
        on="formation_date",
        how="left",
    ).sort_values("formation_date").reset_index(drop=True)
    ic_s = engine.proto.hac_mean_stats(m["rank_ic"])
    rm = engine._risk_metrics(m["net_ret_tiered"], m["RF"])
    ff4_r = engine._ff4_full_hac(m["net_ret_tiered"] - m["RF"], m)
    return {
        "arm": arm,
        "model": model,
        "months": len(m),
        "mean_rank_ic": float(ic_s["mean"]),
        "rank_ic_t_hac": float(ic_s["t_hac"]),
        "gross_ret_pct": float(m["gross_ret"].mean() * 1200.0),
        "net_tiered_pct": float(m["net_ret_tiered"].mean() * 1200.0),
        "turnover_1w_yr_pct": float(m["turnover_one_way"].sum() / 6.0 * 100.0),
        "vol_pct": float(rm["vol_ann"] * 100.0),
        "sharpe": float(rm["excess_sharpe"]),
        "max_dd_pct": float(rm["mdd"] * 100.0),
        "ff4_alpha_pct": float(ff4_r["alpha_ann"] * 100.0),
        "ff4_alpha_t": float(ff4_r["alpha_t_hac"]),
        "beta_hml": float(ff4_r["b_hml"]),
    }


def make_figure(bench_df: pd.DataFrame, paired_df: pd.DataFrame) -> None:
    style = _load_mod("style", "src/story_figure_style.py")
    ACCENT, INK, GREY, PALE = style.ACCENT, style.INK, style.GREY, style.PALE

    order = [
        "Fixed Rule",
        "Elastic Net",
        "Monotonic HistGBDT",
        "MLP-2 (32-16 ReLU)",
        "Unconstrained HistGBDT",
    ]
    q_df = bench_df[bench_df["arm"] == "Quarterly"].set_index("model").reindex(order)
    p_df = paired_df.set_index("model").reindex(order)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(style.WIDTH + 0.90, 3.45),
        gridspec_kw={"width_ratios": [1.15, 1.05], "wspace": 0.24},
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.22, right=0.97, top=0.83, bottom=0.17)

    y = np.arange(len(order))[::-1]
    colors_a = [
        ACCENT if m == "Monotonic HistGBDT" else (INK if m in ("Fixed Rule", "Elastic Net") else GREY)
        for m in order
    ]

    # Panel A: Quarterly Arm Out-of-Sample Mean Rank IC & Net Tiered Return
    style.quiet(ax1, grid="x", left=True)
    style.panel_title(ax1, "A. Quarterly Arm accuracy (Mean Rank IC)", x=-0.26)
    bars1 = ax1.barh(y, q_df["mean_rank_ic"].values, height=0.56, color=colors_a)
    ax1.axvline(0.0, color=INK, linewidth=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(order, fontsize=8.0)
    ax1.set_xlabel("Monthly Spearman Rank IC (2020–2025)", fontsize=8.0)
    ax1.set_xlim(0.0, 0.088)
    for bar, m in zip(bars1, order):
        ic_v = q_df.loc[m, "mean_rank_ic"]
        net_v = q_df.loc[m, "net_tiered_pct"]
        sr_v = q_df.loc[m, "sharpe"]
        ax1.text(
            max(ic_v, 0.0) + 0.0014,
            bar.get_y() + bar.get_height() / 2,
            f"{ic_v:.3f} ({net_v:.1f}%, SR {sr_v:.2f})",
            va="center", ha="left", fontsize=7.1,
            fontweight="bold" if m == "Monotonic HistGBDT" else "normal",
            color=ACCENT if m == "Monotonic HistGBDT" else INK,
        )

    # Panel B: Paired Quarterly − Baseline Net Spread (pp/yr) with 95% HAC CI
    style.quiet(ax2, grid="x", left=True)
    style.panel_title(ax2, "B. Quarterly − Baseline (pp/yr, 95% CI)", x=0.0)
    ax2.axvline(0.0, color=INK, linewidth=0.8, linestyle="--")
    for yi, m in zip(y, order):
        est = p_df.loc[m, "delta_net_pp"]
        ci_lo = p_df.loc[m, "ci95_lo"]
        ci_hi = p_df.loc[m, "ci95_hi"]
        col = ACCENT if m == "Monotonic HistGBDT" else (INK if est > 0 else GREY)
        ax2.plot([ci_lo, ci_hi], [yi, yi], color=col, linewidth=1.6)
        ax2.scatter([est], [yi], color=col, s=36, zorder=4)
        ax2.text(
            ci_hi + 0.45, yi, f"{est:+.2f} (t={p_df.loc[m, 't_hac_net']:+.2f})",
            va="center", ha="left", fontsize=7.1,
            fontweight="bold" if m == "Monotonic HistGBDT" else "normal",
            color=col,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(order))
    ax2.set_xlabel("Paired net return spread (pp/yr, tiered costs)", fontsize=8.0)
    ax2.set_xlim(-10.5, 22.0)

    fig.suptitle(
        "Small-N Tabular ML Benchmark on HOSE PIT Panel (N ≈ 181/mo, 72m OOS)",
        x=0.02, y=0.97, ha="left", fontsize=9.8, fontweight="bold", color=INK,
    )
    fig.savefig(OUT_FIG / "exp1_small_n_ml_benchmark.png", dpi=300)
    plt.close(fig)


def main() -> None:
    engine = _load_mod("engine", "src/08_ingest_quarterly_delisted_and_run_arm_b.py")
    forms = _load_mod("forms", "src/18_tests_named_in_ethics_form.py")

    panel_a = pd.read_parquet(CLEAN_DIR / "panel_arm_a_nonfin_v2.parquet")
    panel_b = pd.read_parquet(CLEAN_DIR / "panel_arm_b_nonfin.parquet")
    ff4 = pd.read_parquet(CLEAN_DIR / "vn_ff4_monthly.parquet")
    oos_a_ref = pd.read_parquet(DIAG_DIR / "arm_a_oos_predictions.parquet")
    oos_b_ref = pd.read_parquet(DIAG_DIR / "arm_b_oos_predictions.parquet")

    print("Running Experiment 1 walk-forward on Baseline Arm (Annual)...")
    oos_a_new = run_new_models_walkforward(panel_a, engine.FEATURE_COLS_ARM_A, engine, "Baseline")
    print("Running Experiment 1 walk-forward on Quarterly Arm (Conservative PIT)...")
    oos_b_new = run_new_models_walkforward(panel_b, engine.FEATURE_COLS_ARM_B, engine, "Quarterly")

    # Merge new predictions onto frozen reference OOS frames to guarantee identical 13,074 rows
    key_cols = ["ticker", "formation_date"]
    oos_a = oos_a_ref.merge(oos_a_new[key_cols + ["score_mono_gbdt", "score_mlp2"]], on=key_cols, how="left", validate="one_to_one")
    oos_b = oos_b_ref.merge(oos_b_new[key_cols + ["score_mono_gbdt", "score_mlp2"]], on=key_cols, how="left", validate="one_to_one")
    assert len(oos_a) == 13074 and len(oos_b) == 13074
    assert oos_a["score_mono_gbdt"].notna().all() and oos_b["score_mlp2"].notna().all()

    model_specs = [
        ("Fixed Rule", "score_nonml"),
        ("Elastic Net", "score_elasticnet"),
        ("Unconstrained HistGBDT", "score_histgbdt"),
        ("Monotonic HistGBDT", "score_mono_gbdt"),
        ("MLP-2 (32-16 ReLU)", "score_mlp2"),
    ]

    bench_rows = []
    paired_rows = []
    monthly_frames = []

    for label, col in model_specs:
        pa_port = engine.compute_portfolio_v2(oos_a, col, weighting="ew")
        pb_port = engine.compute_portfolio_v2(oos_b, col, weighting="ew")
        assert len(pa_port) == 72 and len(pb_port) == 72

        bench_rows.append(summarize_portfolio(pa_port, ff4, engine, "Baseline", label))
        bench_rows.append(summarize_portfolio(pb_port, ff4, engine, "Quarterly", label))

        # Paired Quarterly - Baseline
        diff_net = (pb_port["net_ret_tiered"].to_numpy() - pa_port["net_ret_tiered"].to_numpy()) * 1200.0
        diff_ic = pb_port["rank_ic"].to_numpy() - pa_port["rank_ic"].to_numpy()
        d_net_s = engine.proto.hac_mean_stats(pd.Series(diff_net))
        d_ic_s = engine.proto.hac_mean_stats(pd.Series(diff_ic))

        ma = pa_port.merge(ff4[["formation_date", "RF"]], on="formation_date", how="left")
        mb = pb_port.merge(ff4[["formation_date", "RF"]], on="formation_date", how="left")
        sr_gap, sr_se = forms.sharpe_gap(
            (mb["net_ret_tiered"] - mb["RF"]).to_numpy(),
            (ma["net_ret_tiered"] - ma["RF"]).to_numpy(),
        )
        lw_p = float(2.0 * stats.norm.sf(abs(sr_gap / sr_se))) if sr_se > 1e-12 else np.nan

        paired_rows.append({
            "model": label,
            "delta_rank_ic": float(d_ic_s["mean"]),
            "t_hac_ic": float(d_ic_s["t_hac"]),
            "delta_net_pp": float(d_net_s["mean"]),
            "se_hac_net": float(d_net_s["se_hac"]),
            "t_hac_net": float(d_net_s["t_hac"]),
            "p_hac_net": float(d_net_s["p_hac"]),
            "ci95_lo": float(d_net_s["mean"] - 1.96 * d_net_s["se_hac"]),
            "ci95_hi": float(d_net_s["mean"] + 1.96 * d_net_s["se_hac"]),
            "mde_80_pp": float(2.8016 * d_net_s["se_hac"]),
            "delta_sharpe": float(sr_gap * np.sqrt(12.0)),
            "lw_sharpe_p": lw_p,
        })

        for arm_name, pdf in (("Baseline", pa_port), ("Quarterly", pb_port)):
            tmp = pdf[["formation_date", "n_eligible", "n_selected", "rank_ic", "turnover_one_way", "gross_ret", "net_ret_tiered"]].copy()
            tmp.insert(0, "model", label)
            tmp.insert(0, "arm", arm_name)
            monthly_frames.append(tmp)

    bench_df = pd.DataFrame(bench_rows)
    paired_df = pd.DataFrame(paired_rows)
    monthly_df = pd.concat(monthly_frames, ignore_index=True)

    bench_df.to_csv(OUT_RES / "exp1_small_n_ml_benchmark.csv", index=False)
    paired_df.to_csv(OUT_RES / "exp1_paired_quarterly_vs_baseline.csv", index=False)
    monthly_df.to_csv(OUT_RES / "exp1_monthly_series.csv", index=False)
    make_figure(bench_df, paired_df)

    print("\n=== EXPERIMENT 1: STANDALONE PERFORMANCE ===")
    print(bench_df.to_string(index=False))
    print("\n=== EXPERIMENT 1: PAIRED QUARTERLY − BASELINE ===")
    print(paired_df.to_string(index=False))


if __name__ == "__main__":
    main()
