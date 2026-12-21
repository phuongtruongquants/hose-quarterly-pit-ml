#!/usr/bin/env python3
"""
Experiment 2 (Post-Dissertation Research Extension):
Liquidity- & Impact-Aware Portfolio Optimisation (Jensen et al., 2026 style)
Solving the USD 20M / 50M Unconstrained Min-Var Liquidity Trap on HOSE.

Read-only on frozen OOS predictions (`data/diagnostics/arm_{a,b}_oos_predictions.parquet`),
`data/clean/hose_daily_market.parquet`, and `data/clean/vn_ff4_monthly.parquet`.
Does NOT touch any frozen dissertation tables, drafts, or DOCX files.

Key idea:
  In `src/23_architectural_extensions.py`, unconstrained Ledoit-Wolf 5% Min-Var
  improved Sharpe and drawdown before impact, but trailed Quarterly EW at USD 20M
  (+1.56% vs +8.30% for Elastic Net) because unconstrained variance minimisation
  tilted into thinly traded defensive stocks.

  This experiment embeds:
    1. Dynamic ADTV participation caps: u_i = min(5%, 5 days * 10% ADTV_i / AUM)
       (with Circular 98/2020 10% single-stock cap relaxation only if infeasible).
    2. Direct smooth convex square-root impact + turnover penalisation inside the
       quarterly Ledoit-Wolf QP (minimising annualised portfolio variance plus
       exact smooth explicit + square-root impact cost from drifted holdings).

Outputs (strictly aggregate; zero firm-level tickers or vendor financials):
  - experiments/results/exp2_impact_aware_portfolio.csv
  - experiments/results/exp2_monthly_series.csv
  - experiments/figures/exp2_impact_aware_frontier.png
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
from scipy import optimize, stats
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
OUT_RES = ROOT / "experiments" / "results"
OUT_FIG = ROOT / "experiments" / "figures"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

VND_PER_USD = 25_000.0
EXPLICIT_BPS = 20.0
IMPACT_Y = 1.0
AUM_MAP = {
    5: 5.0e6 * VND_PER_USD,
    20: 20.0e6 * VND_PER_USD,
    50: 50.0e6 * VND_PER_USD,
}


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_cov_lw(
    tickers: list[str],
    formation_date: pd.Timestamp,
    daily_rets_cov: pd.DataFrame,
    lookback_days: int = 252,
) -> np.ndarray:
    """Annualised Ledoit-Wolf covariance matrix strictly using history <= formation_date."""
    n = len(tickers)
    hist = daily_rets_cov.loc[:formation_date].tail(lookback_days)
    assert len(hist) > 0 and hist.index.max() <= formation_date

    valid = [tk for tk in tickers if tk in hist.columns and hist[tk].notna().sum() >= 60]
    missing = [tk for tk in tickers if tk not in valid]
    cov_full = np.zeros((n, n), dtype=float)
    idx_map = {tk: i for i, tk in enumerate(tickers)}

    if len(valid) >= 2:
        X = hist[valid].fillna(0.0).to_numpy(dtype=float)
        cov_sub = LedoitWolf(assume_centered=False).fit(X).covariance_
        cov_sub = 0.5 * (cov_sub + cov_sub.T)
        iv = [idx_map[tk] for tk in valid]
        cov_full[np.ix_(iv, iv)] = cov_sub
        med_v = float(np.median(np.diag(cov_sub)))
    else:
        med_v = 4e-4

    for tk in missing:
        cov_full[idx_map[tk], idx_map[tk]] = med_v

    return cov_full * 252.0  # annualised covariance


def compute_adtv_bounds(
    adtv_arr: np.ndarray,
    aum_vnd: float,
    base_cap: float = 0.05,
    max_days: float = 5.0,
    participation: float = 0.10,
    circular_cap: float = 0.10,
) -> np.ndarray:
    """Per-stock upper weight cap bound by 5-day 10%-ADTV liquidity budget and Circular 98/2020."""
    n = len(adtv_arr)
    adtv_clean = np.where(np.isfinite(adtv_arr) & (adtv_arr > 0), adtv_arr, 1.0e9)
    raw_cap = np.minimum(base_cap, max_days * participation * adtv_clean / aum_vnd)
    # Guarantee feasibility with comfortable slack (sum >= 1.25), respecting 10% issuer ceiling
    if raw_cap.sum() < 1.25:
        scale = 1.25 / max(raw_cap.sum(), 1e-6)
        raw_cap = np.minimum(circular_cap, raw_cap * scale)
    if raw_cap.sum() < 1.02:
        # Extreme USD 50M illiquid corner: tilt smoothly toward ADTV-proportional weights
        raw_cap = np.maximum(raw_cap, np.minimum(circular_cap, 1.25 * adtv_clean / adtv_clean.sum()))
    if raw_cap.sum() < 1.01:
        raw_cap = np.full(n, max(circular_cap, 1.05 / n))
    return raw_cap


def solve_impact_aware_weights(
    tickers: list[str],
    adtv_arr: np.ndarray,
    vol_arr: np.ndarray,
    prev_w_dict: dict[str, float],
    formation_date: pd.Timestamp,
    daily_rets_cov: pd.DataFrame,
    aum_vnd: float,
    mode: str,
    gamma_risk: float = 2.0,
    tc_mult: float = 4.0,
) -> np.ndarray:
    """
    Modes:
      - 'ew'                : Equal weight
      - 'minvar_uncon'      : Unconstrained Ledoit-Wolf Min-Var (5% cap)
      - 'minvar_adtv_cap'   : ADTV-Capped Ledoit-Wolf Min-Var (5d x 10% ADTV cap)
      - 'impact_penalised'  : ADTV-Capped Ledoit-Wolf + smooth explicit & sqrt-impact penalty
                              (Jensen et al., 2026 style cost-aware portfolio optimiser)
    """
    n = len(tickers)
    if mode == "ew":
        return np.full(n, 1.0 / n)

    cov_ann = build_cov_lw(tickers, formation_date, daily_rets_cov)
    if mode == "minvar_uncon":
        ub = np.full(n, max(0.05, 1.0 / n + 1e-4))
    else:
        ub = compute_adtv_bounds(adtv_arr, aum_vnd, base_cap=0.05)

    # Feasible starting point proportional to upper bounds
    w0 = ub / ub.sum()
    bounds = [(0.0, float(u)) for u in ub]
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}]

    if mode in ("minvar_uncon", "minvar_adtv_cap"):
        res = optimize.minimize(
            lambda w: float(0.5 * w @ cov_ann @ w),
            w0,
            jac=lambda w: cov_ann @ w,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-11, "maxiter": 400},
        )
    elif mode == "impact_penalised":
        w_prev = np.array([prev_w_dict.get(tk, 0.0) for tk in tickers], dtype=float)
        adtv_c = np.where(np.isfinite(adtv_arr) & (adtv_arr > 0), adtv_arr, 1.0e9)
        vol_c = np.where(np.isfinite(vol_arr) & (vol_arr > 0), vol_arr, 0.0227)
        c_exp = EXPLICIT_BPS / 10_000.0
        # Impact coefficient per stock: Y * sigma_i * sqrt(AUM / ADTV_i)
        c_imp = IMPACT_Y * vol_c * np.sqrt(aum_vnd / adtv_c)
        eps = 1e-8
        # When initialising (no prior holdings), minimise variance + entry impact
        has_prev = float(w_prev.sum()) > 1e-6
        w_ref = w_prev if has_prev else np.zeros(n)

        def obj(w: np.ndarray) -> float:
            risk = 0.5 * gamma_risk * float(w @ cov_ann @ w)
            dw = w - w_ref
            dw2 = dw * dw + eps
            # Smooth convex surrogate of annualised cost (4 quarterly rebalances/yr)
            tc = tc_mult * float(np.sum(c_exp * np.sqrt(dw2) + c_imp * np.power(dw2, 0.75)))
            return risk + tc

        def jac(w: np.ndarray) -> np.ndarray:
            g_risk = gamma_risk * (cov_ann @ w)
            dw = w - w_ref
            dw2 = dw * dw + eps
            g_tc = tc_mult * (c_exp * dw / np.sqrt(dw2) + 1.5 * c_imp * dw * np.power(dw2, -0.25))
            return g_risk + g_tc

        res = optimize.minimize(
            obj,
            w0,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-10, "maxiter": 400},
        )
    else:
        raise ValueError(mode)

    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.0, ub)
        s = float(w.sum())
        if s > 1e-8:
            return w / s
    return w0


def simulate_opt_single(
    pred_df: pd.DataFrame,
    score_col: str,
    engine,
    daily_rets_cov: pd.DataFrame,
    monthly_rets: pd.DataFrame,
    aum_usd_m: int,
    mode: str,
    every: int = 3,
    offset: int = 0,
) -> pd.DataFrame:
    aum_vnd = AUM_MAP[aum_usd_m]
    rows, w, last_liq = [], {}, {}
    for i, (dt, grp) in enumerate(pred_df.groupby("formation_date", sort=True)):
        g = grp.dropna(subset=[score_col, "ret_next_1m"]).copy()
        tbps_arr = engine._tiered_one_way_bps(g["adtv_60d_med"].to_numpy())
        cost_month = dict(zip(g["ticker"].values, tbps_arr))
        for tk, adtv, vol_r in zip(g["ticker"].values, g["adtv_60d_med"].values, g["vol_raw"].fillna(0.0227).values):
            last_liq[tk] = (
                float(adtv) if np.isfinite(adtv) and adtv > 0 else 3.0e9,
                float(vol_r) if np.isfinite(vol_r) and vol_r > 0 else 0.0227,
            )

        tiered_c = imp_c = to_1w = 0.0
        if i == 0 or (i % every == offset):
            g_s = g.sort_values([score_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
            k_top = max(5, int(np.floor(len(g_s) * 0.20)))
            sel = g_s.iloc[:k_top]
            w_arr = solve_impact_aware_weights(
                sel["ticker"].tolist(),
                sel["adtv_60d_med"].to_numpy(dtype=float),
                sel["vol_raw"].fillna(0.0227).to_numpy(dtype=float),
                w,
                dt,
                daily_rets_cov,
                aum_vnd=aum_vnd,
                mode=mode,
            )
            new_w = dict(zip(sel["ticker"].values, w_arr))
            if w:
                for tk in set(w) | set(new_w):
                    dw = abs(new_w.get(tk, 0.0) - w.get(tk, 0.0))
                    if dw <= 0.0:
                        continue
                    adtv_tk, vol_tk = last_liq.get(tk, (3.0e9, 0.0227))
                    tbps_tk = float(cost_month.get(tk, 50.0))
                    to_1w += 0.5 * dw
                    tiered_c += dw * (tbps_tk / 10_000.0)
                    exp_c = dw * (EXPLICIT_BPS / 10_000.0)
                    imp_c += exp_c + dw * IMPACT_Y * vol_tk * np.sqrt(dw * aum_vnd / adtv_tk)
            w = new_w

        own = dict(zip(g["ticker"].values, g["ret_next_1m"].values))
        r_map = {}
        for tk in w:
            if tk in own:
                r_map[tk] = float(own[tk])
            elif tk in monthly_rets.columns and dt in monthly_rets.index and pd.notna(monthly_rets.at[dt, tk]):
                r_map[tk] = float(monthly_rets.at[dt, tk])
            else:
                r_map[tk] = 0.0
        gross = sum(w[tk] * r_map[tk] for tk in w)
        denom = max(1.0 + gross, 1e-6)
        drifted = {tk: float(w[tk] * max(1.0 + r_map[tk], 0.0) / denom) for tk in w}
        s_dw = sum(drifted.values())
        w = {tk: v / s_dw for tk, v in drifted.items()} if s_dw > 1e-12 else w

        rows.append({
            "formation_date": dt,
            "turnover_1way": float(to_1w),
            "gross_ret": float(gross),
            "net_tiered": float(gross - tiered_c),
            "net_impact": float(gross - imp_c),
        })
    return pd.DataFrame(rows)


def simulate_opt_avg(pred_df, score_col, engine, daily_rets_cov, monthly_rets, aum_usd_m, mode, every=3):
    if every == 1:
        return simulate_opt_single(pred_df, score_col, engine, daily_rets_cov, monthly_rets, aum_usd_m, mode, 1, 0)
    sims = [
        simulate_opt_single(pred_df, score_col, engine, daily_rets_cov, monthly_rets, aum_usd_m, mode, every, off)
        for off in range(every)
    ]
    out = sims[0][["formation_date"]].copy()
    for col in ("turnover_1way", "gross_ret", "net_tiered", "net_impact"):
        out[col] = np.mean([s[col].to_numpy() for s in sims], axis=0)
    return out


def build_freshness_score(arm_a: pd.DataFrame, arm_b: pd.DataFrame, col: str) -> pd.DataFrame:
    """Exact zero-parameter Decoupled Freshness Gate from src/23_architectural_extensions.py."""
    m = arm_b.merge(
        arm_a[["ticker", "formation_date", col]].rename(columns={col: f"{col}_a"}),
        on=["ticker", "formation_date"],
        how="left",
        validate="one_to_one",
    )
    out = m.copy()
    age = out["report_age_days"].fillna(999.0).to_numpy(dtype=float)
    w_q = np.where(age <= 45.0, 0.75, np.where(age <= 90.0, 0.50, 0.25))
    r_a = out.groupby("formation_date")[f"{col}_a"].rank(pct=True).to_numpy()
    r_b = out.groupby("formation_date")[col].rank(pct=True).to_numpy()
    out["score_freshness"] = (1.0 - w_q) * r_a + w_q * r_b
    return out


def eval_summary(sim_df, ff4, engine, forms, signal_label, constructor, aum_usd_m, ref_df=None) -> dict:
    m = sim_df.merge(
        ff4[["formation_date", "RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
        on="formation_date",
        how="left",
    ).sort_values("formation_date").reset_index(drop=True)
    rm_imp = engine._risk_metrics(m["net_impact"], m["RF"])
    rm_tier = engine._risk_metrics(m["net_tiered"], m["RF"])
    ff4_imp = engine._ff4_full_hac(m["net_impact"] - m["RF"], m)

    d_imp = t_imp = lw_p_imp = np.nan
    if ref_df is not None:
        r = ref_df.merge(ff4[["formation_date", "RF"]], on="formation_date", how="left").sort_values("formation_date")
        ds = engine.proto.hac_mean_stats(pd.Series((m["net_impact"].to_numpy() - r["net_impact"].to_numpy()) * 1200.0))
        d_imp, t_imp = float(ds["mean"]), float(ds["t_hac"])
        sr_g, sr_se = forms.sharpe_gap((m["net_impact"] - m["RF"]).to_numpy(), (r["net_impact"] - r["RF"]).to_numpy())
        lw_p_imp = float(2.0 * stats.norm.sf(abs(sr_g / sr_se))) if sr_se > 1e-12 else np.nan

    return {
        "signal": signal_label,
        "aum_usd_m": aum_usd_m,
        "constructor": constructor,
        "net_tiered_pct": float(m["net_tiered"].mean() * 1200.0),
        "net_impact_pct": float(m["net_impact"].mean() * 1200.0),
        "impact_drag_pp": float((m["gross_ret"].mean() - m["net_impact"].mean()) * 1200.0),
        "turnover_1w_yr_pct": float(m["turnover_1way"].sum() / 6.0 * 100.0),
        "vol_impact_pct": float(rm_imp["vol_ann"] * 100.0),
        "sharpe_tiered": float(rm_tier["excess_sharpe"]),
        "sharpe_impact": float(rm_imp["excess_sharpe"]),
        "max_dd_impact_pct": float(rm_imp["mdd"] * 100.0),
        "ff4_alpha_impact_pct": float(ff4_imp["alpha_ann"] * 100.0),
        "ff4_alpha_impact_t": float(ff4_imp["alpha_t_hac"]),
        "delta_vs_uncon_minvar_pp": d_imp,
        "t_hac_vs_uncon_minvar": t_imp,
        "lw_p_vs_uncon_minvar": lw_p_imp,
    }


def make_figure(res_df: pd.DataFrame) -> None:
    style = _load_mod("style", "src/story_figure_style.py")
    ACCENT, INK, GREY, PALE = style.ACCENT, style.INK, style.GREY, style.PALE
    DARK_RED = "#7F1D1D"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(style.WIDTH + 0.65, 3.65),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.42},
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.83, bottom=0.16)

    # Panel A: USD 20M Post-Impact Net Return for Elastic Net (Quarterly & Freshness)
    sub20 = res_df[(res_df["aum_usd_m"] == 20) & (res_df["signal"].str.startswith("Elastic Net"))].copy()
    order_a = [
        ("Elastic Net (Qtr)", "Monthly EW (Official)", "Monthly EW\n(Official)"),
        ("Elastic Net (Qtr)", "Quarterly Unconstrained Min-Var", "Unconstrained\nMin-Var 5%"),
        ("Elastic Net (Qtr)", "Quarterly EW", "Quarterly EW\n(k = 3)"),
        ("Elastic Net (Qtr)", "Quarterly ADTV-Capped Min-Var", "ADTV-Capped\nMin-Var"),
        ("Elastic Net (Qtr)", "Quarterly Impact-Aware Opt", "Impact-Aware\nOptimiser"),
        ("Elastic Net (Freshness)", "Quarterly Impact-Aware Opt", "Freshness +\nImpact-Aware"),
    ]
    y = np.arange(len(order_a))[::-1]
    vals_a, srs_a, lbls_a, cols_a = [], [], [], []
    for sig, con, lbl in order_a:
        r = sub20[(sub20["signal"] == sig) & (sub20["constructor"] == con)].iloc[0]
        vals_a.append(r["net_impact_pct"])
        srs_a.append(r["sharpe_impact"])
        lbls_a.append(lbl)
        if "Impact-Aware" in con and "Freshness" in sig:
            cols_a.append(ACCENT)
        elif "Impact-Aware" in con or "ADTV-Capped" in con:
            cols_a.append(INK)
        elif "Unconstrained" in con:
            cols_a.append(DARK_RED)
        else:
            cols_a.append(PALE)

    style.quiet(ax1, grid="x", left=True)
    style.panel_title(ax1, "A. Escaping the USD 20M liquidity trap", x=-0.28)
    bars = ax1.barh(y, vals_a, height=0.56, color=cols_a)
    ax1.axvline(0.0, color=INK, linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls_a, fontsize=7.6)
    ax1.set_xlabel("Post-impact net return at USD 20M (%/yr)", fontsize=8.0)
    ax1.set_xlim(min(-5.5, min(vals_a) - 1.5), max(25.5, max(vals_a) + 10.5))
    for bar, v, sr, lbl in zip(bars, vals_a, srs_a, lbls_a):
        hi = "Freshness" in lbl or "Impact-Aware" in lbl
        x_t = max(v, 0.0) + 0.55
        ax1.text(
            x_t, bar.get_y() + bar.get_height() / 2,
            f"{v:+.1f}% (SR {sr:.2f})",
            va="center", ha="left", fontsize=7.1,
            fontweight="bold" if hi else "normal",
            color=ACCENT if "Freshness" in lbl else INK,
        )

    # Panel B: Scale Curve across USD 5M -> 20M -> 50M (Elastic Net Post-Impact Return)
    style.quiet(ax2, grid="y", left=True)
    style.panel_title(ax2, "B. Scale resilience (USD 5M to 50M)", x=-0.10)
    aums = [5, 20, 50]
    curves = [
        ("Elastic Net (Freshness)", "Quarterly Impact-Aware Opt", "Freshness + Impact-Aware", ACCENT, "-o", 2.0),
        ("Elastic Net (Qtr)", "Quarterly Impact-Aware Opt", "Qtr Impact-Aware Opt", INK, "-s", 1.6),
        ("Elastic Net (Qtr)", "Quarterly EW", "Quarterly EW (k=3)", GREY, "--^", 1.3),
        ("Elastic Net (Qtr)", "Quarterly Unconstrained Min-Var", "Unconstrained Min-Var", DARK_RED, ":x", 1.4),
    ]
    for sig, con, lbl, col, fmt, lw in curves:
        ys = [
            float(res_df[(res_df["signal"] == sig) & (res_df["constructor"] == con) & (res_df["aum_usd_m"] == a)]["net_impact_pct"].iloc[0])
            for a in aums
        ]
        ax2.plot([0, 1, 2], ys, fmt, color=col, linewidth=lw, markersize=5, label=lbl)
    ax2.axhline(0.0, color=INK, linewidth=0.7, linestyle="--")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["USD 5M", "USD 20M", "USD 50M"], fontsize=8.0)
    ax2.set_ylim(-14.0, 21.0)
    ax2.set_ylabel("Post-impact net return (%/yr)", fontsize=8.0)
    ax2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=6.6, loc="lower left")

    fig.suptitle(
        "Liquidity-Capped & Impact-Penalised Optimisation (Jensen et al., 2026 Style)",
        x=0.02, y=0.97, ha="left", fontsize=9.6, fontweight="bold", color=INK,
    )
    fig.savefig(OUT_FIG / "exp2_impact_aware_frontier.png", dpi=300)
    plt.close(fig)


def main() -> None:
    engine = _load_mod("engine", "src/08_ingest_quarterly_delisted_and_run_arm_b.py")
    forms = _load_mod("forms", "src/18_tests_named_in_ethics_form.py")
    ext23 = _load_mod("ext23", "src/23_architectural_extensions.py")

    arm_a, arm_b, ff4, daily_rets_cov, monthly_rets = ext23.load_frozen_inputs()
    arm_b_fresh_en = build_freshness_score(arm_a, arm_b, "score_elasticnet")

    signal_specs = [
        ("Elastic Net (Qtr)", arm_b, "score_elasticnet"),
        ("Elastic Net (Freshness)", arm_b_fresh_en, "score_freshness"),
        ("Fixed Rule (Qtr)", arm_b, "score_nonml"),
    ]
    constructor_specs = [
        ("Monthly EW (Official)", "ew", 1),
        ("Quarterly EW", "ew", 3),
        ("Quarterly Unconstrained Min-Var", "minvar_uncon", 3),
        ("Quarterly ADTV-Capped Min-Var", "minvar_adtv_cap", 3),
        ("Quarterly Impact-Aware Opt", "impact_penalised", 3),
    ]

    rows = []
    monthly_frames = []
    for aum in (5, 20, 50):
        print(f"Running Experiment 2 at USD {aum}M...")
        for sig_lbl, df_sig, col in signal_specs:
            sims = {}
            for con_lbl, mode, every in constructor_specs:
                sim = simulate_opt_avg(df_sig, col, engine, daily_rets_cov, monthly_rets, aum, mode, every)
                sims[con_lbl] = sim
                if aum == 20 and sig_lbl.startswith("Elastic Net"):
                    tmp = sim.copy()
                    tmp.insert(0, "constructor", con_lbl)
                    tmp.insert(0, "aum_usd_m", aum)
                    tmp.insert(0, "signal", sig_lbl)
                    monthly_frames.append(tmp)
            ref_uncon = sims["Quarterly Unconstrained Min-Var"]
            for con_lbl, _, _ in constructor_specs:
                ref_arg = None if con_lbl == "Quarterly Unconstrained Min-Var" else ref_uncon
                rows.append(eval_summary(sims[con_lbl], ff4, engine, forms, sig_lbl, con_lbl, aum, ref_arg))

    res_df = pd.DataFrame(rows)
    monthly_df = pd.concat(monthly_frames, ignore_index=True)

    res_df.to_csv(OUT_RES / "exp2_impact_aware_portfolio.csv", index=False)
    monthly_df.to_csv(OUT_RES / "exp2_monthly_series.csv", index=False)
    make_figure(res_df)

    print("\n=== EXPERIMENT 2: IMPACT-AWARE PORTFOLIO OPTIMISATION (USD 20M SLICE) ===")
    cols_show = [
        "signal", "constructor", "net_tiered_pct", "net_impact_pct",
        "impact_drag_pp", "turnover_1w_yr_pct", "sharpe_impact",
        "max_dd_impact_pct", "delta_vs_uncon_minvar_pp", "t_hac_vs_uncon_minvar",
    ]
    print(res_df[res_df["aum_usd_m"] == 20][cols_show].to_string(index=False))
    print("\n=== USD 50M SLICE ===")
    print(res_df[res_df["aum_usd_m"] == 50][cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
