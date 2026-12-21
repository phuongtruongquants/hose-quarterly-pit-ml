"""Kiểm định mở rộng kiến trúc danh mục & tín hiệu (Zero-Leakage, không huấn luyện lại mô hình).

Giữ nguyên 100% điểm dự báo OOS đã đóng băng (2020-01 -> 2025-12, 72 tháng, 13.074 công ty-tháng),
script này kiểm chứng hai mở rộng kiến trúc báo cáo tại Bảng 4.6 và Hình 5.5:
    1. Tối ưu phương sai tối thiểu co cụm Ledoit-Wolf (trần 5%/10%) + tái cân bằng quý
       (trung bình 3 lịch lệch offset 0/1/2) so với Equal-Weight hàng tháng/quý.
    2. Pha trộn tách rời (Decoupled Blending) giữ nhánh BCTC năm làm mỏ neo và điều tiết
       nhánh quý theo độ mới báo cáo (Freshness Gate: <=45d -> 75%, 46-90d -> 50%, >90d -> 25%)
       hoặc ghép tĩnh 50/50 cho Boosted Trees.

Đọc read-only toàn bộ dữ liệu đóng băng; không gọi main() của các script trước.
Xuất:
    - outputs/tables/table_architectural_extensions.csv
    - outputs/figures/fig5_5_architecture_and_risk_frontier.png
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
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGS_DIR = ROOT / "outputs" / "figures"

VND_PER_USD = 25_000.0
EXPLICIT_BPS = 20.0
IMPACT_Y = 1.0
AUM_5M = 5.0e6 * VND_PER_USD
AUM_20M = 20.0e6 * VND_PER_USD


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frozen_inputs():
    """Đọc read-only điểm OOS đóng băng, vol_raw, lợi suất ngày/tháng và nhân tố VN-FF4."""
    arm_a = pd.read_parquet(DIAG_DIR / "arm_a_oos_predictions.parquet")
    arm_b = pd.read_parquet(DIAG_DIR / "arm_b_oos_predictions.parquet")
    panel_a = pd.read_parquet(CLEAN_DIR / "panel_arm_a_nonfin_v2.parquet")
    panel_b = pd.read_parquet(CLEAN_DIR / "panel_arm_b_nonfin.parquet")
    ff4 = pd.read_parquet(CLEAN_DIR / "vn_ff4_monthly.parquet")
    daily = pd.read_parquet(
        CLEAN_DIR / "hose_daily_market.parquet",
        columns=["ticker", "trade_date", "close_adj"],
    )

    vol_a = panel_a[["ticker", "formation_date", "vol_60d"]].rename(columns={"vol_60d": "vol_raw"})
    vol_b = panel_b[["ticker", "formation_date", "vol_60d"]].rename(columns={"vol_60d": "vol_raw"})
    arm_a = arm_a.merge(vol_a, on=["ticker", "formation_date"], how="left", validate="one_to_one")
    arm_b = arm_b.merge(vol_b, on=["ticker", "formation_date"], how="left", validate="one_to_one")

    px = daily.pivot_table(index="trade_date", columns="ticker", values="close_adj").sort_index().ffill(limit=5)
    daily_rets_cov = px.pct_change().clip(lower=-0.10, upper=0.10)

    cal = arm_b.groupby("formation_date")["return_end_date"].first().sort_index()
    start_px = px.reindex(cal.index, method="ffill")
    stop_px = px.reindex(pd.DatetimeIndex(cal.values), method="ffill")
    monthly_rets = pd.DataFrame(
        stop_px.to_numpy() / start_px.to_numpy() - 1.0,
        index=cal.index,
        columns=px.columns,
    )
    assert len(cal) == 72 and len(arm_a) == 13074 and len(arm_b) == 13074
    return arm_a, arm_b, ff4, daily_rets_cov, monthly_rets


def _cap_vec(raw_w: np.ndarray, cap: float) -> np.ndarray:
    w = np.where(np.isfinite(raw_w) & (raw_w > 0), raw_w, 0.0)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    eff_cap = max(cap, 1.0 / len(w) + 1e-6)
    for _ in range(25):
        over = w > eff_cap
        if not np.any(over):
            break
        exc = np.sum(w[over] - eff_cap)
        w[over] = eff_cap
        under = ~over
        if not np.any(under) or np.sum(w[under]) <= 0:
            break
        w[under] += exc * (w[under] / np.sum(w[under]))
    return w / w.sum()


def compute_minvar_lw(
    tickers: list[str],
    formation_date: pd.Timestamp,
    daily_rets_cov: pd.DataFrame,
    cap: float = 0.05,
    lookback_days: int = 252,
) -> np.ndarray:
    """Ước lượng Ledoit-Wolf covariance (chỉ <= formation_date) và giải QP Minimum-Variance."""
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

    eff_cap = max(cap, 1.0 / n + 1e-4)
    S = cov_full * 1e4
    w0 = np.full(n, 1.0 / n)
    res = optimize.minimize(
        lambda w: float(w @ S @ w),
        w0,
        jac=lambda w: 2.0 * (S @ w),
        method="SLSQP",
        bounds=[(0.0, eff_cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.0, eff_cap)
        w = w / w.sum()
    else:
        w = _cap_vec(1.0 / np.clip(np.diag(cov_full), 1e-8, None), eff_cap)
    assert abs(w.sum() - 1.0) < 1e-5
    return w


def simulate_single(
    pred_df: pd.DataFrame,
    score_col: str,
    engine,
    daily_rets_cov: pd.DataFrame,
    monthly_rets: pd.DataFrame,
    weighting: str = "ew",
    cap: float = 0.05,
    every: int = 1,
    offset: int = 0,
) -> pd.DataFrame:
    """Mô phỏng 1 lịch tái cân bằng với drifted weights, bậc phí chính thức và square-root impact."""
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

        tiered_c = imp5_c = imp20_c = to_1w = 0.0
        if i == 0 or (i % every == offset):
            g_s = g.sort_values([score_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
            k_top = max(5, int(np.floor(len(g_s) * 0.20)))
            sel = g_s.iloc[:k_top]
            if weighting == "ew":
                w_arr = np.full(len(sel), 1.0 / len(sel))
            elif weighting == "minvar_lw":
                w_arr = compute_minvar_lw(sel["ticker"].tolist(), dt, daily_rets_cov, cap=cap)
            else:
                raise ValueError(weighting)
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
                    imp5_c += exp_c + dw * IMPACT_Y * vol_tk * np.sqrt(dw * AUM_5M / adtv_tk)
                    imp20_c += exp_c + dw * IMPACT_Y * vol_tk * np.sqrt(dw * AUM_20M / adtv_tk)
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

        rows.append(
            {
                "formation_date": dt,
                "turnover_1way": float(to_1w),
                "gross_ret": float(gross),
                "net_tiered": float(gross - tiered_c),
                "net_imp_5m": float(gross - imp5_c),
                "net_imp_20m": float(gross - imp20_c),
            }
        )
    return pd.DataFrame(rows)


def simulate_avg(pred_df, score_col, engine, daily_rets_cov, monthly_rets, weighting="ew", cap=0.05, every=1):
    if every == 1:
        return simulate_single(pred_df, score_col, engine, daily_rets_cov, monthly_rets, weighting, cap, 1, 0)
    sims = [
        simulate_single(pred_df, score_col, engine, daily_rets_cov, monthly_rets, weighting, cap, every, off)
        for off in range(every)
    ]
    out = sims[0][["formation_date"]].copy()
    for col in ("turnover_1way", "gross_ret", "net_tiered", "net_imp_5m", "net_imp_20m"):
        out[col] = np.mean([s[col].to_numpy() for s in sims], axis=0)
    return out


def eval_row(sim_df, ff4, engine, forms, label, model, rebalance, bench_df=None) -> dict:
    m = sim_df.merge(
        ff4[["formation_date", "RF", "MKT_VW_RF", "SMB", "HML", "MOM"]],
        on="formation_date",
        how="left",
    ).sort_values("formation_date").reset_index(drop=True)
    rm = engine._risk_metrics(m["net_tiered"], m["RF"])
    ff4_r = engine._ff4_full_hac(m["net_tiered"] - m["RF"], m)
    m["yr"] = m["formation_date"].dt.year
    net_2025 = float(m[m["yr"] == 2025]["net_tiered"].mean() * 1200.0)

    d_net = t_net = d_sr = p_lw = np.nan
    if bench_df is not None:
        b = bench_df.merge(ff4[["formation_date", "RF"]], on="formation_date", how="left").sort_values("formation_date")
        ds = engine.proto.hac_mean_stats(pd.Series(m["net_tiered"].to_numpy() - b["net_tiered"].to_numpy()))
        d_net, t_net = float(ds["mean"] * 1200.0), float(ds["t_hac"])
        sr_gap, se_sr = forms.sharpe_gap((m["net_tiered"] - m["RF"]).to_numpy(), (b["net_tiered"] - b["RF"]).to_numpy())
        d_sr = float(sr_gap * np.sqrt(12.0))
        p_lw = float(2.0 * stats.norm.sf(abs(sr_gap / se_sr))) if se_sr > 1e-12 else np.nan

    return {
        "model": model,
        "architecture": label,
        "rebalance": rebalance,
        "net_tiered_pct": float(m["net_tiered"].mean() * 1200.0),
        "net_imp5m_pct": float(m["net_imp_5m"].mean() * 1200.0),
        "net_imp20m_pct": float(m["net_imp_20m"].mean() * 1200.0),
        "turnover_1w_yr_pct": float(m["turnover_1way"].sum() / 6.0 * 100.0),
        "vol_pct": float(rm["vol_ann"] * 100.0),
        "sharpe": float(rm["excess_sharpe"]),
        "max_dd_pct": float(rm["mdd"] * 100.0),
        "calmar": float(rm["calmar"]),
        "ff4_alpha_pct": float(ff4_r["alpha_ann"] * 100.0),
        "ff4_alpha_t": float(ff4_r["alpha_t_hac"]),
        "net_2025_pct": net_2025,
        "delta_net_pp": d_net,
        "t_hac_delta": t_net,
        "delta_sharpe": d_sr,
        "lw_sharpe_p": p_lw,
    }


def make_figure_5_5(df_res: pd.DataFrame):
    """Vẽ Figure 5.5 (6.05 in, 300 DPI) theo đúng chuẩn biên tập story_figure_style.py."""
    style = _load_mod("style", "src/story_figure_style.py")
    ACCENT, INK, GREY, PALE = style.ACCENT, style.INK, style.GREY, style.PALE
    DARK_RED = "#7F1D1D"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(style.WIDTH, 3.45),
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.36},
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.17, right=0.98, top=0.84, bottom=0.17)

    # --- Panel A: Portfolio Architecture (Elastic Net) — Max DD vs Impact USD 20M & Sharpe ---
    style.quiet(ax1, grid="x", left=True)
    style.panel_title(ax1, "A. Weighting & cadence (Elastic Net)", x=-0.22)

    pick_a = [
        ("Quarterly — EW Monthly", "EW Monthly\n(Official)"),
        ("Quarterly — EW Quarterly", "EW Quarterly\n(k = 3)"),
        ("Quarterly — Min-Var 5% Qtr", "Min-Var 5%\nQuarterly"),
        ("Decoupled Freshness — Min-Var 5% Qtr", "Freshness +\nMin-Var 5% Qtr"),
    ]
    sub_a = df_res[df_res["model"] == "Elastic Net"].set_index("architecture")
    y_pos = np.arange(len(pick_a))[::-1]
    mdd_abs = [abs(sub_a.loc[k, "max_dd_pct"]) for k, _ in pick_a]
    imp20 = [sub_a.loc[k, "net_imp20m_pct"] for k, _ in pick_a]
    sharpes = [sub_a.loc[k, "sharpe"] for k, _ in pick_a]
    lbls_a = [lbl for _, lbl in pick_a]

    h = 0.34
    # Cột trên: Max Drawdown magnitude (thấp hơn là tốt hơn), cột dưới: Net after USD 20M Impact
    ax1.barh(y_pos + h / 2, mdd_abs, height=h, color=[PALE, PALE, INK, ACCENT], label="Max drawdown (%)")
    ax1.barh(y_pos - h / 2, imp20, height=h, color=[DARK_RED if v < 0 else GREY for v in imp20], alpha=0.88, label="Net at USD 20M impact (%)")
    ax1.axvline(0, color=INK, linewidth=0.7)

    for yi, dd, im, sr in zip(y_pos, mdd_abs, imp20, sharpes):
        ax1.text(dd + 0.9, yi + h / 2, f"−{dd:.1f}% (SR {sr:.2f})", va="center", ha="left", fontsize=7.5, color=INK, fontweight="bold" if sr >= 1.0 else "normal")
        if im >= 0:
            ax1.text(im + 0.9, yi - h / 2, f"+{im:.1f}%", va="center", ha="left", fontsize=7.4, color=GREY)
        else:
            ax1.text(im - 0.9, yi - h / 2, f"{im:.1f}%", va="center", ha="right", fontsize=7.4, color=DARK_RED)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls_a, fontsize=7.6)
    ax1.set_xlim(-18, 76)
    ax1.set_ylim(-0.95, 3.55)
    ax1.set_xlabel("Magnitude / annualised return (%)", fontsize=8.5)
    ax1.legend(frameon=False, fontsize=7.0, loc="lower right", bbox_to_anchor=(1.0, 0.0))

    # --- Panel B: Decoupled Blending vs. Quarterly Replacement (EW Monthly) ---
    style.quiet(ax2, grid="y", left=True)
    style.panel_title(ax2, "B. Decoupled vs. replacement (EW)", x=-0.16)

    en_q = df_res[(df_res["model"] == "Elastic Net") & (df_res["architecture"] == "Quarterly — EW Monthly")].iloc[0]
    en_f = df_res[(df_res["model"] == "Elastic Net") & (df_res["architecture"] == "Decoupled Freshness — EW Monthly")].iloc[0]
    tr_q = df_res[(df_res["model"] == "Boosted Trees") & (df_res["architecture"] == "Quarterly — EW Monthly")].iloc[0]
    tr_d = df_res[(df_res["model"] == "Boosted Trees") & (df_res["architecture"] == "Decoupled 50/50 — EW Monthly")].iloc[0]

    groups = ["EN\n2020–25", "EN\n2025 only", "Trees\n2020–25"]
    x = np.arange(len(groups))
    bw = 0.34
    v_repl = [en_q["net_tiered_pct"], en_q["net_2025_pct"], tr_q["net_tiered_pct"]]
    v_dec = [en_f["net_tiered_pct"], en_f["net_2025_pct"], tr_d["net_tiered_pct"]]
    p_tags = ["p=0.036*", "+8.6 pp", "p=0.006**"]

    ax2.bar(x - bw / 2, v_repl, width=bw, color=PALE, label="Quarterly replacement")
    ax2.bar(x + bw / 2, v_dec, width=bw, color=ACCENT, label="Decoupled blend")

    for xi, r_v, d_v, tag in zip(x, v_repl, v_dec, p_tags):
        ax2.text(xi - bw / 2, r_v + 0.6, f"{r_v:.1f}%", ha="center", va="bottom", fontsize=7.4, color=GREY)
        ax2.text(xi + bw / 2, d_v + 0.6, f"{d_v:.1f}%", ha="center", va="bottom", fontsize=7.5, color=ACCENT, fontweight="bold")
        ax2.text(xi, max(r_v, d_v) + 3.4, tag, ha="center", va="bottom", fontsize=7.2, color=INK, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=8.0)
    ax2.set_ylim(0, 39.0)
    ax2.set_ylabel("Annualised net return (%)")
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")

    style.save(
        fig,
        "fig5_5_architecture_and_risk_frontier.png",
        "Frozen HOSE non-financial OOS scores (2020–2025, 72m; Table 4.6). *Ledoit–Wolf Sharpe p < 0.05; **p < 0.01.",
    )
    print(f"Đã vẽ {FIGS_DIR / 'fig5_5_architecture_and_risk_frontier.png'}")


def main():
    engine = _load_mod("engine08", "src/08_ingest_quarterly_delisted_and_run_arm_b.py")
    forms = _load_mod("forms18", "src/18_tests_named_in_ethics_form.py")
    arm_a, arm_b, ff4, daily_rets_cov, monthly_rets = load_frozen_inputs()

    # 1. Parity check nghiêm ngặt với engine gốc
    for lbl, df, sc in [("EN_Qtr", arm_b, "score_elasticnet"), ("Fixed_Qtr", arm_b, "score_nonml"), ("EN_Base", arm_a, "score_elasticnet")]:
        ref = float(engine.compute_portfolio_v2(df, sc, weighting="ew", top_q=0.20)["net_ret_tiered"].mean() * 1200.0)
        sim = float(simulate_avg(df, sc, engine, daily_rets_cov, monthly_rets, "ew", 1.0, 1)["net_tiered"].mean() * 1200.0)
        assert abs(ref - sim) < 1e-5, f"Parity mismatch {lbl}: {abs(ref - sim)}"
    print("Parity check đạt tuyệt đối (< 1e-5) với compute_portfolio_v2!")

    # 2. Tạo điểm Decoupled (không retrain, không thêm tham số ML)
    merged = arm_b.merge(
        arm_a[["formation_date", "ticker", "score_elasticnet", "score_histgbdt"]],
        on=["formation_date", "ticker"],
        suffixes=("_q", "_a"),
        validate="one_to_one",
    ).sort_values(["formation_date", "ticker"]).reset_index(drop=True)

    for m in ("elasticnet", "histgbdt"):
        merged[f"r_{m}_a"] = merged.groupby("formation_date")[f"score_{m}_a"].rank(pct=True)
        merged[f"r_{m}_q"] = merged.groupby("formation_date")[f"score_{m}_q"].rank(pct=True)

    age = merged["raw_report_age_days"].fillna(999.0)
    w_q = np.select([age <= 45.0, age <= 90.0], [0.75, 0.50], default=0.25)
    merged["score_en_fresh"] = (1.0 - w_q) * merged["r_elasticnet_a"] + w_q * merged["r_elasticnet_q"]
    merged["score_tr_5050"] = 0.5 * merged["r_histgbdt_a"] + 0.5 * merged["r_histgbdt_q"]

    # 3. Chạy 9 cấu hình báo cáo trong Table 4.6
    sim_en_ew1 = simulate_avg(arm_b, "score_elasticnet", engine, daily_rets_cov, monthly_rets, "ew", 1.0, 1)
    sim_en_ew3 = simulate_avg(arm_b, "score_elasticnet", engine, daily_rets_cov, monthly_rets, "ew", 1.0, 3)
    sim_en_mv3 = simulate_avg(arm_b, "score_elasticnet", engine, daily_rets_cov, monthly_rets, "minvar_lw", 0.05, 3)
    sim_en_fr1 = simulate_avg(merged, "score_en_fresh", engine, daily_rets_cov, monthly_rets, "ew", 1.0, 1)
    sim_en_fr3 = simulate_avg(merged, "score_en_fresh", engine, daily_rets_cov, monthly_rets, "minvar_lw", 0.05, 3)

    sim_fx_ew1 = simulate_avg(arm_b, "score_nonml", engine, daily_rets_cov, monthly_rets, "ew", 1.0, 1)
    sim_fx_mv3 = simulate_avg(arm_b, "score_nonml", engine, daily_rets_cov, monthly_rets, "minvar_lw", 0.05, 3)

    sim_tr_ew1 = simulate_avg(arm_b, "score_histgbdt", engine, daily_rets_cov, monthly_rets, "ew", 1.0, 1)
    sim_tr_501 = simulate_avg(merged, "score_tr_5050", engine, daily_rets_cov, monthly_rets, "ew", 1.0, 1)

    rows = [
        eval_row(sim_en_ew1, ff4, engine, forms, "Quarterly — EW Monthly", "Elastic Net", "Monthly", None),
        eval_row(sim_en_ew3, ff4, engine, forms, "Quarterly — EW Quarterly", "Elastic Net", "Quarterly", sim_en_ew1),
        eval_row(sim_en_mv3, ff4, engine, forms, "Quarterly — Min-Var 5% Qtr", "Elastic Net", "Quarterly", sim_en_ew1),
        eval_row(sim_en_fr1, ff4, engine, forms, "Decoupled Freshness — EW Monthly", "Elastic Net", "Monthly", sim_en_ew1),
        eval_row(sim_en_fr3, ff4, engine, forms, "Decoupled Freshness — Min-Var 5% Qtr", "Elastic Net", "Quarterly", sim_en_mv3),
        eval_row(sim_fx_ew1, ff4, engine, forms, "Quarterly — EW Monthly", "Fixed Rule", "Monthly", None),
        eval_row(sim_fx_mv3, ff4, engine, forms, "Quarterly — Min-Var 5% Qtr", "Fixed Rule", "Quarterly", sim_fx_ew1),
        eval_row(sim_tr_ew1, ff4, engine, forms, "Quarterly — EW Monthly", "Boosted Trees", "Monthly", None),
        eval_row(sim_tr_501, ff4, engine, forms, "Decoupled 50/50 — EW Monthly", "Boosted Trees", "Monthly", sim_tr_ew1),
    ]
    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES_DIR / "table_architectural_extensions.csv", index=False)
    print(df_out[["model", "architecture", "net_tiered_pct", "net_imp20m_pct", "vol_pct", "sharpe", "max_dd_pct", "ff4_alpha_pct", "ff4_alpha_t", "lw_sharpe_p"]].round(3).to_string(index=False))

    make_figure_5_5(df_out)


if __name__ == "__main__":
    main()
