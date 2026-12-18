"""Stage 1 Real Empirical Preview:
  1. HOSE Pre- & Post-Announcement Earnings Drift ([-20, +20] trading days, 2016-2025)
     with year-by-year and regime evolution (testing whether HOSE reaction decayed in 2024-2025).
  2. Reusable Expanding Walk-Forward Engine Prototype (Arm 0: Market + P/B, 2020-2025 = 72m OOS)
     comparing Non-ML Scoring Rule, Elastic Net Logistic, and Shallow HistGradientBoostingClassifier.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

FEATURE_COLS_ARM0 = [
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m_skip1m",
    "vol_60d",
    "log_mcap",
    "log_adtv_60d",
    "turnover_60d",
    "pb",
]


def _ols_newey_west(y: np.ndarray, X: np.ndarray, maxlags: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact OLS with Newey-West (1987) Bartlett-kernel HAC standard errors (small-sample corrected)."""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    u = X * resid[:, None]  # n x k score matrix
    S = u.T @ u
    L = min(maxlags, n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma = u[lag:].T @ u[:-lag]
        S = S + w * (gamma + gamma.T)
    # Small-sample degrees-of-freedom correction matching statsmodels cov_type='HAC'
    cov = (n / (n - k)) * (xtx_inv @ S @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_vals = np.where(se > 0, beta / se, np.nan)
    # Normal two-sided p-value matching statsmodels default HAC z/t inference
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(t_vals)))
    return beta, se, t_vals, p_vals


def hac_mean_stats(series: pd.Series, maxlags: int = 3) -> dict:
    """Newey-West HAC mean, t-stat, p-value, and 95% CI for a monthly return/spread series."""
    s = pd.Series(series).dropna().astype(float)
    n = len(s)
    if n < 6:
        return {"mean": np.nan, "se_hac": np.nan, "t_hac": np.nan, "p_hac": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    X = np.ones((n, 1))
    beta, se, t_vals, p_vals = _ols_newey_west(s.values, X, maxlags=maxlags)
    mu, se0 = float(beta[0]), float(se[0])
    return {
        "mean": mu,
        "se_hac": se0,
        "t_hac": float(t_vals[0]),
        "p_hac": float(p_vals[0]),
        "ci_lo": float(mu - 1.96 * se0),
        "ci_hi": float(mu + 1.96 * se0),
    }


def capm_alpha_hac(port_ret: pd.Series, mkt_ret: pd.Series, maxlags: int = 3) -> dict:
    """CAPM alpha & beta (monthly) with Newey-West HAC standard errors."""
    df = pd.DataFrame({"p": port_ret, "m": mkt_ret}).dropna()
    n = len(df)
    if n < 10:
        return {"alpha_ann": np.nan, "alpha_t_hac": np.nan, "alpha_p_hac": np.nan, "beta": np.nan}
    X = np.column_stack([np.ones(n), df["m"].values])
    beta, _se, t_vals, p_vals = _ols_newey_west(df["p"].values, X, maxlags=maxlags)
    return {
        "alpha_ann": float(beta[0] * 12.0),
        "alpha_t_hac": float(t_vals[0]),
        "alpha_p_hac": float(p_vals[0]),
        "beta": float(beta[1]),
    }


def max_drawdown(returns: pd.Series) -> float:
    r = pd.Series(returns).dropna()
    if len(r) == 0:
        return np.nan
    wealth = (1.0 + r).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def compute_top_quintile_portfolio(
    pred_df: pd.DataFrame,
    score_col: str,
    top_frac: float = 0.20,
    cost_bps_list: tuple[int, ...] = (15, 30, 50),
) -> pd.DataFrame:
    """Form monthly Top-20% equal-weight long-only portfolio with exact drifted-weight turnover."""
    months = sorted(pred_df["formation_date"].unique())
    prev_drifted_weights: dict[str, float] = {}
    records = []

    for dt in months:
        g = pred_df[pred_df["formation_date"] == dt].copy()
        g = g.dropna(subset=[score_col, "ret_next_1m"])
        n_elig = len(g)
        if n_elig < 5:
            continue
        k = max(1, int(np.floor(top_frac * n_elig)))
        # Deterministic tie-breaking by ticker
        g = g.sort_values([score_col, "ticker"], ascending=[False, True])
        top = g.iloc[:k]
        w_new = {tk: 1.0 / k for tk in top["ticker"].tolist()}
        assert abs(sum(w_new.values()) - 1.0) < 1e-12

        if not prev_drifted_weights:
            turnover = 0.0  # initial formation excluded from rebalance turnover
        else:
            all_tks = set(prev_drifted_weights) | set(w_new)
            turnover = 0.5 * sum(abs(w_new.get(tk, 0.0) - prev_drifted_weights.get(tk, 0.0)) for tk in all_tks)
        turnover = float(np.clip(turnover, 0.0, 1.0))

        gross_ret = float(top["ret_next_1m"].mean())
        vni_ret = float(g["vni_ret_next_1m"].iloc[0])

        # Monthly cross-sectional Spearman Rank IC and ROC-AUC
        ic, _ = stats.spearmanr(g[score_col], g["ret_next_1m"])
        try:
            auc = float(roc_auc_score(g["y_above_med"], g[score_col]))
        except ValueError:
            auc = np.nan

        row = {
            "formation_date": dt,
            "return_end_date": g["return_end_date"].iloc[0],
            "n_eligible": n_elig,
            "n_holdings": k,
            "rank_ic": float(ic) if not np.isnan(ic) else np.nan,
            "roc_auc": auc,
            "turnover_one_way": turnover,
            "gross_ret": gross_ret,
            "vni_ret": vni_ret,
        }
        for bps in cost_bps_list:
            # Round-trip cost = 2 * one-way bps * one-way turnover
            row[f"net_ret_{bps}bps"] = gross_ret - (2.0 * bps / 10000.0) * turnover
        records.append(row)

        # Drift weights to end of holding month t+1 for next month's turnover
        raw_end = {
            tk: w_new[tk] * (1.0 + float(ret))
            for tk, ret in zip(top["ticker"], top["ret_next_1m"])
        }
        tot_end = sum(raw_end.values())
        if tot_end > 0:
            prev_drifted_weights = {tk: v / tot_end for tk, v in raw_end.items()}
        else:
            prev_drifted_weights = {}

    return pd.DataFrame(records)


def summarize_portfolio_window(port_df: pd.DataFrame, label: str, method: str) -> dict:
    """Compute summary metrics over a monthly portfolio return DataFrame."""
    n = len(port_df)
    ann_gross = float(port_df["gross_ret"].mean() * 12.0)
    vol_ann = float(port_df["gross_ret"].std(ddof=1) * np.sqrt(12.0))
    sharpe_gross = ann_gross / vol_ann if vol_ann > 0 else np.nan
    ic_stats = hac_mean_stats(port_df["rank_ic"])

    out = {
        "window": label,
        "method": method,
        "months": n,
        "mean_n_elig": float(port_df["n_eligible"].mean()),
        "mean_n_hold": float(port_df["n_holdings"].mean()),
        "mean_rank_ic": ic_stats["mean"],
        "rank_ic_t_hac": ic_stats["t_hac"],
        "mean_roc_auc": float(port_df["roc_auc"].mean()),
        "mean_turnover_1way": float(port_df["turnover_one_way"].mean()),
        "gross_ret_ann": ann_gross,
        "vol_ann": vol_ann,
        "sharpe_gross": sharpe_gross,
        "mdd_gross": max_drawdown(port_df["gross_ret"]),
        "vni_ret_ann": float(port_df["vni_ret"].mean() * 12.0),
    }
    for bps in (15, 30, 50):
        col = f"net_ret_{bps}bps"
        nr = port_df[col]
        ann_net = float(nr.mean() * 12.0)
        vol_net = float(nr.std(ddof=1) * np.sqrt(12.0))
        out[f"net_ret_{bps}bps_ann"] = ann_net
        out[f"sharpe_{bps}bps"] = ann_net / vol_net if vol_net > 0 else np.nan
        if bps == 30:
            capm = capm_alpha_hac(nr, port_df["vni_ret"])
            spread_vni = hac_mean_stats(nr - port_df["vni_ret"])
            out["capm_alpha_30bps_ann"] = capm["alpha_ann"]
            out["capm_alpha_30bps_t_hac"] = capm["alpha_t_hac"]
            out["capm_beta_30bps"] = capm["beta"]
            out["excess_vni_30bps_ann"] = spread_vni["mean"] * 12.0
            out["excess_vni_30bps_t_hac"] = spread_vni["t_hac"]
            out["mdd_30bps"] = max_drawdown(nr)
    return out


# ---------------------------------------------------------------------------
# ANALYSIS 1: HOSE PRE- & POST-ANNOUNCEMENT EARNINGS DRIFT (2016-2025)
# ---------------------------------------------------------------------------
def run_event_drift_study(hose_df: pd.DataFrame, vni_df: pd.DataFrame, bb_df: pd.DataFrame) -> pd.DataFrame:
    vni = vni_df[vni_df["index_code"] == "VNINDEX"][["trade_date", "ret_index"]].rename(
        columns={"ret_index": "vni_ret"}
    )
    mkt = hose_df[["ticker", "trade_date", "close_raw", "close_adj", "matched_val_vnd", "ret_adj"]].copy()
    mkt = mkt.sort_values(["ticker", "trade_date"])
    mkt["prior_days"] = mkt.groupby("ticker").cumcount() + 1
    mkt["adtv_60d_med"] = mkt.groupby("ticker")["matched_val_vnd"].transform(
        lambda s: s.rolling(60, min_periods=30).median()
    )
    mkt = mkt.merge(vni, on="trade_date", how="inner")
    # Clean extreme non-trading return anomalies >35% single day (beyond HOSE limits)
    mkt["abn_ret"] = np.where(mkt["ret_adj"].abs() <= 0.35, mkt["ret_adj"] - mkt["vni_ret"], np.nan)

    # Index per ticker for fast window extraction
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

    # Prepare quarterly Bloomberg events with YoY EPS change (SUE_price)
    ev = bb_df[
        bb_df["period_code"].isin(["Q1", "Q2", "Q3", "Q4", "Y_PRELIM_Q4"])
        & bb_df["fiscal_year"].notna()
        & bb_df["actual_eps"].notna()
    ].copy()
    ev["event_year"] = ev["event_date"].dt.year

    # Deduplicate to earliest event per (ticker, fiscal_year, period_code) for clean YoY lag
    ev = ev.sort_values(["ticker", "fiscal_year", "period_code", "event_date"]).drop_duplicates(
        subset=["ticker", "fiscal_year", "period_code"], keep="first"
    )
    lag = ev[["ticker", "fiscal_year", "period_code", "actual_eps"]].copy()
    lag["fiscal_year"] = lag["fiscal_year"] + 1
    lag = lag.rename(columns={"actual_eps": "actual_eps_lag4"})
    ev = ev.merge(lag, on=["ticker", "fiscal_year", "period_code"], how="left")
    ev["delta_eps"] = ev["actual_eps"] - ev["actual_eps_lag4"]

    ev = ev[(ev["event_year"] >= 2016) & (ev["event_year"] <= 2025)].copy()

    event_rows = []
    car_paths = []  # store day -20..+20 cumulative abnormal returns for plotting

    for row in ev.itertuples(index=False):
        panel = ticker_panels.get(row.ticker)
        if panel is None or pd.isna(row.effective_trade_date):
            continue
        dates = panel["dates"]
        # Anchor t=0 to effective_trade_date (first HOSE trading session > event_date)
        pos = int(np.searchsorted(dates, np.datetime64(row.effective_trade_date), side="left"))
        if pos < 21 or pos + 20 >= len(dates):
            continue
        # Ensure anchor matches within 5 calendar days (no long trading halt)
        if (pd.Timestamp(dates[pos]) - pd.Timestamp(row.effective_trade_date)).days > 5:
            continue
        # Pre-event investability check at t = -21
        pre_idx = pos - 21
        if panel["prior_days"][pre_idx] < 120:
            continue
        adtv_pre = panel["adtv_60d_med"][pre_idx]
        if np.isnan(adtv_pre) or adtv_pre < 1.0e9:
            continue
        price_pre = panel["close_raw"][pre_idx]
        if np.isnan(price_pre) or price_pre <= 0:
            continue

        win_abn = panel["abn_ret"][pos - 20 : pos + 21]  # length 41: -20 .. +20
        if np.isnan(win_abn).sum() > 3:
            continue
        win_abn_clean = np.nan_to_num(win_abn, nan=0.0)

        car_pre = float(win_abn_clean[0:20].sum())     # [-20, -1]
        car_01 = float(win_abn_clean[20:22].sum())     # [0, +1]
        car_post = float(win_abn_clean[22:41].sum())   # [+2, +20]
        car_0_20 = float(win_abn_clean[20:41].sum())   # [0, +20]

        sue_price = row.delta_eps / price_pre if pd.notna(row.delta_eps) else np.nan
        event_rows.append(
            {
                "ticker": row.ticker,
                "event_date": row.event_date,
                "effective_trade_date": pd.Timestamp(dates[pos]),
                "event_year": row.event_year,
                "period_code": row.period_code,
                "sue_price": sue_price,
                "surprise_pct": row.surprise_pct,
                "car_pre_m20_m1": car_pre,
                "car_react_0_p1": car_01,
                "car_post_p2_p20": car_post,
                "car_0_p20": car_0_20,
            }
        )
        car_paths.append(np.cumsum(win_abn_clean))

    edf = pd.DataFrame(event_rows)
    car_matrix = np.vstack(car_paths)

    # Assign within-year SUE quintiles (Q1 = worst earnings change, Q5 = best earnings change)
    edf["sue_quintile"] = np.nan
    for yr, idx in edf.groupby("event_year").groups.items():
        sub = edf.loc[idx, "sue_price"].dropna()
        if len(sub) >= 25:
            lo, hi = sub.quantile(0.01), sub.quantile(0.99)
            w = sub.clip(lo, hi)
            q = pd.qcut(w.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(float)
            edf.loc[q.index, "sue_quintile"] = q

    def _spread_row(df_sub: pd.DataFrame, group_label: str, sort_type: str = "SUE Q5-Q1") -> dict:
        if sort_type == "SUE Q5-Q1":
            hi_g = df_sub[df_sub["sue_quintile"] == 5]
            lo_g = df_sub[df_sub["sue_quintile"] == 1]
        else:
            hi_g = df_sub[df_sub["surprise_pct"] > 0]
            lo_g = df_sub[df_sub["surprise_pct"] < 0]

        rec = {
            "group": group_label,
            "sort_type": sort_type,
            "n_total": len(df_sub),
            "n_hi": len(hi_g),
            "n_lo": len(lo_g),
        }
        for col, short in [
            ("car_pre_m20_m1", "pre_m20_m1"),
            ("car_react_0_p1", "react_0_p1"),
            ("car_post_p2_p20", "post_p2_p20"),
            ("car_0_p20", "total_0_p20"),
        ]:
            if len(hi_g) >= 5 and len(lo_g) >= 5:
                diff = float(hi_g[col].mean() - lo_g[col].mean())
                t_val, p_val = stats.ttest_ind(hi_g[col], lo_g[col], equal_var=False)
                rec[f"spread_{short}"] = diff
                rec[f"t_{short}"] = float(t_val)
                rec[f"p_{short}"] = float(p_val)
            else:
                rec[f"spread_{short}"] = np.nan
                rec[f"t_{short}"] = np.nan
                rec[f"p_{short}"] = np.nan
        return rec

    summary_rows = []
    valid_sue = edf[edf["sue_quintile"].notna()]
    summary_rows.append(_spread_row(valid_sue, "Full Sample (2016-2025)"))
    for label, y0, y1 in [
        ("Regime: 2017-2019 (Pre-COVID)", 2017, 2019),
        ("Regime: 2020-2021 (Retail Boom)", 2020, 2021),
        ("Regime: 2022-2023 (Stress & Recovery)", 2022, 2023),
        ("Regime: 2024-2025 (Recent Pre-Upgrade)", 2024, 2025),
    ]:
        summary_rows.append(_spread_row(valid_sue[(valid_sue["event_year"] >= y0) & (valid_sue["event_year"] <= y1)], label))
    for yr in range(2016, 2026):
        summary_rows.append(_spread_row(valid_sue[valid_sue["event_year"] == yr], f"Year {yr}"))

    # Consensus Surprise subset
    cons_df = edf[edf["surprise_pct"].notna()]
    summary_rows.append(_spread_row(cons_df, "Consensus Subset (2016-2025)", sort_type="BB Surprise Pos-Neg"))

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(TABLE_DIR / "table_preview_event_drift.csv", index=False)
    print(f"[Event Drift] Evaluated {len(edf):,} liquid HOSE events ({len(valid_sue):,} with YoY SUE) -> table_preview_event_drift.csv")

    # --- Plot 2-panel 300 DPI Figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Panel A: Average event-time CAR [-20, +20] for Q5 vs Q1
    days_axis = np.arange(-20, 21)
    q5_mask = (edf["sue_quintile"] == 5).values
    q1_mask = (edf["sue_quintile"] == 1).values
    q5_curve = car_matrix[q5_mask].mean(axis=0) * 100.0
    q1_curve = car_matrix[q1_mask].mean(axis=0) * 100.0
    spread_curve = q5_curve - q1_curve

    ax0 = axes[0]
    ax0.plot(days_axis, q5_curve, label="Q5 (Top YoY EPS News)", color="#1b6ca8", linewidth=2.2)
    ax0.plot(days_axis, q1_curve, label="Q1 (Bottom YoY EPS News)", color="#c0392b", linewidth=2.2)
    ax0.plot(days_axis, spread_curve, label="Q5 - Q1 Spread", color="#2c3e50", linestyle="--", linewidth=1.8)
    ax0.axvline(0, color="black", linestyle=":", linewidth=1.2, label="t=0 (First Tradable Session)")
    ax0.axhline(0, color="gray", linewidth=0.7)
    ax0.set_title("A. HOSE Event-Time CAR [-20, +20] (2016–2025)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Trading Days Relative to Verified Announcement (t=0)")
    ax0.set_ylabel("Cumulative Market-Adjusted Return (%)")
    ax0.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax0.grid(alpha=0.25)

    # Panel B: Year-by-year Q5-Q1 spread decomposition
    yr_df = res_df[res_df["group"].str.startswith("Year ")].copy()
    yr_df["yr"] = yr_df["group"].str.replace("Year ", "", regex=False).astype(int)
    x = np.arange(len(yr_df))
    w = 0.27
    ax1 = axes[1]
    ax1.bar(x - w, yr_df["spread_pre_m20_m1"] * 100, width=w, label="Pre-Ann [-20, -1] (Leakage)", color="#e67e22")
    ax1.bar(x, yr_df["spread_react_0_p1"] * 100, width=w, label="Reaction [0, +1]", color="#2980b9")
    ax1.bar(x + w, yr_df["spread_post_p2_p20"] * 100, width=w, label="Post-Drift [+2, +20] (PEAD)", color="#27ae60")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(yr_df["yr"].astype(str), fontsize=9)
    ax1.set_title("B. Year-by-Year Q5 - Q1 Spread Decomposition (HOSE)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Announcement Year")
    ax1.set_ylabel("Q5 - Q1 CAR Spread (%)")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_path = FIG_DIR / "fig_preview_event_drift.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved {fig_path}")
    return res_df


# ---------------------------------------------------------------------------
# ANALYSIS 2: REUSABLE EXPANDING WALK-FORWARD PROTOTYPE (ARM 0: MARKET + P/B)
# ---------------------------------------------------------------------------
def build_monthly_market_panel(hose_df: pd.DataFrame, vni_df: pd.DataFrame, pb_df: pd.DataFrame) -> pd.DataFrame:
    vni = vni_df[vni_df["index_code"] == "VNINDEX"].sort_values("trade_date").copy()
    vni["ym"] = vni["trade_date"].dt.to_period("M")
    month_ends = vni.groupby("ym")["trade_date"].max()
    month_ends = month_ends[(month_ends >= "2016-01-01") & (month_ends <= "2026-01-31")]
    vni_me = vni[vni["trade_date"].isin(month_ends.values)][["trade_date", "close"]].sort_values("trade_date").copy()
    vni_me["vni_ret_next_1m"] = vni_me["close"].shift(-1) / vni_me["close"] - 1.0
    vni_me["return_end_date"] = vni_me["trade_date"].shift(-1)
    vni_me = vni_me.rename(columns={"trade_date": "formation_date"})

    # Daily stock features strictly using past trading days
    df = hose_df.sort_values(["ticker", "trade_date"]).copy()
    df["prior_days"] = df.groupby("ticker").cumcount() + 1
    g = df.groupby("ticker", sort=False)
    df["ret_1m"] = g["close_adj"].pct_change(21)
    df["ret_3m"] = g["close_adj"].pct_change(63)
    df["ret_6m"] = g["close_adj"].pct_change(126)
    df["ret_12m_skip1m"] = g["close_adj"].shift(21) / g["close_adj"].shift(252) - 1.0
    df["vol_60d"] = g["ret_adj"].transform(lambda s: s.where(s.abs() <= 0.35).rolling(60, min_periods=30).std())
    df["adtv_60d_med"] = g["matched_val_vnd"].transform(lambda s: s.rolling(60, min_periods=30).median())
    df["vol_60d_mean"] = g["matched_vol"].transform(lambda s: s.rolling(60, min_periods=30).mean())
    df["turnover_60d"] = np.where(df["shares_outstanding"] > 0, df["vol_60d_mean"] / df["shares_outstanding"], np.nan)
    df["log_mcap"] = np.where(df["market_cap_vnd"] > 0, np.log(df["market_cap_vnd"]), np.nan)
    df["log_adtv_60d"] = np.where(df["adtv_60d_med"] > 0, np.log(df["adtv_60d_med"]), np.nan)

    # Monthly snapshot: last trading day in each calendar month
    df["ym"] = df["trade_date"].dt.to_period("M")
    snap = df.groupby(["ticker", "ym"], as_index=False).tail(1).copy()
    snap["formation_date"] = snap["ym"].map(month_ends)
    snap = snap.dropna(subset=["formation_date"])
    snap["days_stale"] = (snap["formation_date"] - snap["trade_date"]).dt.days
    snap = snap[snap["days_stale"] <= 5].copy()

    # Merge strictly backward P/B (pb_date <= formation_date, tolerance 5 days)
    pb_clean = pb_df.sort_values(["trade_date", "ticker"]).copy()
    snap = snap.sort_values(["formation_date", "ticker"]).copy()
    snap = pd.merge_asof(
        snap,
        pb_clean.rename(columns={"trade_date": "pb_date"}),
        left_on="formation_date",
        right_on="pb_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    )

    # Compute next-month holding return strictly from formation_date(t) to formation_date(t+1)
    snap = snap.merge(vni_me[["formation_date", "return_end_date", "vni_ret_next_1m"]], on="formation_date", how="inner")
    next_px = snap[["ticker", "formation_date", "close_adj"]].rename(
        columns={"formation_date": "return_end_date", "close_adj": "close_adj_next"}
    )
    snap = snap.merge(next_px, on=["ticker", "return_end_date"], how="left")
    snap["ret_next_1m"] = snap["close_adj_next"] / snap["close_adj"] - 1.0

    # Filter to valid investable sample: >=120 prior trading days, ADTV >= 1B VND, valid next return
    snap = snap[
        (snap["formation_date"] >= "2016-01-01")
        & (snap["formation_date"] <= "2025-12-31")
        & (snap["prior_days"] >= 120)
        & (snap["adtv_60d_med"] >= 1.0e9)
        & snap["ret_next_1m"].notna()
        & (snap["ret_next_1m"] > -0.95)
        & (snap["ret_next_1m"] < 2.50)
    ].copy()

    # Binary above-median next-month outperformance target (Wolff & Echterling 2024)
    med = snap.groupby("formation_date")["ret_next_1m"].transform("median")
    snap["y_above_med"] = (snap["ret_next_1m"] > med).astype(int)
    return snap.sort_values(["formation_date", "ticker"]).reset_index(drop=True)


def cross_sectional_standardize(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Strictly cross-sectional (within-month) winsorization, median imputation, and z-scoring.
    Uses zero future information across months.
    """
    out = df.copy()
    for col in feature_cols:
        def _z(s: pd.Series) -> pd.Series:
            med = s.median()
            filled = s.fillna(med if pd.notna(med) else 0.0)
            lo, hi = filled.quantile(0.01), filled.quantile(0.99)
            w = filled.clip(lo, hi)
            std = w.std(ddof=0)
            if std == 0 or np.isnan(std):
                return pd.Series(0.0, index=s.index)
            return (w - w.mean()) / std

        out[col] = out.groupby("formation_date")[col].transform(_z)
    return out


def _eval_cv_rank_ic(model, train_sub: pd.DataFrame, feature_cols: list[str], n_folds: int = 3) -> float:
    months = sorted(train_sub["formation_date"].unique())
    if len(months) < 18:
        return np.nan
    val_size = max(4, len(months) // (n_folds + 2))
    ics = []
    for f in range(n_folds):
        val_end_idx = len(months) - (n_folds - 1 - f) * val_size
        val_start_idx = val_end_idx - val_size
        if val_start_idx < 10:
            continue
        val_months = set(months[val_start_idx:val_end_idx])
        first_val_date = min(val_months)
        # Strictly completed training labels prior to validation start
        tr = train_sub[train_sub["return_end_date"] <= first_val_date]
        va = train_sub[train_sub["formation_date"].isin(val_months)]
        if len(tr) < 100 or len(va) < 50:
            continue
        model.fit(tr[feature_cols].values, tr["y_above_med"].values)
        preds = model.predict_proba(va[feature_cols].values)[:, 1]
        va_tmp = va[["formation_date", "ret_next_1m"]].copy()
        va_tmp["pred"] = preds
        for _, grp in va_tmp.groupby("formation_date"):
            ic, _ = stats.spearmanr(grp["pred"], grp["ret_next_1m"])
            if not np.isnan(ic):
                ics.append(ic)
    return float(np.mean(ics)) if ics else np.nan


def run_walkforward_arm0(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    std_panel = cross_sectional_standardize(panel, FEATURE_COLS_ARM0)

    # Non-ML Transparent Scoring Rule (prespecified equal-weight z-score composite)
    std_panel["score_nonml"] = (
        std_panel["ret_12m_skip1m"]
        - std_panel["ret_1m"]
        - std_panel["vol_60d"]
        - std_panel["pb"]
        + std_panel["log_adtv_60d"]
    ) / 5.0

    oos_years = [2020, 2021, 2022, 2023, 2024, 2025]
    oos_chunks = []
    fold_audit_rows = []

    en_grid = [(c, l1) for c in (0.01, 0.1, 1.0) for l1 in (0.2, 0.5, 0.8)]
    gb_grid = [(d, lr, l2) for d in (2, 3) for lr in (0.03, 0.05) for l2 in (1.0, 10.0)]

    for yr in oos_years:
        test_mask = std_panel["formation_date"].dt.year == yr
        test_df = std_panel[test_mask].copy()
        if test_df.empty:
            continue
        first_test_date = test_df["formation_date"].min()
        # STRICT ANTI-LEAKAGE: only training rows whose holding period ended <= first_test_date
        train_df = std_panel[
            (std_panel["formation_date"] >= "2017-01-01")
            & (std_panel["return_end_date"] <= first_test_date)
        ].copy()
        assert train_df["return_end_date"].max() <= first_test_date, "Look-ahead leak detected!"

        # Tune Elastic Net Logistic
        best_en_score, best_en_params = -999.0, (0.1, 0.5)
        for c_val, l1_val in en_grid:
            clf = LogisticRegression(
                penalty="elasticnet", solver="saga", C=c_val, l1_ratio=l1_val, max_iter=2000, random_state=42
            )
            sc = _eval_cv_rank_ic(clf, train_df, FEATURE_COLS_ARM0)
            if pd.notna(sc) and sc > best_en_score:
                best_en_score, best_en_params = sc, (c_val, l1_val)

        en_final = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=best_en_params[0],
            l1_ratio=best_en_params[1],
            max_iter=2000,
            random_state=42,
        )
        en_final.fit(train_df[FEATURE_COLS_ARM0].values, train_df["y_above_med"].values)
        en_converged = bool(np.all(en_final.n_iter_ < 2000))
        test_df["score_elasticnet"] = en_final.predict_proba(test_df[FEATURE_COLS_ARM0].values)[:, 1]

        # Tune Shallow Histogram GBDT Classifier
        best_gb_score, best_gb_params = -999.0, (2, 0.03, 10.0)
        for d_val, lr_val, l2_val in gb_grid:
            clf = HistGradientBoostingClassifier(
                max_depth=d_val,
                learning_rate=lr_val,
                l2_regularization=l2_val,
                max_iter=150,
                random_state=42,
            )
            sc = _eval_cv_rank_ic(clf, train_df, FEATURE_COLS_ARM0)
            if pd.notna(sc) and sc > best_gb_score:
                best_gb_score, best_gb_params = sc, (d_val, lr_val, l2_val)

        gb_final = HistGradientBoostingClassifier(
            max_depth=best_gb_params[0],
            learning_rate=best_gb_params[1],
            l2_regularization=best_gb_params[2],
            max_iter=150,
            random_state=42,
        )
        gb_final.fit(train_df[FEATURE_COLS_ARM0].values, train_df["y_above_med"].values)
        test_df["score_histgbdt"] = gb_final.predict_proba(test_df[FEATURE_COLS_ARM0].values)[:, 1]

        fold_audit_rows.append(
            {
                "oos_year": yr,
                "train_rows": len(train_df),
                "train_months": int(train_df["formation_date"].nunique()),
                "train_max_return_end_date": str(train_df["return_end_date"].max().date()),
                "test_first_formation_date": str(first_test_date.date()),
                "test_months": int(test_df["formation_date"].nunique()),
                "en_best_C": best_en_params[0],
                "en_best_l1": best_en_params[1],
                "en_converged": en_converged,
                "en_n_iter": int(np.max(en_final.n_iter_)),
                "gb_best_depth": best_gb_params[0],
                "gb_best_lr": best_gb_params[1],
                "gb_best_l2": best_gb_params[2],
            }
        )
        oos_chunks.append(test_df)

    oos_df = pd.concat(oos_chunks, ignore_index=True)
    fold_audit_df = pd.DataFrame(fold_audit_rows)
    fold_audit_df.to_csv(TABLE_DIR / "arm0_fold_audit.csv", index=False)

    # Evaluate Full OOS (2020-2025) & Regime Sub-Periods
    full_rows = []
    regime_rows = []
    regimes = [
        ("2020-2021 (Retail Boom)", 2020, 2021),
        ("2022-2023 (Stress & Recovery)", 2022, 2023),
        ("2024-2025 (Recent 2Y)", 2024, 2025),
        ("2023-2025 (Recent 3Y)", 2023, 2025),
    ]

    for method_name, col in [
        ("Non-ML Scoring Rule", "score_nonml"),
        ("Elastic Net Logistic", "score_elasticnet"),
        ("Shallow HistGBDT", "score_histgbdt"),
    ]:
        port = compute_top_quintile_portfolio(oos_df, col)
        port.to_csv(TABLE_DIR / f"arm0_monthly_{col}.csv", index=False)
        full_rows.append(summarize_portfolio_window(port, "Full OOS (2020-2025)", method_name))
        for r_label, y0, y1 in regimes:
            sub = port[(port["formation_date"].dt.year >= y0) & (port["formation_date"].dt.year <= y1)]
            regime_rows.append(summarize_portfolio_window(sub, r_label, method_name))

    full_df = pd.DataFrame(full_rows)
    regime_df = pd.DataFrame(regime_rows)
    full_df.to_csv(TABLE_DIR / "table_preview_arm0_prototype.csv", index=False)
    regime_df.to_csv(TABLE_DIR / "table_preview_arm0_by_regime.csv", index=False)
    print("[Arm 0 Prototype] Saved table_preview_arm0_prototype.csv, table_preview_arm0_by_regime.csv, arm0_fold_audit.csv")
    return full_df, regime_df, fold_audit_df


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    hose_df = pd.read_parquet(CLEAN_DIR / "hose_daily_market.parquet")
    vni_df = pd.read_parquet(CLEAN_DIR / "vn_indices_daily.parquet")
    pb_df = pd.read_parquet(CLEAN_DIR / "hose_daily_pb.parquet")
    bb_df = pd.read_parquet(CLEAN_DIR / "bloomberg_events_clean.parquet")

    run_event_drift_study(hose_df, vni_df, bb_df)
    monthly_panel = build_monthly_market_panel(hose_df, vni_df, pb_df)
    print(
        f"[Monthly Panel] {len(monthly_panel):,} stock-months across "
        f"{monthly_panel['formation_date'].nunique()} months "
        f"({monthly_panel['formation_date'].min().date()}..{monthly_panel['formation_date'].max().date()})"
    )
    run_walkforward_arm0(monthly_panel)


if __name__ == "__main__":
    main()
