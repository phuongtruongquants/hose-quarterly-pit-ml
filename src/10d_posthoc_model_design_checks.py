"""Standalone Post-Hoc Model-Design Checks. Not part of the locked protocol.

The protocol locked an annual refit, so the annual result stays primary. These checks were first run
on 15 December 2026, after the annual result was known. This script reproduces them from frozen data
so that the post-hoc numbers in Chapter 4 Sections 4.2, 4.3 and 4.5 have one source. Some appendix
detail repeats saved tables. The T+2 and capacity checks have their own scripts, 10b and 10c. It adds
no new configuration.

In the bottom-fifth rows, t and p refer to gross_gap; in all other rows they refer to net_gap.

Checks: monthly refit; 21 Elastic Net penalty settings; Market-Only inputs (9, including P/B) in the
main engine; liquid-share tests at ADTV >= VND 3bn; net-of-cost eligible universe; bottom-fifth gaps.

Outputs:
  outputs/tables/table_posthoc_model_design_checks.csv   one row per comparison
  outputs/tables/table_posthoc_penalty_grid.csv          one row per penalty setting
  outputs/tables/table_posthoc_universe_net_monthly.csv  net universe series for Figure 4.3
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR, DIAG_DIR, TABLE_DIR = ROOT / "data" / "clean", ROOT / "data" / "diagnostics", ROOT / "outputs" / "tables"
EN, TREES, RULE = "score_elasticnet", "score_histgbdt", "score_nonml"
MODEL_NAMES = {EN: "Elastic Net", TREES: "Boosted Trees", RULE: "Fixed Rule"}
PENALTY_GRID = [(a, l1) for a in (1e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1) for l1 in (0.1, 0.5, 0.9)]
LIQUID_FLOOR_VND = 3.0e9


def load_engine():
    """Import the frozen pipeline as a library; its main() is never called."""
    warnings.filterwarnings("ignore")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("engine", ROOT / "src" / "08_ingest_quarterly_delisted_and_run_arm_b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def elastic_net(alpha: float, l1_ratio: float, n_train: int) -> LogisticRegression:
    return LogisticRegression(
        penalty="elasticnet", solver="saga", C=1.0 / (alpha * n_train), l1_ratio=l1_ratio,
        max_iter=2500, tol=1e-3, random_state=42,
    )


def split(std: pd.DataFrame, test_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test rows plus every training row whose return was complete by the first test date."""
    test = std[test_mask].copy()
    first = test["formation_date"].min()
    train = std[(std["formation_date"] >= "2017-01-01") & (std["return_end_date"] <= first)]
    if train["formation_date"].max() >= first:
        raise ValueError("Training data overlap the test period.")
    return test, train


def fit_month(std: pd.DataFrame, cols: list[str], fold: pd.Series, date: pd.Timestamp, seeds: list[int]) -> pd.DataFrame:
    """Refit both learners for one month, keeping the settings chosen at the start of that year."""
    warnings.filterwarnings("ignore")
    test, train = split(std, std["formation_date"] == date)
    x, y = train[cols].values, train["y_above_med"].values
    test[EN] = elastic_net(fold["en_best_alpha"], fold["en_best_l1"], len(train)).fit(x, y).predict_proba(test[cols].values)[:, 1]
    test[TREES] = np.mean([
        HistGradientBoostingClassifier(
            max_depth=int(fold["gb_best_depth"]), learning_rate=0.03, l2_regularization=fold["gb_best_l2"], max_iter=100,
            min_samples_leaf=50, max_bins=63, max_features=0.8, early_stopping=False, random_state=s,
        ).fit(x, y).predict_proba(test[cols].values)[:, 1] for s in seeds], axis=0)
    return test


def fit_setting(std: pd.DataFrame, cols: list[str], year: int, setting: tuple[float, float]) -> tuple[pd.DataFrame, bool]:
    warnings.filterwarnings("ignore")
    test, train = split(std, std["formation_date"].dt.year == year)
    model = elastic_net(*setting, len(train)).fit(train[cols].values, train["y_above_med"].values)
    test["score"] = model.predict_proba(test[cols].values)[:, 1]
    return test, bool(np.all(np.abs(model.coef_) < 1e-6))


def main() -> None:
    m = load_engine()
    hac, port = m.proto.hac_mean_stats, m.compute_portfolio_v2
    ff4 = pd.read_parquet(CLEAN_DIR / "vn_ff4_monthly.parquet")
    frozen = {"B": pd.read_parquet(DIAG_DIR / "arm_a_oos_predictions.parquet"), "Q": pd.read_parquet(DIAG_DIR / "arm_b_oos_predictions.parquet")}
    panels = {"B": pd.read_parquet(CLEAN_DIR / "panel_arm_a_nonfin_v2.parquet"), "Q": pd.read_parquet(CLEAN_DIR / "panel_arm_b_nonfin.parquet")}
    cols = {"B": m.FEATURE_COLS_ARM_A, "Q": m.FEATURE_COLS_ARM_B}
    folds = {"B": pd.read_csv(TABLE_DIR / "arm_a_v2_fold_audit.csv").set_index("oos_year"), "Q": pd.read_csv(TABLE_DIR / "arm_b_fold_audit.csv").set_index("oos_year")}
    std = {a: m.rank_standardize_cross_section(panels[a], cols[a]) for a in panels}
    rows: list[dict] = []

    def add(check: str, comparison: str, model: str, hi: pd.DataFrame, lo: pd.DataFrame) -> dict:
        """Record hi minus lo, in percentage points a year (Rank IC in its own unit)."""
        d, g, ic = hac(hi["net_ret_tiered"] - lo["net_ret_tiered"]), hac(hi["gross_ret"] - lo["gross_ret"]), hac(hi["rank_ic"] - lo["rank_ic"])
        pair = m._paired_spread_v2(hi, lo, ff4, "", "", "")
        row = {
            "check": check, "comparison": comparison, "model": model, "net_first": hi["net_ret_tiered"].mean() * 1200,
            "net_second": lo["net_ret_tiered"].mean() * 1200, "net_gap": d["mean"] * 1200, "t": d["t_hac"], "p": d["p_hac"],
            "ci_low": d["ci_lo"] * 1200, "ci_high": d["ci_hi"] * 1200, "gross_gap": g["mean"] * 1200, "rank_ic_gap": ic["mean"],
            "rank_ic_t": ic["t_hac"], "ff4_alpha_gap": pair["delta_ff4_alpha_tiered_ann"] * 100, "ff4_alpha_t": pair["delta_ff4_alpha_tiered_t_hac"],
        }
        rows.append(row)
        return row

    # 0. The annual result must equal the saved primary table before anything else is reported.
    saved = pd.read_csv(TABLE_DIR / "table_arm_b_vs_arm_a_paired.csv")
    primary = saved[saved["comparison"] == "Arm B (Conservative) - Arm A"].set_index("method")["delta_net_tiered_ann"] * 100
    annual = {a: {s: port(frozen[a], s) for s in MODEL_NAMES} for a in frozen}
    for score, method in ((EN, "Elastic Net Logistic"), (TREES, "Shallow HistGBDT"), (RULE, "Non-ML Scoring Rule")):
        row = add("Annual refit (primary)", "Quarterly - Baseline", MODEL_NAMES[score], annual["Q"][score], annual["B"][score])
        if abs(row["net_gap"] - primary[method]) > 1e-6:
            raise ValueError(f"Annual result for {method} no longer matches the saved table.")

    # 1. Monthly refit.
    dates = sorted(panels["Q"].loc[panels["Q"]["formation_date"] >= "2020-01-01", "formation_date"].unique())
    monthly = {}
    for a in std:
        parts = Parallel(n_jobs=6)(delayed(fit_month)(std[a], cols[a], folds[a].loc[pd.Timestamp(d).year], d, m.HISTGBDT_SEEDS) for d in dates)
        monthly[a] = {s: port(pd.concat(parts), s) for s in (EN, TREES)}
    monthly_rows = [add("Monthly refit", "Quarterly - Baseline", MODEL_NAMES[s], monthly["Q"][s], monthly["B"][s]) for s in (EN, TREES)]
    for a, name in (("B", "Baseline"), ("Q", "Quarterly")):
        add("Monthly refit", f"{name}: monthly - annual", "Elastic Net", monthly[a][EN], annual[a][EN])
    change = hac((monthly["Q"][EN]["net_ret_tiered"] - monthly["B"][EN]["net_ret_tiered"]) - (annual["Q"][EN]["net_ret_tiered"] - annual["B"][EN]["net_ret_tiered"]))
    rows.append({"check": "Monthly refit", "comparison": "Change in Quarterly - Baseline gap", "model": "Elastic Net", "net_gap": change["mean"] * 1200, "t": change["t_hac"], "p": change["p_hac"]})
    p_monthly = np.array([r["p"] for r in monthly_rows])
    wide, narrow = m._bh_fdr(np.concatenate([saved["delta_net_tiered_p_hac"].values, p_monthly]))[-2:], m._bh_fdr(p_monthly)
    for r, w, n in zip(monthly_rows, wide, narrow):
        r["q_fdr_with_main_tests"], r["q_fdr_monthly_pair_only"] = w, n

    # 2. Market-Only inputs in the main engine, with P/B as in the original nine-input reference.
    pb = pd.read_parquet(CLEAN_DIR / "panel_arm_a_nonfin.parquet", columns=["ticker", "trade_date", "pb"])
    market_panel = panels["B"].merge(pb, on=["ticker", "trade_date"], how="left", validate="one_to_one")
    market, _, _ = m.run_walkforward_v2(market_panel, m.MARKET_COLS_V2 + ["pb"], "A", run_models=("elasticnet", "histgbdt"))
    for s in (EN, TREES):
        for a, name in (("B", "Baseline"), ("Q", "Quarterly")):
            add("Market-Only, matched specification", f"{name} - Market-Only", MODEL_NAMES[s], annual[a][s], port(market, s))

    # 3. ADTV >= VND 3bn: original models filtered at selection, and Elastic Net refitted on the subset.
    liquid = {a: frozen[a][frozen[a]["adtv_60d_med"] >= LIQUID_FLOOR_VND] for a in frozen}
    for s in MODEL_NAMES:
        add("ADTV >= 3bn, original model", "Quarterly - Baseline", MODEL_NAMES[s], port(liquid["Q"], s), port(liquid["B"], s))
    # The signed ethics form named a VND 5bn sensitivity that the main run omitted; disclosed in Appendix D.4.
    tier5 = {a: frozen[a][frozen[a]["adtv_60d_med"] >= 5.0e9] for a in frozen}
    for s in MODEL_NAMES:
        add("ADTV >= 5bn, original model", "Quarterly - Baseline", MODEL_NAMES[s], port(tier5["Q"], s), port(tier5["B"], s))
    refit = {}
    for a, arm in (("B", "A"), ("Q", "B")):
        sub = panels[a][panels[a]["adtv_60d_med"] >= LIQUID_FLOOR_VND].sort_values(["formation_date", "ticker"]).reset_index(drop=True)
        sub["y_above_med"] = (sub["ret_next_1m"] > sub.groupby("formation_date")["ret_next_1m"].transform("median")).astype(int)
        refit[a] = port(m.run_walkforward_v2(sub, cols[a], arm, run_models=("elasticnet",))[0], EN)
    add("ADTV >= 3bn, refitted model", "Quarterly - Baseline", "Elastic Net", refit["Q"], refit["B"])

    # 4. Net universe (buy every eligible share) and bottom-fifth gaps (gross).
    universe = port(frozen["Q"], EN, top_q=1.0)
    for a, name in (("B", "Baseline"), ("Q", "Quarterly")):
        for s in MODEL_NAMES:
            row = add("Net universe", f"{name} - all eligible shares", MODEL_NAMES[s], annual[a][s], universe)
            row["rank_ic_gap"] = row["rank_ic_t"] = np.nan  # holding every share ranks nothing
    for s in (EN, RULE):
        gap = {a: annual[a][s]["ew_univ_ret"] - annual[a][s]["q1_ret"] for a in annual}
        d = hac(gap["Q"] - gap["B"])
        rows.append({"check": "Bottom-fifth shortfall (gross)", "comparison": "Quarterly - Baseline", "model": MODEL_NAMES[s], "net_first": np.nan, "gross_first": gap["Q"].mean() * 1200, "gross_second": gap["B"].mean() * 1200, "gross_gap": d["mean"] * 1200, "t": d["t_hac"], "p": d["p_hac"]})

    # 5. Penalty grid. A setting is valid only when no arm-year gives every share the same score.
    grid_rows = []
    for setting in PENALTY_GRID:
        fits = {a: Parallel(n_jobs=6)(delayed(fit_setting)(std[a], cols[a], y, setting) for y in range(2020, 2026)) for a in std}
        p = {a: port(pd.concat([t for t, _ in fits[a]]), "score") for a in fits}
        d, ic = hac(p["Q"]["net_ret_tiered"] - p["B"]["net_ret_tiered"]), hac(p["Q"]["rank_ic"] - p["B"]["rank_ic"])
        grid_rows.append({
            "alpha": setting[0], "l1_ratio": setting[1], "valid": not any(flat for a in fits for _, flat in fits[a]),
            "net_baseline": p["B"]["net_ret_tiered"].mean() * 1200, "net_quarterly": p["Q"]["net_ret_tiered"].mean() * 1200,
            "net_gap": d["mean"] * 1200, "t": d["t_hac"], "p": d["p_hac"], "rank_ic_gap": ic["mean"], "rank_ic_t": ic["t_hac"],
        })
    grid = pd.DataFrame(grid_rows)
    grid.loc[grid["valid"], "q_fdr_valid_settings"] = m._bh_fdr(grid.loc[grid["valid"], "p"].values)

    table = pd.DataFrame(rows)
    series = universe[["formation_date", "gross_ret", "net_ret_tiered", "turnover_one_way"]]
    for frame, name in ((table, "model_design_checks"), (grid, "penalty_grid"), (series, "universe_net_monthly")):
        frame.to_csv(TABLE_DIR / f"table_posthoc_{name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False), grid.round(4).to_string(index=False), sep="\n\n")
    print("\nUniverse gross, net, turnover:", (series[["gross_ret", "net_ret_tiered"]].mean() * 1200).round(2).tolist(), round(series["turnover_one_way"].mean() * 100, 2))


if __name__ == "__main__":
    main()
