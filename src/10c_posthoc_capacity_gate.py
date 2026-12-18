"""Standalone Post-Hoc Capacity Check: how many HOSE shares can each fund size actually buy?

Not part of the locked protocol. The rule was fixed before this script was written; see
plans/reports/posthoc-capacity-gate-rule-261215.md. This script counts eligible names and residual
cash only. It never loads a return column, so it cannot say whether the gate improves performance.

Rule: liquidity L = min(20-session mean, 60-session median) of matched value. A name passes when
10% of L over 5 sessions covers a 5% position. Buy up to 20 names by frozen Elastic Net rank, top up
from rank 1 to min(10% of fund, name capacity), and hold the rest in cash.

Outputs:
  outputs/tables/table_posthoc_capacity_gate.csv
  outputs/tables/table_posthoc_execution_days.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"
TABLE_DIR = ROOT / "outputs" / "tables"

PARTICIPATION = 0.10
SESSIONS = 5
BASE_WEIGHT = 0.05
MAX_WEIGHT = 0.10
MAX_NAMES = 20
OOS_START = "2020-01-01"
N_OOS_MONTHS = 72

# Fund size in VND bn at the Table 6.1 convention of 25,000 VND per USD.
FUNDS_VND_BN = {"USD 5M": 125.0, "USD 10M": 250.0, "VND 400bn": 400.0, "USD 20M": 500.0, "USD 50M": 1250.0}
ARMS = {
    "Quarterly Arm (+PIT Quarterly)": "arm_b_oos_predictions.parquet",
    "Baseline Arm (Annual-Only)": "arm_a_oos_predictions.parquet",
}
# Table 6.1 average position (VND bn) and the ADTV range (VND bn) its execution days refer to.
TABLE_6_1_POSITIONS = {"USD 5M": (3.5, 1.0, 3.0), "USD 20M": (14.0, 3.0, 10.0), "USD 50M": (35.0, 3.0, None)}


def load_liquidity() -> pd.DataFrame:
    """Month-end liquidity per eligible name, using matched value up to the formation date only."""
    daily = pd.read_parquet(
        CLEAN_DIR / "hose_daily_market.parquet", columns=["ticker", "trade_date", "matched_val_vnd"]
    ).sort_values(["ticker", "trade_date"])
    daily["mean_20d"] = daily.groupby("ticker")["matched_val_vnd"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    panel = pd.read_parquet(
        CLEAN_DIR / "panel_arm_b_nonfin.parquet", columns=["formation_date", "trade_date", "ticker", "adtv_60d_med"]
    )
    panel = panel[panel["formation_date"] >= OOS_START]
    out = panel.merge(
        daily[["ticker", "trade_date", "mean_20d"]], on=["ticker", "trade_date"], how="left", validate="one_to_one"
    )
    if out[["mean_20d", "adtv_60d_med"]].isna().any().any():
        raise ValueError("Missing liquidity for at least one eligible company-month.")
    out["liquidity_bn"] = out[["mean_20d", "adtv_60d_med"]].min(axis=1) / 1e9
    return out[["formation_date", "ticker", "liquidity_bn"]]


def allocate(capacity: np.ndarray) -> np.ndarray:
    """Weights for names in rank order; capacity is the largest buildable position as a share of the fund."""
    buyable = capacity[capacity >= BASE_WEIGHT - 1e-12][:MAX_NAMES]
    weights = np.full(len(buyable), BASE_WEIGHT)
    left = 1.0 - weights.sum()
    for i, cap in enumerate(buyable):
        extra = max(0.0, min(left, min(MAX_WEIGHT, cap) - weights[i]))
        weights[i] += extra
        left -= extra
    return weights


def summarise_fund(ranked: pd.DataFrame, arm: str, fund: str, fund_bn: float) -> dict:
    months = []
    for _, grp in ranked.groupby("formation_date"):
        capacity = PARTICIPATION * SESSIONS * grp["liquidity_bn"].to_numpy() / fund_bn
        weights = allocate(capacity)
        if weights.sum() > 1.0 + 1e-9 or (weights > MAX_WEIGHT + 1e-9).any():
            raise ValueError(f"Allocation breaches its limits for {fund}.")
        months.append(
            {
                "eligible": int((capacity >= BASE_WEIGHT - 1e-12).sum()),
                "cash": max(0.0, 1.0 - weights.sum()),
                "cash_no_topup": 1.0 - BASE_WEIGHT * len(weights),
            }
        )
    m = pd.DataFrame(months)
    if len(m) != N_OOS_MONTHS:
        raise ValueError(f"Expected {N_OOS_MONTHS} months, found {len(m)}.")
    return {
        "arm": arm,
        "fund": fund,
        "fund_vnd_bn": fund_bn,
        "min_liquidity_vnd_bn": round(BASE_WEIGHT * fund_bn / (PARTICIPATION * SESSIONS), 1),
        "median_eligible_names": float(m["eligible"].median()),
        "months_with_20_names": int((m["eligible"] >= MAX_NAMES).sum()),
        "avg_cash_without_topup_pct": round(m["cash_no_topup"].mean() * 100, 1),
        "avg_cash_pct": round(m["cash"].mean() * 100, 1),
        "max_cash_pct": round(m["cash"].max() * 100, 1),
        "months_cash_over_1pct": int((m["cash"] > 0.01).sum()),
    }


def execution_days() -> pd.DataFrame:
    """Sessions needed to build the Table 6.1 average position at 10% daily participation."""
    rows = []
    for fund, (position_bn, adtv_low, adtv_high) in TABLE_6_1_POSITIONS.items():
        rows.append(
            {
                "fund": fund,
                "avg_position_vnd_bn": position_bn,
                "adtv_low_vnd_bn": adtv_low,
                "adtv_high_vnd_bn": adtv_high,
                "days_at_low_adtv": round(position_bn / (PARTICIPATION * adtv_low), 1),
                "days_at_high_adtv": round(position_bn / (PARTICIPATION * adtv_high), 1) if adtv_high else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    liquidity = load_liquidity()
    rows = []
    for arm, file_name in ARMS.items():
        scores = pd.read_parquet(DIAG_DIR / file_name, columns=["formation_date", "ticker", "score_elasticnet"])
        ranked = liquidity.merge(scores, on=["formation_date", "ticker"], how="left", validate="one_to_one")
        if ranked["score_elasticnet"].isna().any():
            raise ValueError(f"Missing frozen score in {arm}.")
        ranked = ranked.sort_values(["formation_date", "score_elasticnet", "ticker"], ascending=[True, False, True])
        rows += [summarise_fund(ranked, arm, fund, size) for fund, size in FUNDS_VND_BN.items()]

    for table, name in (
        (pd.DataFrame(rows), "table_posthoc_capacity_gate.csv"),
        (execution_days(), "table_posthoc_execution_days.csv"),
    ):
        table.to_csv(TABLE_DIR / name, index=False)
        print(f"\nSaved {len(table)} rows to {TABLE_DIR / name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
