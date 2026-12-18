"""Post-hoc check, 18 December 2026: is the information slope (Table 4.5, Panel A) driven by rows whose
quarterly inputs come from reviewed/audited filings, the rows a vendor may have overwritten?

Reads frozen inputs only (data/diagnostics/*.parquet, outputs/audit/*.csv). Writes only to
plans/261218-audit-reliability/. Reuses the estimators of src/12_tier3_panel_inference.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from panel_inference_estimators import hac_mean, monthly_slopes, pooled_month_fe, rank_center  # noqa: E402

MODELS = {"Fixed Rule": "score_nonml", "Elastic Net": "score_elasticnet", "Boosted Trees": "score_histgbdt"}
KEYS = ["formation_date", "ticker"]
ANN = 1200.0


def load() -> pd.DataFrame:
    a = pd.read_parquet(ROOT / "data/diagnostics/arm_a_oos_predictions.parquet")
    b = pd.read_parquet(ROOT / "data/diagnostics/arm_b_oos_predictions.parquet")
    keep_b = ["q_period", "q_audit_status", "q_period_end", "q_effective_available_date", "report_age_days"]
    m = a[KEYS + ["ret_next_1m", *MODELS.values()]].merge(
        b[KEYS + [*MODELS.values(), *keep_b]], on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == 13074 and m["formation_date"].nunique() == 72, "frozen panel changed"
    m = m.sort_values(KEYS).reset_index(drop=True)
    by = m.groupby("formation_date")
    m["y_win"] = by["ret_next_1m"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    for name, col in MODELS.items():
        m[f"{name}|base"] = by[f"{col}_a"].transform(rank_center)
        m[f"{name}|qtr"] = by[f"{col}_b"].transform(rank_center)
        m[f"{name}|dz"] = m[f"{name}|qtr"] - m[f"{name}|base"]
    m["audited"] = (m["q_audit_status"] == "Đã kiểm toán").astype(float)
    m["month_of_year"] = pd.to_datetime(m["formation_date"]).dt.month
    m["lag_days"] = (pd.to_datetime(m["q_effective_available_date"]) - pd.to_datetime(m["q_period_end"])).dt.days
    return m


def fm(m: pd.DataFrame, name: str, min_rows: int = 30) -> dict:
    """Fama-MacBeth dz slope (y_win ~ base + dz), months with at least `min_rows` rows."""
    ok = m.groupby("formation_date")["ticker"].transform("size") >= min_rows
    d = m[ok]
    if d["formation_date"].nunique() < 6:
        return {"months": d["formation_date"].nunique(), "rows": len(d), "coef": np.nan, "t": np.nan, "p": np.nan}
    s = monthly_slopes(d, "y_win", [f"{name}|base", f"{name}|dz"])[f"{name}|dz"]
    r = hac_mean(s)
    return {"months": len(s), "rows": len(d), "coef": r["coef"] * ANN, "t": r["t"], "p": r["p"]}


def main() -> None:
    m = load()
    rows = []
    season = m.groupby("formation_date")["audited"].mean()
    audited_months = season[season > 0.05].index
    print("audited share of rows:", round(m.audited.mean(), 3))
    print("audited rows by q_period:", m[m.audited == 1].q_period.value_counts().to_dict())
    print("audited rows by formation month-of-year:", m[m.audited == 1].month_of_year.value_counts().sort_index().to_dict())
    print("months with >5% audited rows:", len(audited_months))
    print("lag_days of audited Q2 rows:", m[(m.audited == 1) & (m.q_period == "Q2")].lag_days.describe().round(1).to_dict())
    print("lag_days of audited Q4 rows:", m[(m.audited == 1) & (m.q_period == "Q4")].lag_days.describe().round(1).to_dict())
    for name in MODELS:
        dz, base = f"{name}|dz", f"{name}|base"
        specs = {
            "All rows (replicates Table 4.5 A)": m,
            "Self-prepared rows only": m[m.audited == 0],
            "Audited/reviewed rows only": m[m.audited == 1],
            "Months with <=5% audited rows": m[~m.formation_date.isin(audited_months)],
            "Months with >5% audited rows": m[m.formation_date.isin(audited_months)],
            "Drop audited Q4 rows (late-audit exposure)": m[~((m.audited == 1) & (m.q_period == "Q4"))],
        }
        for label, d in specs.items():
            rows.append({"model": name, "spec": label, **fm(d, name, 30 if "only" not in label else 15)})
        # Pooled month-FE with audited interaction, CGM two-way clustered errors.
        d = m.assign(x=m[dz] * m["audited"])
        p = pooled_month_fe(d, "y_win", [base, dz, "audited", "x"], "x")
        p0 = pooled_month_fe(d, "y_win", [base, dz, "audited", "x"], dz)
        rows.append({"model": name, "spec": "Pooled: dz slope on self-prepared rows", "coef": p0["coef"] * ANN,
                     "t": p0["cgm_t"], "p": p0["cgm_p"], "rows": len(d)})
        rows.append({"model": name, "spec": "Pooled: extra dz slope on audited rows", "coef": p["coef"] * ANN,
                     "t": p["cgm_t"], "p": p["cgm_p"], "rows": len(d)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "01_lookahead_check.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
