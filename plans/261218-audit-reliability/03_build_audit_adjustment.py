"""Build the year-end audit adjustment for every HOSE firm-year from vendor data alone.

The vendor overwrites reviewed/audited quarterly figures, but it keeps the self-prepared Q4 statement
(tag 'Chưa kiểm toán', never replaced in either hand audit) and stores the audited annual statement
separately. So, for calendar firm-years whose four quarters are present and whose Q4 is still tagged
self-prepared:

    audit_adj = NPAT(FY audited) - [Q1 + Q2 + Q3 + Q4 (self-prepared)]

Q2 is the reviewed figure (already replaced by the vendor), so audit_adj isolates what changed between
the self-prepared Q4 and the audited year: mainly the year-end audit. Validated against the hand-audited
filings (first-filed vs audited cumulative profit). Reads frozen data only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def build() -> pd.DataFrame:
    q = pd.read_parquet(ROOT / "data/clean/hose_quarterly_financials.parquet")
    a = pd.read_parquet(ROOT / "data/clean/hose_annual_financials.parquet")
    q = q[q["scope"] == "consolidated"]
    wide = q.pivot_table(index=["ticker", "fiscal_year"], columns="period", values="npat", aggfunc="first")
    tag4 = q[q["period"] == "Q4"].set_index(["ticker", "fiscal_year"])
    d = wide.join(tag4[["audit_status", "total_assets", "net_revenue", "cfo", "bloomberg_event_date",
                        "period_end", "fye_month", "total_liab", "total_equity"]].rename(
        columns=lambda c: f"q4_{c}"), how="inner")
    ann = a[a["period"] == "FY_AUD"].set_index(["ticker", "fiscal_year"])[
        ["npat", "public_date", "effective_available_date", "total_assets", "cfo", "net_revenue"]].rename(
        columns=lambda c: f"fy_{c}")
    d = d.join(ann, how="inner").reset_index()
    d = d.dropna(subset=["Q1", "Q2", "Q3", "Q4", "fy_npat"])
    d["sum4"] = d[["Q1", "Q2", "Q3", "Q4"]].sum(axis=1)
    d["audit_adj"] = d["fy_npat"] - d["sum4"]
    d["scale"] = d["fy_total_assets"].where(d["fy_total_assets"] > 0, d["q4_total_assets"])
    d["adj_to_assets"] = d["audit_adj"] / d["scale"]
    d["adj_to_sum4"] = d["audit_adj"] / d["sum4"].abs().clip(lower=0.01 * d["scale"])
    d["q4_self_prepared"] = d["q4_audit_status"] == "Chưa kiểm toán"
    d["material"] = d["adj_to_sum4"].abs() >= 0.05
    return d


def validate(d: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_csv(ROOT / "outputs/audit/audit_84pdf_reconciliation.csv")
    e = e[(e["quarter"] == "Q4") & e["ra_cum_npat_vnd"].notna() & e["fr_cum_npat_vnd"].notna()].copy()
    e["true_adj"] = e["ra_cum_npat_vnd"] - e["fr_cum_npat_vnd"]
    v = e.merge(d, on=["ticker", "fiscal_year"], how="left")
    return v[["ticker", "fiscal_year", "fiinx_audit_status", "fr_cum_npat_vnd", "ra_cum_npat_vnd", "true_adj",
              "sum4", "fy_npat", "audit_adj", "q4_self_prepared"]]


def main() -> None:
    d = build()
    d.to_parquet(OUT / "03_audit_adjustment_panel.parquet", index=False)
    v = validate(d)
    v.to_csv(OUT / "03_validation_vs_hand_audit.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:,.0f}".format):
        print(v.to_string(index=False))
    s = d[d["q4_self_prepared"]]
    print("\nfirm-years:", len(d), "| Q4 self-prepared:", len(s))
    print("share with |adj| >= 5% of 12M self-prepared profit:", round(s["material"].mean(), 3))
    print("share exactly zero (|adj| < 1m VND):", round((s["audit_adj"].abs() < 1e6).mean(), 3))
    m = s[s["material"]]
    print("material adjustments: n", len(m), "| income-decreasing share", round((m["audit_adj"] < 0).mean(), 3))
    print("by year:\n", s.groupby("fiscal_year").agg(n=("material", "size"), material=("material", "mean"),
          down=("audit_adj", lambda x: (x < -1e6).mean()), med_adj_assets=("adj_to_assets", "median")).round(3))


if __name__ == "__main__":
    main()
