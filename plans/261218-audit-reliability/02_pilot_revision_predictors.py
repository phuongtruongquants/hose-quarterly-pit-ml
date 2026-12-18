"""Pilot, 18 December 2026: are the reviewed/audited quarterly profits that the vendor later replaced
distinguishable ex ante from those it kept?

Sample: the 54 reviewed/audited filings of the random audit (Appendix E.11) plus the 23 of the exploratory
audit (Table 4.1). Label: vendor net profit differs from the first filing by more than 0.1%.
Features use only the PREVIOUS quarter (Q1 for a Q2 target, Q3 for a Q4 target), which is unaudited and
was never replaced in either audit, plus the first-filed profit itself.

N is tiny (about 48 revisions). This is a descriptive pilot to decide whether a larger study is worth
building, not evidence. Reads frozen inputs only; writes to plans/261218-audit-reliability/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def sample() -> pd.DataFrame:
    r = pd.read_csv(ROOT / "outputs/tables/table_posthoc_random_audit_150.csv")
    r = r[r["tag"] == "Reviewed or audited"].assign(source="random")
    r[["fiscal_year", "period"]] = r["quarter"].str.split("-", expand=True)
    r = r.rename(columns={"first_filing_npat_vnd": "first_npat"})[
        ["ticker", "fiscal_year", "period", "first_npat", "difference_pct", "revised", "source"]]
    e = pd.read_csv(ROOT / "outputs/audit/audit_84pdf_reconciliation.csv")
    e = e[e["fiinx_audit_status"] == "Đã kiểm toán"].assign(source="exploratory")
    e["fiscal_year"], e["period"] = e["fiscal_year"].astype(str), e["quarter"]
    e = e.rename(columns={"official_pdf_npat_vnd": "first_npat", "npat_discrepancy_pct": "difference_pct"})
    e["revised"] = e["difference_pct"].abs() > 0.1
    e = e[["ticker", "fiscal_year", "period", "first_npat", "difference_pct", "revised", "source"]]
    s = pd.concat([r, e], ignore_index=True)
    s["fiscal_year"] = s["fiscal_year"].astype(int)
    return s.drop_duplicates(["ticker", "fiscal_year", "period"])


def features(s: pd.DataFrame) -> pd.DataFrame:
    q = pd.read_parquet(ROOT / "data/clean/hose_quarterly_financials.parquet")
    q = q.sort_values(["ticker", "q_idx"])
    q["prev_idx"] = q["q_idx"] - 1
    prev = q[["ticker", "q_idx", "accruals_ttm", "cfo_assets_ttm", "roa_ttm", "net_margin_ttm",
              "debt_to_assets_q", "rev_growth_q_yoy", "total_assets", "npat", "cfo"]].rename(
        columns=lambda c: c if c in ("ticker",) else f"prev_{c}")
    cur = q[["ticker", "fiscal_year", "period", "q_idx", "net_revenue"]]
    d = s.merge(cur, on=["ticker", "fiscal_year", "period"], how="left")
    d = d.merge(prev, left_on=["ticker", d["q_idx"] - 1], right_on=["ticker", "prev_q_idx"], how="left")
    d["first_npat_to_assets"] = d["first_npat"] / d["prev_total_assets"]
    d["abs_first_npat_to_assets"] = d["first_npat_to_assets"].abs()
    d["first_loss"] = (d["first_npat"] < 0).astype(float)
    d["prev_cfo_minus_npat_to_assets"] = (d["prev_cfo"] - d["prev_npat"]) / d["prev_total_assets"]
    d["log_assets"] = np.log(d["prev_total_assets"])
    d["is_q2"] = (d["period"] == "Q2").astype(float)
    return d


def main() -> None:
    d = features(sample())
    feats = ["is_q2", "first_loss", "abs_first_npat_to_assets", "prev_accruals_ttm", "prev_cfo_minus_npat_to_assets",
             "prev_cfo_assets_ttm", "prev_roa_ttm", "prev_debt_to_assets_q", "prev_rev_growth_q_yoy", "log_assets"]
    print("filings:", len(d), "revised:", int(d["revised"].sum()), "with features:", int(d["prev_total_assets"].notna().sum()))
    rows = []
    for f in feats:
        x = d[[f, "revised"]].dropna()
        a, b = x.loc[x.revised, f], x.loc[~x.revised, f]
        if f in ("is_q2", "first_loss"):
            t = pd.crosstab(x[f] > 0.5, x.revised).reindex(index=[False, True], columns=[False, True], fill_value=0)
            p = fisher_exact(t.to_numpy())[1]
            rows.append({"feature": f, "n": len(x), "revised_rate_if_0": t.loc[False, True] / max(t.loc[False].sum(), 1),
                         "revised_rate_if_1": t.loc[True, True] / max(t.loc[True].sum(), 1), "p": p})
        else:
            p = mannwhitneyu(a, b).pvalue if len(a) > 3 and len(b) > 3 else np.nan
            rows.append({"feature": f, "n": len(x), "median_revised": a.median(), "median_kept": b.median(), "p": p})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "02_pilot_revision_predictors.csv", index=False)
    d.to_csv(OUT / "02_pilot_sample_with_features.csv", index=False)
    with pd.option_context("display.width", 200):
        print(out.round(4).to_string(index=False))
    print("\nRevision rate by period:", d.groupby("period")["revised"].agg(["mean", "size"]).round(2).to_dict("index"))


if __name__ == "__main__":
    main()
