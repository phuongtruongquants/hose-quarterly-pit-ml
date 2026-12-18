"""Draw a reproducible stratified 48-filing manual audit worksheet (2018-2025).

Stratified across:
  - 8 Years (2018-2025)
  - 3 Market-Cap Terciles (Large, Mid, Small within liquid HOSE)
  - Quarters oversampling Q2 & Q4 (where reviewed H1 / audited FY overwrites cluster):
    2 filings per (year, cap_tercile) -> 8 * 3 * 2 = 48 filings total.

Pre-populates Bloomberg EVTS dates, Bloomberg Actual EPS, and matched HOSE PDF URLs
where available from Proposal_Evaluation_Output/VN30_2015_2025_HOSE_filing_evidence_all66.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
AUDIT_DIR = ROOT / "outputs" / "audit"


def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    hose = pd.read_parquet(CLEAN_DIR / "hose_daily_market.parquet")
    bb = pd.read_parquet(CLEAN_DIR / "bloomberg_events_clean.parquet")

    master_path = CLEAN_DIR / "hose_company_master.parquet"
    sector_map: dict[str, str] = {}
    if master_path.exists():
        master = pd.read_parquet(master_path)
        master["ticker"] = master["ticker"].astype(str).str.strip().str.upper()
        nonfin_set = set(master.loc[master["is_non_financial"], "ticker"])
        sector_map = master.set_index("ticker")["sector_group"].to_dict()
        hose["ticker"] = hose["ticker"].astype(str).str.strip().str.upper()
        hose = hose[hose["ticker"].isin(nonfin_set)].copy()

    # Compute annual median market cap & liquid status per ticker-year (2018-2025)
    hose["year"] = hose["trade_date"].dt.year
    yr_meta = (
        hose[(hose["year"] >= 2018) & (hose["year"] <= 2025)]
        .groupby(["ticker", "year"], as_index=False)
        .agg(
            med_mcap=("market_cap_vnd", "median"),
            med_adtv=("matched_val_vnd", "median"),
            trading_days=("trade_date", "nunique"),
        )
    )
    yr_meta = yr_meta[(yr_meta["trading_days"] >= 120) & (yr_meta["med_adtv"] >= 1.0e9)].copy()
    yr_meta["cap_tercile"] = yr_meta.groupby("year")["med_mcap"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["Small", "Mid", "Large"])
    )

    # Quarterly Bloomberg events matched to liquid HOSE ticker-years
    bb_q = bb[
        bb["period_code"].isin(["Q1", "Q2", "Q3", "Y_PRELIM_Q4"])
        & (bb["fiscal_year"] >= 2018)
        & (bb["fiscal_year"] <= 2025)
    ].copy()
    bb_q["quarter"] = np.where(bb_q["period_code"] == "Y_PRELIM_Q4", "Q4", bb_q["period_code"])
    bb_q = bb_q.merge(
        yr_meta,
        left_on=["ticker", "fiscal_year"],
        right_on=["ticker", "year"],
        how="inner",
    )

    # Pre-link existing HOSE PDF URLs for the 66 historical VN30 tickers where available
    hose_ev_path = ROOT / "Proposal_Evaluation_Output" / "VN30_2015_2025_HOSE_filing_evidence_all66.csv"
    if hose_ev_path.exists():
        hev = pd.read_csv(hose_ev_path, encoding="utf-8-sig")
        hev = hev[
            (hev["filename_matches_ticker"] == "yes")
            & (hev["hose_report_type"] == "Quý")
            & hev["report_period_candidate"].notna()
        ].copy()
        hev["is_consol"] = hev["file_name"].fillna("").str.lower().str.contains("hop nhat|hn|consolidated").astype(int)
        hev = hev.sort_values(["ticker", "report_period_candidate", "is_consol", "hose_created_at_ict"], ascending=[True, True, False, True])
        hev_best = hev.drop_duplicates(subset=["ticker", "report_period_candidate"], keep="first")[
            ["ticker", "report_period_candidate", "hose_created_at_ict", "file_name", "file_url"]
        ].rename(columns={"report_period_candidate": "quarter_key"})
        bb_q = bb_q.merge(hev_best, on=["ticker", "quarter_key"], how="left")
    else:
        bb_q["hose_created_at_ict"] = ""
        bb_q["file_name"] = ""
        bb_q["file_url"] = ""

    rng = np.random.default_rng(42)
    selected = []

    # Oversample Q2 & Q4: for each (year, cap_tercile), pick 1 from {Q2, Q4} and 1 from {Q1, Q3, Q2, Q4}
    # weighting Q2/Q4 so ~65-75% of the 48 filings are Q2/Q4 (where H1 review / FY audit restatements occur)
    for yr in range(2018, 2026):
        for tercile in ["Large", "Mid", "Small"]:
            pool = bb_q[(bb_q["fiscal_year"] == yr) & (bb_q["cap_tercile"] == tercile)].copy()
            if pool.empty:
                continue
            pool_q24 = pool[pool["quarter"].isin(["Q2", "Q4"])]
            pool_q13 = pool[pool["quarter"].isin(["Q1", "Q3"])]

            # Slot 1: always Q2 or Q4
            if not pool_q24.empty:
                pick1_idx = rng.choice(pool_q24.index.values)
                selected.append(pool.loc[pick1_idx])
                used_ticker = pool.loc[pick1_idx, "ticker"]
            else:
                used_ticker = None

            # Slot 2: alternate Q2/Q4 (even years) vs Q1/Q3 (odd years) for 75% Q2/Q4, 25% Q1/Q3 balance
            sub2 = pool_q24 if (yr % 2 == 0 and not pool_q24.empty) else pool_q13
            sub2 = sub2[sub2["ticker"] != used_ticker]
            if sub2.empty:
                sub2 = pool[pool["ticker"] != used_ticker]
            if not sub2.empty:
                pick2_idx = rng.choice(sub2.index.values)
                selected.append(pool.loc[pick2_idx])

    audit_df = pd.DataFrame(selected).reset_index(drop=True)
    audit_df.insert(0, "audit_id", [f"AUD_{i:02d}" for i in range(1, len(audit_df) + 1)])
    audit_df["sector_group"] = audit_df["ticker"].map(sector_map).fillna("")

    out_cols = [
        "audit_id",
        "fiscal_year",
        "quarter",
        "quarter_key",
        "cap_tercile",
        "ticker",
        "company_name_bb",
        "sector_group",
        "med_mcap",
        "event_date",
        "event_time",
        "actual_eps",
        "hose_created_at_ict",
        "file_name",
        "file_url",
    ]
    audit_df = audit_df[out_cols].rename(
        columns={
            "event_date": "bloomberg_event_date",
            "event_time": "bloomberg_event_time",
            "actual_eps": "bloomberg_actual_eps",
            "hose_created_at_ict": "hose_pdf_created_at_ict",
            "file_name": "hose_pdf_filename",
            "file_url": "hose_pdf_url",
        }
    )

    # Empty manual verification columns for the 1-evening audit
    for col in [
        "vendor_public_date",
        "vendor_net_revenue_vnd",
        "vendor_npat_vnd",
        "official_pdf_signed_date",
        "official_pdf_public_date",
        "official_pdf_scope",
        "official_pdf_net_revenue_vnd",
        "official_pdf_npat_vnd",
        "rev_discrepancy_pct",
        "npat_discrepancy_pct",
        "date_gap_days",
        "confirmed_amendment_found",
        "audit_notes",
    ]:
        audit_df[col] = ""

    out_path = AUDIT_DIR / "stratified_filing_audit_sheet.csv"
    audit_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    q_dist = audit_df["quarter"].value_counts().to_dict()
    n_urls = int(audit_df["hose_pdf_url"].notna().sum())
    print(f"[Audit Sampler] Generated {len(audit_df)} stratified filings -> {out_path.name} (quarters={q_dist}, pre-linked HOSE URLs={n_urls})")


if __name__ == "__main__":
    main()
