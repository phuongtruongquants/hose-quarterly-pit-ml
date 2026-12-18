"""Merge Vietcap IQ vendor audit outputs (Part A & Part B, 48 stratified HOSE non-financial
filings) into outputs/audit/stratified_filing_audit_sheet.csv and generate timestamp
overwrite diagnostics (outputs/tables/table_audit_vendor_timestamp_summary.csv).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = ROOT / "outputs" / "audit"
TABLE_DIR = ROOT / "outputs" / "tables"


def _summarize_group(df: pd.DataFrame, panel: str, group_label: str) -> dict:
    gaps = df["date_gap_days"].dropna()
    n = len(gaps)
    n_within_3 = int((gaps.abs() <= 3).sum())
    n_gt_20 = int((gaps > 20).sum())
    n_lt_neg7 = int((gaps < -7).sum())
    return {
        "panel": panel,
        "group": group_label,
        "n": n,
        "median_gap_days": float(gaps.median()) if n else None,
        "min_gap_days": int(gaps.min()) if n else None,
        "max_gap_days": int(gaps.max()) if n else None,
        "n_within_3d": n_within_3,
        "pct_within_3d": round(100.0 * n_within_3 / n, 1) if n else None,
        "n_gt_20d": n_gt_20,
        "pct_gt_20d": round(100.0 * n_gt_20 / n, 1) if n else None,
        "n_lt_neg7d": n_lt_neg7,
    }


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    sheet_path = AUDIT_DIR / "stratified_filing_audit_sheet.csv"
    sheet = pd.read_csv(sheet_path)
    part_a = pd.read_csv(AUDIT_DIR / "audit_vendor_partA.csv")
    part_b = pd.read_csv(AUDIT_DIR / "audit_vendor_partB.csv")

    assert part_a.shape == (24, 9), f"Part A unexpected shape: {part_a.shape}"
    assert part_b.shape == (24, 9), f"Part B unexpected shape: {part_b.shape}"

    vendor = pd.concat([part_a, part_b], ignore_index=True)
    expected_ids = [f"AUD_{i:02d}" for i in range(1, 49)]
    assert len(vendor) == 48, f"Expected 48 vendor rows, got {len(vendor)}"
    assert vendor["audit_id"].duplicated().sum() == 0, "Duplicate audit_id in vendor data"
    assert vendor["audit_id"].tolist() == expected_ids, "audit_id order/coverage mismatch"

    for col in [
        "vendor_public_date",
        "vendor_net_revenue_vnd",
        "vendor_npat_vnd",
        "vendor_parent_npat_vnd",
    ]:
        assert vendor[col].isna().sum() == 0, f"Missing values in {col}"

    # Validate 100% ticker and quarter match against audit sheet
    check = sheet[["audit_id", "ticker", "quarter_key"]].merge(
        vendor[["audit_id", "ticker", "target_quarter"]],
        on="audit_id",
        how="inner",
        suffixes=("_sheet", "_vendor"),
    )
    assert len(check) == 48, f"Join mismatch: got {len(check)} rows"
    assert (check["ticker_sheet"] == check["ticker_vendor"]).all(), "Ticker mismatch!"
    assert (check["quarter_key"] == check["target_quarter"]).all(), "Quarter mismatch!"

    # Merge vendor fields cleanly without overwriting manual PDF verification columns
    v_idx = vendor.set_index("audit_id")
    sheet["vietcap_year"] = sheet["audit_id"].map(v_idx["vietcap_year"]).astype(int)
    sheet["vietcap_quarter"] = sheet["audit_id"].map(v_idx["vietcap_quarter"]).astype(int)
    sheet["vendor_public_date"] = sheet["audit_id"].map(v_idx["vendor_public_date"]).astype(str)
    sheet["vendor_net_revenue_vnd"] = sheet["audit_id"].map(v_idx["vendor_net_revenue_vnd"])
    sheet["vendor_npat_vnd"] = sheet["audit_id"].map(v_idx["vendor_npat_vnd"])
    sheet["vendor_parent_npat_vnd"] = sheet["audit_id"].map(v_idx["vendor_parent_npat_vnd"])

    bb_dt = pd.to_datetime(sheet["bloomberg_event_date"])
    v_dt = pd.to_datetime(sheet["vendor_public_date"])
    sheet["date_gap_days"] = (v_dt - bb_dt).dt.days.astype(int)
    sheet["probable_vendor_overwrite_flag"] = sheet["date_gap_days"] > 20

    # Place new columns cleanly alongside existing vendor/gap columns, preserving manual columns
    preferred_order = [
        "audit_id",
        "fiscal_year",
        "quarter",
        "quarter_key",
        "cap_tercile",
        "ticker",
        "company_name_bb",
        "sector_group",
        "med_mcap",
        "bloomberg_event_date",
        "bloomberg_event_time",
        "bloomberg_actual_eps",
        "hose_pdf_created_at_ict",
        "hose_pdf_filename",
        "hose_pdf_url",
        "vietcap_year",
        "vietcap_quarter",
        "vendor_public_date",
        "vendor_net_revenue_vnd",
        "vendor_npat_vnd",
        "vendor_parent_npat_vnd",
        "date_gap_days",
        "probable_vendor_overwrite_flag",
        "official_pdf_signed_date",
        "official_pdf_public_date",
        "official_pdf_scope",
        "official_pdf_net_revenue_vnd",
        "official_pdf_npat_vnd",
        "rev_discrepancy_pct",
        "npat_discrepancy_pct",
        "confirmed_amendment_found",
        "audit_notes",
    ]
    extra_cols = [c for c in sheet.columns if c not in preferred_order]
    sheet = sheet[[c for c in preferred_order if c in sheet.columns] + extra_cols]
    sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")

    # Build summary statistics table
    summary_rows = []
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        sub = sheet[sheet["quarter"] == q]
        summary_rows.append(_summarize_group(sub, "by_quarter", q))
    summary_rows.append(_summarize_group(sheet, "by_quarter", "ALL"))
    for terc in ["Large", "Mid", "Small"]:
        sub = sheet[sheet["cap_tercile"] == terc]
        summary_rows.append(_summarize_group(sub, "by_cap_tercile", terc))

    summary_df = pd.DataFrame(summary_rows)
    summary_path = TABLE_DIR / "table_audit_vendor_timestamp_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("=== 48-FILING VENDOR AUDIT TIMESTAMP SUMMARY ===")
    print(summary_df.to_string(index=False))

    print("\n=== ALL ROWS WITH probable_vendor_overwrite_flag (date_gap_days > 20) ===")
    over = sheet[sheet["probable_vendor_overwrite_flag"]][
        [
            "audit_id",
            "ticker",
            "quarter_key",
            "cap_tercile",
            "bloomberg_event_date",
            "vendor_public_date",
            "date_gap_days",
            "hose_pdf_filename",
        ]
    ]
    print(f"Total flagged (>20d): {len(over)} / {len(sheet)}")
    print(over.to_string(index=False))

    print("\n=== ALL 10 PRE-LINKED HOSE PDF ROWS ===")
    linked = sheet[sheet["hose_pdf_url"].notna() & (sheet["hose_pdf_url"].astype(str).str.strip() != "")][
        [
            "audit_id",
            "ticker",
            "quarter_key",
            "bloomberg_event_date",
            "vendor_public_date",
            "date_gap_days",
            "probable_vendor_overwrite_flag",
            "hose_pdf_filename",
        ]
    ]
    print(linked.to_string(index=False))


if __name__ == "__main__":
    main()
