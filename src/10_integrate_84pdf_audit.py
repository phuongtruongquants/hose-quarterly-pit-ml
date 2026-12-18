"""Integrate the 84-row Ground-Truth Official PDF Audit (48 FIRST_RELEASE + 36 REVIEWED_AUDITED)
into stratified_filing_audit_sheet.csv, compute forensic discrepancy summaries, and export clean
reconciliation datasets without modifying immutable raw files or Stage 2 v2.1 ML outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = ROOT / "outputs" / "audit"
TABLE_DIR = ROOT / "outputs" / "tables"

SHEET_PATH = AUDIT_DIR / "stratified_filing_audit_sheet.csv"
FIINX_PATH = AUDIT_DIR / "audit_fiinx_48.csv"
PDF_PATH = AUDIT_DIR / "audit_vietcap_pdf_48.csv"


def main() -> None:
    sheet = pd.read_csv(SHEET_PATH)
    fiinx = pd.read_csv(FIINX_PATH)
    pdf = pd.read_csv(PDF_PATH)

    assert len(sheet) == 48, f"Expected 48 rows in audit sheet, found {len(sheet)}"
    assert len(fiinx) == 48, f"Expected 48 rows in audit_fiinx_48.csv, found {len(fiinx)}"
    assert len(pdf) == 84, f"Expected 84 rows in audit_vietcap_pdf_48.csv, found {len(pdf)}"
    assert pdf["audit_id"].nunique() == 48, "Expected 48 unique audit_ids in PDF audit"
    assert not pdf["notes"].astype(str).str.contains("NOT_FOUND", case=False, na=False).any(), "Unexpected NOT_FOUND row"

    num_cols = [
        "q_net_revenue_vnd",
        "q_npat_vnd",
        "q_parent_npat_vnd",
        "cum_net_revenue_vnd",
        "cum_npat_vnd",
    ]
    for c in num_cols:
        pdf[c] = pd.to_numeric(pdf[c], errors="coerce")

    fr = pdf[pdf["version_type"] == "FIRST_RELEASE"].copy()
    ra = pdf[pdf["version_type"] == "REVIEWED_AUDITED"].copy()
    assert len(fr) == 48, f"Expected 48 FIRST_RELEASE rows, found {len(fr)}"
    assert len(ra) == 36, f"Expected 36 REVIEWED_AUDITED rows, found {len(ra)}"
    assert fr["q_net_revenue_vnd"].notna().all(), "Missing FIRST_RELEASE revenue!"
    assert fr["q_npat_vnd"].notna().all(), "Missing FIRST_RELEASE NPAT!"

    fr_idx = fr.set_index("audit_id")
    ra_idx = ra.set_index("audit_id")
    fx_idx = fiinx.set_index("audit_id")

    # Preserve existing Bloomberg, Vietcap, and audit_notes; populate ONLY official_pdf_* & discrepancy fields
    sheet["official_pdf_signed_date"] = sheet["audit_id"].map(fr_idx["doc_signed_date"])
    sheet["official_pdf_public_date"] = sheet["audit_id"].map(fr_idx["doc_public_date"])
    sheet["official_pdf_scope"] = sheet["audit_id"].map(fr_idx["scope"])
    sheet["official_pdf_net_revenue_vnd"] = sheet["audit_id"].map(fr_idx["q_net_revenue_vnd"]).round().astype("Int64")
    sheet["official_pdf_npat_vnd"] = sheet["audit_id"].map(fr_idx["q_npat_vnd"]).round().astype("Int64")

    v_rev = pd.to_numeric(sheet["vendor_net_revenue_vnd"], errors="coerce")
    v_npat = pd.to_numeric(sheet["vendor_npat_vnd"], errors="coerce")
    p_rev = pd.to_numeric(sheet["official_pdf_net_revenue_vnd"], errors="coerce")
    p_npat = pd.to_numeric(sheet["official_pdf_npat_vnd"], errors="coerce")

    rev_pct = (100.0 * (v_rev - p_rev) / p_rev.abs().replace(0, np.nan)).round(4)
    npat_pct = (100.0 * (v_npat - p_npat) / p_npat.abs().replace(0, np.nan)).round(4)

    sheet["rev_discrepancy_pct"] = rev_pct
    sheet["npat_discrepancy_pct"] = npat_pct
    sheet["confirmed_amendment_found"] = (npat_pct.abs() > 0.1) | (rev_pct.abs() > 0.1)

    sheet.to_csv(SHEET_PATH, index=False, encoding="utf-8-sig")

    # Build full 5-way reconciliation table for Figure 4.1 & Appendix provenance
    rec = sheet.copy()
    rec["fiinx_audit_status"] = rec["audit_id"].map(fx_idx["fiinx_audit_status"])
    rec["fiinx_scope"] = rec["audit_id"].map(fx_idx["fiinx_scope"])
    rec["fiinx_net_revenue_vnd"] = pd.to_numeric(rec["audit_id"].map(fx_idx["fiinx_net_revenue_vnd"]), errors="coerce")
    rec["fiinx_npat_vnd"] = pd.to_numeric(rec["audit_id"].map(fx_idx["fiinx_npat_vnd"]), errors="coerce")
    rec["fiinx_parent_npat_vnd"] = pd.to_numeric(rec["audit_id"].map(fx_idx["fiinx_parent_npat_vnd"]), errors="coerce")
    rec["fr_doc_url"] = rec["audit_id"].map(fr_idx["doc_url"])
    rec["fr_audit_label"] = rec["audit_id"].map(fr_idx["audit_label_in_pdf"])
    rec["fr_cum_net_revenue_vnd"] = rec["audit_id"].map(fr_idx["cum_net_revenue_vnd"])
    rec["fr_cum_npat_vnd"] = rec["audit_id"].map(fr_idx["cum_npat_vnd"])
    rec["ra_doc_signed_date"] = rec["audit_id"].map(ra_idx["doc_signed_date"])
    rec["ra_doc_public_date"] = rec["audit_id"].map(ra_idx["doc_public_date"])
    rec["ra_doc_url"] = rec["audit_id"].map(ra_idx["doc_url"])
    rec["ra_audit_label"] = rec["audit_id"].map(ra_idx["audit_label_in_pdf"])
    rec["ra_cum_net_revenue_vnd"] = rec["audit_id"].map(ra_idx["cum_net_revenue_vnd"])
    rec["ra_cum_npat_vnd"] = rec["audit_id"].map(ra_idx["cum_npat_vnd"])

    rec["rev_diff_vnd"] = v_rev - p_rev
    rec["npat_diff_vnd"] = v_npat - p_npat
    rec["ra_cum_npat_diff_vnd"] = rec["ra_cum_npat_vnd"] - rec["fr_cum_npat_vnd"]
    rec["exact_cum_plug_match"] = (rec["npat_diff_vnd"] - rec["ra_cum_npat_diff_vnd"]).abs() < 1e4
    rec["bb_minus_signed_days"] = (
        pd.to_datetime(rec["bloomberg_event_date"], errors="coerce")
        - pd.to_datetime(rec["official_pdf_signed_date"], errors="coerce")
    ).dt.days
    rec["vc_fx_exact_match"] = (
        (v_rev - rec["fiinx_net_revenue_vnd"]).abs() < 1e3
    ) & ((v_npat - rec["fiinx_npat_vnd"]).abs() < 1e3)

    rec_path = AUDIT_DIR / "audit_84pdf_reconciliation.csv"
    rec.to_csv(rec_path, index=False, encoding="utf-8-sig")

    # Verify core forensic findings against Stage 2 expectations before saving summary
    aud_mask = rec["fiinx_audit_status"] == "Đã kiểm toán"
    unaud_mask = rec["fiinx_audit_status"] == "Chưa kiểm toán"
    assert int(aud_mask.sum()) == 23 and int(unaud_mask.sum()) == 25
    aud_npat_rev = int((rec.loc[aud_mask, "npat_discrepancy_pct"].abs() > 0.1).sum())
    unaud_npat_rev = int((rec.loc[unaud_mask, "npat_discrepancy_pct"].abs() > 0.1).sum())
    assert aud_npat_rev == 17, f"Expected 17/23 audited NPAT revisions, got {aud_npat_rev}"
    assert unaud_npat_rev == 0, f"Expected 0/25 unaudited NPAT revisions, got {unaud_npat_rev}"

    # Compute summary table across 7 strata
    groups = [
        ("ALL_48", pd.Series(True, index=rec.index)),
        ("FIINX_AUDITED_REVIEWED", aud_mask),
        ("FIINX_UNAUDITED", unaud_mask),
        ("DATE_OVERWRITTEN_GT20D", rec["probable_vendor_overwrite_flag"].fillna(False).astype(bool)),
        ("Q2_SEMIANNUAL", rec["quarter"] == "Q2"),
        ("Q4_YEAREND", rec["quarter"] == "Q4"),
        ("Q1_Q3_INTERIM", rec["quarter"].isin(["Q1", "Q3"])),
    ]
    sum_rows = []
    for g_name, mask in groups:
        sub = rec[mask]
        n = int(len(sub))
        abs_npat = sub["npat_discrepancy_pct"].abs()
        abs_rev = sub["rev_discrepancy_pct"].abs()
        n_npat_01 = int((abs_npat > 0.1).sum())
        n_npat_5 = int((abs_npat >= 5.0).sum())
        n_npat_10 = int((abs_npat >= 10.0).sum())
        n_rev_01 = int((abs_rev > 0.1).sum())
        bb_lags = sub["bb_minus_signed_days"].dropna()
        bb_ge_0_pct = round(100.0 * float((bb_lags >= 0).mean()), 2) if len(bb_lags) else np.nan
        med_bb_lag = round(float(bb_lags.median()), 2) if len(bb_lags) else np.nan
        sum_rows.append(
            {
                "group": g_name,
                "n_filings": n,
                "n_npat_revised_gt01pct": n_npat_01,
                "pct_npat_revised": round(100.0 * n_npat_01 / n, 2),
                "n_npat_ge5pct": n_npat_5,
                "pct_npat_ge5pct": round(100.0 * n_npat_5 / n, 2),
                "n_npat_ge10pct": n_npat_10,
                "pct_npat_ge10pct": round(100.0 * n_npat_10 / n, 2),
                "median_abs_npat_pct": round(float(abs_npat.median()), 2),
                "mean_abs_npat_pct": round(float(abs_npat.mean()), 2),
                "n_rev_revised_gt01pct": n_rev_01,
                "median_abs_rev_pct": round(float(abs_rev.median()), 2),
                "bb_ge_signed_pct": bb_ge_0_pct,
                "median_bb_minus_signed_days": med_bb_lag,
            }
        )

    sum_df = pd.DataFrame(sum_rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = TABLE_DIR / "table_audit_84pdf_summary.csv"
    sum_df.to_csv(sum_path, index=False, encoding="utf-8-sig")

    print("[84-PDF Audit] Updated stratified_filing_audit_sheet.csv (48/48 official PDF entries).")
    print(f"[84-PDF Audit] Saved {rec_path.name} and {sum_path.name}.")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
