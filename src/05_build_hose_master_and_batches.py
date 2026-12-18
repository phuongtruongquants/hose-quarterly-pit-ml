"""Build merged HOSE Company Master (ICB), reconcile against hose_daily_market.parquet,
and export Stage 2 non-financial ticker batches (FiinProX + Gemini formats).
"""

from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FIN_DIR = ROOT / "data" / "raw_financials"
CLEAN_DIR = ROOT / "data" / "clean"
DIAG_DIR = ROOT / "data" / "diagnostics"

EXPECTED_COLS = [
    "ticker",
    "company_name",
    "exchange",
    "icb_l1",
    "icb_l2",
    "icb_l3",
    "icb_l4",
    "market_cap",
    "adtv_value",
    "source_vendor",
]

EXCLUDED_FIN_L2 = {"Ngân hàng", "Bảo hiểm", "Dịch vụ tài chính"}


def load_fiin_company_lookup() -> dict[str, dict[str, str]]:
    """Read-only lookup from Fiin_Data1.xlsx (if present) for unmatched ticker names/status."""
    candidates = [
        ROOT / "data" / "raw_auxiliary" / "Fiin_Data1.xlsx",
        Path.home() / "Downloads" / "Fiin_Data1.xlsx",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return {}
    lookup: dict[str, dict[str, str]] = {}
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if "stx_cpf_CompanyInformation" in wb.sheetnames:
        ws = wb["stx_cpf_CompanyInformation"]
        header = None
        for r in ws.iter_rows(values_only=True):
            if header is None:
                header = [str(x).strip() if x is not None else "" for x in r]
                continue
            row = dict(zip(header, r))
            t = str(row.get("Ticker") or "").strip().upper()
            if not t or t == "NULL":
                continue
            lookup[t] = {
                "fiin_name": str(row.get("OrganName") or "").strip(),
                "fiin_status": str(row.get("EnterpriseStatusCode") or "").strip(),
                "fiin_vsic": str(row.get("VsicCode") or "").strip(),
            }
    wb.close()
    return lookup


def is_likely_etf_or_fund(ticker: str, name: str) -> bool:
    t = ticker.upper()
    n = (name or "").lower()
    if t.startswith("E1VF") or t.startswith("FUE") or t.startswith("FUCV"):
        return True
    if any(k in n for k in ("quỹ đầu tư", "etf", "chứng chỉ quỹ", "fund")):
        return True
    return False


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    p1 = pd.read_csv(RAW_FIN_DIR / "01_hose_company_master_part1.csv")
    p2 = pd.read_csv(RAW_FIN_DIR / "01_hose_company_master_part2.csv")

    for name, df in [("part1", p1), ("part2", p2)]:
        assert list(df.columns) == EXPECTED_COLS, f"{name} columns mismatch: {list(df.columns)}"
        assert df["ticker"].isna().sum() == 0, f"{name} has null tickers"

    assert len(p1) == 232, f"Expected 232 rows in part1, got {len(p1)}"
    assert len(p2) == 181, f"Expected 181 rows in part2, got {len(p2)}"

    master = pd.concat([p1, p2], ignore_index=True)
    master["ticker"] = master["ticker"].astype(str).str.strip().str.upper()
    master["icb_l1"] = master["icb_l1"].fillna("").astype(str).str.strip()
    master["icb_l2"] = master["icb_l2"].fillna("").astype(str).str.strip()
    master["icb_l3"] = master["icb_l3"].fillna("").astype(str).str.strip()
    master["icb_l4"] = master["icb_l4"].fillna("").astype(str).str.strip()

    dups = master[master["ticker"].duplicated(keep=False)]
    assert len(dups) == 0, f"Duplicate tickers across part1 & part2: {dups['ticker'].tolist()}"
    assert len(master) == 413, f"Expected 413 merged rows, got {len(master)}"

    master["is_financial_excluded"] = (master["icb_l1"] == "Tài chính") & (
        master["icb_l2"].isin(EXCLUDED_FIN_L2)
    )
    master["is_non_financial"] = ~master["is_financial_excluded"]
    master["sector_group"] = np.where(master["icb_l2"] != "", master["icb_l2"], master["icb_l1"])

    assert int(master["is_financial_excluded"].sum()) == 49, (
        f"Expected 49 excluded financials, got {int(master['is_financial_excluded'].sum())}"
    )
    assert int(master["is_non_financial"].sum()) == 364, (
        f"Expected 364 non-financials, got {int(master['is_non_financial'].sum())}"
    )

    # Reconcile against hose_daily_market.parquet & bloomberg_events_clean.parquet
    mkt = pd.read_parquet(
        CLEAN_DIR / "hose_daily_market.parquet",
        columns=["ticker", "trade_date", "matched_val_vnd", "market_cap_vnd"],
    )
    mkt["ticker"] = mkt["ticker"].astype(str).str.strip().str.upper()
    mkt_agg = (
        mkt.groupby("ticker", as_index=False)
        .agg(
            mkt_rows=("trade_date", "count"),
            first_trade_date=("trade_date", "min"),
            last_trade_date=("trade_date", "max"),
            med_adtv_vnd=("matched_val_vnd", "median"),
            med_mcap_vnd=("market_cap_vnd", "median"),
        )
    )

    bb = pd.read_parquet(
        CLEAN_DIR / "bloomberg_events_clean.parquet",
        columns=["ticker", "company_name_bb"],
    )
    bb["ticker"] = bb["ticker"].astype(str).str.strip().str.upper()
    bb_names = (
        bb.dropna(subset=["company_name_bb"])
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")["company_name_bb"]
        .to_dict()
    )

    fiin_lookup = load_fiin_company_lookup()

    mkt_tickers = set(mkt_agg["ticker"])
    master["in_hose_market_parquet"] = master["ticker"].isin(mkt_tickers)
    master = master.sort_values(["is_financial_excluded", "sector_group", "ticker"]).reset_index(drop=True)

    master.to_parquet(CLEAN_DIR / "hose_company_master.parquet", index=False)
    master.to_csv(RAW_FIN_DIR / "01_hose_company_master_merged.csv", index=False, encoding="utf-8-sig")

    # Build full reconciliation table across union of mkt_agg (430) and master (413)
    recon = pd.merge(
        mkt_agg,
        master[
            [
                "ticker",
                "company_name",
                "icb_l1",
                "icb_l2",
                "sector_group",
                "is_financial_excluded",
                "is_non_financial",
                "market_cap",
                "adtv_value",
            ]
        ],
        on="ticker",
        how="outer",
    )

    recon["bb_company_name"] = recon["ticker"].map(bb_names).fillna("")
    recon["fiin_company_name"] = recon["ticker"].map(lambda t: fiin_lookup.get(t, {}).get("fiin_name", ""))
    recon["fiin_status"] = recon["ticker"].map(lambda t: fiin_lookup.get(t, {}).get("fiin_status", ""))

    def classify_recon(r: pd.Series) -> str:
        in_mkt = pd.notna(r["mkt_rows"])
        in_mst = pd.notna(r["is_financial_excluded"])
        if in_mkt and in_mst:
            return "ACTIVE_FIN_EXCLUDED" if bool(r["is_financial_excluded"]) else "ACTIVE_NONFIN_IN_MARKET"
        if in_mst and not in_mkt:
            return "NEWLY_LISTED_POST_20261016"
        # in_mkt and not in_mst
        best_name = r["fiin_company_name"] or r["bb_company_name"]
        if is_likely_etf_or_fund(str(r["ticker"]), str(best_name)):
            return "IN_MARKET_NOT_IN_MASTER_ETF_OR_FUND"
        return "IN_MARKET_NOT_IN_MASTER_OTHER"

    recon["recon_status"] = recon.apply(classify_recon, axis=1)
    recon = recon.sort_values(["recon_status", "ticker"]).reset_index(drop=True)
    recon.to_csv(DIAG_DIR / "hose_universe_reconciliation.csv", index=False, encoding="utf-8-sig")

    # Export Stage 2 ticker extraction batches
    nonfin_in_mkt = sorted(
        recon.loc[recon["recon_status"] == "ACTIVE_NONFIN_IN_MARKET", "ticker"].tolist()
    )
    unmatched_other = recon[recon["recon_status"] == "IN_MARKET_NOT_IN_MASTER_OTHER"].copy()
    unmatched_etf = recon[recon["recon_status"] == "IN_MARKET_NOT_IN_MASTER_ETF_OR_FUND"].copy()
    newly_listed = recon[recon["recon_status"] == "NEWLY_LISTED_POST_20261016"].copy()

    lines: list[str] = []
    lines.append("# STAGE 2 HOSE NON-FINANCIAL TICKER BATCHES FOR BCTC EXTRACTION")
    lines.append(f"# Active Non-Financial HOSE tickers present in hose_daily_market.parquet: {len(nonfin_in_mkt)}")
    lines.append("# Excluded: 49 Active Financials (22 Banks, 5 Insurance, 22 Financial Services) + ETFs/Funds")
    lines.append("# Kept: All 58 Real Estate (ICB L2 Bất động sản) + 8 non-financial ICB L1 sectors")
    lines.append("")

    # 4 FiinProX Data Explorer batches (~90 tickers/batch)
    n_fiin_batches = 4
    fiin_chunk = math.ceil(len(nonfin_in_mkt) / n_fiin_batches)
    lines.append("=" * 80)
    lines.append(f"SECTION A: FIINPROX DATA EXPLORER ({n_fiin_batches} BATCHES, ~{fiin_chunk} TICKERS/BATCH)")
    lines.append("=" * 80)
    for i in range(n_fiin_batches):
        chunk = nonfin_in_mkt[i * fiin_chunk : (i + 1) * fiin_chunk]
        if not chunk:
            continue
        lines.append(f"\n--- FiinProX Batch {i + 1} ({len(chunk)} tickers) ---")
        lines.append(", ".join(chunk))

    # Small Gemini batches (6 tickers/batch)
    gem_chunk = 6
    n_gem = math.ceil(len(nonfin_in_mkt) / gem_chunk)
    lines.append("\n" + "=" * 80)
    lines.append(f"SECTION B: GEMINI WEB MCP ({n_gem} BATCHES, {gem_chunk} TICKERS/BATCH)")
    lines.append("=" * 80)
    for i in range(n_gem):
        chunk = nonfin_in_mkt[i * gem_chunk : (i + 1) * gem_chunk]
        lines.append(f"Gemini Batch {i + 1:02d} ({len(chunk)}): " + ", ".join(chunk))

    # Unmatched tickers transparency section
    lines.append("\n" + "=" * 80)
    lines.append(f"SECTION C: IN hose_daily_market.parquet BUT NOT IN VIETCAP MASTER ({len(unmatched_etf) + len(unmatched_other)})")
    lines.append("=" * 80)
    lines.append(f"\n[C1] Likely ETF / Closed-End Funds ({len(unmatched_etf)} — exclude from stock universe):")
    for _, r in unmatched_etf.iterrows():
        nm = r["fiin_company_name"] or r["bb_company_name"] or "(no name)"
        lines.append(
            f"  - {r['ticker']}: {nm} | rows={int(r['mkt_rows'])}, last={pd.Timestamp(r['last_trade_date']).strftime('%Y-%m-%d')}"
        )

    lines.append(f"\n[C2] Other Unmatched Tickers in P/HOSE ({len(unmatched_other)} — inspect for delisting/transfer/financial):")
    for _, r in unmatched_other.iterrows():
        nm = r["fiin_company_name"] or r["bb_company_name"] or "(no name)"
        lines.append(
            f"  - {r['ticker']}: {nm} | status={r['fiin_status'] or 'N/A'} | rows={int(r['mkt_rows'])}, last={pd.Timestamp(r['last_trade_date']).strftime('%Y-%m-%d')}"
        )

    lines.append(f"\n[C3] In Vietcap Master (2026-12-11) but NOT in P/HOSE (cut 2026-10-16) ({len(newly_listed)}):")
    for _, r in newly_listed.iterrows():
        lines.append(
            f"  - {r['ticker']}: {r['company_name']} | sector={r['sector_group']} | fin_excl={bool(r['is_financial_excluded'])}"
        )

    (DIAG_DIR / "hose_nonfin_extraction_batches.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Print clear summary diagnostics
    print("=== HOSE COMPANY MASTER & UNIVERSE RECONCILIATION ===")
    print(f"Merged Vietcap Active HOSE Master: {len(master)} tickers")
    print(f"  - Non-Financial (Kept): {int(master['is_non_financial'].sum())} (incl. {int((master['sector_group'] == 'Bất động sản').sum())} Bất động sản)")
    print(f"  - Financial (Excluded): {int(master['is_financial_excluded'].sum())} (Ngân hàng/Bảo hiểm/Dịch vụ tài chính)")
    print("\nSector breakdown (Master):")
    print(master.groupby(["is_financial_excluded", "sector_group"])["ticker"].count().to_string())

    print("\nReconciliation with hose_daily_market.parquet (430 tickers):")
    print(recon["recon_status"].value_counts().to_string())

    print(f"\n--- Unmatched ETF/Fund ({len(unmatched_etf)}) ---")
    for _, r in unmatched_etf.iterrows():
        nm = r["fiin_company_name"] or r["bb_company_name"] or "(no name)"
        print(f"  {r['ticker']:10s} | {nm} | last={pd.Timestamp(r['last_trade_date']).strftime('%Y-%m-%d')} | rows={int(r['mkt_rows'])}")

    print(f"\n--- Unmatched OTHER ({len(unmatched_other)}) ---")
    for _, r in unmatched_other.iterrows():
        nm = r["fiin_company_name"] or r["bb_company_name"] or "(no name)"
        print(f"  {r['ticker']:10s} | {nm} | fiin_status={r['fiin_status']} | last={pd.Timestamp(r['last_trade_date']).strftime('%Y-%m-%d')} | rows={int(r['mkt_rows'])}")

    print(f"\n--- Master NOT in P/HOSE (Newly Listed Post 2026-10-16) ({len(newly_listed)}) ---")
    for _, r in newly_listed.iterrows():
        print(f"  {r['ticker']:10s} | {r['company_name']} | sector={r['sector_group']} | fin_excl={bool(r['is_financial_excluded'])}")

    # Preliminary investability breadth on ACTIVE_NONFIN_IN_MARKET
    mkt_nf = mkt[mkt["ticker"].isin(nonfin_in_mkt)].copy()
    mkt_nf["year"] = mkt_nf["trade_date"].dt.year
    yr = (
        mkt_nf[(mkt_nf["year"] >= 2016) & (mkt_nf["year"] <= 2025)]
        .groupby(["ticker", "year"], as_index=False)
        .agg(days=("trade_date", "nunique"), med_adtv=("matched_val_vnd", "median"))
    )
    elig = yr[(yr["days"] >= 120) & (yr["med_adtv"] >= 1.0e9)]
    print(f"\nUnique Active Non-Fin tickers passing (>=120d & ADTV>=1B) in at least 1 year (2016-2025): {elig['ticker'].nunique()} / {len(nonfin_in_mkt)}")
    print("Annual count of Active Non-Fin tickers passing (>=120d & ADTV>=1B):")
    print(elig.groupby("year")["ticker"].nunique().to_string())


if __name__ == "__main__":
    main()
