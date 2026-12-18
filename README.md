# Point-in-time quarterly statements and ML stock selection on HOSE

Code for a study of whether point-in-time (PIT) quarterly financial statements improve monthly stock selection on the Ho Chi Minh Stock Exchange (HOSE), beyond market data and audited annual accounts.
- Universe: non-financial HOSE firms, 2016–2025.
- Out-of-sample period: 2020–2025 (72 months).
- Includes a follow-up study of year-end audit adjustments.

**Data are not included.** Market and financial-statement data come from a licensed commercial vendor and cannot be redistributed. The scripts expect them under `data/` (see `.gitignore`).

## Layout

| Path | Content |
|---|---|
| `src/01_`–`08_` | Pipeline: ingest market data and announcement dates, schema contract and anti-look-ahead joiner, audit sample, Baseline (annual) and Quarterly arms, walk-forward models (fixed scoring rule, Elastic Net logistic, shallow boosted trees), portfolios with tiered costs, VN four-factor attribution, risk tests |
| `src/10_`–`10e_`, `16_`, `19_`, `20_` | Archival PDF audit integration and **post-hoc** checks, each labelled as such |
| `src/12_`, `18_`, `panel_inference_estimators.py` | Cross-sectional inference (Fama–MacBeth, two-way clustered panels) and the tests named in the ethics form |
| `src/13_` | Data-pipeline overhead cost build-up |
| `src/tests/` | Unit tests (`python3 -m unittest discover -s src/tests -v`); they need the private data |
| `plans/261218-audit-reliability/` | Follow-up study: where the information slope sits, a pilot on revised filings, and year-end audit adjustments built from the vendor's vintage gap. The pre-registration draft and the analysis plan were hashed in `LOCK.txt` before the tests ran |

Figure and manuscript scripts are not included.

## Run order

The numeric prefixes are a dependency order: `01` → `08`, then `10`, then the post-hoc scripts.

## Note on `plans/261218-audit-reliability/05_results.csv`

`auc_prior_only` (0.466) used a mis-specified tie-break. The correct value is 0.603; see `06_results_note.md`.

## Python

Python 3.10+; see `requirements.txt`.
