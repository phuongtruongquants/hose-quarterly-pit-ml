# Result tables

The tables in this folder are aggregate outputs of the pipeline: monthly series summarised over the 72 out-of-sample months, or counts. None of them holds firm-level data. Returns are in percent a year after tiered costs unless the column says otherwise.

Some file and column names still use the pipeline's internal labels:

| Internal label | Meaning in the README |
|---|---|
| `Arm A`, `arm_a`, `Annual-Only` | Baseline arm: market data + audited annual accounts |
| `Arm B (Conservative)`, `Arm B (Conservative Q)`, `Q` | Quarterly arm: point-in-time quarterly ratios replace annual ones, with 60/90-day availability floors |
| `Arm B (Naive)`, `B` (in `table_posthoc_rebalancing.csv`) | Unadjusted timing: raw release dates, no floors |
| `arm0`, `Market-Only` | Market-data-only reference |
| `Non-ML Scoring Rule`, `Fixed Rule` | Equal-weight fixed scoring rule |
| `HistGBDT`, `Boosted Trees` | Shallow gradient-boosted trees (depth 2–3, 10 seeds) |

Files whose names start with `table_posthoc_` hold **post-hoc** checks, run after the main results were known.
