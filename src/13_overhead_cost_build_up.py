"""Bottom-up check of the USD 60,000-120,000 a year data overhead (Appendix E.10). Presentation input only: no empirical result uses it."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FX = 25_000            # VND per USD, the rate already used for fund sizes (USD 5M = VND 125B)
CAP = 50.6             # VND million a month: 20 x the 2.53 million base salary from 1 July 2026 (social and health insurance)


def staff(monthly_m: float, share: float = 1.0) -> float:
    """Yearly employer cost in USD: 13 months of pay + 20.5% social/health (capped) + 1% unemployment insurance (PwC, 2026)."""
    year_m = 13 * monthly_m + 12 * (0.205 * min(monthly_m, CAP) + 0.01 * monthly_m)
    return year_m * share * 1e6 / FX


rows = [  # item, lean, full
    ("Data engineer, full time", staff(41.3), staff(56.9)),          # ITviec: overall median; 3-4 years' experience
    ("Independent validation", staff(40.65, .25), staff(40.65, .5)),  # ITviec: data analyst median; quarter / half post
    ("FiinProX data interface", 100e6 / FX, 140e6 / FX),              # author's market knowledge
    ("Bloomberg terminal", 28_320, 31_980),                           # Koyfin (2026): each of two or more terminals; a single terminal
    ("Cloud and storage", 3_000, 6_000),                              # author's assumption
]
t = pd.DataFrame(rows, columns=["item", "lean_usd", "full_usd"]).round({"lean_usd": -2, "full_usd": -2})
t.loc[len(t)] = ["Total", t.lean_usd.sum(), t.full_usd.sum()]
t.to_csv(ROOT / "outputs/tables/table_overhead_cost_build_up.csv", index=False)
print(t.to_string(index=False))
