"""POST-HOC (first run 16 December 2026, after all main results were known): cut exposure around earnings releases.

Base: frozen Quarterly Arm scores, top 20% equal weight, monthly, 2020-2025, daily returns. No model is refitted.
Overlay: each holding is cut by `cut` from 5 sessions before its EXPECTED release until K sessions after the ACTUAL
release (observable), then restored. Expected lag = same firm, same quarter, previous year; else last year's market median.
Controls: (1) constant exposure with the same average; (2) the same calendar shifted by every offset 1..61 sessions.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

V1 = Path(__file__).resolve().parent.parent
OUT = V1 / "outputs" / "tables"
PRE, CAP = 5, 20

px = pd.read_parquet(V1 / "data/clean/hose_daily_market.parquet", columns=["ticker", "trade_date", "ret_adj"])
px = px[px.trade_date.between("2019-12-01", "2026-02-28")]
R = px.pivot_table(index="trade_date", columns="ticker", values="ret_adj")
days = R.index
R = R.fillna(0.0)
rf = pd.read_parquet(V1 / "data/clean/vn_rf_monthly.parquet")
rf_d = 0.0178 / 250

q = pd.read_parquet(V1 / "data/clean/hose_quarterly_financials.parquet")[["ticker", "fiscal_year", "q_num", "period_end", "bloomberg_event_date"]]
q["A"], q["period_end"] = pd.to_datetime(q.bloomberg_event_date), pd.to_datetime(q.period_end)
q = q.dropna(subset=["A"]).drop_duplicates(["ticker", "fiscal_year", "q_num"])
q["lag"] = (q.A - q.period_end).dt.days
prev = q[["ticker", "fiscal_year", "q_num", "lag"]].assign(fiscal_year=lambda d: d.fiscal_year + 1).rename(columns={"lag": "lag_prev"})
med = q.groupby(["fiscal_year", "q_num"]).lag.median().rename("med_prev").reset_index().assign(fiscal_year=lambda d: d.fiscal_year + 1)
q = q.merge(prev, how="left").merge(med, how="left")
q["E_firm"] = q.period_end + pd.to_timedelta(q.lag_prev.fillna(q.med_prev), unit="D")
q["E_med"] = q.period_end + pd.to_timedelta(q.med_prev, unit="D")
q = q.dropna(subset=["E_firm"])
for c in ("A", "E_firm", "E_med"):
    q["i" + c] = days.searchsorted(q[c].values)
q = q[(q.iA > 0) & (q.iA < len(days) - 1)]


def tier(a):
    b = a / 1e9
    return np.select([b >= 20, b >= 5, b >= 3, b >= 1], [20, 35, 50, 85], 120) / 1e4


def windows(kind, K, shift=0):
    """Boolean (day x ticker): True = reduced exposure earns that day's return."""
    M = np.zeros(R.shape, bool)
    col = {t: i for i, t in enumerate(R.columns)}
    for r in q.itertuples():
        if r.ticker not in col:
            continue
        E = r.iE_firm if kind != "median" else r.iE_med
        if kind in ("firm", "wait_release"):
            if r.iA < E - PRE:
                continue                                   # released before we acted: no trade
            a, b = E - PRE, min(r.iA + K, E + CAP)
        elif kind == "median":
            a, b = E - PRE, E + K                           # fixed calendar zone, same for every share
        elif kind == "after":
            a, b = r.iA + 1, r.iA + K                       # exit only once the report is out
        elif kind == "before":
            if r.iA < E - PRE:
                continue
            a, b = E - PRE, min(r.iA, E + CAP)              # avoid only the run-up and release
        a, b = a + shift, b + shift
        if b >= 0 and a < len(days):
            M[max(a, 0):b + 1, col[r.ticker]] = True
    return M


def holdings(score, arm="arm_b", top=0.20):
    p = pd.read_parquet(V1 / f"data/diagnostics/{arm}_oos_predictions.parquet")
    out = []
    for f, g in p.groupby("formation_date"):
        g = g.sort_values([score, "ticker"], ascending=[False, True])
        g = g.iloc[:max(5, int(len(g) * top))] if top < 1 else g
        out.append((days.searchsorted(f, side="right"), days.searchsorted(g.return_end_date.iloc[0], side="right"),
                    [R.columns.get_loc(t) for t in g.ticker], tier(g.adtv_60d_med.to_numpy()), g.ret_next_1m.mean()))
    return out


RV = R.to_numpy()


def run(H, M=None, cut=0.0):
    ret, expo, chk, prev_w = [], [], [], {}
    for a, b, cols, c, frozen in H:
        r = RV[a:b, cols]
        m = np.ones_like(r) if M is None else 1.0 - cut * M[a:b, :][:, cols]
        m0 = np.ones(len(cols)) if M is None else 1.0 - cut * M[a - 1, cols]
        dm = np.abs(np.diff(np.vstack([m0, m]), axis=0))
        sleeve = np.cumprod(1 + m * r + (1 - m) * rf_d - dm * c, axis=0)
        w0 = np.full(len(cols), 1 / len(cols))
        v = sleeve @ w0
        # month-end rebalancing cost, as in the main design (two-way weight change x one-way cost)
        tc = sum(abs(w - prev_w.get(k, 0)) * ci for k, w, ci in zip(cols, w0, c)) + sum(w * 0.005 for k, w in prev_w.items() if k not in cols) if prev_w else 0.0
        d = np.diff(np.concatenate([[1.0], v])) / np.concatenate([[1.0], v[:-1]])
        d[0] -= tc
        ret.append(d); expo.append(m.mean(axis=1)); chk.append((v[-1] - 1, frozen))
        fin = sleeve[-1] * w0
        prev_w = dict(zip(cols, fin / fin.sum()))
    return np.concatenate(ret), np.concatenate(expo), chk


def stats(d, e):
    w = np.cumprod(1 + d); peak = np.maximum.accumulate(np.concatenate([[1], w]))[1:]
    ann, vol = d.mean() * 250, d.std() * 250 ** .5
    mo = np.sort(d)[: int(len(d) * .05)].mean()
    return dict(exposure=e.mean() * 100, ret=ann * 100, vol=vol * 100, sharpe=(ann - .0178) / vol, mdd=(w / peak - 1).min() * 100, cvar5_day=mo * 100)


if __name__ == "__main__":
    H = holdings("score_elasticnet")
    d0, e0, chk = run(H)
    c = np.array(chk); print("monthly gross vs frozen: corr %.5f, mean abs diff %.5f" % (np.corrcoef(c.T)[0, 1], np.abs(c[:, 0] - c[:, 1]).mean()))
    rows = [dict(rule="No overlay", K="", cut="", **stats(d0, e0))]
    for kind in ("firm", "median", "after", "before"):
        for K in ((5, 10, 15) if kind != "before" else (0,)):
            for cut in (0.5, 1.0):
                d, e, _ = run(H, windows(kind, K), cut)
                s = stats(d, e)
                k = e.mean()
                flat = stats(k * d0 + (1 - k) * rf_d, np.full(len(d0), k))
                P = [stats(*run(H, windows(kind, K, sh), cut)[:2]) for sh in range(1, 62)]
                rows.append(dict(rule=kind, K=K, cut=cut, **s, flat_ret=flat["ret"], flat_mdd=flat["mdd"], flat_sharpe=flat["sharpe"],
                                 placebo_mdd=np.median([x["mdd"] for x in P]), placebo_ret=np.median([x["ret"] for x in P]),
                                 beat_mdd=np.mean([s["mdd"] > x["mdd"] for x in P]), beat_sharpe=np.mean([s["sharpe"] > x["sharpe"] for x in P])))
    T = pd.DataFrame(rows); T.to_csv(OUT / "table_posthoc_release_overlay.csv", index=False)
    print(T.round(2).to_string(index=False))
