"""Post-hoc (Appendix E.13): how the Fixed Rule and Elastic Net choose different shares.

Reads the frozen out-of-sample scores of the Quarterly Arm only. Trains nothing.
Top 20% of eligible shares each month, equal weight, as in the main study.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/tables"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

RULE_SIGNS = {  # the thirteen signals of the Fixed Rule and their fixed direction
    "ret_1m": -1, "ret_6m": 1, "ret_12m_skip1m": 1, "vol_60d": -1, "log_adtv_60d": 1,
    "bm_q": 1, "roe_ttm": 1, "gp_assets_ttm": 1, "net_margin_ttm": 1, "cfo_assets_ttm": 1,
    "accruals_ttm": -1, "debt_to_assets_q": -1, "npat_sue_assets_q": 1,
}
SHOW = list(RULE_SIGNS) + ["log_mcap", "turnover_60d", "report_age_days"]

b = pd.read_parquet(ROOT / "data/diagnostics/arm_b_oos_predictions.parquet")
b["formation_date"] = pd.to_datetime(b["formation_date"])


def pick(df, col):
    n = int(np.floor(0.2 * len(df)))
    return set(df.nlargest(n, col)["ticker"])


rows, held = [], []
for d, g in b.groupby("formation_date"):
    r, e = pick(g, "score_nonml"), pick(g, "score_elasticnet")
    g = g.assign(in_rule=g.ticker.isin(r), in_en=g.ticker.isin(e))
    g["bucket"] = np.select([g.in_rule & g.in_en, g.in_rule, g.in_en], ["both", "rule_only", "en_only"], "neither")
    held.append(g)
    rows.append({"formation_date": d, "n": len(g), "n_sel": len(r), "overlap": len(r & e) / len(r),
                 "rule_gross": g.loc[g.in_rule, "ret_next_1m"].mean(), "en_gross": g.loc[g.in_en, "ret_next_1m"].mean(),
                 "both": g.loc[g.bucket == "both", "ret_next_1m"].mean(),
                 "rule_only": g.loc[g.bucket == "rule_only", "ret_next_1m"].mean(),
                 "en_only": g.loc[g.bucket == "en_only", "ret_next_1m"].mean(),
                 "all": g["ret_next_1m"].mean()})
m = pd.DataFrame(rows).set_index("formation_date")
h = pd.concat(held)

# A. replica check against the frozen monthly files
for name, col in [("nonml", "rule_gross"), ("elasticnet", "en_gross")]:
    f = pd.read_csv(ROOT / f"outputs/tables/arm_b_monthly_score_{name}.csv", parse_dates=["formation_date"]).set_index("formation_date")
    print(f"replica check {name}: max abs monthly gap = {(m[col] - f['gross_ret']).abs().max():.2e}")

ann = lambda s: (1 + s).prod() ** (12 / len(s)) - 1
print("\nB. overlap of the two lists: mean %.1f%%, min %.1f%%, max %.1f%%" % (100 * m.overlap.mean(), 100 * m.overlap.min(), 100 * m.overlap.max()))
print(m.groupby(m.index.year).overlap.mean().round(3).to_string())

print("\nC. average rank (-1 lowest .. +1 highest) of what each list holds")
c = pd.DataFrame({k: h.loc[mask, SHOW].mean() for k, mask in
                  [("rule_list", h.in_rule), ("en_list", h.in_en), ("both", h.bucket == "both"),
                   ("rule_only", h.bucket == "rule_only"), ("en_only", h.bucket == "en_only")]}).round(2)
c.insert(0, "rule_sign", [RULE_SIGNS.get(k, 0) for k in c.index])
print(c.to_string())
print("negative equity share: rule %.3f, en %.3f" % (h.loc[h.in_rule, "neg_equity_flag_q"].mean(), h.loc[h.in_en, "neg_equity_flag_q"].mean()))

print("\nD. gross return per year (annualised) by bucket")
d = pd.DataFrame({k: [ann(m[k])] + [ann(x) for _, x in m[k].groupby(m.index.year)] for k in ["rule_gross", "en_gross", "both", "rule_only", "en_only", "all"]},
                 index=["2020-25"] + sorted(set(m.index.year))).mul(100).round(1)
print(d.to_string())
diff = m.en_only - m.rule_only
print("EN-only minus Rule-only, monthly mean %.2f%%, t=%.2f, months EN-only ahead %d/72" % (100 * diff.mean(), diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff)), (diff > 0).sum()))

print("\nE. falls (net of tiered costs, frozen monthly files)")
for name in ["nonml", "elasticnet"]:
    f = pd.read_csv(ROOT / f"outputs/tables/arm_b_monthly_score_{name}.csv", parse_dates=["formation_date"]).set_index("formation_date")
    w = (1 + f["net_ret_tiered"]).cumprod(); dd = w / w.cummax() - 1
    trough = dd.idxmin(); peak = w[:trough].idxmax()
    print(f"{name}: max fall {100*dd.min():.1f}%, peak formed {peak.date()}, trough formed {trough.date()}, back above peak: {(w[trough:] >= w[peak]).idxmax().date() if (w[trough:] >= w[peak]).any() else 'not yet'}")
win = m.loc["2022-03-31":"2022-10-31"]
print("months Apr-Nov 2022 (formed Mar-Oct): cumulative gross  rule %.1f%%  en %.1f%%  both %.1f%%  rule_only %.1f%%  en_only %.1f%%  all %.1f%%" % tuple(100 * ((1 + win[k]).prod() - 1) for k in ["rule_gross", "en_gross", "both", "rule_only", "en_only", "all"]))
hw = h[(h.formation_date >= "2022-03-31") & (h.formation_date <= "2022-10-31")]
print(pd.DataFrame({k: hw.loc[hw.bucket == k, SHOW].mean() for k in ["both", "rule_only", "en_only"]}).round(2).to_string())

print("\nF. learned Elastic Net weight by refit year vs the rule's fixed sign (Quarterly Arm)")
fa = pd.read_csv(ROOT / "data/diagnostics/fold_feature_attribution_v2.csv")
fa = fa[(fa.arm.str.startswith("Arm B")) & (fa.model.str.startswith("Elastic")) & (fa.metric == "standardized_rank_coef")]
p = fa.pivot(index="feature", columns="oos_year", values="value").round(2)
p["mean"] = p.mean(axis=1).round(2); p.insert(0, "rule_sign", [RULE_SIGNS.get(k, 0) for k in p.index])
print(p.sort_values("mean").to_string())

print("\nG. shares held most often by one list only (months out of 72)")
for k in ["rule_only", "en_only"]:
    print(k, h[h.bucket == k].ticker.value_counts().head(15).to_dict())

OUT.mkdir(parents=True, exist_ok=True)
c.to_csv(OUT / "table_posthoc_rule_versus_model_holdings.csv"); p.to_csv(OUT / "table_posthoc_rule_versus_model_weights.csv")

# ---- second part: is the gap one year, are the lists converging, are the falls different ----
fr = pd.read_csv(ROOT / "outputs/tables/arm_b_monthly_score_nonml.csv", parse_dates=["formation_date"]).set_index("formation_date")
fe = pd.read_csv(ROOT / "outputs/tables/arm_b_monthly_score_elasticnet.csv", parse_dates=["formation_date"]).set_index("formation_date")
print("\nH. per year: net return after tiered costs and Rank IC")
y = pd.DataFrame({"rule_net": fr.net_ret_tiered.groupby(fr.index.year).apply(ann) * 100, "en_net": fe.net_ret_tiered.groupby(fe.index.year).apply(ann) * 100,
                  "rule_ic": fr.rank_ic.groupby(fr.index.year).mean(), "en_ic": fe.rank_ic.groupby(fe.index.year).mean()}).round(3)
print(y.to_string())
print("all years: rule %.2f en %.2f | gap %.2f" % (100 * ann(fr.net_ret_tiered), 100 * ann(fe.net_ret_tiered), 100 * (ann(fe.net_ret_tiered) - ann(fr.net_ret_tiered))))
for yr in range(2020, 2026):
    k = fr.index.year != yr
    print(f"  leaving out {yr}: gap EN - rule = {100 * (ann(fe.net_ret_tiered[k]) - ann(fr.net_ret_tiered[k])):+.2f} points a year")
print("months EN ahead of rule (net): %d/72; years EN ahead: %d/6" % ((fe.net_ret_tiered > fr.net_ret_tiered).sum(), (y.en_net > y.rule_net).sum()))

print("\nI. are the two lists converging?")
sc = h.groupby("formation_date").apply(lambda g: g.score_nonml.corr(g.score_elasticnet, method="spearman"))
print("rank correlation of the two scores, by year:", sc.groupby(sc.index.year).mean().round(2).to_dict())
t = np.arange(len(m)); sl = np.polyfit(t, m.overlap.values, 1)[0]
import scipy.stats as st
r = st.linregress(t, m.overlap.values); print("overlap trend per year: %+.3f (t=%.2f, p=%.4f)" % (12 * r.slope, r.slope / r.stderr, r.pvalue))
r2 = st.linregress(t, sc.values); print("score correlation trend per year: %+.3f (t=%.2f, p=%.4f)" % (12 * r2.slope, r2.slope / r2.stderr, r2.pvalue))

print("\nJ. negative-equity shares held")
ne = h[h.neg_equity_flag_q == 1]
print("company-months with negative equity in the eligible set:", len(ne), "| held by rule:", int(ne.in_rule.sum()), "| held by EN:", int(ne.in_en.sum()))
print(ne[ne.in_en].groupby("ticker").agg(months=("ticker", "size"), first=("formation_date", "min"), last=("formation_date", "max"), mean_next_ret=("ret_next_1m", "mean")).to_string())

print("\nK. fall difference, paired stationary block resampling (mean block 6 months, 5,000 draws)")
rng = np.random.default_rng(20261216)
a, e = fr.net_ret_tiered.values, fe.net_ret_tiered.values
mdd = lambda x: ((1 + x).cumprod() / np.maximum.accumulate((1 + x).cumprod()) - 1).min()
obs = mdd(e) - mdd(a); T = len(a); draws = []
for _ in range(5000):
    idx = np.empty(T, int); idx[0] = rng.integers(T)
    for i in range(1, T):
        idx[i] = rng.integers(T) if rng.random() < 1 / 6 else (idx[i - 1] + 1) % T
    draws.append(mdd(e[idx]) - mdd(a[idx]))
draws = np.array(draws)
print("observed EN fall minus rule fall: %.1f points; resampled 95%% range %.1f to %.1f; share of draws where EN falls further: %.0f%%" % (100 * obs, 100 * np.percentile(draws, 2.5), 100 * np.percentile(draws, 97.5), 100 * (draws < 0).mean()))
for nm, f in [("rule", fr), ("en", fe)]:
    w = (1 + f.net_ret_tiered).cumprod(); print(nm, "months below an earlier peak: %d/72; wealth at end vs early-2022 peak: %.2f" % ((w < w.cummax()).sum(), w.iloc[-1] / w[:"2022-12-31"].max()))
print("\nL. months of history available to each refit"); print(pd.read_csv(ROOT / "outputs/tables/arm_b_fold_audit.csv").head(12).to_string())

# ---- third part: same convention as the frozen tables (monthly mean x 12) and the agreement list ----
print("\nM. frozen-table convention (mean x 12), net of tiered costs")
a12 = lambda s: 12 * s.mean()
gap = fe.net_ret_tiered - fr.net_ret_tiered
print("rule %.2f  en %.2f  gap %.2f" % (100 * a12(fr.net_ret_tiered), 100 * a12(fe.net_ret_tiered), 100 * a12(gap)))
print("by year gap:", (gap.groupby(gap.index.year).mean() * 1200).round(1).to_dict())
for yr in range(2020, 2026):
    print(f"  leaving out {yr}: {1200 * gap[gap.index.year != yr].mean():+.2f}")
print("\nN. shares on both lists (gross, before costs)")
print("average number on both lists per month: %.1f of %.1f" % ((h.bucket == "both").groupby(h.formation_date).sum().mean(), m.n_sel.mean()))
tt = lambda s: s.mean() / s.std(ddof=1) * np.sqrt(len(s))
for nm, base in [("all eligible", "all"), ("rule list", "rule_gross"), ("model list", "en_gross"), ("rule only", "rule_only"), ("model only", "en_only")]:
    dlt = m.both - m[base]; print("both minus %-13s %+.2f points a year, plain t=%.2f, ahead in %d/72 months" % (nm, 1200 * dlt.mean(), tt(dlt), (dlt > 0).sum()))
print("mean x 12 gross: both %.1f rule %.1f model %.1f rule_only %.1f model_only %.1f all %.1f" % tuple(1200 * m[k].mean() for k in ["both", "rule_gross", "en_gross", "rule_only", "en_only", "all"]))
print("both, by year (mean x 12):", (m.both.groupby(m.index.year).mean() * 1200).round(1).to_dict())
w = (1 + m.both).cumprod(); print("both: worst fall gross %.1f%%; rule gross %.1f%%; model gross %.1f%%" % tuple(100 * ((1 + m[k]).cumprod() / (1 + m[k]).cumprod().cummax() - 1).min() for k in ["both", "rule_gross", "en_gross"]))

y["overlap"] = m.overlap.groupby(m.index.year).mean().round(3); y["both_gross"] = (m.both.groupby(m.index.year).apply(ann) * 100).round(3)
y.rename_axis("year").to_csv(OUT / "table_posthoc_rule_versus_model_by_year.csv")
pd.DataFrame({k: pd.Series(h[h.bucket == k].ticker.value_counts().head(6).index) for k in ["rule_only", "en_only"]}).to_csv(OUT / "table_posthoc_rule_versus_model_names.csv", index=False)
pd.Series({"n_selected": m.n_sel.mean(), "n_both": (h.bucket == "both").groupby(h.formation_date).sum().mean(), "overlap": m.overlap.mean()}).to_csv(OUT / "table_posthoc_rule_versus_model_overlap.csv", header=["value"])
