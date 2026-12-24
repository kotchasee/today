"""The single-share models already made, side by side: steadiness and return. In = the share(s), out = GLD+XLP+XLU. No new model."""
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True; os.chdir("/home/user/cre/work/STABLE"); sys.path.insert(0, "code")
import numpy as np, pandas as pd, features as F, drivers as DR, round8b as Y, stable as X, guard
d = F.load(2026, exam=True); v = F.build(d, pd.read_pickle("build/e_scores.pkl")); Wt = (v["W"] if isinstance(v, dict) else v[1]); V, days, s = DR.votes(2026, True); _, S8 = Y.load(2026, exam=True)
def avg3(k, sg): f = [F.flag(s[k] > s[k].shift(n), s[k], s[k].shift(n)) for n in (3, 6, 12)]; a = pd.concat([x if sg > 0 else 1 - x for x in f], axis=1); return (a.mean(axis=1) > .5).astype(float).where(a.notna().all(axis=1))
own = {"DHI": avg3("mort", -1), "VLO": S8.REFINERS, "FCX": S8.METALS}; ON = {}
for t in F.STOCKS:
    if t == "MU": ON[t] = S8.CHIPS; continue
    w = Wt.xs(t, level="stock").reindex(days)[["A", "B", "C", "D"]].astype(float)
    if t in own: w["A"] = own[t].reindex(days)
    q = (w[["A", "B", "C"]] if w.A.notna().any() else w[["B", "C", "D"]]); y = (q >= .5).astype(float).where(q.notna()); ON[t] = (y.sum(axis=1) >= 2).astype(float).where(y.notna().sum(axis=1) >= 2)
ON["CRUISES"], ON["AUTOS"] = S8.CRUISES, S8.AUTOS; MEM = {t: [t] for t in F.STOCKS} | {"CRUISES": ["CCL", "RCL", "NCLH"], "AUTOS": ["F", "GM", "BWA"]}; ON = pd.DataFrame(ON).reindex(days)
P = pd.DataFrame({t: (lambda q: pd.Series(q.adj.values, pd.to_datetime(q.date)))(pd.read_pickle(guard.safe(guard.EXAM / f"px/{t}.pkl", True)).drop_duplicates("date", keep="last")) for t in sorted({t for m in MEM.values() for t in m} | set(X.PARK) | {"SOXX", "SPY", "QQQ"})}); P = P[(P.index >= "2000-01-03") & P.SPY.notna()].ffill(limit=5); PK = {t: 1 / 3 for t in X.PARK}; D = [x for x in days if x >= pd.Timestamp("2004-11-01")]
def wt(k, x): m = [t for t in MEM[k] if X.alive(P, x, t)]; return {t: 1 / len(m) for t in m}
def rec(W, a="2005-01-03", b="2025-12-31"):
    m, _ = X.simulate(P, W, a, b); r = pd.concat([pd.Series([1.0], [m.index[0].to_period("M") - 1]), m.groupby(m.index.to_period("M")).last()]); y = r.groupby(r.index.year).last().pct_change().dropna(); w3 = (r / r.shift(36)).dropna() ** (1 / 3) - 1; sub = lambda p, q: 100 * ((r[q] / r[p]) ** (1 / ((pd.Period(q, "M") - pd.Period(p, "M")).n / 12)) - 1)
    return m, dict(yr=X.st(m)["cagr"], fall=X.st(m)["fall"], win_years=f"{int((y > 0).sum())}/{len(y)}", worst_year=100 * y.min(), worst_3y=100 * w3.min(), bad_3y=100 * w3.nsmallest(max(1, len(w3) // 5)).mean(), p05_11=sub("2004-12", "2011-12"), p12_18=sub("2011-12", "2018-12"), p19_25=sub("2018-12", "2025-12"))
rows = []; T = {}
for k in ON.columns:
    o = ON[k]; W = {x: (wt(k, x) if o.get(x) == 1 and wt(k, x) else PK) for x in D}; T[k] = W; m, q = rec(W); h = {x: (wt(k, x) or PK) for x in D}; _, hq = rec(h); e, _ = X.simulate(P, W, "2026-01-02", "2026-11-30"); eh, _ = X.simulate(P, h, "2026-01-02", "2026-11-30")
    rows.append(dict(model=k, **q, hold_yr=hq["yr"], hold_fall=hq["fall"], hold_bad3=hq["bad_3y"], on=100 * np.mean([o.get(x) == 1 for x in D if x < pd.Timestamp("2025-12-01")]), y26=100 * (e.iloc[-1] - 1), hold26=100 * (eh.iloc[-1] - 1), now="IN" if o.iloc[-1] == 1 else "out"))
for k, W in {"PARK": {x: PK for x in D}, "SPY": {x: {"SPY": 1.0} for x in D}, "QQQ": {x: {"QQQ": 1.0} for x in D}, "ENGINE_50": {x: ({"MU": .5, "SOXX": .5} if ON.MU.get(x) == 1 else PK) for x in D}}.items(): e, _ = X.simulate(P, W, "2026-01-02", "2026-11-30"); rows.append(dict(model="= " + k, **rec(W)[1], y26=100 * (e.iloc[-1] - 1)))
t = pd.DataFrame(rows).sort_values("bad_3y", ascending=False); print(t.round(1).to_string(index=False)); t.to_csv("/home/user/cre/work/RACE/out/compare.csv", index=False); pd.to_pickle(dict(ON=ON, P=P, T=T), "/home/user/cre/work/RACE/build/compare.pkl"); print("last decision", days[-1].date())
