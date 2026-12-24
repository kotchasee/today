"""Every January choose 3 of the 13 models with the past only: by steadiness (worst fifth of 3-year windows so far) or by profit so far. One third each, each model in its own in/out state."""
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True; os.chdir("/home/user/cre/work/STABLE"); sys.path.insert(0, "code")
import numpy as np, pandas as pd, stable as X
z = pd.read_pickle("/home/user/cre/work/RACE/build/compare.pkl"); T, P, ON = z["T"], z["P"], z["ON"]; D = sorted(T["MU"]); PK = {t: 1 / 3 for t in X.PARK}; N = {k: X.simulate(P, W, "2005-01-03", "2026-11-30")[0] for k, W in T.items()}; M = pd.DataFrame({k: m.groupby(m.index.to_period("M")).last() for k, m in N.items()}); first = {k: min((x for x in D if ON[k].notna().get(x, False) and set(T[k][x]) != set(PK)), default=D[-1]) for k in T}
def bad3(m): w = (m / m.shift(36)).dropna() ** (1 / 3) - 1; return w.nsmallest(max(1, len(w) // 5)).mean()
def book(rule, pool, k=3):
    out, ch = {}, {}
    for x in D:
        y = (x + pd.offsets.MonthBegin(1)).year
        if y < 2010: continue
        if y not in ch: h = M[:f"{y-1}-11"]; c = [q for q in pool if first[q] <= pd.Timestamp(f"{y-4}-12-31")]; s = {q: bad3(h[q]) if rule == "steady" else h[q].iloc[-1] for q in c}; ch[y] = sorted(s, key=s.get, reverse=True)[:k] if rule != "all" else c
        w = {}
        for q in ch[y]:
            for t, a in T[q][x].items(): w[t] = w.get(t, 0) + a / len(ch[y])
        out[x] = w
    return out, ch
pool = list(T); B = {"3 steadiest so far": book("steady", pool), "3 most profitable so far": book("profit", pool), "all 13 in equal parts": book("all", pool), "3 steadiest, MU not allowed": book("steady", [q for q in pool if q != "MU"]), "3 most profitable, MU not allowed": book("profit", [q for q in pool if q != "MU"])}
R = {k: v[0] for k, v in B.items()} | {"ENGINE_50": {x: ({"MU": .5, "SOXX": .5} if ON.MU.get(x) == 1 else PK) for x in D}, "MU model alone": T["MU"], "QQQ": {x: {"QQQ": 1.0} for x in D}, "SPY": {x: {"SPY": 1.0} for x in D}}
print(f"{'':36s}{'2010-2017':>18s}{'2018-2025':>18s}{'2010-2025':>18s}  ratio  worst3y  bad3y  losing yrs | 2026")
for k, W in R.items():
    o = []
    for a, b in (("2010-01-04", "2017-12-29"), ("2018-01-02", "2025-12-31"), ("2010-01-04", "2025-12-31")): m, _ = X.simulate(P, W, a, b); s = X.st(m); o.append(f"{s['cagr']:7.1f}% {s['fall']:5.0f}%")
    r = m.groupby(m.index.to_period("M")).last(); w = (r / r.shift(36)).dropna() ** (1 / 3) - 1; y = r.groupby(r.index.year).last().pct_change(); y.iloc[0] = r[:"2010-12"].iloc[-1] - 1; e, _ = X.simulate(P, W, "2026-01-02", "2026-11-30"); print(f"{k:36s}" + "".join(f"{q:>18s}" for q in o) + f"{s['sharpe']:7.2f}{100 * w.min():8.1f}{100 * bad3(r):8.1f}{int((y < 0).sum()):6d}/16   | {100 * (e.iloc[-1] - 1):+.0f}% {100 * (e / e.cummax() - 1).min():.0f}%")
for k in ("3 steadiest so far", "3 most profitable so far"): print(k, {y: " ".join(c) for y, c in B[k][1].items()})
q = B["3 steadiest so far"]; print("now:", {t: round(a, 2) for t, a in q[0][D[-1]].items()}, "| choice for 2027 with data to 2026-11:", sorted(M.columns, key=lambda c: bad3(M[c]), reverse=True)[:4])
