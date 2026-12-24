import sys, json, itertools, os; os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/cre/work/BESTMODEL/code"); import build as B, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor; from sklearn.linear_model import Ridge
P, D, X, S, TK, T3 = B.P, B.D, B.X, B.S, B.TK, B.T3; H = B.HOLD["groups"]; cal = B.cal; CA = "/home/user/cre/work/BESTMODEL/build/"; RT = P.pct_change(fill_method=None)
OPT = dict(money=["tilt", "tilt 0-2x"], panic=[0, 1], entry=["none", "half", "full"], exit=["none", "weak half", "weak out", "correction half"], cap=["none", "chips 45%", "seat 12%"], vol=[0, .25, .20], size=[1.0, 1.25, 1.5], fc=["now", "more"])
FEAT = "feat2.pkl" if len(TK) == 13 else f"feat2_{len(TK)}.pkl"   # 12 seats (BEST12, TSLA taken out of B.TK before this import) keep their own table and forecast
def vote_share():
    out = {}
    for t in TK:
        q = T3.PART[B.mp.get(t, t)]
        if t == "MU": out[t] = q.A.astype(float); continue
        a = pd.concat([q.A, q.B, q.C], axis=1).astype(float) if t != "NFLX" else pd.concat([q.B, q.C, T3.Wt.xs("NFLX", level="stock").reindex(B.days).D.astype(float)], axis=1); out[t] = (a >= .5).astype(float).where(a.notna()).mean(axis=1)
    return out
def prepare():
    vs = vote_share(); c = dict(B.START); s, _ = B.strength(c); sv = {t: vs[t].to_dict() for t in TK}; f0 = B.forecast(c); LV = {t: (1 + RT[H[t]].mean(axis=1)).cumprod() for t in TK}; F = {}
    for d in D:
        i = cal.get_loc(d); F[d] = {}
        for t in TK:
            if not any(X.alive(P, d, q) for q in H[t]) or s[t].get(d) != s[t].get(d): continue
            l = LV[t]; r = RT[H[t]].mean(axis=1); F[d][t] = dict(on=float(s[t][d] >= .5), sv=float(sv[t][d]), hi=l.iloc[i] / l.iloc[max(0, i - 251):i + 1].max() - 1, lo=l.iloc[i] / l.iloc[max(0, i - 125):i + 1].min() - 1, m1=l.iloc[i] / l.iloc[i - 21] - 1, m12=l.iloc[i] / l.iloc[i - 252] - 1, v20=r.iloc[i - 19:i + 1].std() / r.iloc[i - 119:i + 1].std(), f=f0.get(d, {}).get(t, np.nan))
    S.MEM.update(H); T3.SE[:] = TK; Q, _ = T3.forecast(); g = lambda d, t, k: F.get(d, {}).get(t, {}).get(k, np.nan)
    for k in ("hi", "lo", "sv", "v20"): Q[k] = [g(d, t, k) for d, t in zip(Q.d, Q.seat)]
    C = ["A", "B", "C", "m12", "m6", "m1", "vol", "pp", "hi", "lo", "sv", "v20"]; Z = (Q.groupby("d")[C].rank(pct=True) - .5).fillna(0); Q["t"] = Q.groupby("d").y.rank(pct=True) - .5; kk = {y: min(Q.k[Q.yr == y]) for y in Q.yr.unique()}; Q["more"] = np.nan
    for y in range(2005, 2028):
        if y in kk: tr = (Q.k <= kk[y] - 4) & Q.t.notna() & (Q.d < "2025-10-01"); te = Q.yr == y; Q.loc[te, "more"] = Ridge(alpha=50).fit(Z[tr], Q.t[tr]).predict(Z[te])
    for d, q in Q.groupby("d"):
        for t, v in zip(q.seat, q.more):
            if d in F and t in F[d]: F[d][t]["g"] = v
    AR = {t: np.nan_to_num(RT[H[t]].mean(axis=1).values) for t in TK}; pd.to_pickle(dict(F=F, AR=AR), CA + FEAT)
if not os.path.exists(CA + FEAT): prepare()
_z = pd.read_pickle(CA + FEAT); F, AR = _z["F"], _z["AR"]; IX = {d: cal.get_loc(d) for d in D}; LEG = {d: {t: [q for q in H[t] if X.alive(P, d, q)] for t in F[d]} for d in D}; FL = [x for x in cal[1:][np.diff(B.PAN.values) != 0] if x >= D[0]]; dec = np.array(D, dtype="datetime64[ns]")
def book(c, seats=False):
    out, so = {}, {}
    for x in sorted(set(D) | (set(FL) if c["panic"] else set())):
        d = D[np.searchsorted(dec, np.datetime64(x, "ns"), side="right") - 1]; G = F[d]; N = len(G); w = {}; pn = c["panic"] and B.PAN[x]
        for t, g in G.items():
            z = g["on"]
            if z and c["exit"].startswith("weak") and g["sv"] < .99: z = .5 if c["exit"] == "weak half" else 0.0
            if z and c["exit"] == "correction half" and g["m12"] > 0 and g["m1"] < 0: z = .5
            if not g["on"] and c["entry"] != "none" and g["hi"] < -.4 and g["lo"] > .2: z = max(z, .5 if c["entry"] == "half" else 1.0)
            if pn and g["sv"] >= 1 / 3 - 1e-9: z = 1.0
            if z: w[t] = z / N
        I = list(w); n = len(I); k = "f" if c["fc"] == "now" else "g"
        if n >= 3 and all(G[t].get(k, np.nan) == G[t].get(k, np.nan) for t in I):
            r = np.argsort(np.argsort([G[t][k] for t in I], kind="stable"), kind="stable"); a = (.5 + r / (n - 1)) if c["money"] == "tilt" else 2 * r / (n - 1); v = np.array([w[t] for t in I]); v2 = v * a; v2 *= v.sum() / v2.sum(); w = {t: float(q) for t, q in zip(I, v2) if q > 0}
        if c["size"] > 1 and w and B.SUP[d.to_period("M")]: fac = min(c["size"], 1 / sum(w.values())); w = {t: q * fac for t, q in w.items()}
        if c["cap"] == "chips 45%":
            ch = sum(q for t, q in w.items() if t in B.CHIP)
            if ch > .45: w = {t: q * .45 / ch if t in B.CHIP else q for t, q in w.items()}
        if c["cap"] == "seat 12%": w = {t: min(q, .12) for t, q in w.items()}
        if c["vol"] and w: i = IX[d]; sd = float(np.std(sum(q * AR[t][i - 59:i + 1] for t, q in w.items())) * 252 ** .5); fac = min(1.0, c["vol"] / max(sd, 1e-6)); w = {t: q * fac for t, q in w.items()}
        so[x] = w; z = {}
        for t, q in w.items():
            for y in LEG[d][t]: z[y] = z.get(y, 0) + q / len(LEG[d][t])
        rest = 1 - sum(w.values())
        for t, b in S.PK.items(): z[t] = z.get(t, 0) + rest * b
        out[x] = z
    return (out, so) if seats else out
COL = {t: j for j, t in enumerate(P.columns)}; AV = P.values; CO = np.array([X.COST(t) for t in P.columns])
def fast(W, a="2005-01-03", b="2025-12-31"):
    """same accounting as X.simulate, in arrays"""
    T = {}
    for d in sorted(W): i = cal.searchsorted(d, side="right"); T[i] = W[d]
    ks = sorted(i for i in T if i < len(cal) and cal[i] >= pd.Timestamp(a)); i1 = cal.searchsorted(pd.Timestamp(b), side="right") - 1; ks = [k for k in ks if k <= i1]; nav = 1.0; cur = np.zeros(len(CO)); out = np.empty(i1 - ks[0] + 1); i0 = ks[0]
    for n, k in enumerate(ks):
        t = np.zeros(len(CO)); 
        for q, v in T[k].items(): t[COL[q]] = v if v > 1e-9 else 0
        nav *= 1 - (CO * np.abs(t - cur)).sum(); e = ks[n + 1] if n + 1 < len(ks) else i1; j = np.where(t > 0)[0]; path = (AV[k:e + 1][:, j] / AV[k, j]) @ t[j] + (1 - t[j].sum()) ; out[k - i0:e - i0 + 1] = nav * path; g = path[-1]; cur = np.zeros(len(CO)); cur[j] = t[j] * AV[e, j] / AV[k, j] / g; nav *= g
    return pd.Series(out, cal[i0:i1 + 1])
def measures(m):
    s = X.st(m); r = pd.concat([pd.Series([1.0], [m.index[0].to_period("M") - 1]), m.groupby(m.index.to_period("M")).last()]); y = r.groupby(r.index.year).last().pct_change().dropna(); w = (r / r.shift(36)).dropna() ** (1 / 3) - 1
    return dict(yr=s["cagr"], fall=s["fall"], ratio=s["sharpe"], ce1=B.ce(m, None, "2014-12"), ce2=B.ce(m, "2015-12", None), ce=B.ce(m), w3=100 * w.min(), lose=int((y < 0).sum()))
def one(v): c = dict(zip(OPT, v)); return {**c, **measures(fast(book(c)))}
if __name__ == "__main__":
    c0 = {k: v[0] for k, v in OPT.items()}; a = fast(book(c0)); b = B.nav(B.build(B.START)); print("check against the slow simulator: TILT13", measures(a), "largest gap", float((a / b - 1).abs().max()))
    with ProcessPoolExecutor(4) as ex: R = pd.DataFrame(list(ex.map(one, itertools.product(*OPT.values()), chunksize=24)))
    R.to_pickle(CA + "grid2.pkl"); print(len(R), "books done")
