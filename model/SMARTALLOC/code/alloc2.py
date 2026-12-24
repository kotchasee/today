import sys, os, io, contextlib, warnings; warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/cre/work/RACE/code")
with contextlib.redirect_stdout(io.StringIO()): import choose as C
import numpy as np, pandas as pd; X, T, ON, PK, D = C.X, C.T, C.ON, C.PK, C.D; X.COST = lambda t: .0025 if t == "MU" else .001 if t in ("GLD", "XLP", "XLU", "SOXX", "SPY", "QQQ", "SHY", "IEF", "TLT") else .0015
U = "/home/user/cre/work/"; rd = lambda f: (lambda d: pd.Series(d.adj.values, pd.to_datetime(d.date)).groupby(level=0).last())(pd.read_pickle(f)); P = C.P.copy(); P.index = pd.to_datetime(P.index)
for t in ("SHY", "IEF", "TLT"): P[t] = rd(U + f"US500/px/{t}.pkl").reindex(P.index).ffill(limit=5)
vix = rd(U + "SMARTALLOC/raw/IDX_VIX.pkl"); cal = P.index; RT = P.pct_change(fill_method=None); SAFE = {"SHY": 1.0}
def signals(px, v): r = px.pct_change(); return ((px < px.rolling(200).mean()).astype(int) + (v > 1.25 * v.rolling(60).mean()).astype(int) + (r.rolling(20).std() > 1.5 * r.rolling(250).std()).astype(int))
def alarm(px, v, back):
    v = v.reindex(px.index).ffill(); s = signals(px, v).values; q = v.values; m10 = (px > px.rolling(10).mean()).values; a = np.zeros(len(px), int); state = peak = calm = 0; block = 0.0
    for i in range(len(px)):
        calm = calm + 1 if s[i] < 2 else 0
        if calm >= 5: block = 0.0
        if state: 
            peak = max(peak, q[i])
            if calm >= 5: state = 0
            elif back and q[i] <= .7 * peak and m10[i]: state, block = 0, peak
        elif s[i] >= 2 and q[i] > block: state, peak = 1, q[i]
        a[i] = state
    return a
AL = {k: pd.Series(alarm(P.SPY, vix, k == "C2"), cal) for k in ("C1", "C2")}
def crisis(W, a, cut=1.0):
    out = {}; dec = sorted(W); flip = [x for x in cal[1:][np.diff(a.values) != 0] if x >= dec[0]]
    for x in sorted(set(dec) | set(flip)):
        w = W[dec[np.searchsorted(dec, x, side="right") - 1]]
        out[x] = w if a[x] == 0 else {**{t: v * (1 - cut) for t, v in w.items()}, "SHY": w.get("SHY", 0) * (1 - cut) + cut}
    return out
CH = ["GLD", "XLP", "XLU", "IEF", "TLT", "QQQ", "SPY"]
def bestpark(d): i = cal.get_loc(d); r = P[CH + ["SHY"]].iloc[i] / P[CH + ["SHY"]].iloc[i - 126] - 1; q = (r[CH] / RT[CH].iloc[i - 125:i + 1].std())[r[CH] > r["SHY"]].dropna().nlargest(2).index; return {t: 1 / len(q) for t in q} if len(q) else SAFE
BP = {d: bestpark(d) for d in D}
def park(W):
    out = {}
    for d, w in W.items():
        p = sum(w.get(t, 0) for t in PK) ; n = {t: v for t, v in w.items() if t not in PK}
        for t, v in BP[d].items(): n[t] = n.get(t, 0) + p * v
        out[d] = n
    return out
fill = [cal[min(cal.searchsorted(d, side="right"), len(cal) - 1)] for d in D]; pm = lambda w, k: sum(v * (P[t].loc[fill[k + 1]] / P[t].loc[fill[k]] - 1) for t, v in w.items() if np.isfinite(P[t].loc[fill[k]])); IN = {m: np.array([ON[m].get(d) == 1 and set(T[m][d]) != set(PK) for d in D]) for m in T}; pay = {m: np.array([pm(T[m][D[k]], k) - pm(PK, k) if IN[m][k] else np.nan for k in range(len(D) - 1)]) for m in T}
def kelly(freq):
    out = {}; last = None; wk = pd.Series(cal, cal).groupby(cal.to_period("W")).last().values
    days = D if freq == "M" else [x for x in (cal if freq == "D" else pd.DatetimeIndex(wk)) if x >= D[0]] ; days = sorted(set(days) | set(D))
    ks = np.searchsorted(np.array(D, dtype="datetime64[ns]"), np.array(days, dtype="datetime64[ns]"), side="right") - 1; LV = {m: RT[C_mem(m)].mean(axis=1).rolling(60).var() * 21 for m in T}
    for x, k in zip(days, ks):
        w = {}
        for m in T:
            if not IN[m][k]: continue
            h = pay[m][:max(k - 1, 0)]; h = h[np.isfinite(h)]; mu = h.sum() / (len(h) + 24); v = LV[m][x]
            if mu > 0 and v > 0: w[m] = min(.34, .5 * mu / v)
        s = sum(w.values()); w = {m: a / max(s, 1) for m, a in w.items()}; z = {}
        for m, a in w.items():
            for t, b in T[m][D[k]].items(): z[t] = z.get(t, 0) + a * b
        r = 1 - sum(w.values())
        for t, b in PK.items(): z[t] = z.get(t, 0) + r * b
        if x in IND or last is None or sum(abs(z.get(t, 0) - last.get(t, 0)) for t in set(z) | set(last)) / 2 > .10: out[x] = z; last = z
    return out
MEM = {k: [k] for k in T} | {"CRUISES": ["CCL", "RCL", "NCLH"], "AUTOS": ["F", "GM", "BWA"]}; C_mem = MEM.get; IND = set(D)
def eq13(d): ks = [m for m in T if pd.notna(ON[m].get(d)) and (m not in ("AVGO", "TSLA") or X.alive(P, d, m))]; w = {}; [w.__setitem__(t, w.get(t, 0) + a / len(ks)) for m in ks for t, a in T[m][d].items()]; return w
BASE = {"E": {d: ({"MU": .5, "SOXX": .5} if ON.MU.get(d) == 1 else PK) for d in D}, "A": {d: eq13(d) for d in D}, "R": C.B["3 steadiest so far"][0]}; ST = {"E": "2005-01-03", "A": "2005-01-03", "R": "2010-01-04"}
def meas(W, a, b): m, tn = X.simulate(P, W, a, b); s = X.st(m); r = m.groupby(m.index.to_period("M")).last(); return dict(yr=s["cagr"], fall=s["fall"], ratio=s["sharpe"], bad3=100 * C.bad3(r) if len(r) > 60 else np.nan, tn=tn, m=m)
def show(n, W, st): h = [meas(W, st, "2014-12-31"), meas(W, "2015-01-02", "2025-12-31"), meas(W, st, "2025-12-31")]; e, _ = X.simulate(P, W, "2026-01-02", "2026-11-30"); print(f"{n:34s}" + "".join(f" |{q['yr']:6.1f}%{q['fall']:5.0f}%{q['ratio']:6.2f}" for q in h) + f"  bad3y{h[2]['bad3']:6.1f} turn{h[2]['tn']:5.1f} | {100 * (e.iloc[-1] - 1):+5.0f}%{100 * (e / e.cummax() - 1).min():5.0f}%"); return h
if __name__ == "__main__":
    print(f"{'':34s} | to 2014            | 2015-2025          | whole              |                      2026"); H = {}
    for b in ("E", "A", "R"):
        W, st = BASE[b], ST[b]; L = {"base": W, "C1 crisis cash": crisis(W, AL["C1"]), "C2 crisis cash, buy back": crisis(W, AL["C2"]), "C3 half cash, buy back": crisis(W, AL["C2"], .5), "P best parking": park(W)}
        for n, w in L.items(): H[b, n] = show(f"{b} {n}", w, st)
    KE = {q: kelly(q) for q in ("M", "W", "D")}
    for q, w in KE.items(): H["K", q] = show(f"K reward for risk, {dict(M='monthly', W='weekly', D='daily')[q]}", w, "2005-01-03")
    pd.to_pickle(dict(KE=KE, BASE=BASE), "/home/user/cre/work/SMARTALLOC/build/books.pkl"); print("\nLAYER RULE")
    for n in ("C1 crisis cash", "C2 crisis cash, buy back", "C3 half cash, buy back", "P best parking"): r = {b: (H[b, n][0]["ratio"] >= H[b, "base"][0]["ratio"], H[b, n][1]["ratio"] >= H[b, "base"][1]["ratio"], H[b, n][2]["fall"] - H[b, "base"][2]["fall"] >= 3) for b in "EAR"}; print(f"  {n:28s}", {b: "".join("Y" if q else "n" for q in v) for b, v in r.items()}, "KEEP" if all(all(v) for v in r.values()) else "drop")
