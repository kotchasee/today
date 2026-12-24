import sys, json; sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/cre/work/SMARTALLOC/code"); sys.path.insert(0, "/home/user/cre/work/BEST/code")
import numpy as np, pandas as pd, stepb as SB
T3, S, R, X, P, D = SB.T3, SB.S, SB.R, SB.X, SB.P, SB.D; cal = P.index; SG = pd.read_pickle("/home/user/cre/work/BESTMODEL/build/signals.pkl"); days = T3.days; mp = SG["mp"]; TK = list(SB.M13); CHIP = {"MU", "NVDA", "AMD", "AVGO", "LRCX", "STX"}
HOLD = {"groups": {t: (T3.G[mp[t]] if t in mp else [t]) for t in TK}, "single": SB.M13}; MC = P.groupby(cal.to_period("M")).last(); QUP = MC.QQQ > MC.QQQ.rolling(10).mean(); SUP = MC.SPY > MC.SPY.rolling(10).mean(); PAN = R.panic(); AL = R.AL; dec = np.array(D, dtype="datetime64[ns]"); mu_on = {d: SB.ON0["MU"].get(d) == 1 for d in D}
OPT = [("signal", ["common", "K1", "K2", "average", "average graded"]), ("hold", ["groups", "single"]), ("money", ["tilt", "equal", "drop", "tilt 0-2x", "tilt forecast+strength"]), ("engine", [0, .15, .30]), ("crisis", ["none", "alarm", "panic", "alarm+panic"]), ("park", ["GLD XLP XLU", "half QQQ trend", "half IEF"]), ("size", [1.0, 1.25, 1.5])]
START = {k: v[0] for k, v in OPT}; FC, ST = {}, {}
def strength(c):
    k = (c["signal"], c["hold"])
    if k not in ST:
        com = SG["common_group" if c["hold"] == "groups" else "common"]; avg = {t: pd.concat([com[t], SG["K1"][t], SG["K2"][t]], axis=1).mean(axis=1).where(com[t].notna()) for t in TK}; s = {"common": com, "K1": SG["K1"], "K2": SG["K2"], "average": avg, "average graded": avg}[c["signal"]]; ST[k] = ({t: s[t].to_dict() for t in TK}, {t: avg[t].to_dict() for t in TK})
    return ST[k]
def forecast(c):
    k = (c["signal"], c["hold"])
    if k not in FC:
        s, _ = strength(c); H = HOLD[c["hold"]]; S.MEM.update(H); T3.SE[:] = TK
        for t in TK: g = mp.get(t); T3.PART[t] = T3.PART[g] if g else T3.PART[t]; T3.LEV[t] = (1 + P[H[t]].pct_change(fill_method=None).mean(axis=1)).cumprod(); T3.ON[t] = (pd.Series(s[t]).reindex(days) >= .5).astype(float).where(pd.Series(s[t]).reindex(days).notna())
        Q, _ = T3.forecast(); FC[k] = {d: q.set_index("seat").trained.to_dict() for d, q in Q.groupby("d")}
    return FC[k]
def build(c):
    s, sv = strength(c); f = forecast(c); H = HOLD[c["hold"]]; graded = c["signal"] == "average graded"; ev = set(D)
    if "alarm" in c["crisis"]: ev |= {x for a in AL.values() for x in cal[1:][np.diff(a.values) != 0] if x >= D[0]}
    if "panic" in c["crisis"]: ev |= {x for x in cal[1:][np.diff(PAN.values) != 0] if x >= D[0]}
    out = {}
    for x in sorted(ev):
        d = D[np.searchsorted(dec, np.datetime64(x, "ns"), side="right") - 1]; L = [t for t in TK if any(X.alive(P, d, q) for q in H[t]) and s[t].get(d, np.nan) == s[t].get(d, np.nan)]; w = {}; pn = "panic" in c["crisis"] and PAN[x]
        for t in L:
            v = s[t][d]; z = (v if v >= 1 / 3 - 1e-9 else 0) if graded else float(v >= .5)
            if pn and sv[t][d] >= 1 / 3 - 1e-9: z = max(z, 1.0)
            if z > 0: w[t] = z / len(L)
        I = list(w); n = len(I); m = c["money"]
        if n >= 3 and m != "equal" and d in f:
            g = pd.Series({t: f[d].get(t, np.nan) for t in I}); r = g.rank(method="first")
            if m == "tilt forecast+strength": r = (r / n + pd.Series({t: sv[t][d] for t in I}).rank(method="average") / n).rank(method="first")
            a = (.5 + (r - 1) / (n - 1)) if m in ("tilt", "tilt forecast+strength") else 2 * (r - 1) / (n - 1) if m == "tilt 0-2x" else (r > n / 3).astype(float); a = a.fillna(1.0); k = sum(w.values()) / sum(w[t] * a[t] for t in I); w = {t: w[t] * a[t] * k for t in I if a[t] > 0}
        per = d.to_period("M"); tot = sum(w.values()); fac = min(c["size"], 1 / tot) if tot > 0 and SUP[per] else 1.0; w = {t: v * fac for t, v in w.items()}; z = {}; cash = 0.0; used = sum(w.values())
        for t, v in w.items():
            cut = .5 * v if "alarm" in c["crisis"] and AL["chip" if t in CHIP else "rest"][x] else 0; cash += cut; q = [y for y in H[t] if X.alive(P, d, y)]
            for y in q: z[y] = z.get(y, 0) + (v - cut) / len(q)
        rest = 1 - used; pk = dict(S.PK) if c["park"] == "GLD XLP XLU" or (c["park"] == "half QQQ trend" and not QUP[per]) else {**{t: b / 2 for t, b in S.PK.items()}, ("QQQ" if "QQQ" in c["park"] else "IEF"): .5}
        for t, b in pk.items(): z[t] = z.get(t, 0) + rest * b
        if cash: z["SHY"] = z.get("SHY", 0) + cash
        e = c["engine"] if mu_on[d] else 0
        if e: h = .5 if "alarm" in c["crisis"] and AL["chip"][x] else 0; z = {t: v * (1 - e) for t, v in z.items()}; z["MU"] = z.get("MU", 0) + e * (1 - h) / 2; z["SOXX"] = z.get("SOXX", 0) + e * (1 - h) / 2; z.update({"SHY": z.get("SHY", 0) + e * h} if h else {})
        out[x] = z
    return out
def nav(W, a="2005-01-03", b="2025-12-31", **k): return X.simulate(P, W, a, b, **k)[0]
def ce(m, a=None, b=None): r = pd.concat([pd.Series([1.0], [m.index[0].to_period("M") - 1]), m.groupby(m.index.to_period("M")).last()]); y = (r / r.shift(12)).dropna()[a:b]; return 100 * ((y ** -3).mean() ** (-1 / 3) - 1)
def score(c): m = nav(build(c)); return ce(m), ce(m, None, "2014-12"), ce(m, "2015-12", None), m
def line(m): s = X.st(m); return f"{s['cagr']:5.1f}% {s['fall']:4.0f}% {s['sharpe']:.2f}"
if __name__ == "__main__":
    c = dict(START); cur = score(c); print("start (TILT13):", line(cur[3]), "CE", [round(q, 2) for q in cur[:3]]); tries = 1; log = []
    for ps in (1, 2, 3):
        ch = False
        for k, opts in OPT:
            res = {}
            for o in opts:
                if o == c[k]: continue
                v = score({**c, k: o}); tries += 1; ok = v[1] > cur[1] and v[2] > cur[2]; res[o] = (v, ok); print(f"  pass {ps} {k:7s} {str(o):24s} {line(v[3])} CE {v[0]:6.2f} ({v[1]:6.2f} / {v[2]:6.2f}) {'better in both halves' if ok else ''}")
            good = {o: v for o, (v, ok) in res.items() if ok}
            if good: o = max(good, key=lambda q: good[q][0]); c[k], cur, ch = o, good[o], True; print(f"  -> {k} = {o}")
        if not ch: break
    print("\nBESTMODEL:", c, "| tries", tries, "\ntraining", line(cur[3]), "CE", [round(q, 2) for q in cur[:3]]); json.dump(dict(config=c, tries=tries), open("/home/user/cre/work/BESTMODEL/build/config.json", "w"))
