import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/cre/work/SMARTALLOC/code")
import numpy as np, pandas as pd, alloc2 as S, round2 as R, round3 as T3
D, P, X = S.D, S.P, S.X; ON0 = pd.read_pickle("/home/user/cre/work/RACE/build/compare.pkl")["ON"]; T13 = "MU NVDA AMD AVGO LRCX STX TSLA NFLX FCX VLO DHI CRUISES AUTOS".split(); M13 = {m: [m] for m in T13[:11]} | {"CRUISES": ["CCL", "RCL", "NCLH"], "AUTOS": ["F", "GM", "BWA"]}; M30 = {t: [t] for t in T3.TECH} | T3.G
def seats(ON, MEM): return {d: (lambda L: {m: 1 / len(L) for m in L if ON[m].get(d) == 1})([m for m in MEM if any(X.alive(P, d, t) for t in MEM[m]) and pd.notna(ON[m].get(d))]) for d in D}
US = "/home/user/cre/work/US500/px/"; dv = {}
for t in sorted({t for g in T3.G.values() for t in g}): q = pd.read_pickle(US + t + ".pkl").drop_duplicates("date"); dv[t] = pd.Series((q.close * q.vol).values, pd.to_datetime(q.date)).rolling(60).mean()
dv = pd.DataFrame(dv).reindex(D, method="ffill")
def tobook(Q, MEM, top=None):
    out = {}
    for d, w in Q.items():
        z = {}
        for m, v in w.items():
            L = [t for t in MEM[m] if X.alive(P, d, t)]; L = sorted(L, key=lambda t: -dv.at[d, t])[:top] if top and len(L) > top else L
            for t in L: z[t] = z.get(t, 0) + v / len(L)
        r = 1 - sum(w.values())
        for t, b in S.PK.items(): z[t] = z.get(t, 0) + r * b
        out[d] = z
    return out
def mix(*p):
    out = {}
    for d in D:
        z = {}
        for x, b in p:
            for t, v in b[d].items(): z[t] = z.get(t, 0) + x * v
        out[d] = z
    return out
Q13, Q30 = seats(ON0, M13), seats(T3.ON, M30); A13, A30, E = tobook(Q13, M13), tobook(Q30, M30), S.BASE["E"]; A30s = tobook(Q30, M30, 2)
B = {"SEATS30": A30, "SEATS13": A13, "ENGINE_50": E, "half SEATS30 + half ENGINE": mix((.5, A30), (.5, E)), "half SEATS13 + half ENGINE": mix((.5, A13), (.5, E)), "thirds of all three": mix((1/3, A30), (1/3, A13), (1/3, E)), "SEATS30 small (2 a group)": A30s, "half SEATS30 small + half ENGINE": mix((.5, A30s), (.5, E)), "thirds, small": mix((1/3, A30s), (1/3, A13), (1/3, E)), "QQQ": {d: {"QQQ": 1.0} for d in D}, "SPY": {d: {"SPY": 1.0} for d in D}}
if __name__ == "__main__":
    ST = "2005-01-03"; print(f"{'':34s} | 2005-2014          | 2015-2025          | 2005-2025          |                      2026"); H = {k: S.show(k, w, ST) for k, w in B.items()}; parts = ["SEATS30", "SEATS13", "ENGINE_50"]; c = [k for k in B if k not in parts + ["QQQ", "SPY"] and all(H[k][i]["ratio"] > max(H[p][i]["ratio"] for p in parts) for i in (0, 1))]; print("above every part in both halves:", c); full = [k for k in c if "small" not in k]; ch = max(full, key=lambda k: H[k][2]["bad3"]) if full else "SEATS13"; print("CHOICE:", ch)
    r = pd.DataFrame({k: H[k][2]["m"].groupby(H[k][2]["m"].index.to_period("M")).last().pct_change() for k in B}).dropna(); print("\nmonthly correlation:\n", r[parts + ["SPY"]].corr().round(2).to_string()); print("\nby year:"); print(pd.DataFrame({k: (lambda m: (m.groupby(m.index.year).last().pct_change().fillna(m.groupby(m.index.year).last().iloc[0] - 1) * 100).round(0).astype(int))(H[k][2]["m"]) for k in parts + ["half SEATS30 + half ENGINE", "half SEATS13 + half ENGINE", "thirds of all three", "thirds, small"]}).T.to_string()); print("\nnumber of holdings now:", {k: len(B[k][D[-1]]) for k in B}); pd.to_pickle(dict(B=B, Q13=Q13, Q30=Q30, M13=M13, M30=M30), "/home/user/cre/work/BEST/build/stepb.pkl")
    for k in ("SEATS13", "half SEATS13 + half ENGINE", "thirds of all three"): m = H[k][2]["m"]; mm = m.groupby(m.index.to_period("M")).last(); q = (mm / mm.shift(36)).dropna(); print(k, "worst 3 years: 10,000 ->", round(10000 * q.min()), "middle", round(10000 * q.median()), "losing 3-year windows", f"{(q < 1).mean():.0%}")
