import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "code")
import stable as X, round6 as R6, drivers as DR, features as F, numpy as np, pandas as pd, guard
from pathlib import Path
X.LINES = {"CHIPS": ["MU"], "CRUISES": ["CCL", "RCL", "NCLH"], "AUTOS": ["F", "GM", "BWA"], "METALS": ["FCX", "AA"], "REFINERS": ["VLO", "MPC", "PSX"]}; L5 = list(X.LINES)
def load(see, exam=False):
    guard.check_see(see); base = Path(guard.data_dir(exam)); last = guard.last_day(see); V, days, s = DR.votes(see, exam); T = sorted({t for l in X.LINES.values() for t in l}) + X.PARK + ["SOXX", "SPY", "QQQ"]; px = {}
    for t in T: d = pd.read_pickle(guard.safe(base / f"px/{t}.pkl", exam)).drop_duplicates("date", keep="last").set_index("date").sort_index().adj; px[t] = d[d.index <= last]
    P = pd.DataFrame(px); P = P[(P.index >= "2000-01-03") & P.SPY.notna()]
    def vote(k, sg, kind):
        f = []
        for n in (3, 6, 12): up = F.above_avg(s[k], n) if kind == "avg" else F.flag(s[k] > s[k].shift(n), s[k], s[k].shift(n)); f.append(up if sg > 0 else 1 - up)
        a = pd.concat(f, axis=1); return (a.mean(axis=1) > .5).astype(float).where(a.notna().all(axis=1))
    st = pd.read_csv(guard.safe(base / "mu_states.csv", exam), parse_dates=["decision"]).set_index("decision"); S = pd.DataFrame(dict(CRUISES=vote("oil", -1, "chg"), AUTOS=vote("gasoline", -1, "chg"), METALS=vote("copper", 1, "avg"), REFINERS=vote("crack", -1, "avg")))
    S["CHIPS"] = st.best3_on_frozen.reindex(S.index).astype(float); S["CHIPS_plain"] = st.plain_on.reindex(S.index).astype(float); return P.ffill(limit=5), S
def books(P, S, start="2004-11-01"):
    D = [d for d in S.index if d >= pd.Timestamp(start)]; mk = lambda lines, ch="CHIPS": R6.brakes(P, S, X.weights(P, S, ("equal", .34), lines, ch, start), market=True); eq = lambda ts: {d: (lambda m: {t: 1 / len(m) for t in m})([t for t in ts if X.alive(P, d, t)]) for d in D}
    al = [t for l in L5 for t in X.LINES[l]]; B = {"Y with MU": mk(L5), "Y textbook MU": mk(L5, "CHIPS_plain"), "Y without MU": mk(L5[1:]), "ENGINE_50": {d: ({"MU": .5, "SOXX": .5} if S.CHIPS.loc[d] == 1 else {t: 1 / 3 for t in X.PARK}) for d in D}, "same shares held": eq(al), "same without MU held": eq(al[1:]), "parking": eq(X.PARK), "SPY": eq(["SPY"]), "QQQ": eq(["QQQ"])}
    W = B["Y without MU"]; avg = {}; 
    for w in W.values():
        for t, x in w.items(): avg[t] = avg.get(t, 0) + x / len(W)
    B["constant weights of 'without MU'"] = {d: (lambda m: {t: x / sum(m.values()) for t, x in m.items()})({t: x for t, x in avg.items() if X.alive(P, d, t) or t in X.PARK}) for d in D}; return B
if __name__ == "__main__":
    P, S = load(2025); B = books(P, S)
    for a, b in (("2005-01-03", "2025-12-31"), ("2005-01-03", "2014-12-31"), ("2015-01-02", "2025-12-31"), ("2020-01-02", "2025-12-31")):
        print(f"\nTRAINING {a[:4]}-{b[:4]}"); 
        for k, W in B.items(): n, t = X.simulate(P, W, a, b); s = X.st(n); print(f"  {k:36s} {s['cagr']:6.1f}% {s['fall']:6.1f}% {s['sharpe']:5.2f} turn {t:3.1f}" + (f"  {X.years(n)}" if a == "2005-01-03" and b[:4] == "2025" and k in ("Y with MU", "Y without MU") else ""))
    print("on:", S.loc["2004-12":"2025-11"].mean().round(2).to_dict())
