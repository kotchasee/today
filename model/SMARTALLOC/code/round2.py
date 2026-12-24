import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/cre/work/SMARTALLOC/code")
import numpy as np, pandas as pd, alloc2 as S
from concurrent.futures import ProcessPoolExecutor
P, X, T, ON, PK, D, cal = S.P, S.X, S.T, S.ON, S.PK, S.D, S.cal; CHIP = ["MU", "NVDA", "AMD", "AVGO", "LRCX", "STX"]; AL = {"chip": pd.Series(S.alarm(P.SOXX.ffill(), S.vix, True), cal), "rest": S.AL["C2"]}
VOL = {m: S.RT[S.MEM[m]].mean(axis=1).rolling(60).std() for m in T}; K = {d: k for k, d in enumerate(D)}
def listed(m, d): return any(X.alive(P, d, t) for t in S.MEM[m]) and pd.notna(ON[m].get(d))
def legs(m, d): q = [t for t in S.MEM[m] if X.alive(P, d, t)]; return {t: 1 / len(q) for t in q}
def seats(how, models=None, on=None, hold=False):
    out = {}
    for d in D:
        L = [m for m in (models or list(T)) if listed(m, d)]; I = L if hold else [m for m in L if (on[m][d] if on is not None else ON[m].get(d)) == 1]; inv = len(I) / len(L)
        if how == "equal": w = {m: 1 / len(L) for m in I}
        else:
            r = {}
            for m in I:
                h = S.pay[m][:max(K[d] - 1, 0)]; h = h[np.isfinite(h)]; n = len(h); tr = (h.sum() - (h.std() * n ** .5 if n > 1 else 0)) / (n + 24) if n else 0; r[m] = (max(tr, .001) if how == "reward" else 1) / VOL[m][d]
            w = {}
            if I:
                s = sum(r.values()); w = {m: inv * v / s for m, v in r.items()}
                for _ in range(6):
                    c = sum(v for m, v in w.items() if m in CHIP); lim = .5 * inv
                    if c > lim + 1e-9 and any(m not in CHIP for m in w): f = lim / c; o = inv - c; w = {m: v * f if m in CHIP else v * (inv - lim) / o for m, v in w.items()}
                    w = {m: min(v, .20) for m, v in w.items()}
        out[d] = w
    return out
def tobook(Q, alarm=False, more=False):
    dec = sorted(Q); ev = set(dec)
    if alarm: ev |= {x for a in AL.values() for x in cal[1:][np.diff(a.values) != 0] if x >= dec[0]}
    if more: ev |= {x for x in cal[1:][np.diff(PAN.values) != 0] if x >= dec[0]}
    out = {}
    for x in sorted(ev):
        d = dec[np.searchsorted(dec, x, side="right") - 1]; w = {}; cash = 0; used = 0
        for m, v in Q[d].items():
            c = .5 * v if alarm and AL["chip" if m in CHIP else "rest"][x] else 0; cash += c; used += v
            for t, b in legs(m, d).items(): w[t] = w.get(t, 0) + (v - c) * b
        rest = 1 - used; q = .5 * rest if more and PAN[x] else 0
        if q: w["QQQ"] = w.get("QQQ", 0) + q
        for t, b in PK.items(): w[t] = w.get(t, 0) + (rest - q) * b
        if cash: w["SHY"] = cash
        out[x] = w
    return out
def panic():
    v = S.vix.reindex(cal).ffill().values; a = np.zeros(len(cal), int); pk = 0.0; until = -1
    for i in range(len(v)):
        pk = max(pk, v[i])
        if pk >= 35 and v[i] <= .7 * pk: until, pk = i + 126, v[i]
        if v[i] < 20: pk = v[i]
        a[i] = i <= until
    return pd.Series(a, cal)
PAN = panic(); ST = "2005-01-03"; states = np.array([[1.0 if ON[m].get(d) == 1 else 0.0 for m in T] for d in D])
def shifted(k): z = np.roll(states, k, axis=0); on = {m: dict(zip(D, z[:, j])) for j, m in enumerate(T)}; q = S.meas(tobook(seats("equal", on=on)), ST, "2025-12-31"); return q["ratio"], q["fall"], q["yr"], q["bad3"]
if __name__ == "__main__":
    print(f"{'':34s} | 2005-2014          | 2015-2025          | 2005-2025          |                      2026"); eq, rw, iv = seats("equal"), seats("reward"), seats("inverse")
    B = {"A all models, equal seats": tobook(eq), "A1 group alarm, buy back": tobook(eq, True), "A2 reward for risk": tobook(rw), "A3 = A2 + alarm": tobook(rw, True), "A4 inverse volatility": tobook(iv), "A5 = A1 + buy more after panic": tobook(eq, True, True)}; H = {k: S.show(k, w, ST) for k, w in B.items()}; b = H["A all models, equal seats"]
    for k, h in H.items():
        if h is not b: c = [h[0]["ratio"] >= b[0]["ratio"], h[1]["ratio"] >= b[1]["ratio"], h[2]["fall"] - b[2]["fall"] >= 3]; print(f"   {k:34s} better in halves {c[0]}, {c[1]}; fall 3 points milder {c[2]} -> {'KEEP' if all(c) else 'drop'}")
    print("\nCONTROLS"); no4 = [m for m in T if m not in ("NVDA", "AVGO", "TSLA", "NFLX")]; no5 = [m for m in no4 if m != "MU"]
    for n, w in {"13 just held": tobook(seats("equal", hold=True)), "without the 4 big winners: A": tobook(seats("equal", no4)), "  A1": tobook(seats("equal", no4), True), "  the 9 just held": tobook(seats("equal", no4, hold=True)), "without them and MU: A": tobook(seats("equal", no5)), "  the 8 just held": tobook(seats("equal", no5, hold=True)), "E = ENGINE_50": S.BASE["E"], "SPY": {d: {"SPY": 1.0} for d in D}}.items(): S.show(n, w, ST)
    with ProcessPoolExecutor(4) as ex: Z = np.array(list(ex.map(shifted, range(24, len(D) - 24, 2), chunksize=8)))
    q = b[2]; print(f"\nIN/OUT STATES SHIFTED IN TIME ({len(Z)} copies), book A: ratio {q['ratio']:.2f} against median {np.median(Z[:, 0]):.2f}, p {np.mean(Z[:, 0] >= q['ratio']):.3f}; fall {q['fall']:.0f}% / {np.median(Z[:, 1]):.0f}%, p {np.mean(Z[:, 1] >= q['fall']):.3f}; return {q['yr']:.1f}% / {np.median(Z[:, 2]):.1f}%, p {np.mean(Z[:, 2] >= q['yr']):.3f}; bad 3 years {q['bad3']:.1f} / {np.median(Z[:, 3]):.1f}, p {np.mean(Z[:, 3] >= q['bad3']):.3f}")
    y = lambda k: (lambda r: (r.groupby(r.index.year).last().pct_change().fillna(r.groupby(r.index.year).last().iloc[0] - 1) * 100).round(0).astype(int))(H[k][2]["m"]); print("\nBY YEAR"); print(pd.DataFrame({k[:3]: y(k) for k in H}).T.to_string())
    d = D[-1]; print("\nNOW", d.date(), "seats in:", list(eq[d]), "alarm chip/rest:", int(AL["chip"].iloc[-1]), int(AL["rest"].iloc[-1]), "panic", int(PAN.iloc[-1])); [print("  ", k, {t: round(v, 3) for t, v in sorted(B[k][max(B[k])].items(), key=lambda z: -z[1])}) for k in ("A all models, equal seats", "A1 group alarm, buy back")]; pd.to_pickle(B, "/home/user/cre/work/SMARTALLOC/build/round2.pkl")
