import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/cre/work/SMARTALLOC/code")
import numpy as np, pandas as pd, alloc2 as S, round2 as R, features as F, drivers as DR
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
US = Path("/home/user/cre/work/US500"); X, D, cal = S.X, S.D, S.cal; V6, days, s = DR.votes(2026, True); TECH = ["MU", "NVDA", "AMD", "AVGO", "LRCX", "STX", "TSLA", "NFLX"]
KEY = {"airlines": ("oil", -1, "chg"), "cruises": ("oil", -1, "chg"), "parcels": ("oil", -1, "chg"), "building": ("mort", -1, "chg"), "banks": ("curve", 1, "chg"), "lifeins": ("y10", 1, "chg"), "oil": ("oil", 1, "avg"), "oilserv": ("oil", 1, "avg"), "gas": ("gas", 1, "avg"), "fert_corn": ("corn", 1, "avg"), "gold": ("gold", 1, "avg"), "chem": ("oilgas", 1, "avg"), "metals": ("copper", 1, "avg"), "autos": ("gasoline", -1, "chg"), "solar": ("y10", -1, "chg"), "reits": ("y10", -1, "chg"), "brokers": ("vix", -1, "avg"), "steel": ("dxy", -1, "chg"), "food": ("corn", -1, "chg"), "retail": ("gasoline", -1, "chg"), "builders": ("mort", -1, "chg"), "refiners": ("crack", -1, "avg")}
G = {g: [t for t in DR.GROUPS[g].split() if (US / f"px/{t}.pkl").exists()] for g in KEY}
for t in sorted({t for m in G.values() for t in m} - set(S.P.columns)): S.P[t] = S.rd(US / f"px/{t}.pkl").reindex(cal).ffill(limit=5)
P = S.P; adj = P.ffill(limit=5); MO = adj.reindex(days)
def driver(g):
    k, sg, kind = KEY[g]; f = []
    for n in (3, 6, 12): up = F.above_avg(s[k], n) if kind == "avg" else F.flag(s[k] > s[k].shift(n), s[k], s[k].shift(n)); f.append(up if sg > 0 else 1 - up)
    a = pd.concat(f, axis=1); return a.mean(axis=1).where(a.notna().all(axis=1))
r63 = (adj / adj.shift(63) - 1).reindex(days); r12 = (adj.shift(21) / adj.shift(252) - 1).reindex(days)
def trend(t): return pd.concat([F.above_avg(MO[t], 10), F.flag((r63[t] > 0) & (r63.SPY > 0), r63[t], r63.SPY), F.flag(r12[t] > 0, r12[t])], axis=1).mean(axis=1)
def reports(t):
    f = US / f"fund/{t}.pkl"
    if not f.exists(): return pd.Series(np.nan, days)
    z = pd.read_pickle(f)
    if "filed" not in z.columns or not len(z): return pd.Series(np.nan, days)
    z = z.assign(filed=pd.to_datetime(z.filed).astype("datetime64[ns]")).dropna(subset=["filed"]).sort_values(["filed", "q_end"]); m = pd.merge_asof(pd.DataFrame({"D": days.astype("datetime64[ns]")}), z[["filed", "rev_acc", "dgm", "rev_sue"]], left_on="D", right_on="filed", tolerance=pd.Timedelta(days=200), allow_exact_matches=False); v = m[["rev_acc", "dgm", "rev_sue"]].astype(float); return pd.Series((v > 0).astype(float).where(v.notna()).mean(axis=1).values, days)
ON = {t: S.ON[t] for t in TECH}; PART = {}
for g, m in G.items():
    live = MO[m].notna() & MO[m].shift(12).notna(); a = driver(g); b = pd.concat([reports(t) for t in m], axis=1, keys=m).where(live).mean(axis=1); c = pd.concat([trend(t) for t in m], axis=1, keys=m).where(live).mean(axis=1); q = pd.concat([a, b, c], axis=1, keys=["A", "B", "C"]); y = (q >= .5).astype(float).where(q.notna()); ON[g] = (y.sum(axis=1) >= 2).astype(float).where(y.notna().sum(axis=1) >= 2); PART[g] = q
S.MEM.update(G); S.MEM.update({t: [t] for t in TECH}); SE = list(ON); fd = F.load(2026, exam=True); Wt = F.build(fd, pd.read_pickle("build/e_scores.pkl"))["W"]
for t in TECH: PART[t] = pd.concat([fd["mu"].votes_frozen.reindex(days) / 3 if t == "MU" else Wt.xs(t, level="stock").reindex(days).A.astype(float), reports(t), trend(t)], axis=1, keys=["A", "B", "C"])
LEV = pd.DataFrame({m: (1 + S.P[S.MEM[m]].pct_change(fill_method=None).mean(axis=1)).cumprod() for m in SE}); fl = [cal[min(cal.searchsorted(d, side="right"), len(cal) - 1)] for d in days]
def forecast():
    rows = []
    for k, d in enumerate(days):
        L = [m for m in SE if pd.notna(ON[m].get(d)) and any(X.alive(P, d, t) for t in S.MEM[m])]
        if len(L) < 8: continue
        i = cal.get_loc(d); l = LEV[L]; q = pd.DataFrame({"seat": L, "d": d, "k": k, **{c: [PART[m][c].get(d, np.nan) for m in L] for c in "ABC"}, "m12": (l.iloc[i - 21] / l.iloc[i - 252]).values, "m6": (l.iloc[i] / l.iloc[i - 126]).values, "m1": (l.iloc[i] / l.iloc[i - 21]).values, "vol": l.pct_change().iloc[i - 59:i + 1].std().values})
        q["y"] = (l.loc[fl[k + 3]] / l.loc[fl[k]]).values if k + 3 < len(days) and fl[k + 3] > days[k + 3] else np.nan; q["r1"] = (l.loc[fl[k + 1]] / l.loc[fl[k]]).values - 1 if k + 1 < len(days) and fl[k + 1] > days[k + 1] else np.nan; q["in"] = [ON[m].get(d) == 1 for m in L]; q["n"] = len(L); rows.append(q)
    Q = pd.concat(rows, ignore_index=True); Q["pp"] = Q.r1.where(Q["in"]); Q["pp"] = Q.groupby("seat").pp.transform(lambda x: x.shift(2).expanding().mean()); C = ["A", "B", "C", "m12", "m6", "m1", "vol", "pp"]; Z = (Q.groupby("d")[C].rank(pct=True) - .5).fillna(0); Q["t"] = Q.groupby("d").y.rank(pct=True) - .5; Q["simple"] = (Q[["A", "B", "C"]].mean(axis=1).groupby(Q.d).rank(pct=True) + Q.groupby("d").m12.rank(pct=True)) / 2; Q["trained"] = np.nan; Q["yr"] = [(d + pd.offsets.MonthBegin(1)).year for d in Q.d]; co = {}
    from sklearn.linear_model import Ridge
    kk = {y: min(Q.k[Q.yr == y]) for y in Q.yr.unique()}
    for y in range(2005, 2028):
        if y not in kk: continue
        tr = (Q.k <= kk[y] - 4) & Q.t.notna() & (Q.d < "2025-10-01"); te = Q.yr == y; g = Ridge(alpha=50).fit(Z[tr], Q.t[tr]); Q.loc[te, "trained"] = g.predict(Z[te]); co[y] = dict(zip(C, g.coef_.round(3)))
    return Q, co
def tilt(Q, col, how):
    g = {d: q.set_index("seat")[col] for d, q in Q.groupby("d")}; base = seats(SE); out = {}
    for d, w in base.items():
        I = list(w); n = len(I)
        if n < 3: out[d] = w; continue
        r = g[d].reindex(I).rank(method="first"); a = (.5 + (r - 1) / (n - 1)) if how == "tilt" else (r > n / 3).astype(float); a = a / a.sum() * sum(w.values()); out[d] = {m: float(a[m]) for m in I if a[m] > 0}
    return out
def seats(models, on=None, hold=False, choose=None):
    out = {}
    for d in D:
        L = [m for m in models if any(X.alive(P, d, t) for t in S.MEM[m]) and pd.notna(ON[m].get(d))]; L = [m for m in L if m in choose[(d + pd.offsets.MonthBegin(1)).year]] if choose and (d + pd.offsets.MonthBegin(1)).year in choose else L
        out[d] = {m: 1 / len(L) for m in L if hold or (on[m][d] if on else ON[m].get(d)) == 1}
    return out
states = np.array([[1.0 if ON[m].get(d) == 1 else 0.0 for m in SE] for d in D])
def shifted(k): z = np.roll(states, k, axis=0); q = S.meas(R.tobook(seats(SE, {m: dict(zip(D, z[:, j])) for j, m in enumerate(SE)})), "2005-01-03", "2025-12-31"); return q["ratio"], q["fall"], q["yr"], q["bad3"]
def nav1(m): return m, X.simulate(P, R.tobook(seats([m])), "2005-01-03", "2026-11-30")[0], S.meas(R.tobook(seats([m], hold=True)), "2005-01-03", "2025-12-31")
if __name__ == "__main__":
    ST = "2005-01-03"; Q, co = forecast()
    with ProcessPoolExecutor(4) as ex: Z = np.array(list(ex.map(shifted, range(24, len(D) - 24, 4), chunksize=4))); NV = list(ex.map(nav1, SE, chunksize=2))
    M = pd.DataFrame({m: n.groupby(n.index.to_period("M")).last() for m, n, _ in NV}); first = {m: min(d for d in D if pd.notna(ON[m].get(d)) and any(X.alive(P, d, t) for t in S.MEM[m])) for m in SE}
    ch = {y: sorted([m for m in SE if first[m] <= pd.Timestamp(f"{y-4}-12-31")], key=lambda m: S.C.bad3(M[m][:f"{y-1}-11"]), reverse=True)[:10] for y in range(2010, 2028)}
    B = {"F all 30 seats": R.tobook(seats(SE)), "F1 all 30 seats + alarm": R.tobook(seats(SE), True), "F10 ten steadiest + alarm": R.tobook(seats(SE, choose=ch), True), "G1 cut the weak, simple": R.tobook(tilt(Q, "simple", "tilt"), True), "G2 cut the weak, trained": R.tobook(tilt(Q, "trained", "tilt"), True), "G3 drop weakest third, trained": R.tobook(tilt(Q, "trained", "drop"), True), "N 22 industries only": R.tobook(seats(list(G))), "N1 22 industries + alarm": R.tobook(seats(list(G)), True), "30 seats just held": R.tobook(seats(SE, hold=True)), "22 industries just held": R.tobook(seats(list(G), hold=True))}; old = pd.read_pickle("/home/user/cre/work/SMARTALLOC/build/round2.pkl"); B["A 13 seats"] = old["A all models, equal seats"]; B["A1 13 seats + alarm"] = old["A1 group alarm, buy back"]; B["SPY"] = {d: {"SPY": 1.0} for d in D}
    print(f"{'':34s} | 2005-2014          | 2015-2025          | 2005-2025          |                      2026"); H = {k: S.show(k, w, ST) for k, w in B.items()}; q = H["F all 30 seats"][2]
    print(f"\nSHIFTED STATES ({len(Z)} copies), book F: ratio {q['ratio']:.2f} / median {np.median(Z[:, 0]):.2f}, p {np.mean(Z[:, 0] >= q['ratio']):.3f}; fall {q['fall']:.0f}% / {np.median(Z[:, 1]):.0f}%, p {np.mean(Z[:, 1] >= q['fall']):.3f}; return {q['yr']:.1f} / {np.median(Z[:, 2]):.1f}, p {np.mean(Z[:, 2] >= q['yr']):.3f}")
    b = H["F1 all 30 seats + alarm"]
    for k in ("G1 cut the weak, simple", "G2 cut the weak, trained", "G3 drop weakest third, trained"): h = H[k]; c = [h[0]["ratio"] >= b[0]["ratio"], h[1]["ratio"] >= b[1]["ratio"], h[2]["yr"] > b[2]["yr"]]; print(f"  {k}: halves {c[0]} {c[1]}, return {c[2]} -> {'KEEP' if all(c) else 'drop'}")
    for col in ("simple", "trained"):
        for lab, z in (("all seats", Q), ("seats in", Q[Q["in"]])): z = z[(z.d >= "2004-12-01") & (z.d < "2025-10-01")].dropna(subset=[col, "y"]); ic = z.groupby("d").apply(lambda q: q[col].corr(q.y, method="spearman") if len(q) > 4 else np.nan).dropna(); print(f"  forecast {col}, {lab}: rank correlation with the next 3 months {ic.mean():+.3f} (t {ic.mean() / ic.std() * (len(ic) / 3) ** .5:+.1f}); 2005-14 {ic[:'2014'].mean():+.3f}, 2015-25 {ic['2015':].mean():+.3f}")
    print("  learned weights:", {y: co[y] for y in (2005, 2015, 2026)})
    print("\nEVERY SEAT ALONE 2005-2025, by steadiness (in/out book | just held | in now)"); rows = []
    for m, n, h in NV: a = n[:"2025-12-31"]; r = a.groupby(a.index.to_period("M")).last(); g = n["2026-01-02":]; rows.append((m, 100 * (a.iloc[-1] ** (365.25 / (a.index[-1] - a.index[0]).days) - 1), 100 * (a / a.cummax() - 1).min(), 100 * S.C.bad3(r), h["yr"], h["fall"], 100 * (g.iloc[-1] / g.iloc[0] - 1), "IN" if ON[m].iloc[-1] == 1 else "out", " ".join(S.MEM[m])))
    t = pd.DataFrame(rows, columns="seat yr fall bad3y held_yr held_fall y2026 now shares".split()).sort_values("bad3y", ascending=False); print(t.round(1).to_string(index=False)); t.to_csv("/home/user/cre/work/SMARTALLOC/out/seats30.csv", index=False); print("\nten steadiest for 2026:", ch[2026], "\nfor 2027:", ch[2027]); pd.to_pickle(dict(B=B, ON=ON, G=G, PART=PART, Q=Q), "/home/user/cre/work/SMARTALLOC/build/round3.pkl")
