"""ROUND 5: lines that passed compete. python3 -I code/stable.py --see 2019. Prices from train/ (exam/ only with the guard)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse, json, numpy as np, pandas as pd, guard, features as F, drivers as DR
LINES = {"CHIPS": ["MU"], "HOUSING": ["DHI", "LEN", "PHM"], "REFINERS": ["VLO", "MPC", "PSX"], "METALS": ["FCX", "AA"]}; VOTE = {"HOUSING": "builders", "REFINERS": "refiners", "METALS": "metals"}
PARK = ["GLD", "XLP", "XLU"]; COST = lambda t: .0025 if t == "MU" else .001 if t in PARK + ["SOXX", "SPY", "QQQ"] else .0015
def load(see, exam=False):
    guard.check_see(see); base = Path(guard.data_dir(exam)); last = guard.last_day(see); V, days, _ = DR.votes(see, exam)
    T = sorted({t for l in LINES.values() for t in l}) + PARK + ["SOXX", "SPY", "QQQ"]; px = {}
    for t in T: d = pd.read_pickle(guard.safe(base / f"px/{t}.pkl", exam)).drop_duplicates("date", keep="last").set_index("date").sort_index().adj; px[t] = d[d.index <= last]
    P = pd.DataFrame(px); P = P[P.index >= "2000-01-03"]; P = P[P.SPY.notna()]; st = pd.read_csv(guard.safe(base / "mu_states.csv", exam), parse_dates=["decision"]).set_index("decision")
    S = pd.DataFrame({l: V[VOTE[l]] for l in VOTE}); S["CHIPS"] = st.best3_on_frozen.reindex(S.index).astype(float); S["CHIPS_plain"] = st.plain_on.reindex(S.index).astype(float); return P.ffill(limit=5), S
def simulate(P, W, start, end, mult=1.0, delay=0):
    """W: decision -> {asset: weight}; trade at the close of the next session (delay: one month later). -> daily value"""
    cal = P.index; A = P.values; ix = {t: j for j, t in enumerate(P.columns)}; dec = sorted(W); T = {}
    for k, d in enumerate(dec):
        src = dec[k - delay] if k - delay >= 0 else None; i = cal.searchsorted(d, side="right")
        if src is not None and i < len(cal): T[i] = W[src]
    i0 = min(i for i in T if cal[i] >= pd.Timestamp(start)); i1 = cal.searchsorted(pd.Timestamp(end), side="right") - 1; units = {}; nav = 1.0; out = []; turn = 0
    for i in range(i0, i1 + 1):
        if units: nav = sum(u * A[i, ix[t]] for t, u in units.items())
        if i in T:
            tgt = {t: w for t, w in T[i].items() if w > 1e-9}; cur = {t: u * A[i, ix[t]] / nav for t, u in units.items()}; c = sum(COST(t) * mult * abs(tgt.get(t, 0) - cur.get(t, 0)) for t in set(tgt) | set(cur)); turn += sum(abs(tgt.get(t, 0) - cur.get(t, 0)) for t in set(tgt) | set(cur)) / 2
            nav *= 1 - c; units = {t: w * nav / A[i, ix[t]] for t, w in tgt.items()}
        out.append(nav)
    return pd.Series(out, cal[i0:i1 + 1]), turn / ((i1 - i0) / 252)
def alive(P, d, t): i = P.index.get_loc(d); return i >= 252 and np.isfinite(P[t].values[i - 252]) and np.isfinite(P[t].values[i])
def line_w(P, d, l): m = [t for t in LINES[l] if alive(P, d, t)]; return {t: 1 / len(m) for t in m}
def mix(parts, cap):
    """parts: line -> raw share; each at most cap, rest to the parking basket."""
    tot = sum(parts.values()); w = {}
    if tot > 0:
        s = {l: v / tot for l, v in parts.items()}
        for _ in range(4):
            over = {l: v for l, v in s.items() if v > cap}
            if not over: break
            free = {l: v for l, v in s.items() if v < cap}; ex = sum(v - cap for v in over.values()); f = sum(free.values()); s = {l: cap if l in over else v + (ex * v / f if f else 0) for l, v in s.items()}
        w = {l: min(v, cap) for l, v in s.items()}
    return w
def weights(P, S, how, lines, chips="CHIPS", start="2004-11-01"):
    """how: ('equal', cap) or ('strength', cap)"""
    W = {}; D = S.index; fill = [P.index[min(P.index.searchsorted(d, side="right"), len(P) - 1)] for d in D]; col = lambda l: chips if l == "CHIPS" else l
    pay = {l: [] for l in lines}
    lr = {}
    for l in lines:
        r = np.full(len(D), np.nan)
        for k in range(len(D) - 1):
            w = line_w(P, D[k], l)
            if w: r[k] = sum(x * (P[t].loc[fill[k + 1]] / P[t].loc[fill[k]] - 1) for t, x in w.items()) - np.mean([P[t].loc[fill[k + 1]] / P[t].loc[fill[k]] - 1 for t in PARK if np.isfinite(P[t].loc[fill[k]])])
        lr[l] = r
    for k, d in enumerate(D):
        if d < pd.Timestamp(start): continue
        on = [l for l in lines if S[col(l)].iloc[k] == 1 and line_w(P, d, l)]
        if how[0] == "equal": parts = {l: 1.0 for l in on}
        else:
            past = {l: np.array([lr[l][j] for j in range(k - 1) if S[col(l)].iloc[j] == 1 and np.isfinite(lr[l][j])]) for l in lines}; allm = np.concatenate([x for x in past.values()]) if any(len(x) for x in past.values()) else np.array([0.0]); g = allm.mean() if len(allm) else 0
            parts = {}
            for l in on:
                m = (past[l].sum() + 60 * g) / (len(past[l]) + 60); i = P.index.get_loc(d); r = sum(x * P[t].pct_change(fill_method=None).values[i - 125:i + 1] for t, x in line_w(P, d, l).items()); parts[l] = max(m, 0) / max(np.nanvar(r) * 252, .01)
        share = mix(parts, how[1]); w = {}
        for l, x in share.items():
            for t, y in line_w(P, d, l).items(): w[t] = w.get(t, 0) + x * y
        rest = 1 - sum(share.values()); pk = [t for t in PARK if np.isfinite(P[t].loc[d])]
        if rest > 1e-9:
            for t in pk: w[t] = w.get(t, 0) + rest / len(pk)
        W[d] = w
    return W
def st(n):
    y = (n.index[-1] - n.index[0]).days / 365.25; m = n.groupby(n.index.to_period("M")).last().pct_change().dropna(); return dict(cagr=100 * ((n.iloc[-1] / n.iloc[0]) ** (1 / y) - 1), fall=100 * (n / n.cummax() - 1).min(), sharpe=m.mean() / m.std() * 12 ** .5)
def years(n): e = n.groupby(n.index.year).last(); b = e.shift(1); b.iloc[0] = n.iloc[0]; return (100 * (e / b - 1)).round(0).astype(int).to_dict()
def basket(P, S, w0, start="2004-11-01"): return {d: w0(d) for d in S.index if d >= pd.Timestamp(start)}
