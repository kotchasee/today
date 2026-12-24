import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "code")
import stable as X, numpy as np, pandas as pd
def brakes(P, S, W, vol=None, market=False):
    spy = P.SPY.reindex(S.index); ok = spy > spy.rolling(10).mean(); R = P.pct_change(fill_method=None); out = {}
    for d, w in W.items():
        sh = {t: x for t, x in w.items() if t not in X.PARK}; k = 1.0
        if sh and vol: i = P.index.get_loc(d); tot = sum(sh.values()); s = np.nanstd(sum(x / tot * R[t].values[i - 59:i + 1] for t, x in sh.items())) * 252 ** .5; k = min(1.0, vol / (s * tot))
        if market and not ok.loc[d]: k *= .5
        n = {t: x * k for t, x in sh.items()}; rest = 1 - sum(n.values()); pk = [t for t in X.PARK if np.isfinite(P[t].loc[d])]
        for t in pk: n[t] = n.get(t, 0) + rest / len(pk)
        out[d] = {t: x for t, x in n.items() if x > 1e-9}
    return out
def falls(n, k=4):
    out = []; s = n.copy()
    for _ in range(k):
        dd = s / s.cummax() - 1; b = dd.idxmin(); a = s.loc[:b].idxmax(); rec = s.loc[b:][s.loc[b:] >= s.loc[a]]; e = rec.index[0] if len(rec) else s.index[-1]; out.append(f"{100*dd.min():.0f}% {a:%Y-%m}>{b:%Y-%m}"); s = s[(s.index < a) | (s.index > e)]
        if len(s) < 60: break
    return " | ".join(out)
if __name__ == "__main__":
    P, S = X.load(2019); L4 = list(X.LINES); L3 = L4[1:]; a, b = "2005-01-03", "2019-12-31"
    print(f"{'TRAINING 2005-2019':52s} {'a year':>7s} {'worst':>7s} {'ratio':>5s}")
    for how, hn in ((("equal", .34), "c 34%"), (("equal", .5), "a 50%")):
        for lab, lines, ch in (("with MU", L4, "CHIPS"), ("textbook MU", L4, "CHIPS_plain"), ("without MU", L3, "CHIPS")):
            W = X.weights(P, S, how, lines, ch)
            for bn, k in (("none", {}), ("V", dict(vol=.25)), ("M", dict(market=True)), ("V+M", dict(vol=.25, market=True))):
                n, t = X.simulate(P, brakes(P, S, W, **k), a, b); s = X.st(n); print(f"{hn} {lab:12s} brake {bn:5s}{'':22s} {s['cagr']:6.1f}% {s['fall']:6.1f}% {s['sharpe']:5.2f}  turn {t:4.1f}  {falls(n, 3) if lab != 'textbook MU' else ''}")
