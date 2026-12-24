"""Votes of every watcher form and the returns. python3 -I code/features.py [--see 2019]
-> build/votes.pkl, build/returns.pkl (nothing later than --see is read into them). Watcher E comes from score_e.py."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse, numpy as np, pandas as pd
import guard

STOCKS = "MU NVDA AMD AVGO LRCX STX TSLA FCX VLO DHI NFLX".split(); PARK = ["GLD", "XLP", "XLU"]; FUNDS = ["SPY", "QQQ", "SOXX"]; ASSETS = STOCKS + ["PARK"] + FUNDS
SECTOR = dict(MU="SOXX", NVDA="SOXX", AMD="SOXX", AVGO="SOXX", LRCX="SOXX", STX="XLK", TSLA="XLY", FCX="XLB", VLO="XLE", DHI="ITB", NFLX="XLY")
TWSER = dict(NVDA=[["2376", "2377", "2357"], ["2382", "3231", "2356", "2317", "6669"]], AMD=[["2376", "2377", "2357", "2353"], ["2330"]], AVGO=[["2345"], ["2330"]],
             LRCX=[["2330", "2303"], ["2408", "2344"]], STX=[["8299", "2451", "3260"]], TSLA=[["1536", "2308"]])

def load(see, base=None, exam=False):
    """All raw inputs, cut to what was dated AND known by the last day of --see."""
    guard.check_see(see); base = Path(base or guard.data_dir(exam)); last = guard.last_day(see)
    rd = lambda f: guard.safe(base / f, exam)
    def px(t):
        d = pd.read_pickle(rd(f"px/{t}.pkl")).drop_duplicates("date", keep="last").set_index("date").sort_index(); return d[d.index <= last]
    d = dict(last=last, px={t: px(t) for t in STOCKS + FUNDS + PARK + sorted(set(SECTOR.values()) - {"SOXX"}) + ["XLY", "IDX_VIX", "HG_F"]})
    d["fund"] = {t: (lambda f: f[pd.to_datetime(f.filed) <= last])(pd.read_pickle(rd(f"fund/{t}.pkl"))) for t in STOCKS}
    tw = pd.read_csv(rd("tw_rev.csv"), dtype={"firm": str}); known = pd.PeriodIndex(tw.month, freq="M").to_timestamp() + pd.offsets.MonthBegin(1) + pd.Timedelta(days=9); d["tw"] = tw[known <= last]
    for k, f in (("wti", "EIA_spot_WTI"), ("gas", "EIA_spot_NYH_gasoline"), ("ho", "EIA_spot_NYH_heatingoil")):
        e = pd.read_csv(rd(f + ".csv"), parse_dates=["date"]).set_index("date").value; d[k] = e[e.index <= last - pd.Timedelta(days=7)]
    m = pd.read_csv(rd("mortgage30.csv"), parse_dates=["date"]).set_index("date").rate; d["mortgage"] = m[m.index <= last]
    s = pd.read_csv(rd("mu_states.csv"), parse_dates=["decision"]).set_index("decision"); d["mu"] = s[s.index <= last]
    d["e_panel"] = (lambda a: a[a.date_E <= last])(pd.read_pickle(rd("e_panel.pkl"))); d["e_px"] = (lambda p: p[p.index <= last])(pd.read_pickle(rd("e_px.pkl")))
    return d

def calendar(d):
    c = d["px"]["SPY"].index; return c[c >= "2000-01-03"]

def decisions(cal):
    """Last session of each complete month (the month of the last data day is complete when the data end at its end)."""
    s = pd.Series(cal, index=cal); return pd.DatetimeIndex(s.groupby(cal.to_period("M")).max().values)

def asof(s, days, stale=None):
    s = s.dropna().sort_index(); v = s.reindex(days, method="ffill", tolerance=pd.Timedelta(days=stale) if stale else None); return pd.Series(v.values, index=days, dtype=float)

def flag(cond, *need):
    """1/0 where every input exists, NaN otherwise."""
    ok = np.ones(len(cond), bool)
    for x in need: ok &= np.isfinite(np.asarray(x, float))
    return pd.Series(np.where(ok, np.asarray(cond, float), np.nan), index=cond.index)

def above_avg(m, n): a = m.rolling(n, min_periods=n).mean(); return flag(m > a, m, a)

def tw_forms(tw, firms):
    """(a1, a2, a3) by revenue month for one basket; growth = log(3-month revenue / the same 3 months a year before, ly column)."""
    g = tw[tw.firm.isin(firms) & tw.revenue.gt(0) & tw.ly.gt(0)].drop_duplicates(["firm", "month"])
    if not len(g): return None
    s = g.groupby(pd.PeriodIndex(g.month, freq="M"))[["revenue", "ly"]].sum(); s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    r3 = s.rolling(3, min_periods=3).sum(); gr = np.log(r3.revenue / r3.ly); acc = gr - gr.shift(3); peak = acc.rolling(6, min_periods=6).max()
    return pd.DataFrame({"a1": flag(acc > 0, acc), "a2": flag(gr > 0, gr), "a3": flag((acc >= 0) & (acc >= .5 * peak), acc, peak)})

def build(d, e_scores):
    """-> forms (decision, stock), watcher averages (decision, stock x A..E), MU state table."""
    cal = calendar(d); days = decisions(cal); px = d["px"]; adj = {t: px[t].adj.reindex(cal) for t in px if t != "HG_F"}
    mon = {t: asof(adj[t], days) for t in adj}; vix = asof(px["IDX_VIX"].close, days)
    spy10 = above_avg(mon["SPY"], 10); vix12 = vix.rolling(12, min_periods=12).mean(); d3 = flag(vix < vix12, vix, vix12)
    def sec_of(t):                                     # ITB starts 2006: XLY until it has the history needed
        f = SECTOR[t]; r63 = (adj[f] / adj[f].shift(63) - 1).reindex(days); a = above_avg(mon[f], 10)
        if f == "ITB": r2 = (adj["XLY"] / adj["XLY"].shift(63) - 1).reindex(days); r63 = r63.fillna(r2); a = a.fillna(above_avg(mon["XLY"], 10))
        return r63, a
    crack = ((2 * 42 * d["gas"] + 42 * d["ho"]) / 3 - d["wti"]).dropna(); ck = asof(crack, days - pd.Timedelta(days=7), 14).set_axis(days)
    copper = asof(px["HG_F"].close, days, 14); rate = asof(d["mortgage"], days, 21)
    twf = {t: [tw_forms(d["tw"], s) for s in ss] for t, ss in TWSER.items()}
    out = []
    for t in STOCKS:
        f = pd.DataFrame(index=days); price = adj[t].reindex(days); F = {}; DT = {}
        if t in twf:                                   # revenue of month M-1 is published by the 10th of M
            want = days.to_period("M") - 1
            for i, q in enumerate(twf[t]):
                for k in ("a1", "a2", "a3"):
                    F[f"{k}_{i}"] = pd.Series(q[k].reindex(want).values, index=days) if q is not None else pd.Series(np.nan, days)
                    DT[f"{k}_{i}"] = pd.Series((want + 1).to_timestamp() + pd.Timedelta(days=9), index=days)
        level = dict(FCX=(copper, False), VLO=(ck, False), DHI=(rate, True)).get(t)
        if level:
            s, mortgage = level
            for k, n in zip(("a1_0", "a2_0", "a3_0"), (3, 6, 12)):
                F[k] = flag(s < s.shift(n), s, s.shift(n)) if mortgage else above_avg(s, n)
                DT[k] = pd.Series(days - pd.Timedelta(days=7) if t == "VLO" else days, index=days)
        z = d["fund"][t].assign(filed=lambda q: pd.to_datetime(q.filed).astype("datetime64[ns]")).sort_values(["filed", "q_end"])
        m = pd.merge_asof(pd.DataFrame({"D": days.astype("datetime64[ns]")}), z[["filed", "rev_acc", "dgm", "rev_sue"]], left_on="D", right_on="filed", tolerance=pd.Timedelta(days=200), allow_exact_matches=False)
        for k, c in (("b1", "rev_acc"), ("b2", "dgm"), ("b3", "rev_sue")):
            v = pd.Series(m[c].values.astype(float), index=days); F[k] = flag(v > 0, v); DT[k] = pd.Series(m.filed.values, index=days)
        sr63, s10 = sec_of(t); a = adj[t].ffill(limit=5); r63 = (a / a.shift(63) - 1).reindex(days); r12 = (a.shift(21) / a.shift(252) - 1).reindex(days)
        F["c1"] = above_avg(mon[t], 10); F["c2"] = flag((r63 > 0) & (sr63 > 0), r63, sr63); F["c3"] = flag(r12 > 0, r12)
        F["d1"], F["d2"], F["d3"] = spy10, s10, d3
        for k in ("c1", "c2", "c3", "d1", "d2", "d3"): DT[k] = pd.Series(days, index=days)
        es = e_scores[e_scores.firm == t].set_index("M"); v = es.reindex(days.to_period("M"))
        F["e"] = pd.Series(v.vote.values.astype(float), index=days); DT["e"] = pd.Series(v.date_t.values, index=days)
        f = pd.DataFrame(F, index=days).where(price.notna(), np.nan, axis=0)
        for k, v in DT.items(): f["dt_" + k] = pd.to_datetime(v.values)
        for k in F: f["dt_" + k] = f["dt_" + k].where(f[k].notna())
        f.index.name = "decision"; f["stock"] = t; out.append(f.reset_index())
    forms = pd.concat(out, ignore_index=True).set_index(["decision", "stock"])
    cols = {w: [c for c in forms.columns if not c.startswith("dt_") and (c == "e" if w == "E" else c.startswith(w.lower()) and c != "e")] for w in "ABCDE"}
    W = pd.DataFrame({w: forms[c].mean(axis=1) for w, c in cols.items()})
    s = d["mu"]; mu = pd.DataFrame({"user_share": s.votes_frozen / 3, "user_on": s.best3_on_frozen, "plain": s.plain_on})
    return dict(last=d["last"], forms=forms, W=W, mu=mu.reindex(days))

def returns(d):
    """Daily total-return matrix: REL[day, asset] = level / level at the fill close of the period the day belongs to; period = (fill, next fill]."""
    cal = calendar(d); days = decisions(cal); px = d["px"]
    days = days[cal.searchsorted(days, side="right") < len(cal)]; fill = cal[cal.searchsorted(days, side="right")]
    days, fill = days[fill < cal[-1]], fill[fill < cal[-1]]; end = fill[1:].append(pd.DatetimeIndex([cal[-1]]))
    P = pd.DataFrame({t: px[t].adj.reindex(cal) for t in STOCKS + PARK + FUNDS}); obs = P.notna(); P = P.ffill()
    REL = []; dd = []; pid = []
    fi, en = cal.get_indexer(fill), cal.get_indexer(end); V = P.values; col = {t: j for j, t in enumerate(P.columns)}
    for k, (a, b) in enumerate(zip(fi, en)):
        with np.errstate(all="ignore"): rel = V[a + 1:b + 1] / V[a]
        rel = np.where(np.isfinite(rel), rel, 1.0)
        pk = [col[t] for t in PARK]; have = np.isfinite(V[a, pk])                         # GLD starts November 2004
        park = rel[:, [j for j, h in zip(pk, have) if h]].mean(1)
        REL.append(np.column_stack([rel[:, [col[t] for t in STOCKS]], park, rel[:, [col[t] for t in FUNDS]]])); dd.append(cal[a + 1:b + 1].values); pid += [k] * (b - a)
    REL = np.vstack(REL); pid = np.array(pid)
    live = obs[STOCKS].reindex(days).values & obs[STOCKS].reindex(fill).values
    r = P[STOCKS].where(obs[STOCKS]).pct_change(fill_method=None)
    var = ((r.rolling(60, min_periods=60).var() + r.rolling(252, min_periods=60).var()) / 2).reindex(days).values
    return dict(last=d["last"], D=days, fill=fill, end=end, days=pd.DatetimeIndex(np.concatenate(dd)), pid=pid, REL=REL, live=live, var=var, assets=ASSETS)

def main(see=2019):
    guard.check_see(see); guard.BUILD.mkdir(exist_ok=True)
    import score_e
    d = load(see); p = guard.BUILD / "e_scores.pkl"; es = pd.read_pickle(p) if p.exists() else None
    if es is None or es.attrs.get("last") != str(d["last"].date()): es = score_e.main(see)
    v = build(d, es); pd.to_pickle(v, guard.BUILD / "votes.pkl"); pd.to_pickle(returns(d), guard.BUILD / "returns.pkl")
    cov = v["W"].notna(); first = {w: cov[w][cov[w]].reset_index().groupby("stock").decision.min().dt.strftime("%Y-%m") for w in "ABCDE"}
    print("first month with each watcher (decision month):"); print(pd.DataFrame(first).reindex(STOCKS).fillna("-").to_string())
    f = v["forms"]; print("first month per form family b:", {k: f[k].dropna().reset_index().groupby("stock").decision.min().dt.year.to_dict() for k in ["b3"]})

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--see", type=int, default=2019); main(a.parse_args().see)
