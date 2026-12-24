"""US panel with fundamentals + Taiwan links -> us_panel.pkl. Reuses the panel block of us.py and the matrix block of panel.py."""
import sys, json, bisect
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parent
if not (R / "tw_mat.npz").exists():
    ns = {"__file__": str(HERE / "panel.py"), "__name__": "__main__"}; exec(compile((HERE / "panel.py").read_text().split("# ---- revenue features")[0].replace("ProcessPoolExecutor", "ThreadPoolExecutor"), "panel.py", "exec"), ns)
    np.savez_compressed(R / "tw_mat.npz", CUM=ns["CUM"].astype(np.float32), OBS=ns["OBS"], VAL=ns["VAL"].astype(np.float32), firms=np.array(ns["firms"]), cal=ns["cal"].values)
sys.argv = ["x"]; exec(compile((HERE / "us.py").read_text().split("U = pd.concat(rows, ignore_index=True)")[0].replace("Path(__file__).resolve().parent.parent", f'Path("{R}")'), "us.py", "exec"))
U = pd.concat(rows, ignore_index=True); U["date_t"] = [cal[i - 1] for i in U.e]
# ---- fundamentals: one record per 10-Q/10-K ----
D = pd.Timestamp; REVT = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"]
COGT = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]
def load(j, tag, u="USD"):
    r = [x for x in j.get(tag, {}).get(u, []) if x["form"].split("/")[0] in ("10-Q", "10-K") and not x["form"].endswith("/A")]; d = pd.DataFrame(r)
    if d.empty: return d
    d["end"] = pd.to_datetime(d.end); d["filed"] = pd.to_datetime(d.filed)
    if "start" in d: d["days"] = (d.end - pd.to_datetime(d.start)).dt.days
    return d
def flow(j, tags):
    """{accn: (q_end, filed, value, prior-year value)} using figures printed in the same filing; first tag that works per filing"""
    out = {}
    for tag in tags:
        d = load(j, tag)
        if d.empty or "days" not in d: continue
        nine = {}
        for a, g in d.sort_values("filed").groupby("accn", sort=False):
            for _, x in g[g.days.between(258, 292)].iterrows(): nine.setdefault(x.end, x.val)
        for a, g in d.groupby("accn"):
            if a in out: continue
            f = g.filed.iloc[0]; q = g[g.days.between(80, 105)]; y = g[g.days.between(350, 380)]
            if g.form.iloc[0].startswith("10-Q"):
                q = q[(f - q.end).dt.days <= 140]
                if q.empty: continue
                e = q.end.max(); v = q[q.end == e].val.iloc[-1]; p = g[g.days.between(80, 105) & (e - g.end).dt.days.between(350, 380)]; out[a] = (e, f, v, p.val.iloc[-1] if len(p) else np.nan)
            else:
                y = y[(f - y.end).dt.days <= 200]
                if y.empty: continue
                e = y.end.max(); v = y[y.end == e].val.iloc[-1]; p = g[g.days.between(350, 380) & (e - g.end).dt.days.between(350, 380)]
                n9 = lambda z: next((nv for ne, nv in nine.items() if 80 <= (z - ne).days <= 105), np.nan)
                out[a] = (e, f, v - n9(e), (p.val.iloc[-1] - n9(p.end.iloc[-1])) if len(p) else np.nan)
    return out
def stock(j, tag):
    d = load(j, tag); 
    if d.empty: return {}
    o = {}
    for a, g in d.groupby("accn"): e = g.end.max(); o[a] = (e, g[g.end == e].val.iloc[-1])
    ser = d.sort_values("filed").drop_duplicates("end"); return o, ser[["end", "filed", "val"]].values
def sue(v):
    v = np.asarray(v, float); o = np.full(len(v), np.nan)
    for i in range(len(v)):
        w = v[max(0, i - 8):i]; w = w[np.isfinite(w)]
        if len(w) >= 6 and w.std(ddof=1) > 0: o[i] = (v[i] - w.mean()) / w.std(ddof=1)
    return o
def firm(t):
    f = R / f"facts/{t}.json"
    if not f.exists(): return None
    j = json.loads(f.read_text()); rv = flow(j, REVT)
    if len(rv) < 4: return None
    cg, gp, oi, ni, rd = flow(j, COGT), flow(j, ["GrossProfit"]), flow(j, ["OperatingIncomeLoss"]), flow(j, ["NetIncomeLoss"]), flow(j, ["ResearchAndDevelopmentExpense"])
    st = {k: stock(j, tg) for k, tg in dict(inv="InventoryNet", at="Assets", eq="StockholdersEquity", ar="AccountsReceivableNetCurrent", dr="ContractWithCustomerLiabilityCurrent", dr2="DeferredRevenueCurrent").items()}
    def bal(k, a, fl):
        if not st[k] or a not in st[k][0]: return np.nan, np.nan
        e, v = st[k][0][a]; c = [x for x in st[k][1] if 350 <= (e - x[0]).days <= 380 and x[1] <= fl]; return v, (c[-1][2] if c else np.nan)
    r = []; nan2 = (None, None, np.nan, np.nan); dv = lambda a, b: a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan
    for a, (e, fl, v, ly) in rv.items():
        c, g, o, n, d = (x.get(a, nan2) for x in (cg, gp, oi, ni, rd)); G, Gl = g[2], g[3]
        if not np.isfinite(G): G = v - c[2]
        if not np.isfinite(Gl): Gl = ly - c[3]
        C, Cl = v - G, ly - Gl; iv, ivl = bal("inv", a, fl); at, atl = bal("at", a, fl); eq, _ = bal("eq", a, fl); ar, arl = bal("ar", a, fl); dr, drl = bal("dr", a, fl)
        if not np.isfinite(drl): dr, drl = bal("dr2", a, fl)
        yo = dv(v, ly) - 1
        r.append(dict(q_end=e, filed=fl, rev_yoy=yo, dr_=v - ly, dn_=n[2] - n[3], gm=dv(G, v), dgm=dv(G, v) - dv(Gl, ly), om=dv(o[2], v), dom=dv(o[2], v) - dv(o[3], ly), rd_int=dv(d[2], v), inv_chg=dv(iv, C) - dv(ivl, Cl),
                      inv_gap=dv(iv, ivl) - 1 - yo, ar_gap=dv(ar, arl) - 1 - yo, dr_yoy=dv(dr, drl) - 1, at_growth=dv(at, atl) - 1, roe=dv(n[2], eq), gpa=dv(G, at)))
    z = pd.DataFrame(r).sort_values(["filed", "q_end"]).drop_duplicates("q_end", keep="first"); z["rev_acc"] = z.rev_yoy - z.rev_yoy.shift(1); z["rev_sue"] = sue(z.dr_); z["ni_sue"] = sue(z.dn_); z["firm"] = t
    return z.drop(columns=["dr_", "dn_"])
Fd = pd.concat([z for z in map(firm, sorted(U.firm.unique())) if z is not None]).sort_values("filed")
U = U.sort_values("date_t"); U = pd.merge_asof(U, Fd, left_on="date_t", right_on="filed", by="firm", tolerance=pd.Timedelta(days=200)); U["age"] = (U.date_t - U.filed).dt.days
ea = pd.read_csv(S / "ear_events.csv", parse_dates=["day0"]).rename(columns={"ticker": "firm"})[["firm", "day0", "ear"]].sort_values("day0"); ea["k"] = ea.day0 + pd.Timedelta(days=3)
U = pd.merge_asof(U, ea, left_on="date_t", right_on="k", by="firm", tolerance=pd.Timedelta(days=100)); col = {f: i for i, f in enumerate(tk)}
i0 = cal.searchsorted(U.day0.fillna(cal[0])); U["drift_since"] = np.where(U.day0.notna(), CUM[U.e.values - 1, U.firm.map(col).values] - CUM[np.minimum(i0 + 1, NT - 1), U.firm.map(col).values], np.nan)
sm = pd.read_csv(R.parent / "LAZY/pairs.csv", parse_dates=["filing_date"]).rename(columns={"ticker": "firm"})[["firm", "filing_date", "sim"]].sort_values("filing_date")
U = pd.merge_asof(U.sort_values("date_t"), sm, left_on="date_t", right_on="filing_date", by="firm", tolerance=pd.Timedelta(days=400))
# ---- Taiwan links ----
M = np.load(R / "tw_mat.npz", allow_pickle=True); tc = pd.DatetimeIndex(M["cal"]); tf = list(M["firms"]); P = pd.read_csv(R.parent / "TWREV/rev_panel.csv", dtype={"firm": str})
TECH = ["半導體業", "電腦及週邊設備業", "光電業", "通信網路業", "電子零組件業", "其他電子業"]; ind = P.sort_values("month").groupby("firm").industry.last(); ix = [i for i, f in enumerate(tf) if ind.get(f) in TECH]
TC = M["CUM"][:, ix]; TOB = M["OBS"].cumsum(0)[:, ix]; TVAL = M["VAL"][:, ix]; tn = [tf[i] for i in ix]; lk = {k: np.full(len(U), np.nan) for k in ("tw_sur", "tw_dyoy3", "tw_r21")}
pv = pd.read_pickle(R / "panel.pkl")[["month", "firm", "sur", "dyoy3"]]; PS = pv.pivot(index="month", columns="firm", values="sur").reindex(columns=tn); PY = pv.pivot(index="month", columns="firm", values="dyoy3").reindex(columns=tn); links = {}
for (e, m), g in U.groupby(["e", "month"]):
    t = e - 1; wk = np.arange(t - 5 * 104, t + 1, 5)
    if wk[0] < 1: continue
    tk_i = tc.searchsorted(cal[wk], side="right") - 1; tt = tk_i[-1]; X = np.diff(TC[tk_i], axis=0); live = (TOB[tt] - TOB[max(0, tt - 500)]) > 400
    if live.sum() < 50: continue
    c_ = [col[f] for f in g.firm]; Y = np.diff(CUM[wk][:, c_], axis=0); X = X[:, live]; X = X - X.mean(1, keepdims=True); Y = Y - Y.mean(1, keepdims=True)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9); Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-9); Cc = Y.T @ X / len(X); top = np.argsort(-Cc, 1)[:, :10]; pm = str(pd.Period(m, "M") - 1); nl = np.array(tn)[live]
    r21 = (TC[tt] - TC[tt - 21])[live]; a = PS.loc[pm].values[live] if pm in PS.index else np.full(live.sum(), np.nan); b = PY.loc[pm].values[live] if pm in PY.index else a * np.nan; w = U.index.get_indexer(g.index)
    with np.errstate(all="ignore"): lk["tw_sur"][w] = np.nanmean(np.clip(a, -5, 5)[top], 1); lk["tw_dyoy3"][w] = np.nanmean(np.clip(b, -2, 2)[top], 1); lk["tw_r21"][w] = r21[top].mean(1)
    if m == "2026-12": links = {f: [(nl[k], round(float(Cc[i, k]), 2)) for k in top[i][:5]] for i, f in enumerate(g.firm) if f in ("MU", "NVDA", "AMD", "AVGO", "INTC")}
for k, v in lk.items(): U[k] = v
U.drop(columns=["k"]).to_pickle(R / "us_panel.pkl"); (R / "links_example.json").write_text(json.dumps(links, indent=1)); print("rows", len(U), "months", U.month.min(), U.month.max()); y = U.month.str[:4]
print("non-missing share by year"); print(U.groupby(y)[["rev_yoy", "rev_sue", "ni_sue", "gm", "om", "inv_gap", "dr_yoy", "ear", "sim", "tw_sur"]].apply(lambda x: x.notna().mean()).round(2).loc["2009":].to_string())
print(U[(U.firm == "MU") & (U.month >= "2026-06")][["month", "date_E", "q_end", "filed", "rev_yoy", "rev_sue", "gm", "dgm", "inv_gap", "ear", "sim", "tw_sur", "tw_dyoy3", "tw_r21"]].round(3).to_string()); print(links)
