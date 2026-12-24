"""Round 8: whole-picture combination study (protocol section 'รอบ 8').

Monthly decisions (last MU session of month), fills next US close. Features grouped into families,
each analysed separately (era IC), then combined walk-forward (expanding window, label embargo)
by five methods. Out-of-sample decisions 2008-01 .. 2026-11. Reserve asset: SPY.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from capture_lab import simulate, stats, yearly
from capture_lab_data import us_prices, asia_prices
from capture_lab_r2 import revenue_acc, month_decisions

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/combo_lab"

# family -> list of (feature, prior sign). Prior sign = expected direction for MU-minus-SPY, set before results.
FAMILIES = {
    "trend": [("mu_ma10", 1), ("mu_mom3", 1), ("mu_mom6", 1), ("mu_mom12_1", 1)],
    "sector": [("sox_ma10", 1), ("mu_rel_sox63", 1)],
    "asia": [("hynix_mom3", 1), ("samsung_mom3", 1), ("winbond_mom3", 1), ("nanya_mom3", 1), ("krw_mom3", -1)],
    "revenue": [("acc_mem", 1), ("acc_nanya", 1), ("yoy_mem", 1), ("mom3_mem", 1)],
    "risk": [("vix_chg1", -1), ("vix_level", 1), ("tnx_chg3", -1), ("dollar_mom3", -1), ("copper_mom3", 1), ("spy_ma10", 1)],
    "reversal": [("mu_ret36", -1), ("mu_dd252", -1)],
}
FEATS = [f for fam in FAMILIES.values() for f, _ in fam]


def build_panel(decision_cutoff=None):
    adj = us_prices()
    asia = asia_prices()
    ctx = pd.read_csv(ROOT / "data/context_market_close.csv", parse_dates=["date"])
    ctxc = ctx.pivot(index="date", columns="symbol", values="close")
    daily = pd.DataFrame({"MU": np.log(adj.MU).diff(), "alt": np.log(adj.SPY).diff()}).dropna(subset=["MU"])
    cal = daily.index[daily.index >= "2000-01-01"]
    if decision_cutoff is None:
        dec, fills = month_decisions(cal, "2003-01-01", "2026-11-30")
    else:
        # The caller validates the final session against the exchange calendar.
        cutoff = pd.Timestamp(decision_cutoff)
        cal = cal[cal <= cutoff]
        if cal[-1] != cutoff:
            raise ValueError("missing MU decision close")
        dec, fills = month_decisions(cal, "2003-01-01", cutoff)
        dec = dec.append(pd.DatetimeIndex([cutoff]))
        fills = fills.append(pd.DatetimeIndex([pd.NaT]))
        adj, asia, ctxc, daily = [x.loc[:cutoff] for x in (adj, asia, ctxc, daily)]
    p = pd.DataFrame(index=dec)
    p["fill"] = fills
    mu, sp = adj.MU, adj.SPY
    sox = ctxc["^SOX"].dropna()
    def at(s, lag=0):
        return s.reindex(dec - pd.Timedelta(days=lag), method="ffill").values
    lm = np.log(mu)
    p["mu_ma10"] = at(np.log(mu / mu.rolling(210).mean()))
    p["mu_mom3"] = at(lm - lm.shift(63)); p["mu_mom6"] = at(lm - lm.shift(126))
    p["mu_mom12_1"] = at(lm.shift(21) - lm.shift(252))
    p["mu_ret36"] = at(lm - lm.shift(756)); p["mu_dd252"] = at(lm - np.log(mu.rolling(252).max()))
    p["sox_ma10"] = at(np.log(sox / sox.rolling(210).mean()))
    p["mu_rel_sox63"] = at(np.log(mu.reindex(sox.index, method="ffill") / sox).diff(63))
    def asia_mom(s):
        s = s.dropna(); return at(np.log(s / s.shift(63)), lag=1)
    p["hynix_mom3"] = asia_mom(asia["000660.KS"]); p["nanya_mom3"] = asia_mom(asia["2408.TW"])
    p["samsung_mom3"] = asia_mom(ctxc["005930.KS"]); p["winbond_mom3"] = asia_mom(ctxc["2344.TW"])
    p["krw_mom3"] = asia_mom(ctxc["KRW=X"])
    vix = ctxc["^VIX"].dropna()
    p["vix_level"] = at(vix); p["vix_chg1"] = at(np.log(vix / vix.shift(21)))
    tnx = ctxc["^TNX"].dropna(); p["tnx_chg3"] = at(tnx - tnx.shift(63))
    dx = ctxc["DX-Y.NYB"].dropna(); p["dollar_mom3"] = at(np.log(dx / dx.shift(63)))
    hg = ctxc["HG=F"].dropna(); p["copper_mom3"] = at(np.log(hg / hg.shift(63)))
    p["spy_ma10"] = at(np.log(sp / sp.rolling(210).mean()))
    # revenue (official MOPS, available 10th of next month)
    acc, avail = revenue_acc()
    d = pd.read_csv(ROOT / "data/mops_memory_revenue.csv", dtype={"ticker": str})
    d["m"] = pd.PeriodIndex(d.revenue_month, freq="M")
    yo, m3 = {}, {}
    for t, g in d.groupby("ticker"):
        s = g.set_index("m").revenue_ntd_thousand.astype(float)
        s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
        r3 = s.rolling(3).sum(); yo[t] = np.log(r3 / r3.shift(12)); m3[t] = np.log(r3 / r3.shift(3))
    yo, m3 = pd.DataFrame(yo), pd.DataFrame(m3)
    rows = []
    for t in dec:
        r = {}
        for tk in acc.columns:
            av = avail[tk].dropna(); av = av[av <= t]
            if av.empty: continue
            m = av.index.max()
            if (pd.Period(t, freq="M") - m).n > 3: continue
            r[("acc", tk)] = acc[tk].get(m, np.nan); r[("yoy", tk)] = yo[tk].get(m, np.nan); r[("m3", tk)] = m3[tk].get(m, np.nan)
        rows.append(r)
    rv = pd.DataFrame(rows, index=dec)
    for k, nm in [("acc", "acc_mem"), ("yoy", "yoy_mem"), ("m3", "mom3_mem")]:
        sub = rv[[c for c in rv.columns if c[0] == k]]
        p[nm] = sub.mean(axis=1).where(sub.notna().sum(axis=1) >= 3)
    p["acc_nanya"] = rv.get(("acc", "2408"))
    # labels: fill -> next fill (1m) and fill -> 3rd next fill (3m), MU minus SPY
    nxt = list(fills[1:]) + [pd.NaT]
    nxt3 = list(fills[3:]) + [pd.NaT] * 3
    def lr(s, a, b):
        return np.log(s.reindex(pd.DatetimeIndex(b)).values / s.reindex(pd.DatetimeIndex(a)).values)
    p["y1"] = lr(mu, fills, nxt) - lr(sp, fills, nxt)
    p["y3"] = lr(mu, fills, nxt3) - lr(sp, fills, nxt3)
    p["mu_fill"] = mu.reindex(fills).values
    p["mu_fill3"] = mu.reindex(pd.DatetimeIndex(nxt3)).values
    p["spy_r3"] = lr(sp, fills, nxt3)
    return p, daily


def era_ic(p):
    eras = {"2003_2010": ("2003", "2010"), "2011_2016": ("2011", "2016"), "2017_2026": ("2017", "2026")}
    rows = []
    for fam, items in FAMILIES.items():
        for f, sgn in items:
            r = {"family": fam, "feature": f, "prior_sign": sgn}
            for e, (a, b) in eras.items():
                sub = p.loc[a:b]
                for y in ["y1", "y3"]:
                    x = sub[[f, y]].dropna()
                    r[f"{e}_{y}"] = x.corr(method="spearman").iloc[0, 1] if len(x) > 12 else np.nan
                r[f"{e}_n"] = int(sub[f].notna().sum())
            ics = [r[f"{e}_y3"] for e in eras]
            r["same_sign_as_prior_all_eras_y3"] = all(np.sign(v) == sgn for v in ics if pd.notna(v))
            rows.append(r)
    return pd.DataFrame(rows)


def zscore_train(train, test, cols):
    mu_, sd = train[cols].mean(), train[cols].std().replace(0, np.nan)
    return ((train[cols] - mu_) / sd).clip(-3, 3), ((test[cols] - mu_) / sd).clip(-3, 3)


def walk_forward(p, target="y3", embargo=3, min_train=60, start="2008-01-01"):
    out = []
    idx = p.index
    for i, t in enumerate(idx):
        if t < pd.Timestamp(start):
            continue
        tr = p.iloc[: max(i - embargo, 0)].dropna(subset=[target])
        if len(tr) < min_train:
            continue
        te = p.iloc[[i]]
        row = {"decision": t}
        # family composites (prior-signed, equal within family). Missing features are skipped.
        ztr, zte = zscore_train(tr, te, FEATS)
        fam_tr, fam_te = pd.DataFrame(index=tr.index), pd.DataFrame(index=te.index)
        for fam, items in FAMILIES.items():
            cols = [f for f, _ in items]; sg = pd.Series({f: s for f, s in items})
            fam_tr[fam] = (ztr[cols] * sg).mean(axis=1); fam_te[fam] = (zte[cols] * sg).mean(axis=1)
            row["fam_" + fam] = float(fam_te[fam].iloc[0]) if pd.notna(fam_te[fam].iloc[0]) else np.nan
        # M1 equal-weight of available family composites
        row["M1_equal"] = float(fam_te.mean(axis=1).iloc[0])
        # M4 weights = trailing 60-row Spearman IC of each family on target, shrunk 50% to equal, negatives floored at 0
        recent = fam_tr.join(tr[target]).iloc[-60:]
        ics = recent.corr(method="spearman")[target].drop(target).fillna(0)
        w = 0.5 * ics.clip(lower=0) + 0.5 * (1 / len(ics))
        w = w / w.sum()
        row["M4_icweight"] = float((fam_te.fillna(0) * w).sum(axis=1).iloc[0])
        for fam in w.index:
            row["w_" + fam] = float(w[fam])
        # M6 (added after first run, labelled): expanding-window IC weights (all past rows), floored at 0
        allic = fam_tr.join(tr[target]).corr(method="spearman")[target].drop(target).fillna(0).clip(lower=0)
        w6 = allic / allic.sum() if allic.sum() > 0 else allic * 0 + 1 / len(allic)
        row["M6_expanding_ic"] = float((fam_te.fillna(0) * w6).sum(axis=1).iloc[0])
        for fam in w6.index:
            row["w6_" + fam] = float(w6[fam])
        # M2 ridge on all z features (missing -> 0 = training mean)
        X, Xt = ztr.fillna(0), zte.fillna(0)
        y = tr[target]
        rg = Ridge(alpha=50.0).fit(X, y)
        row["M2_ridge"] = float(rg.predict(Xt)[0])
        # M3 shallow boosting
        gb = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0)
        gb.fit(X, y)
        row["M3_boost"] = float(gb.predict(Xt)[0])
        out.append(row)
    w = pd.DataFrame(out).set_index("decision")
    # M5: average of standardized (by own past) predictions of M1..M4
    for m in ["M1_equal", "M2_ridge", "M3_boost", "M4_icweight"]:
        s = w[m]
        w[m + "_z"] = (s - s.expanding(12).mean().shift(1)) / s.expanding(12).std().shift(1)
    w["M5_stack"] = w[[m + "_z" for m in ["M1_equal", "M2_ridge", "M3_boost", "M4_icweight"]]].mean(axis=1)
    return w


def positions(pred, kind):
    if kind == "binary":
        return (pred > 0).astype(float)
    # graded: percentile of prediction among its own past values (expanding), maps to 0..1
    r = pred.expanding(24).apply(lambda v: (v[:-1] < v[-1]).mean() if len(v) > 1 else np.nan, raw=True)
    return r.fillna(0.5).round(2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, daily = build_panel()
    p.to_csv(OUT / "panel.csv")
    ic = era_ic(p); ic.to_csv(OUT / "family_ic.csv", index=False)
    res = {}
    for target in ["y1", "y3"]:
        w = walk_forward(p, target=target, embargo=1 if target == "y1" else 3)
        w.to_csv(OUT / f"predictions_{target}.csv")
        res[target] = w
    rows, yrs, eqs = [], {}, {}
    fills = p.fill
    for target, w in res.items():
        dec = w.index
        for m in ["M1_equal", "M2_ridge", "M3_boost", "M4_icweight", "M5_stack", "M6_expanding_ic"]:
            pred = w[m] if m != "M5_stack" else w[m]
            if m != "M5_stack" and m + "_z" in w:  # threshold at 0 for raw; stack already centred
                pass
            for kind in ["binary", "graded"]:
                pos = positions(pred, kind)
                pos = pos.where(pred.notna())
                key = f"{target}|{m}|{kind}"
                e, n, _ = simulate(daily, pos, fills.reindex(dec), "MU", "alt", 0.0025)
                e = e.loc[:"2026-12-04"]
                yrs[key] = yearly(e); eqs[key] = e
                # direction hit-rate of the model's predicted sign vs realized y
                y = p.loc[dec, target]
                ok = pred.notna() & y.notna()
                rows.append({"target": target, "model": m, "position": kind, "switch_events": n,
                             "dir_hit": float((np.sign(pred[ok]) == np.sign(y[ok])).mean()),
                             "always_up_hit": float((y[ok] > 0).mean()), "ic": float(pred[ok].corr(y[ok], method="spearman")),
                             **stats(e)})
    e, n, _ = simulate(daily, pd.Series(1.0, index=res["y1"].index), fills.reindex(res["y1"].index), "MU", "alt", 0.0025)
    e = e.loc[:"2026-12-04"]; yrs["HOLD"] = yearly(e); eqs["HOLD"] = e
    rows.append({"target": "-", "model": "HOLD", "position": "-", **stats(e)})
    summ = pd.DataFrame(rows)
    yr = pd.DataFrame(yrs)
    d = yr.sub(yr.HOLD, axis=0)
    summ["years_lose_gt1pp"] = [int((d[k] < -0.01).sum()) if k in d else 0 for k in
                               [f"{r.target}|{r.model}|{r.position}" if r.model != "HOLD" else "HOLD" for r in summ.itertuples()]]
    summ["years_win_gt1pp"] = [int((d[k] > 0.01).sum()) if k in d else 0 for k in
                              [f"{r.target}|{r.model}|{r.position}" if r.model != "HOLD" else "HOLD" for r in summ.itertuples()]]
    summ.to_csv(OUT / "summary.csv", index=False); yr.to_csv(OUT / "yearly.csv"); pd.DataFrame(eqs).to_csv(OUT / "equity.csv")
    # 3-month price accuracy: P_fill * exp(pred_y3 + realised SPY 3m is NOT known) -> use pred of MU-SPY + SPY past mean? keep pure:
    # price forecast = MU_fill * exp(pred_y3 + mean SPY 3m log return in training window) ; compare to random walk.
    w = res["y3"]; acc = []
    for m in ["M1_equal", "M2_ridge", "M3_boost", "M4_icweight"]:
        pass
    w2 = w.join(p[["mu_fill", "mu_fill3", "spy_r3", "y3"]])
    spy_drift = p.spy_r3.expanding(60).mean().shift(3).reindex(w2.index)
    for m in ["M2_ridge", "M3_boost"]:
        est = w2.mu_fill * np.exp(w2[m] + spy_drift)
        ok = est.notna() & w2.mu_fill3.notna()
        ape = (est[ok] / w2.mu_fill3[ok] - 1).abs() * 100
        rw = (w2.mu_fill[ok] / w2.mu_fill3[ok] - 1).abs() * 100
        drift = (w2.mu_fill[ok] * np.exp(p.y3.expanding(60).mean().shift(3).reindex(w2.index)[ok] + spy_drift[ok]) / w2.mu_fill3[ok] - 1).abs() * 100
        acc.append({"model": m, "n": int(ok.sum()), "median_ape_3m": ape.median(), "rw_median_ape": rw.median(),
                    "hist_drift_median_ape": drift.median(), "log_mae": np.log(est[ok] / w2.mu_fill3[ok]).abs().mean(),
                    "rw_log_mae": np.log(w2.mu_fill[ok] / w2.mu_fill3[ok]).abs().mean()})
    pd.DataFrame(acc).to_csv(OUT / "price_accuracy_3m.csv", index=False)
    pd.set_option("display.width", 250)
    print(ic.round(2).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    print(pd.DataFrame(acc).round(3).to_string(index=False))
    print((d * 100).round(1).to_string())


if __name__ == "__main__":
    main()
