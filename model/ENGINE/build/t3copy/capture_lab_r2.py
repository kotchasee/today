"""Capture Lab round 2 (protocol section 'รอบ 2'): MOPS memory revenue acceleration, P1 2003-2016 / P2 2017-2026."""
from pathlib import Path
import numpy as np
import pandas as pd

from capture_lab import simulate, stats, yearly
from capture_lab_data import us_prices, asia_prices

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/capture_lab/round2"
PERIODS = {"P1_2003_2016": ("2003-01-01", "2016-12-31"), "P2_2017_2026": ("2017-01-01", "2026-11-30")}


def revenue_acc():
    d = pd.read_csv(ROOT / "data/mops_memory_revenue.csv", dtype={"ticker": str}, parse_dates=["available_date"])
    d["m"] = pd.PeriodIndex(d.revenue_month, freq="M")
    acc, avail = {}, {}
    for t, g in d.groupby("ticker"):
        s = g.set_index("m").revenue_ntd_thousand.astype(float)
        s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
        r3 = s.rolling(3).sum()
        yoy3 = np.log(r3 / r3.shift(12))
        acc[t] = yoy3 - yoy3.shift(3)
        avail[t] = g.set_index("m").available_date
    return pd.DataFrame(acc), pd.DataFrame(avail)


def asof_acc(dates, acc, avail):
    rows = []
    for t in dates:
        row = {}
        for tk in acc.columns:
            ok = avail[tk].dropna()
            ok = ok[ok <= t]
            if ok.empty:
                continue
            m = ok.index.max()
            if (pd.Period(t, freq="M") - m).n > 3:
                continue
            v = acc[tk].get(m, np.nan)
            if pd.notna(v):
                row[tk] = v
        rows.append(row)
    f = pd.DataFrame(rows, index=dates)
    out = pd.DataFrame(index=dates)
    out["acc_nanya"] = f.get("2408")
    n = f.notna().sum(axis=1)
    out["acc_mem"] = f.mean(axis=1).where(n >= 3)
    out["acc_n"] = n
    for c in f.columns:
        out["acc_" + c] = f[c]
    return out


def month_decisions(cal, start, end):
    s = pd.Series(cal, index=cal)
    dec = pd.DatetimeIndex(s.groupby([cal.year, cal.month]).max().values)
    pos = {d: i for i, d in enumerate(cal)}
    fills = pd.DatetimeIndex([cal[pos[d] + 1] if pos[d] + 1 < len(cal) else pd.NaT for d in dec])
    keep = (dec >= start) & (dec <= end) & ~fills.isna()
    return dec[keep], fills[keep]


def signals(f):
    s = pd.DataFrame(index=f.index)
    def rule(cond, need):
        return np.where(need.isna().any(axis=1), np.nan, cond.astype(float))
    s["R2A_nanya"] = rule(f.acc_nanya > 0, f[["acc_nanya"]])
    s["R2B_mem"] = rule(f.acc_mem > 0, f[["acc_mem"]])
    s["R4B_mem_and_trend"] = rule((f.acc_mem > 0) & (f.own_ma10 > 0), f[["acc_mem", "own_ma10"]])
    s["TREND"] = rule(f.own_ma10 > 0, f[["own_ma10"]])
    s["HOLD"] = 1.0
    return s


def run(name, daily, level, cal, risky, alt_label, acc, avail, lag_days=0):
    rows, eqs, yrs, sigs_all = [], {}, {}, []
    for pname, (a, b) in PERIODS.items():
        dec, fills = month_decisions(cal, a, b)
        f = asof_acc(dec - pd.Timedelta(days=lag_days), acc, avail)
        f.index = dec
        f["own_ma10"] = np.log(level / level.rolling(210).mean()).reindex(dec).values
        sg = signals(f)
        sigs_all.append(sg.join(f).assign(period=pname))
        for cost in [0.001, 0.0025]:
            for alt in ["alt", "cash"]:
                for c in sg.columns:
                    if c == "HOLD" and alt == "cash":
                        continue
                    e, n, _ = simulate(daily, sg[c], fills, risky, alt, cost)
                    e = e.loc[: pd.Timestamp(b) + pd.Timedelta(days=40)]
                    key = f"{pname}|{c}|{alt_label if alt == 'alt' else 'cash'}|{int(cost*1e4)}bp"
                    rows.append({"asset": name, "period": pname, "model": c,
                                 "reserve": alt_label if alt == "alt" else "cash", "cost_bp": int(cost * 1e4),
                                 "first": e.index[0].date(), "last": e.index[-1].date(), "switches": n,
                                 "pct_in": float(np.nanmean(pd.Series(sg[c]).ffill())), **stats(e)})
                    eqs[key] = e; yrs[key] = yearly(e)
    return pd.DataFrame(rows), pd.DataFrame(eqs), pd.DataFrame(yrs), pd.concat(sigs_all)


def gates(summ, yrs, asset, period, model, reserve):
    s = summ[(summ.asset == asset) & (summ.period == period) & (summ.cost_bp == 25)]
    h = s[(s.model == "HOLD")].iloc[0]
    m = s[(s.model == model) & (s.reserve == reserve)].iloc[0]
    ym = yrs[f"{period}|{model}|{reserve}|25bp"]; yh = yrs[f"{period}|HOLD|{h.reserve}|25bp"]
    diff = (ym - yh).dropna()
    return {"asset": asset, "period": period, "model": model, "reserve": reserve,
            "end_model": m.end100, "end_hold": h.end100, "dd_model": m.maxDD, "dd_hold": h.maxDD,
            "a_wealth": m.end100 > h.end100, "b_dd": m.maxDD >= 0.8 * h.maxDD,
            "years": len(diff), "years_lose_gt10pp": int((diff < -0.10).sum()),
            "years_beat_or_tie": int((diff >= -0.005).sum()), "c_years": int((diff < -0.10).sum()) <= 3}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    acc, avail = revenue_acc()
    adj = us_prices()
    daily = pd.DataFrame({"MU": np.log(adj.MU).diff(), "alt": np.log(adj.SPY).diff()})
    irx = adj["^IRX"].ffill() / 100
    gap = pd.Series(daily.index, index=daily.index).diff().dt.days.fillna(1)
    daily["cash"] = np.log1p(irx.reindex(daily.index).ffill().shift(1) * gap / 365)
    daily = daily.dropna(subset=["MU"])
    cal = daily.index
    res = [run("MU", daily, adj.MU, cal[cal >= "1995-01-01"], "MU", "SPY", acc, avail)]
    asia = asia_prices()
    for stock, idx, nm in [("000660.KS", "^KS11", "SKhynix"), ("2408.TW", "^TWII", "Nanya")]:
        pair = asia[[stock, idx]].dropna()
        d = pd.DataFrame({stock: np.log(pair[stock]).diff(), "alt": np.log(pair[idx]).diff(), "cash": 0.0})
        res.append(run(nm, d, pair[stock], pair.index, stock, idx, acc, avail))
    summ = pd.concat([r[0] for r in res], ignore_index=True)
    yrs = {}
    for r, nm in zip(res, ["MU", "SKhynix", "Nanya"]):
        r[2].to_csv(OUT / f"{nm}_yearly.csv"); r[1].to_csv(OUT / f"{nm}_equity.csv"); r[3].to_csv(OUT / f"{nm}_signals.csv")
        yrs[nm] = r[2]
    summ.to_csv(OUT / "summary.csv", index=False)
    g = []
    for nm in yrs:
        rv = summ[summ.asset == nm].query("model=='HOLD'").reserve.iloc[0]
        for p in PERIODS:
            for mdl in ["R2A_nanya", "R2B_mem", "R4B_mem_and_trend", "TREND"]:
                for reserve in [rv, "cash"]:
                    g.append(gates(summ, yrs[nm], nm, p, mdl, reserve))
    g = pd.DataFrame(g); g.to_csv(OUT / "gates.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ[summ.cost_bp == 25].round(3).to_string())
    print(g.round(3).to_string())
