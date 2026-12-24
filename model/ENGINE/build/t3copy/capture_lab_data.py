"""Capture Lab: point-in-time monthly panel for MU / memory timing (Dec 2026).

Every feature at decision date t (last US trading day of a month) uses only data
observable on or before t. Orders fill at the next US close (t+1 session).
Holding-period return runs from fill close to the next decision's fill close.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def us_prices():
    d = pd.read_csv(ROOT / "data/prices.csv", usecols=["ticker", "date", "adjclose", "close"], parse_dates=["date"])
    adj = d.pivot(index="date", columns="ticker", values="adjclose")
    return adj


def asia_prices():
    d = pd.read_csv(ROOT / "data/memory_peer_close.csv", parse_dates=["date"])
    return d.pivot(index="date", columns="symbol", values="close")


def nanya_revenue():
    d = pd.read_csv(ROOT / "data/nanya_revenue_releases.csv", parse_dates=["publication_date"])
    d["month"] = pd.PeriodIndex(d.revenue_month, freq="M")
    d = d.sort_values("month").drop_duplicates("month", keep="last")
    s = d.set_index("month")
    rev = s.revenue_ntd_thousand.astype(float)
    out = pd.DataFrame({"rev": rev, "pub": s.publication_date})
    full = pd.period_range(out.index.min(), out.index.max(), freq="M")
    out = out.reindex(full)  # 6 months missing in source (2016-02, 2020-07..11): left NaN, never filled
    out["yoy"] = np.log(out.rev / out.rev.shift(12))
    r3 = out.rev.rolling(3).sum()
    out["yoy3"] = np.log(r3 / r3.shift(12))
    out["mom3"] = np.log(r3 / r3.shift(3))
    out["yoy3_acc"] = out.yoy3 - out.yoy3.shift(3)
    return out


def asof_nanya(dates, nan):
    """Latest Nanya month whose publication_date <= decision date (strict: published by that day)."""
    pub = nan.dropna(subset=["yoy3"]).copy()
    pub = pub.reset_index().rename(columns={"index": "month"})
    pub = pub.sort_values("pub")
    rows = []
    for t in dates:
        avail = pub[pub.pub <= t]
        if avail.empty:
            rows.append({})
            continue
        # most recent revenue month among published rows
        r = avail.sort_values("month").iloc[-1]
        if (pd.Period(t, freq="M") - r["month"]).n > 3:  # stale (source gap): treat as missing
            rows.append({})
            continue
        rows.append({"nan_month": str(r["month"]), "nan_pub": r["pub"], "nan_yoy3": r.yoy3,
                     "nan_mom3": r.mom3, "nan_acc": r.yoy3_acc, "nan_yoy": r.yoy})
    f = pd.DataFrame(rows, index=dates)
    return f


def monthly_panel(start="1994-01-01"):
    adj = us_prices()
    asia = asia_prices()
    cal = adj.MU.dropna().index
    cal = cal[cal >= start]
    s = pd.Series(cal, index=cal)
    month_end = s.groupby([cal.year, cal.month]).max().values
    dec = pd.DatetimeIndex(month_end)
    pos = {d: i for i, d in enumerate(cal)}
    fill = pd.DatetimeIndex([cal[pos[d] + 1] if pos[d] + 1 < len(cal) else pd.NaT for d in dec])
    p = pd.DataFrame(index=dec)
    p["fill"] = fill
    p["next_fill"] = list(fill[1:]) + [pd.NaT]
    for tk in ["MU", "SPY", "SOXX", "^IRX"]:
        p[tk] = adj[tk].reindex(dec).values
    a = adj.loc[: cal.max()]
    mu = a.MU
    # price features at t (close of decision day)
    p["mu_ma10"] = np.log(mu.reindex(dec) / mu.rolling(210).mean().reindex(dec))
    p["mu_mom12_1"] = np.log(mu.shift(21).reindex(dec) / mu.shift(252).reindex(dec))
    p["mu_mom6"] = np.log(mu.reindex(dec) / mu.shift(126).reindex(dec))
    p["mu_mom3"] = np.log(mu.reindex(dec) / mu.shift(63).reindex(dec))
    p["mu_mom1"] = np.log(mu.reindex(dec) / mu.shift(21).reindex(dec))
    p["mu_vol63"] = np.log(mu).diff().rolling(63).std().reindex(dec) * np.sqrt(252)
    p["mu_dd252"] = np.log(mu.reindex(dec) / mu.rolling(252).max().reindex(dec))
    so = a.SOXX
    p["soxx_ma10"] = np.log(so.reindex(dec) / so.rolling(210).mean().reindex(dec))
    p["soxx_mom6"] = np.log(so.reindex(dec) / so.shift(126).reindex(dec))
    sp = a.SPY
    p["spy_ma10"] = np.log(sp.reindex(dec) / sp.rolling(210).mean().reindex(dec))
    p["mu_rel_soxx63"] = np.log((mu / so).reindex(dec) / (mu / so).shift(63).reindex(dec))
    p["irx"] = a["^IRX"].reindex(dec).values / 100
    # Asian peers: use last Asian close strictly before US decision date (Asia closes earlier same calendar day,
    # but we use previous calendar day to stay conservative, matching memory_lead).
    for stock, idx, nm in [("000660.KS", "^KS11", "hynix"), ("2408.TW", "^TWII", "nanya")]:
        pair = asia[[stock, idx]].dropna()
        lvl = pair[stock]
        prior = dec - pd.Timedelta(days=1)
        def asof(series):
            return series.reindex(prior, method="ffill").values
        p[f"{nm}_mom3"] = asof(np.log(lvl / lvl.shift(63)))
        p[f"{nm}_mom6"] = asof(np.log(lvl / lvl.shift(126)))
        p[f"{nm}_ma10"] = asof(np.log(lvl / lvl.rolling(210).mean()))
        p[f"{nm}_rel63"] = asof(np.log(pair[stock] / pair[idx]).diff(63))
    nan = nanya_revenue()
    p = p.join(asof_nanya(dec, nan))
    # holding period returns fill -> next_fill (adjusted closes, total return proxy)
    def hold(tk):
        x = adj[tk]
        return np.log(x.reindex(p.next_fill).values / x.reindex(p.fill).values)
    p["r_mu"] = hold("MU")
    p["r_spy"] = hold("SPY")
    p["r_soxx"] = hold("SOXX")
    days = (p.next_fill - p.fill).dt.days
    p["r_cash"] = np.log1p(p.irx.fillna(0) * days / 365.0)
    p["x_mu_spy"] = p.r_mu - p.r_spy
    p["x_mu_cash"] = p.r_mu - p.r_cash
    return p


if __name__ == "__main__":
    p = monthly_panel()
    print(p.shape, p.index.min(), p.index.max())
    print(p.dropna(subset=["nan_yoy3"]).index.min())
    out = ROOT / "results/capture_lab"
    out.mkdir(parents=True, exist_ok=True)
    p.to_csv(out / "monthly_panel.csv")
