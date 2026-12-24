"""State of each watching model at each decision day (last session of the month). Signals only, no portfolio returns.
  python3 -I code/m5_freeze.py   first (build/m5.csv)
  python3 -I code/states.py      -> build/states.csv and a count of how often each state is on
BEST3 state and votes = the MU model's stored state (PORT/mu_state.pkl). Its single votes (Nanya k6, trend, M5 > 0) are recomputed
with the rules of T3/repro_out/t3_run.py on the data copy in build/t3copy and must add up to the stored number."""
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT.parent
import numpy as np, pandas as pd

DATA = ROOT / "build" / "t3copy" / "data"
FIRST, LAST = pd.Timestamp("2003-01-31"), pd.Timestamp("2026-11-30")

def load_raw():
    """All series the states are made from. A test cuts them at a date and recomputes."""
    px = lambda t: pd.read_pickle(WORK / "US500" / "px" / f"{t}.pkl").drop_duplicates("date", keep="last").set_index("date")
    mu = pd.read_csv(DATA / "prices.csv", parse_dates=["date"]).pivot(index="date", columns="ticker", values="adjclose")[["MU", "SPY"]].dropna()
    ctx = pd.read_csv(DATA / "context_market_close.csv", parse_dates=["date"]).pivot(index="date", columns="symbol", values="close")
    asia = pd.read_csv(DATA / "memory_peer_close.csv", parse_dates=["date"]).pivot(index="date", columns="symbol", values="close")
    rev = pd.read_csv(DATA / "mops_memory_revenue.csv", dtype={"ticker": str}, parse_dates=["available_date"])
    return dict(t3=mu, sox=ctx["^SOX"].dropna(), hynix=asia["000660.KS"].dropna(), rev=rev, spy=px("SPY").adj)

def cut(raw, day):
    """Everything dated after day is removed; a revenue figure counts by the day it was published."""
    out = {k: v.loc[:day] for k, v in raw.items() if k != "rev"}
    out["rev"] = raw["rev"][raw["rev"].available_date <= day]
    return out

def decision_days(cal, last=LAST):
    """Last session of each month up to `last` (the caller passes a calendar that reaches the end of that month)."""
    s = pd.Series(cal, index=cal)
    d = pd.DatetimeIndex(s.groupby(cal.to_period("M")).max().values)
    return d[(d >= FIRST) & (d <= last)]

def acc_series(rev, ticker="2408"):
    """3-month year-on-year revenue growth (log) minus its value 3 months earlier, by revenue month."""
    g = rev[rev.ticker == ticker]
    s = g.set_index(pd.PeriodIndex(g.revenue_month, freq="M")).revenue_ntd_thousand.astype(float).sort_index()
    s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    r3 = s.rolling(3).sum(); yoy = np.log(r3 / r3.shift(12))
    return yoy - yoy.shift(3)

def above_10m(level, days):
    """Month-end level above the average of the last 10 month-end levels (the current one included)."""
    m = level.groupby(level.index.to_period("M")).last()
    flag = (m > m.rolling(10).mean()).where(m.rolling(10).count() == 10)
    out = flag.reindex(days.to_period("M"))
    return pd.Series(out.values, index=days).fillna(0).astype(int)

def compute(raw, last=LAST):
    """Return-free states that need only the raw series (no stored model output)."""
    t3 = raw["t3"]; days = decision_days(raw["spy"].index, last)
    acc = acc_series(raw["rev"])
    # PLAIN: the month before the decision month, known from the 10th of the decision month (date rule)
    want = days.to_period("M") - 1
    known = (want + 1).to_timestamp() + pd.Timedelta(days=9) <= days
    nacc = pd.Series(acc.reindex(want).values, index=days).where(known)
    out = pd.DataFrame(index=days)
    out["nanya_month"] = want.astype(str); out["nanya_acc"] = nacc
    out["sox_above"] = above_10m(raw["sox"], days)
    out["spy_above"] = above_10m(raw["spy"], days)
    out["plain_on"] = ((nacc > 0) & (out.sox_above == 1)).astype(int)
    # BEST3 votes 1 and 2 as in t3_run.py
    rev = raw["rev"]; g = rev[rev.ticker == "2408"]
    avail = g.set_index(pd.PeriodIndex(g.revenue_month, freq="M")).available_date.sort_index()
    visible = pd.Series({d: acc.get(avail[avail <= d].index.max(), np.nan) if (avail <= d).any() else np.nan for d in days})
    peak = visible.rolling(6).max()
    out["k6_acc"] = visible; out["k6_peak6"] = peak
    out["k6"] = ((visible >= 0) & (visible >= peak * .5)).astype(int)
    ix = t3.index
    sox = raw["sox"].reindex(ix)
    hx = raw["hynix"].reindex(ix - pd.Timedelta(days=1), method="ffill").set_axis(ix)
    parts = dict(trend_sox_above_210d=sox > sox.rolling(210).mean(), trend_hynix_up_63d=hx > hx.shift(63), trend_mu_up_63d=t3.MU > t3.MU.shift(63))
    for k, v in parts.items(): out[k] = v.reindex(days).fillna(False).astype(int)
    out["trend"] = (out[list(parts)].sum(axis=1) == 3).astype(int)
    return out

def build():
    raw = load_raw(); s = compute(raw)
    st = pd.read_pickle(WORK / "PORT" / "mu_state.pkl")
    missing = s.index.difference(st.index)
    if len(missing): raise SystemExit(f"mu_state has no row for {list(missing[:3])}")
    st = st.loc[s.index]
    m5 = pd.read_csv(ROOT / "build" / "m5.csv", index_col=0, parse_dates=True).reindex(s.index)
    s["fill"] = st.fill
    s["best3_on"] = st.w.astype(int); s["votes"] = st.votes.astype(int)
    s["m5"] = m5.m5; s["m5_vote"] = (m5.m5 > 0).astype(int)
    s["m5_frozen"] = m5.m5_frozen
    add = s.k6 + s.trend + s.m5_vote
    bad = s.index[add != s.votes]
    if len(bad): raise SystemExit(f"single votes do not add up to the stored votes on {len(bad)} days: {[str(d.date()) for d in bad[:8]]}")
    if ((s.votes >= 2).astype(int) != s.best3_on).any(): raise SystemExit("stored state is not 2 of 3")
    frozen = s.index >= "2025-12-31"
    s["votes_frozen"] = np.where(frozen, s.k6 + s.trend + (s.m5_frozen > 0).astype(int), s.votes).astype(int)
    s["best3_on_frozen"] = (s.votes_frozen >= 2).astype(int)
    return s.rename_axis("decision")

ERAS = [("2005-09", "2005", "2009"), ("2010-14", "2010", "2014"), ("2015-19", "2015", "2019"), ("2020-25", "2020", "2025")]

def summary(s):
    """Return-free. A decision belongs to the era of the month it is held (the month after)."""
    held = (s.index.to_period("M") + 1).year
    out = []
    for name, a, b in [*ERAS, ("2005-25", "2005", "2025"), ("2026 (Jan-Nov)", "2026", "2026")]:
        z = s[(held >= int(a)) & (held <= int(b))]
        if name.startswith("2026"): z = z[z.index <= "2026-10-31"]
        out.append(dict(era=name, months=len(z), BEST3=z.best3_on.mean(), PLAIN=z.plain_on.mean(), SOX10=z.sox_above.mean(), SPY10=z.spy_above.mean(),
                        BEST3_PLAIN_agree=(z.best3_on == z.plain_on).mean(), both_on=int((z.best3_on & z.plain_on).sum()),
                        BEST3_only=int((z.best3_on & (1 - z.plain_on)).sum()), PLAIN_only=int((z.plain_on & (1 - z.best3_on)).sum())))
    return pd.DataFrame(out)

if __name__ == "__main__":
    s = build(); s.to_csv(ROOT / "build" / "states.csv")
    pd.set_option("display.width", 200)
    print(summary(s).round(2).to_string(index=False))
    ch = s.index[s.best3_on != s.best3_on_frozen]
    print("BEST3 decisions changed by the M5 freeze:", [str(d.date()) for d in ch])
    print(s.loc["2026-09":"2026-11", ["k6", "trend", "m5_vote", "votes", "votes_frozen", "best3_on", "best3_on_frozen"]].to_string())
    a = s.k6_acc - s.nanya_acc
    print("PLAIN Nanya figure differs from the one BEST3 sees on", int((a.abs() > 1e-12).sum()), "of", len(s), "decisions")
