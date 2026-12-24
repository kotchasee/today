"""Capture Lab runner: frozen candidates from capture-lab-protocol.md (7 Dec 2026)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from capture_lab_data import monthly_panel, us_prices, asia_prices, nanya_revenue, asof_nanya

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/capture_lab"
LOGIT_COLS = ["nan_acc", "nan_mom3", "rel_sector63", "peer_rel63", "own_ma10"]


def rule_signals(f):
    """f has columns nan_acc, own_ma10. Returns DataFrame of 1/0/NaN signals."""
    s = pd.DataFrame(index=f.index)
    a, m = f.nan_acc, f.own_ma10
    s["C2_cycle"] = np.where(a.isna(), np.nan, (a > 0).astype(float))
    s["C3_cycle_or_trend"] = np.where(a.isna() | m.isna(), np.nan, ((a > 0) | (m > 0)).astype(float))
    s["C4_cycle_and_trend"] = np.where(a.isna() | m.isna(), np.nan, ((a > 0) & (m > 0)).astype(float))
    s["C5_trend"] = np.where(m.isna(), np.nan, (m > 0).astype(float))
    return s


def logit_signal(f, label):
    """Expanding-window logistic; at decision i trains on rows <= i-2 whose label is complete."""
    out = pd.Series(np.nan, index=f.index)
    idx = list(f.index)
    for i in range(len(idx)):
        tr = f.iloc[: max(i - 1, 0)].dropna(subset=LOGIT_COLS + [label])
        x = f.iloc[[i]][LOGIT_COLS]
        if len(tr) < 36 or x.isna().any(axis=1).iloc[0]:
            continue
        y = (tr[label] > 0).astype(int)
        if y.nunique() < 2:
            continue
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        mdl.fit(tr[LOGIT_COLS], y)
        out.iloc[i] = float(mdl.predict_proba(x)[0, 1] > 0.5)
    return out


def simulate(daily, sig, fills, risky, alt, cost):
    """daily: DataFrame of daily log returns for columns [risky, alt]. sig: 1/0/NaN per decision.
    fills: fill dates per decision. Weight changes at the fill close (return from next day)."""
    w_target = pd.Series(sig.values, index=pd.DatetimeIndex(fills)).ffill()
    w_target = w_target[~w_target.index.isna()]
    first = w_target.first_valid_index()
    d = daily.loc[first:].copy()
    w = w_target.reindex(d.index).ffill().shift(1)  # held from day after fill
    w.iloc[0] = np.nan
    rA = np.expm1(d[risky]); rB = np.expm1(d[alt])
    eq = [1.0]; cur = None; trades = 0
    for t in range(1, len(d)):
        tgt = w.iloc[t]
        if pd.isna(tgt):
            tgt = cur if cur is not None else 0.0
        if cur is None:
            # initial purchase at first fill close: pay cost on full amount
            eq[-1] *= (1 - cost); cur = tgt; trades += 1
        elif tgt != cur:
            eq[-1] *= (1 - cost * abs(tgt - cur) * 2)  # sell one leg + buy other leg
            cur = tgt; trades += 1
        eq.append(eq[-1] * (1 + cur * rA.iloc[t] + (1 - cur) * rB.iloc[t]))
    e = pd.Series(eq, index=d.index)
    weights = w.ffill()
    return e, trades, weights


def stats(e):
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    dd = (e / e.cummax() - 1).min()
    return {"end100": 100 * e.iloc[-1] / e.iloc[0], "CAGR": (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, "maxDD": dd}


def yearly(e):
    y = e.groupby(e.index.year).last()
    prev = e.groupby(e.index.year).first()
    base = pd.concat([pd.Series([e.iloc[0]], index=[y.index[0]]), y.iloc[:-1].set_axis(y.index[1:])])
    return y / base - 1


def run_asset(name, daily, f, fills, risky, alt_label, cost_list, start, end, label):
    sigs = rule_signals(f)
    sigs["C6_logit"] = logit_signal(f, label)
    sigs["HOLD"] = 1.0
    keep = (f.index >= start) & (f.index <= end)
    rows, eqs, yrs = [], {}, {}
    for cost in cost_list:
        for alt in ["alt", "cash"]:
            for c in sigs.columns:
                if c == "HOLD" and alt == "cash":
                    continue
                s = sigs.loc[keep, c]
                fl = fills[keep]
                e, n, _ = simulate(daily, s, fl, risky, alt, cost)
                e = e.loc[: f.loc[keep].index.max() + pd.Timedelta(days=40)]
                st = stats(e)
                key = f"{c}|{alt_label if alt=='alt' else 'cash'}|{int(cost*1e4)}bp"
                rows.append({"asset": name, "model": c, "reserve": alt_label if alt == "alt" else "cash",
                             "cost_bp": int(cost * 1e4), "first": e.index[0].date(), "last": e.index[-1].date(),
                             "switches": n, "pct_in_risky": float(np.nanmean(s.ffill().values)), **st})
                eqs[key] = e
                yrs[key] = yearly(e)
    return pd.DataFrame(rows), pd.DataFrame(eqs), pd.DataFrame(yrs), sigs


def mu_case(costs):
    p = monthly_panel()
    p = p[p.index < "2026-12-01"].copy()
    p = p.dropna(subset=["next_fill"])
    f = pd.DataFrame(index=p.index)
    f["nan_acc"] = p.nan_acc; f["nan_mom3"] = p.nan_mom3
    f["rel_sector63"] = p.mu_rel_soxx63; f["peer_rel63"] = p.hynix_rel63; f["own_ma10"] = p.mu_ma10
    f["label"] = p.x_mu_spy
    adj = us_prices()
    daily = pd.DataFrame({"MU": np.log(adj.MU).diff(), "SPY": np.log(adj.SPY).diff()})
    irx = adj["^IRX"].ffill() / 100
    gap = pd.Series(daily.index, index=daily.index).diff().dt.days.fillna(1)
    daily["cash"] = np.log1p(irx.reindex(daily.index).ffill().shift(1) * gap / 365)
    daily = daily.dropna(subset=["MU"])
    daily = daily.rename(columns={"SPY": "alt"})
    return run_asset("MU", daily, f, p.fill, "MU", "SPY", costs, "2017-01-01", "2026-11-30", "label"), f, p


def asia_case(stock, index, name, costs, peer_rel):
    asia = asia_prices()
    adj = us_prices()
    pair = asia[[stock, index]].dropna()
    cal = pair.index
    s = pd.Series(cal, index=cal)
    dec = pd.DatetimeIndex(s.groupby([cal.year, cal.month]).max().values)
    dec = dec[(dec >= "2011-01-01") & (dec < "2026-12-01")]
    pos = {d: i for i, d in enumerate(cal)}
    fills = pd.DatetimeIndex([cal[pos[d] + 1] if pos[d] + 1 < len(cal) else pd.NaT for d in dec])
    ok = ~fills.isna()
    dec, fills = dec[ok], fills[ok]
    lvl = pair[stock]
    f = pd.DataFrame(index=dec)
    nan = nanya_revenue()
    na = asof_nanya(dec, nan)
    f["nan_acc"] = na.nan_acc; f["nan_mom3"] = na.nan_mom3
    f["rel_sector63"] = np.log(pair[stock] / pair[index]).diff(63).reindex(dec).values
    mu = adj.MU; so = adj.SOXX
    musox = np.log(mu / so).diff(63)
    f["peer_rel63"] = musox.reindex(dec - pd.Timedelta(days=1), method="ffill").values  # US close of prior day
    f["own_ma10"] = np.log(lvl / lvl.rolling(210).mean()).reindex(dec).values
    nf = list(fills[1:]) + [pd.NaT]
    f["label"] = np.log(pair[stock].reindex(nf).values / pair[stock].reindex(fills).values) - \
        np.log(pair[index].reindex(nf).values / pair[index].reindex(fills).values)
    daily = pd.DataFrame({stock: np.log(pair[stock]).diff(), "alt": np.log(pair[index]).diff(), "cash": 0.0})
    return run_asset(name, daily, f, fills, stock, index, costs, "2017-01-01", "2026-11-30", "label"), f


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    costs = [0.001, 0.0025]
    (mu_rows, mu_eq, mu_yr, mu_sig), mu_f, panel = mu_case(costs)
    hx, _ = asia_case("000660.KS", "^KS11", "SKhynix", costs, None)
    ny, _ = asia_case("2408.TW", "^TWII", "Nanya", costs, None)
    summ = pd.concat([mu_rows, hx[0], ny[0]], ignore_index=True)
    summ.to_csv(OUT / "summary.csv", index=False)
    mu_eq.to_csv(OUT / "mu_equity.csv"); mu_yr.to_csv(OUT / "mu_yearly.csv")
    hx[1].to_csv(OUT / "hynix_equity.csv"); ny[1].to_csv(OUT / "nanya_equity.csv")
    hx[2].to_csv(OUT / "hynix_yearly.csv"); ny[2].to_csv(OUT / "nanya_yearly.csv")
    sig = mu_sig.join(mu_f); sig.to_csv(OUT / "mu_signals.csv")
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string())
