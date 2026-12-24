"""ROUND 3: the lead's extra hypotheses per stock (ROUNDS.md), same walls and dating as features.py. -> dict name -> Series by decision, per stock"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, guard
import features as F

CHIPS = ["NVDA", "AMD", "AVGO", "LRCX", "STX"]
def hypotheses(see, exam=False):
    d = F.load(see, exam=exam); base = Path(guard.data_dir(exam)); last = d["last"]; cal = F.calendar(d); days = F.decisions(cal)
    def px(t, col="close"): x = pd.read_pickle(guard.safe(base / f"px/{t}.pkl", exam)).drop_duplicates("date", keep="last").set_index("date").sort_index()[col]; return x[x.index <= last]
    tnx, dxy = F.asof(px("_TNX"), days, 14), F.asof(px("DX-Y_NYB"), days, 14); xhb = F.asof(px("XHB", "adj"), days, 14); qqq = F.asof(d["px"]["QQQ"].adj, days, 14)
    def stocks_low(f):                                     # weekly stock against the mean of the same week in the five years before; public about 5 days after the week ends
        s = pd.read_csv(guard.safe(base / f"{f}.csv", exam), parse_dates=["date"]).set_index("date").value; s = s[s.index <= last - pd.Timedelta(days=7)]
        past = pd.concat([F.asof(s, s.index - pd.Timedelta(days=364 * k), 10).set_axis(s.index) for k in range(1, 6)], axis=1); m = past.mean(axis=1).where(past.notna().all(axis=1))
        a, b = F.asof(s, days - pd.Timedelta(days=7), 14).set_axis(days), F.asof(m, days - pd.Timedelta(days=7), 14).set_axis(days); return F.flag(a < b, a, b)
    p = pd.read_csv(guard.safe(base / "permits.csv", exam)); p = pd.Series(p.permits.values.astype(float), index=pd.PeriodIndex(p.month, freq="M")); g = np.log(p.rolling(3).sum() / p.rolling(3).sum().shift(12)); acc = g - g.shift(3)
    want = days.to_period("M") - 1; permits = F.flag(pd.Series(acc.reindex(want).values, index=days) > 0, acc.reindex(want).values)      # month M-1 is out about the 18th of M
    chip = pd.Series(d["mu"].best3_on_frozen.reindex(days).values.astype(float), index=days); tsmc = F.tw_forms(d["tw"], ["2330"])["a3"].reindex(want); tsmc = pd.Series(tsmc.values, index=days)
    H = {t: {} for t in F.STOCKS}
    for t in CHIPS: H[t]["chip"] = chip
    for t in ("NVDA", "LRCX", "AVGO"): H[t]["tsmcK6"] = tsmc
    for t in CHIPS:
        z = d["fund"][t].assign(filed=lambda q: pd.to_datetime(q.filed).astype("datetime64[ns]")).sort_values(["filed", "q_end"])
        m = pd.merge_asof(pd.DataFrame({"D": days.astype("datetime64[ns]")}), z[["filed", "inv_gap"]], left_on="D", right_on="filed", tolerance=pd.Timedelta(days=200), allow_exact_matches=False); v = pd.Series(m.inv_gap.values.astype(float), index=days); H[t]["inv_ok"] = F.flag(v <= 0, v)
    y_down = F.flag(tnx < tnx.shift(6), tnx, tnx.shift(6)); y_up = F.flag(tnx > tnx.shift(6), tnx, tnx.shift(6))
    for t in ("NFLX", "TSLA", "NVDA", "DHI"): H[t]["y10_down"] = y_down
    for t in ("NFLX", "TSLA"): H[t]["qqq10"] = F.above_avg(qqq, 10)
    H["FCX"]["dxy_weak"] = 1 - F.above_avg(dxy, 6); H["FCX"]["y10_up"] = y_up
    H["DHI"]["permits_up"] = permits; H["DHI"]["xhb10"] = F.above_avg(xhb, 10)
    H["VLO"]["gaso_low"] = stocks_low("EIA_gasoline_stocks"); H["VLO"]["dist_low"] = stocks_low("EIA_distillate_stocks")
    for t in F.STOCKS:
        a = d["px"][t].adj.reindex(cal).ffill(limit=5); H[t]["deep"] = F.flag((a / a.rolling(252, min_periods=252).max() - 1 < -.25).reindex(days), (a.shift(251)).reindex(days))
    return H, days
