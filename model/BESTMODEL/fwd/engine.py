"""Run inside the sandbox made by run.py: the five books at the decision day, the reasons, and the distance to a switch."""
import sys, json, warnings, io, contextlib
sys.dont_write_bytecode = True
from pathlib import Path
ROOT, ASOF, OUT, MARK = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
sys.path.insert(0, str(ROOT / "BESTMODEL/code")); sys.path.insert(0, str(ROOT / "SMARTALLOC/code")); sys.path.insert(0, str(ROOT / "BEST/code"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

# signals.pkl: only the plain model states are used by the books (K1/K2 committees feed a book that is not among the five)
import stepb as SB
T3, S, R, X, P, D, days, F = SB.T3, SB.S, SB.R, SB.X, SB.P, SB.D, SB.T3.days, SB.T3.F
MP = {"VLO": "refiners", "FCX": "metals", "DHI": "builders", "CRUISES": "cruises", "AUTOS": "autos"}
com = {t: SB.ON0[t].reindex(days).astype(float) for t in SB.M13}; comg = {t: T3.ON[MP.get(t, t)].reindex(days).astype(float) for t in SB.M13}
pd.to_pickle(dict(K1=com, K2=com, common=com, common_group=comg, mp=MP), ROOT / "BESTMODEL/build/signals.pkl")
import build2 as Z
B = Z.B; cal = P.index
d, prev = D[-1], D[-2]
assert str(d.date()) == ASOF and cal[-1] == d, f"last decision day {d.date()}, data end {cal[-1].date()}, asked {ASOF}"
CFG = json.load(open(ROOT / "BESTMODEL/build/final.json"))
c0 = {k: v[0] for k, v in Z.OPT.items()}
BM, BMs = Z.book(CFG, seats=True); T02, T02s = Z.book({**c0, "money": "tilt 0-2x"}, seats=True); T13, T13s = Z.book(c0, seats=True)
Q13 = SB.Q13; SE = SB.A13; EN = S.BASE["E"]          # SEATS13 holds single shares (VLO, FCX, DHI alone; autos F GM BWA)
BOOKS = {"BESTMODEL": BM, "TILT02": T02, "TILT13": T13, "SEATS13": SE, "ENGINE_50": EN}
SEATW = {"BESTMODEL": BMs, "TILT02": T02s, "TILT13": T13s, "SEATS13": Q13}

# ---------- files ----------
def table(w):
    return pd.DataFrame([(k, round(x, 4), round(10000 * x)) for k, x in sorted(w.items(), key=lambda z: -z[1]) if x > 1e-9], columns=["asset", "weight", "of_10000"])

table(BM[d]).to_csv(OUT / "final_now.csv", index=False)                       # same format as BESTMODEL/out/final_now.csv
pd.DataFrame([{"decision": x.date(), **{t: (round(BMs[x].get(t, 0), 5) if t in Z.F[x] else "") for t in Z.TK}} for x in Z.D]).to_csv(OUT / "seat_weights.csv", index=False)
pd.concat([table(W[d]).assign(book=k, decision=d.date()) for k, W in BOOKS.items()])[["decision", "book", "asset", "weight", "of_10000"]].to_csv(OUT / "holdings.csv", index=False)
for k, W in BOOKS.items():
    assert abs(sum(W[d].values()) - 1) < 1e-9, k

# ---------- reasons ----------
i = cal.get_loc(d); MU = json.load(open(OUT / "mu.json"))
fm = F.build(T3.fd, pd.read_pickle(ROOT / "STABLE/build/e_scores.pkl")); forms, Wt = fm["forms"], fm["W"]
adj = {t: T3.fd["px"][t].adj.reindex(cal) for t in F.STOCKS}
mon = lambda a: F.asof(a, days)
GRID = sorted(np.arange(-.60, .805, .005), key=abs)

def move(value_at):
    """smallest uniform price change at the decision close that flips the vote (value >= .5); None if none within -60%..+80%"""
    now = value_at(1.0) >= .5
    for x in GRID:
        if (value_at(1.0 + x) >= .5) != now:
            return f"{x:+.1%}"
    return "no price move within -60%..+80% flips it"

def need(fs):
    """fs: list of 0/1 forms; vote on when at least half are true"""
    fs = [v for v in fs if v == v]; n, k = len(fs), int(sum(fs)); h = int(np.ceil(n / 2))
    return f"{k} of {n} forms true, " + (f"{k - h + 1} must turn false to switch off" if k >= h else f"{h - k} must turn true to switch on")

def forms_of(t, letter):
    f = forms.loc[(d, t)]
    return [f[c] for c in f.index if c.startswith(letter) and not c.startswith("dt_") and c != "e"]

SEC = F.SECTOR
def c_value(t):
    a = adj[t]; m = mon(a); prior = m.iloc[-10:-1].mean(); ff = a.ffill(limit=5); f = SEC[t]; sa = T3.fd["px"][f].adj.reindex(cal); sr = sa.iloc[i] / sa.iloc[i - 63] - 1
    c3 = float(forms.loc[(d, t)].c3)
    def v(x):
        c1 = float(m.iloc[-1] * x > (prior * 9 + m.iloc[-1] * x) / 10); r = ff.iloc[i] * x / ff.iloc[i - 63] - 1
        return np.nanmean([c1, float(r > 0 and sr > 0), c3])
    return v

def trend_value(g):
    mem = [t for t in T3.G[g] if pd.notna(T3.MO[t].iloc[-1]) and pd.notna(T3.MO[t].iloc[-13])]
    spy63 = T3.r63.SPY.iloc[-1]
    def v(x):
        out = []
        for t in mem:
            m = T3.MO[t]; r = (T3.adj[t].iloc[i] * x / T3.adj[t].iloc[i - 63] - 1); r12 = T3.r12[t].iloc[-1]
            fs = [float(m.iloc[-1] * x > (m.iloc[-10:-1].sum() + m.iloc[-1] * x) / 10), float(r > 0 and spy63 > 0) if np.isfinite(r) else np.nan, float(r12 > 0) if np.isfinite(r12) else np.nan]
            out.append(np.nanmean(fs))
        return float(np.mean(out))
    return v

UNIT = dict(oil="WTI future", gasoline="gasoline future", copper="copper future", mort="30-year mortgage rate", crack="3-2-1 crack spread")
def driver_lines(key, sign, kind):
    x = T3.s[key]; out, votes = [], []
    for n in (3, 6, 12):
        thr = x.iloc[-n:-1].mean() if kind == "avg" else x.iloc[-1 - n]; cur = x.iloc[-1]
        up = cur > thr; vote = bool(up) == (sign > 0); votes.append(vote)
        dist = f"{thr - cur:+.2f} points" if key == "mort" else f"{thr / cur - 1:+.1%}"
        out.append(f"{n}m {'yes' if vote else 'no'} (flips at {thr:.2f}, {dist})")
    return float(np.mean(votes)), f"{UNIT.get(key, key)} now {x.iloc[-1]:.2f}: " + "; ".join(out)

def vote_tech(t):
    w = Wt.xs(t, level="stock"); letters = "ABC" if w.A.notna().any() else "BCD"; w = w.loc[d]; rows = []          # as RACE/code/compare.py: A missing today (early in a month) leaves B and C, both needed
    label = dict(A="own data (Taiwan revenue)", B="company reports", C="price trend", D="market")
    for L in letters:
        val = float(w[L]) if pd.notna(w[L]) else np.nan
        how = need(forms_of(t, L.lower()))
        if L == "C":
            how += f"; price move that flips it: {move(c_value(t))}"
        if L == "A":
            how += "; changes only with the next monthly revenue (about the 10th)"
        if L == "B":
            last = forms.loc[(d, t)].get("dt_b1"); how += f"; changes only with a new filing (last filed {pd.Timestamp(last).date() if pd.notna(last) else 'none in 200 days'})"
        if L == "D":
            how += " (S&P 500 10m average, sector 10m average, VIX against its 12m average)"
        rows.append((f"{L} {label[L]}", val, val >= .5 if val == val else None, how))
    return rows

def vote_group(seat):
    g = MP[seat]; q = T3.PART[g].loc[d]; k, sg, kind = T3.KEY[g]
    a, atext = driver_lines(k, sg, kind)
    live = [t for t in T3.G[g] if pd.notna(T3.MO[t].iloc[-1])]; rep = {t: float(T3.reports(t).iloc[-1]) for t in live}
    cv = trend_value(g)
    assert abs(cv(1.0) - q.C) < 1e-9 and abs(a - q.A) < 1e-9, (seat, cv(1.0), q.C, a, q.A)
    return [("A own data (driver)", float(q.A), q.A >= .5, atext),
            ("B company reports", float(q.B), q.B >= .5, "share of positive figures, needs 0.50: " + ", ".join(f"{t} {v:.2f}" for t, v in rep.items()) + "; changes only with new filings"),
            ("C price trend", float(q.C), q.C >= .5, f"members' average, needs 0.50; same price move in all members that flips it: {move(cv)}")]

def vote_mu():
    m = MU
    return [("Nanya revenue", None, bool(m["k6"]), f"acceleration {m['nanya_acc']:+.3f}, needs >= {m['nanya_needed']:+.3f}; changes only with the next revenue release"),
            ("chip trend", None, bool(m["trend"]), f"all three needed: MU {m['mu']:.0f} vs 63 sessions ago {m['mu_63ago']:.0f} ({'yes' if m['trend_mu'] else 'no'}, {m['mu_63ago'] / m['mu'] - 1:+.1%}); SOX {m['sox']:.0f} vs 210-day line, flips near {m['sox_needed']:.0f} ({'yes' if m['trend_sox'] else 'no'}, {m['sox_needed'] / m['sox'] - 1:+.1%}); SK hynix {m['hynix']:.0f} vs {m['hynix_63ago']:.0f} ({'yes' if m['trend_hynix'] else 'no'}, {m['hynix_63ago'] / m['hynix'] - 1:+.1%})"),
            ("M5 (4 models)", None, m["m5_used"] > 0, f"score {m['m5_used']:+.3f}, needs > 0 ({m['m5_mode']}; live {m['m5']:+.3f}, frozen at 2025 {m['m5_frozen']:+.3f})")]

def single_votes(t):
    """votes behind SEATS13 (and the single-share states) for the five seats that are groups in BESTMODEL"""
    s8 = S8
    if t in ("CRUISES", "AUTOS"):
        k, sg, kind = (("oil", -1, "chg") if t == "CRUISES" else ("gasoline", -1, "chg"))
        v, text = driver_lines(k, sg, kind)
        return [("driver, 2 of 3 forms", v, v > .5, text)]
    own = {"DHI": ("mort", -1, "chg"), "VLO": ("crack", -1, "avg"), "FCX": ("copper", 1, "avg")}[t]
    v, text = driver_lines(*own); w = Wt.xs(t, level="stock").loc[d]
    a = dict(DHI=float(v > .5), VLO=float(s8.REFINERS.loc[d]), FCX=float(s8.METALS.loc[d]))[t]
    return [("A own data", a, a >= .5, text), ("B company reports", float(w.B), w.B >= .5, need(forms_of(t, "b"))), ("C price trend", float(w.C), w.C >= .5, need(forms_of(t, "c")) + f"; price move that flips it: {move(c_value(t))}")]

import round8b as Y8
_, S8 = Y8.load(2026, exam=True)
TECH = ["NVDA", "AMD", "AVGO", "LRCX", "STX", "TSLA", "NFLX"]
VOTES = {t: (vote_mu() if t == "MU" else vote_tech(t) if t in TECH else vote_group(t)) for t in Z.TK}
for t, v in VOTES.items():                                   # the explanation must agree with the model
    n_on = sum(1 for r in v if r[2])
    assert (n_on >= 2) == (comg[t].loc[d] >= .5), (t, v, comg[t].loc[d])
SINGLE = {t: single_votes(t) for t in MP}
for t, v in SINGLE.items():
    on = v[0][2] if len(v) == 1 else sum(1 for r in v if r[2]) >= 2
    assert bool(on) == (com[t].loc[d] >= .5), (t, v, com[t].loc[d])

# ---------- money, step by step (BESTMODEL) ----------
G = Z.F[d]; N = len(G)
base = {t: (.5 if g["on"] and g["m12"] > 0 and g["m1"] < 0 else float(g["on"])) / N for t, g in G.items()}; base = {t: v for t, v in base.items() if v}
order = sorted(base, key=lambda t: G[t]["f"]); n = len(order)
mult = {t: (2 * r / (n - 1) if n >= 3 else 1.0) for r, t in enumerate(order)}
MC = P.groupby(cal.to_period("M")).last().SPY; spy_thr = MC.iloc[-10:-1].mean(); up = bool(B.SUP[d.to_period("M")])
tilted = {t: base[t] * mult[t] for t in base}; k = sum(base.values()) / sum(tilted.values()); tilted = {t: v * k for t, v in tilted.items()}
fac = min(CFG["size"], 1 / sum(tilted.values())) if up and tilted else 1.0; chips = sum(v for t, v in tilted.items() if t in B.CHIP) * fac

seat_rows = []
for t in Z.TK:
    g = G.get(t)
    for name_, val, on, how in VOTES[t]:
        seat_rows.append(dict(decision=d.date(), seat=t, model="BESTMODEL/TILT", vote=name_, value=val, yes=on, distance=how, seat_in=None if g is None else bool(g["on"])))
    for name_, val, on, how in SINGLE.get(t, []):
        seat_rows.append(dict(decision=d.date(), seat=t, model="SEATS13", vote=name_, value=val, yes=on, distance=how, seat_in=bool(com[t].loc[d] >= .5)))
pd.DataFrame(seat_rows).to_csv(OUT / "votes.csv", index=False)

L = []
p = L.append
if MARK:
    p(f"*** {MARK} ***")
p(f"Decision at the close of {d.date()} (previous: {prev.date()}). Trade at the next close. Paper only. Money of 10,000.")
if N != 13:
    p(f"!!! ONLY {N} OF 13 SEATS HAVE DATA: {sorted(set(Z.TK) - set(G))} missing")
stale = {}
for t in sorted(set(C_USED := (F.STOCKS + [x for t in Z.TK for x in Z.H[t]] + ["SPY", "SOXX", "GLD", "XLP", "XLU", "XLK", "XLY", "XLB", "XLE", "ITB", "HG_F", "CL_F", "RB_F", "IDX_VIX"]))):
    last = pd.to_datetime(pd.read_pickle(ROOT / f"STABLE/exam/px/{t}.pkl").date).max()
    if last < d:
        stale[t] = str(last.date())
for n_, col in (("EIA_spot_WTI", "date"), ("EIA_spot_NYH_gasoline", "date"), ("EIA_spot_NYH_heatingoil", "date"), ("mortgage30", "date")):
    stale_last = pd.read_csv(ROOT / f"STABLE/exam/{n_}.csv")[col].max(); lim = 10 if n_.startswith("EIA") else 9
    if (d - pd.Timestamp(stale_last)).days > lim:
        stale[n_] = stale_last
p(f"Price series without a close on {d.date()} / old weekly inputs: {stale or 'none'}")
if MU["history_recompute_differs"]:
    p(f"MU votes recomputed from today's files differ from the record on: {MU['history_recompute_differs']} (record used)")
if MU["on"] != MU["on_other_m5"]:
    p("!!! MU SEAT DEPENDS ON THE M5 VERSION (live against frozen at 2025). The owner must choose; this run used " + MU["m5_mode"])

p("\n== HOLDINGS ==")
assets = sorted({a for W in BOOKS.values() for a, v in W[d].items() if v > 1e-9}, key=lambda a: (-round(BM[d].get(a, 0), 9), a))
p(f"{'asset':6s}" + "".join(f"{k:>18s}" for k in BOOKS))
for a_ in assets:
    p(f"{a_:6s}" + "".join(f"{100 * W[d].get(a_, 0):8.2f}% {10000 * W[d].get(a_, 0):7.0f}" for W in BOOKS.values()))

p("\n== BESTMODEL, how the money is set ==")
p(f"S&P 500 month close {MC.iloc[-1]:.2f}, 10-month line flips near {spy_thr:.2f} ({spy_thr / MC.iloc[-1] - 1:+.1%}): {'above, size x' + format(CFG['size'], '.2f') + ' -> x' + format(fac, '.3f') if up else 'below, no size-up'}")
p(f"chips and hardware before the cap {chips:.1%} (cap 45%): {'CUT' if chips > .45 else 'not binding'}")
p(f"{'seat':8s} {'state':5s} {'12m':>7s} {'1m':>7s} {'half?':28s} {'forecast':>8s} {'x':>5s} {'money':>7s}")
for t in sorted(Z.TK, key=lambda t: -BMs[d].get(t, 0)):
    g = G.get(t)
    if g is None:
        p(f"{t:8s} no data"); continue
    half = ""
    if g["on"]:
        half = (f"HALF, full if 1m {-g['m1'] / (1 + g['m1']):+.1%}" if g["m1"] < 0 else f"full, half if {-g['m1'] / (1 + g['m1']):+.1%}") if g["m12"] > 0 else "full (12m below 0)"
    p(f"{t:8s} {'IN' if g['on'] else 'out':5s} {g['m12']:+7.0%} {g['m1']:+7.1%} {half:28s} {g['f']:+8.3f} {mult.get(t, 0):5.2f} {BMs[d].get(t, 0):7.2%}")
if n >= 3:
    p("forecast order (weakest to strongest) and gap to the next: " + ", ".join(f"{a_}<{b} {G[b]['f'] - G[a_]['f']:.3f}" for a_, b in zip(order, order[1:])))

p("\n== WHAT CHANGED SINCE " + str(prev.date()) + " (previous decision as recomputed now) ==")
for k_, W in BOOKS.items():
    ch = {a_: W[d].get(a_, 0) - W[prev].get(a_, 0) for a_ in sorted(set(W[d]) | set(W[prev]))}
    ch = {a_: v for a_, v in ch.items() if abs(v) >= .0005}
    p(f"{k_}: " + (", ".join(f"{a_} {100 * v:+.1f}" for a_, v in sorted(ch.items(), key=lambda z: (-round(z[1], 9), z[0]))) or "no change") + (f"  | traded {50 * sum(abs(v) for v in ch.values()):.1f}% of the money" if ch else ""))
for label, st in (("BESTMODEL/TILT seats", comg), ("SEATS13 seats", com)):
    ch = [f"{t} {'now IN' if st[t].loc[d] >= .5 else 'now out'}" for t in Z.TK if (st[t].loc[d] >= .5) != (st[t].loc[prev] >= .5)]
    p(f"{label}: {', '.join(ch) or 'no seat switched'}")
p(f"ENGINE_50: MU state {'ON' if EN[d].get('MU') else 'off'} (was {'ON' if EN[prev].get('MU') else 'off'})")

p("\n== VOTES AND HOW FAR FROM SWITCHING (seat is in with 2 of 3) ==")
for t in Z.TK:
    p(f"{t}: {'IN' if comg[t].loc[d] >= .5 else 'out'}")
    for name_, val, on, how in VOTES[t]:
        p(f"   {'YES' if on else 'no ':3s} {name_}{'' if val is None else f' {val:.2f}'}: {how}")
    if t in SINGLE:
        p(f"   -- SEATS13 uses the single-share model: {'IN' if com[t].loc[d] >= .5 else 'out'}")
        for name_, val, on, how in SINGLE[t]:
            p(f"      {'YES' if on else 'no ':3s} {name_} {val:.2f}: {how}")
p("\nPrice distances assume only this month's last close moves. Not investment advice.")
(OUT / "REPORT.txt").write_text("\n".join(L) + "\n")

# ---------- seats.json: the same facts as above, per BESTMODEL seat, for the daily page (adds one file, changes nothing) ----------
def num(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 6)

place = {t: n - r for r, t in enumerate(order)}                          # 1 = strongest forecast among the seats that get money
JS = []
for t in Z.TK:
    g = G.get(t); legs = list(Z.LEG[d].get(t, [])); share = float(BMs[d].get(t, 0))
    JS.append(dict(seat=t, has_data=g is not None, **{"in": None if g is None else bool(g["on"])},
                   m12=None if g is None else num(g["m12"]), m1=None if g is None else num(g["m1"]),
                   size="out" if g is None or not g["on"] else ("half" if t in base and base[t] < 1 / N - 1e-12 else "full"),
                   forecast=None if g is None else num(g["f"]), rank=place.get(t), ranked=n, mult=num(mult.get(t, 0.0)), money=num(share),
                   members=legs, held={q: num(share / len(legs)) for q in legs} if share > 1e-9 else {},
                   votes=[dict(name=a_, yes=None if on is None else bool(on), value=num(val), distance=how) for a_, val, on, how in VOTES[t]]))
(OUT / "seats.json").write_text(json.dumps(dict(
    decision=str(d.date()), previous=str(prev.date()), mark=MARK, seats=JS,
    book=dict(spy_month=num(MC.iloc[-1]), spy_line=num(spy_thr), spy_above=up, size_factor=num(fac), size_rule=num(CFG["size"]),
              chips_before_cap=num(chips), chips_cap=0.45, chips_cut=bool(chips > .45), chips=sorted(B.CHIP),
              parked=num(1 - sum(BMs[d].values())), parking=list(S.PK), stale=stale)), indent=1, allow_nan=False))
