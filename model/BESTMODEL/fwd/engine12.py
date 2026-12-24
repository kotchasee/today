"""Run inside the sandbox made by run.py, after engine.py: BEST12, the main paper book (TSLA out, 12 seats).
In with 2 of 3 votes, 1/N of the seats with data, money 0-2x by the forecast rank, no halving, no size-up, no chip cap, rest GLD XLP XLU.
BEST12 is the book LOCKED on data to 31 December 2025 (DIRECTOR/J_WEIGHTS/out/notsla/build/LOCK_2025.json, copied into LOCK below): MU votes
"Nanya acceleration > 0", "trend all three", M5 trained on labels finished by 2025; builders' driver = mortgage rate against its 3/6/12 month
averages (sign -1); the other drivers, the family ABC and the money rules are as locked there. The 13-seat books keep their own votes.
The forecast is still refitted each January, on the states of this book. Vote shares and forecast are rounded to 9 decimals, ties by seat order.
TSLA is taken out of the seat list before build2 is imported, so it is not in N, the ranks or the forecast (own table feat2_12.pkl).
Adds rows book=BEST12 to holdings.csv and its section to REPORT.txt, writes seat_weights12.csv and seats12.json; nothing else changes."""
import sys, json, warnings
sys.dont_write_bytecode = True
from pathlib import Path
ROOT, ASOF, OUT, MARK = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
for x in ("BESTMODEL/code", "SMARTALLOC/code", "BEST/code", "ENGINE/code", "ENGINE/build/t3copy"):
    sys.path.insert(0, str(ROOT / x))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import build as B
B.TK.remove("TSLA")                     # in place, before build2: features, forecast, ranks and book all read this list

# ---------- the lock: MU's and the builders' votes of 31 December 2025, set before the forecast and the book read them ----------
LOCK = dict(T="2025-12-31", mu=["Nanya acceleration > 0", "trend all three", "M5"], dhi=("mort", -1, "avg"))
T3, F = B.T3, B.T3.F; days = T3.days; LOCKT = pd.Timestamp(LOCK["T"]); mp = B.mp
import states as MS, best3_asof as asof, combo_lab as combo
day = pd.Timestamp(ASOF)
ms = MS.compute(MS.load_raw(), last=day)
assert ms.index[-1] == day, f"MU-model data end {ms.index[-1].date()}, not {day.date()}"
panel, _ = asof.build_panel(day)
panel.loc[~(panel.fill.shift(-3) <= LOCKT), "y3"] = np.nan                  # M5 learns nothing that finished after the lock
w = combo.walk_forward(panel); old_ = w.index <= LOCKT; PARTS = ["M1_equal", "M2_ridge", "M3_boost", "M4_icweight"]
z = w[[m + "_z" for m in PARTS]].copy()
for m in PARTS:                                                             # after the lock: scaled by the record up to the lock
    c = z[m + "_z"].copy(); c[~old_] = (w.loc[~old_, m] - w.loc[old_, m].mean()) / w.loc[old_, m].std(); z[m + "_z"] = c
m5 = z.mean(axis=1)
ser = lambda x: x.reindex(days).values.astype(float)
assert np.isfinite(m5.reindex(days).iloc[-1]), "M5 has no value on the decision day (missing input)"
trend3 = ms[["trend_sox_above_210d", "trend_hynix_up_63d", "trend_mu_up_63d"]].sum(axis=1)
v1 = np.nan_to_num((ser(ms.k6_acc) > 0).astype(float)); v2 = np.nan_to_num(ser((trend3 == 3).astype(float))); v3 = np.nan_to_num((ser(m5) > 0).astype(float))
okmu = np.isfinite(ser(ms.k6.astype(float))); assert okmu[-1], "no MU votes on the decision day"
MU_A = pd.Series(np.where(okmu, (v1 + v2 + v3) / 3, np.nan), days)
MU_ON = pd.Series(np.where(okmu, (v1 + v2 + v3 >= 2).astype(float), np.nan), days)


def dhi_driver():
    key, sign, kind = LOCK["dhi"]; x = T3.s[key]
    a = pd.concat([F.above_avg(x, n) if kind == "avg" else F.flag(x > x.shift(n), x, x.shift(n)) for n in (3, 6, 12)], axis=1)
    v = a.mean(axis=1).where(a.notna().all(axis=1))
    return (v if sign > 0 else 1 - v).reindex(days).astype(float)


def two_of_three(q):
    a = q.values.astype(float); yes = np.where(np.isfinite(a), (a >= .5).astype(float), np.nan)
    return pd.Series(np.where(np.isfinite(yes).sum(1) >= 2, (np.nansum(yes, 1) >= 2).astype(float), np.nan), q.index)


for k in [mp.get(t, t) for t in B.TK]:                                      # ties: shares to 9 decimals
    T3.PART[k] = T3.PART[k].astype(float).round(9)
q = T3.PART["MU"].copy(); q["A"] = MU_A.reindex(q.index).round(9); T3.PART["MU"] = q
q = T3.PART[mp["DHI"]].copy(); q["A"] = dhi_driver().reindex(q.index).round(9); T3.PART[mp["DHI"]] = q
B.SG["common_group"]["MU"] = MU_ON
B.SG["common_group"]["DHI"] = two_of_three(q[["A", "B", "C"]].reindex(days))
assert not B.ST and not B.FC, "states were read before the lock was set"

import build2 as Z
S, P, D, TK = Z.S, Z.P, Z.D, Z.TK
for x in Z.F.values():                                                       # ties: forecast to 9 decimals, then seat order (stable sort)
    for g in x.values():
        g["f"] = round(float(g["f"]), 9)
assert len(TK) == 12 and "TSLA" not in TK and Z.FEAT == "feat2_12.pkl", TK
cal = P.index; d, prev = D[-1], D[-2]
assert str(d.date()) == ASOF and cal[-1] == d, f"last decision day {d.date()}, data end {cal[-1].date()}, asked {ASOF}"

c0 = {k: v[0] for k, v in Z.OPT.items()}
CFG = {**c0, "money": "tilt 0-2x"}
assert CFG == dict(money="tilt 0-2x", panic=0, entry="none", exit="none", cap="none", vol=0, size=1.0, fc="now"), CFG
BK, BKs = Z.book(CFG, seats=True)
assert not any("TSLA" in w for w in BK.values()) and abs(sum(BK[d].values()) - 1) < 1e-9


HOLD = pd.read_csv(OUT / "holdings.csv")                                    # amount and its column name as engine.py wrote them
assert "BEST12" not in set(HOLD.book) and list(HOLD.columns[:4]) == ["decision", "book", "asset", "weight"] and len(HOLD.columns) == 5 and HOLD.columns[4].startswith("of_")
AMOUNT_COL = HOLD.columns[4]; AMOUNT = int(AMOUNT_COL[3:])


def table(w):
    return pd.DataFrame([(k, round(x, 4), round(AMOUNT * x)) for k, x in sorted(w.items(), key=lambda z: -z[1]) if x > 1e-9], columns=["asset", "weight", AMOUNT_COL])


# ---------- the same facts per seat: members and the other votes are those engine.py just wrote (same models) ----------
OLD = json.loads((OUT / "seats.json").read_text()); assert OLD["decision"] == ASOF
OLDS = {s["seat"]: s for s in OLD["seats"]}; MU = json.load(open(OUT / "mu.json"))
G = Z.F[d]; N = len(G)

# ---------- the vote texts of the two seats whose locked votes differ from the 13-seat books ----------
x = T3.s[LOCK["dhi"][0]]; lines = []
for m in (3, 6, 12):
    thr = x.iloc[-m:-1].mean(); cur = x.iloc[-1]; yes = not cur > thr
    lines.append(f"{m}m {'yes' if yes else 'no'} (flips at {thr:.2f}, {thr - cur:+.2f} points)")
dA = float(T3.PART[mp["DHI"]].A.loc[d])
assert abs(sum(" yes " in q for q in lines) / 3 - dA) < 1e-8, (lines, dA)
now_ = ms.loc[d]; m5now = float(m5.reindex(days).iloc[-1])
assert bool(OLDS["MU"]["votes"][1]["yes"]) == bool(v2[-1]), "the chip trend differs between the two books"
OLDS["MU"]["votes"] = [dict(name="Nanya revenue", yes=bool(v1[-1]), value=None, distance=f"acceleration {float(now_.k6_acc):+.3f}, needs > +0.000; changes only with the next revenue release"),
                       OLDS["MU"]["votes"][1],
                       dict(name="M5 (4 models)", yes=bool(v3[-1]), value=None, distance=f"score {m5now:+.3f}, needs > 0 (trained on data to 31 December 2025)")]
OLDS["DHI"]["votes"] = [dict(name="A own data (driver)", yes=dA >= .5, value=round(dA, 6), distance=f"30-year mortgage rate now {x.iloc[-1]:.2f}: " + "; ".join(lines))] + OLDS["DHI"]["votes"][1:]
assert "TSLA" not in G
base = {t: 1 / N for t, g in G.items() if g["on"]}
order = sorted(base, key=lambda t: G[t]["f"]); n = len(order)
ranked = all(np.isfinite(G[t]["f"]) for t in base)                        # as in Z.book: equal parts if a held seat has no forecast
mult = {t: (2 * r / (n - 1) if n >= 3 and ranked else 1.0) for r, t in enumerate(order)}
for t in Z.TK:
    assert abs(BKs[d].get(t, 0) - base.get(t, 0) * mult.get(t, 0)) < 1e-9, (t, BKs[d].get(t, 0), base.get(t), mult.get(t))
    g = G.get(t)
    if g is not None:                                                     # the votes shown must agree with the state used
        assert (sum(1 for v in OLDS[t]["votes"] if v["yes"]) >= 2) == bool(g["on"]), (t, OLDS[t]["votes"], g["on"])

MC = P.groupby(cal.to_period("M")).last().SPY; spy_thr = MC.iloc[-10:-1].mean(); up = bool(B.SUP[d.to_period("M")])
chips = sum(v for t, v in BKs[d].items() if t in B.CHIP); parked = 1 - sum(BKs[d].values())
stale = {k: v for k, v in OLD["book"]["stale"].items() if k != "TSLA"}


def num(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 6)


place = {t: n - r for r, t in enumerate(order)}
JS = []
for t in TK:
    g = G.get(t); legs = list(Z.LEG[d].get(t, [])); share = float(BKs[d].get(t, 0))
    JS.append(dict(seat=t, has_data=g is not None, **{"in": None if g is None else bool(g["on"])},
                   m12=None if g is None else num(g["m12"]), m1=None if g is None else num(g["m1"]),
                   size="out" if g is None or not g["on"] else "full",
                   forecast=None if g is None else num(g["f"]), rank=place.get(t), ranked=n, mult=num(mult.get(t, 0.0)), money=num(share),
                   members=legs, held={q: num(share / len(legs)) for q in legs} if share > 1e-9 else {},
                   votes=OLDS[t]["votes"]))
(OUT / "seats12.json").write_text(json.dumps(dict(
    decision=ASOF, previous=str(prev.date()), mark=MARK, seats=JS,
    book=dict(spy_month=num(MC.iloc[-1]), spy_line=num(spy_thr), spy_above=up, size_factor=1.0, size_rule=1.0,
              chips_before_cap=num(chips), chips_cap=1.0, chips_cut=False, chips=sorted(B.CHIP),
              parked=num(parked), parking=list(S.PK), stale=stale)), indent=1, allow_nan=False))

pd.DataFrame([{"decision": x.date(), **{t: (round(BKs[x].get(t, 0), 5) if t in Z.F[x] else "") for t in TK}} for x in D]).to_csv(OUT / "seat_weights12.csv", index=False)

table(BK[d]).assign(book="BEST12", decision=d.date())[list(HOLD.columns)].to_csv(OUT / "holdings.csv", mode="a", header=False, index=False)

# ---------- the report section, put first ----------
L = []
p = L.append
p("\n== BEST12, how the money is set ==")
p("Main paper book: 12 seats, a seat is in with 2 of 3 votes, 1/N each (N = seats with data), money 0-2x by the forecast rank,")
p("no halving, no size-up, no chip cap, the rest in GLD XLP XLU. BESTMODEL below is the old 13-seat book, kept for the record.")
p("Votes as locked on data to 31 December 2025. MU and builders (DHI) therefore differ from the lists further down (13-seat books):")
for t in ("MU", "DHI"):
    p(f"  {t}: " + "; ".join(f"{'YES' if v['yes'] else 'no'} {v['name']} ({v['distance']})" for v in OLDS[t]["votes"]))
if N != 12:
    p(f"!!! ONLY {N} OF 12 SEATS HAVE DATA: {sorted(set(TK) - set(G))} missing")
if stale:
    p(f"Old inputs that this book may use: {stale}")
if not ranked:
    p("!!! a held seat has no forecast: equal parts this month")
p(f"{'seat':8s} {'state':5s} {'12m':>7s} {'1m':>7s} {'forecast':>8s} {'x':>5s} {'money':>7s}")
for t in sorted(TK, key=lambda t: -BKs[d].get(t, 0)):
    g = G.get(t)
    if g is None:
        p(f"{t:8s} no data"); continue
    p(f"{t:8s} {'IN' if g['on'] else 'out':5s} {g['m12']:+7.0%} {g['m1']:+7.1%} {g['f']:+8.3f} {mult.get(t, 0):5.2f} {BKs[d].get(t, 0):7.2%}")
if n >= 3 and ranked:
    p("forecast order (weakest to strongest) and gap to the next: " + ", ".join(f"{a}<{b} {G[b]['f'] - G[a]['f']:.3f}" for a, b in zip(order, order[1:])))
p(f"seats in {n} of {N}, in shares {1 - parked:.1%}, parked {parked:.1%}; chips and hardware {chips:.1%} (no cap)")
p(f"holdings (of {AMOUNT:,}): " + ", ".join(f"{a} {100 * w_:.2f}% {m_:.0f}" for a, w_, m_ in table(BK[d]).itertuples(index=False)))
ch = {a: BK[d].get(a, 0) - BK[prev].get(a, 0) for a in sorted(set(BK[d]) | set(BK[prev]))}
ch = {a: v for a, v in ch.items() if abs(v) >= .0005}
p(f"changed since {prev.date()}: " + (", ".join(f"{a} {100 * v:+.1f}" for a, v in sorted(ch.items(), key=lambda z: (-round(z[1], 9), z[0]))) + f"  | traded {50 * sum(abs(v) for v in ch.values()):.1f}% of the money" if ch else "no change"))

rep = (OUT / "REPORT.txt").read_text(); mark = "\n\n== HOLDINGS =="
assert rep.count(mark) == 1, "REPORT.txt: no place for the BEST12 section"
(OUT / "REPORT.txt").write_text(rep.replace(mark, "\n" + "\n".join(L) + mark))
