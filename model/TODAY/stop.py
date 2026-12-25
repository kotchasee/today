"""The stop rule (BESTMODEL/FORWARD.md points 8 and 9), worked out by the program from daily closes. Called by daily.py.
In an S&P 500 fall of 10% or more the model (BEST12) may fall at most 1.5 times as deep, and must be ahead of the S&P on the day the S&P is
whole again. A breach is a warning; if the model is not ahead on that day, or breaches again in a later fall, FIX60 becomes the main book.
Levels are 1 on 6 October 2026 (the S&P's high): stop_base.json up to 21 December, then the same holdings carried on by daily prices, and
from the first official trade day on, the paper record. The verdicts are kept in official/stop.json: added to, never changed.
A verdict is written only when a second download, at least 20 minutes later, gives the same one (one false close must not change the main
book for ever). Correction by hand: set "cancelled": "why" in that entry; it stays in the file as a trace and the day gives no verdict."""
import json, math, os, datetime as dt
from pathlib import Path
import daily as D

BASE = Path(__file__).resolve().parent / "stop_base.json"
LIMIT, FALL = 1.5, -.10 + 1e-9        # a fall of exactly 10% counts
WAIT = 20                          # minutes between the two downloads that must agree
BOOKS = ("BEST12", "FIX60")
SIMPLE = "แบบง่าย (หุ้น 60% คงที่)"


def day(s):
    return dt.date.fromisoformat(s)


# ---------------- daily levels of SPY, BEST12 and FIX60 ----------------
def targets(official, d):
    """what the two books buy at the trade of the official decision d"""
    f = official / str(d) / "seats12.json"
    seats = json.loads((f if f.exists() else official / str(d) / "seats.json").read_text())
    return dict(BEST12={h["asset"]: h["share"] for h in D.book_from(official / str(d))["holdings"]}, FIX60=D.fix60(seats))


def levels(official, data, paper, asof):
    """[(day, {SPY, BEST12, FIX60})] from 6 October 2026 to asof"""
    B = json.loads(BASE.read_text())
    end = day(B["end"])
    out = [(day(d), {k: B[k][i] for k in ("SPY", *BOOKS)}) for i, d in enumerate(B["dates"]) if day(d) <= asof]
    if asof <= end:
        return out
    spy = D.series(data, "SPY")
    days = [d for d in spy.index if end < d <= asof]
    offs = D.official_list(official)
    t0 = D.trade_day(official, offs[0]) if offs else None
    chained = bool(offs and t0 > end and paper["dates"] and day(paper["dates"][0]) == t0)
    px = {}
    for a in {a for n in BOOKS for a in B["weights"][n]} | {"SPY"}:
        s = D.series(data, a)
        px[a] = s.reindex(sorted(set(s.index) | {end, *days})).ffill()          # a missing price day keeps the last close
    ratio = lambda a, d: float(px[a][d] / px[a][end])
    rows = {d: dict(SPY=B["SPY"][-1] * ratio("SPY", d)) for d in days}
    for n in BOOKS:
        w = B["weights"][n]
        for d in days:
            rows[d][n] = B[n][-1] * sum(x * ratio(a, d) for a, x in w.items())
        if chained and t0 <= asof:
            pos = {a: B[n][-1] * x * ratio(a, t0) for a, x in w.items()}
            value, new = sum(pos.values()), targets(official, offs[0])[n]
            start = value - sum(D.cost(a) * abs(new.get(a, 0) * value - pos.get(a, 0)) for a in set(new) | set(pos))
            for d, v in zip(paper["dates"], paper[n]):
                if day(d) <= asof:
                    rows[day(d)][n] = start * v / paper[n][0]
    return out + [(d, rows[d]) for d in days]


# ---------------- the rule ----------------
def filed(official):
    f = official / "stop.json"
    return json.loads(f.read_text())["events"] if f.exists() else []


def events(official):
    return [e for e in filed(official) if not e.get("cancelled")]


def walk(L, stored, dead=()):
    """replays the rule day by day; returns (position on the last day, verdicts not yet stored). dead: days cancelled by hand.
    The first breach is a warning, remembered through the next fall of 10% only; a second one changes the main book. A breach is a fall more
    than 1.5 times as deep, or (after the first fall) being behind on the day the S&P is whole."""
    known = {day(e["day"]): e for e in stored}
    last = max(known, default=dt.date.min)
    peak_day, peak = L[0]
    s = b = deep_s = deep_b = 0.0
    breach = remembered = False
    main, new = "BEST12", []

    def verdict(d, kind):
        new.append(dict(day=str(d), kind=kind, since=str(peak_day), spy=round(s, 6), book=round(b, 6), spy_deep=round(deep_s, 6),
                        book_deep=round(deep_b, 6), ratio=round(deep_b / deep_s, 4) if deep_s < 0 else None))

    for d, x in L[1:]:
        if str(d) in dead:                                                     # a day cancelled by hand: its close counts for nothing
            continue
        s, b = x["SPY"] / peak["SPY"] - 1, x["BEST12"] / peak["BEST12"] - 1
        whole = s >= -1e-9 or d in known and known[d]["kind"] != "again"         # a stored recovery stays one, though old closes are revised
        if not whole:
            deep_s, deep_b = min(deep_s, s), min(deep_b, b)
        over = deep_s <= FALL and deep_b / deep_s > LIMIT
        kind = None
        if not whole and over:
            breach = True
            kind = "again" if remembered else None
        elif whole and (breach or remembered and deep_s <= FALL):
            kind = "ahead" if b > s + 1e-9 else "behind"
            if kind == "ahead" and not breach:                                # the fall after the breach passed clean
                kind, remembered = None, False
        elif whole and deep_s <= FALL and b <= s + 1e-9:                       # not too deep, but behind: a first breach
            remembered = True
        if d in known:
            kind = known[d]["kind"]
        elif kind and (d <= last or main == "FIX60"):
            kind = None
        elif kind:
            verdict(d, kind)
        if kind == "ahead":
            remembered, breach = True, False
        elif kind:
            main = "FIX60"
        if whole:
            peak_day, peak, deep_s, deep_b, breach = d, x, 0.0, 0.0, False
    open_ = deep_s <= FALL
    ratio = deep_b / deep_s if open_ else None
    state = "switched" if main == "FIX60" else "warning" if open_ and ratio > LIMIT else "ok"
    return dict(state=state, main=main, since=str(peak_day), asof=str(L[-1][0]), spy_now=s, spy_deep=deep_s, book_now=b, book_deep=deep_b,
                open=open_, breached=breach, remembered=remembered, ratio=ratio,
                need_spy=max(1 / (1 + s) - 1, 0), need_book=max(1 / (1 + b) - 1, 0)), new


# ---------------- Thai words ----------------
def move(v):
    return f"{'ขึ้น' if v > 0 else 'ลง'} {abs(v):.1%}"


def reason(e):
    if e["kind"] == "again":
        return (f"ตลาดตกเกิน 10% อีกรอบ (นับจาก {D.thai_day(e['since'])}) แล้วพอร์ตของโมเดลลงลึกเป็น {e['ratio']:.2f} เท่าของ S&P 500 "
                f"เกินเกณฑ์ {LIMIT} เป็นครั้งที่สอง")
    head = f"วันที่ S&P 500 กลับถึงจุดเดิมของ {D.thai_day(e['since'])} พอร์ตของโมเดล{move(e['book'])} "
    if e["kind"] == "ahead":
        return head + "ยังนำ S&P 500 จึงจบการเตือน"
    return head + f"ตาม S&P 500 ({move(e['spy'])}) ไม่ทัน"


def words(p, stored):
    """(the live sentence in the part about falls, the short line near the top or an empty string)"""
    since = D.thai_day(p["since"])
    switched = next((e for e in stored if e["kind"] != "ahead" and e["day"] <= p["asof"]), None)
    if p["main"] == "FIX60" and switched:
        top = f"ตัวหลักเปลี่ยนเป็น{SIMPLE} แล้ว ตั้งแต่ {D.thai_day(switched['day'])} เพราะ{reason(switched)}"
        return top + " โมเดลเดิมยังจดต่อไว้เทียบ", top
    if not p["open"]:
        text = f"ตอนนี้ S&P 500 ไม่ได้อยู่ในช่วงตกเกิน 10% จึงไม่มีการเตือน"
        if p["remembered"]:
            text += " แต่รอบก่อนเคยเกินเกณฑ์ ถ้ารอบหน้าเกินอีก จะเปลี่ยนตัวหลักเป็นแบบง่ายในวันนั้น"
        return text, ""
    text = (f"ตั้งแต่ {since} พอร์ต{move(p['book_now'])} S&P 500 {move(p['spy_now'])} ลึกสุดเป็น {p['ratio']:.2f} เท่า "
            + (f"เกินเกณฑ์ {LIMIT}" if p["ratio"] > LIMIT else f"ตอนนี้อยู่ในเกณฑ์ {LIMIT}"))
    if p["remembered"]:
        text += f" รอบก่อนเคยเกินเกณฑ์แล้ว ถ้ารอบนี้เกิน {LIMIT} เท่าอีก จะเปลี่ยนตัวหลักเป็นแบบง่ายในวันนั้น"
    elif p["breached"]:
        need = f" (ต้องขึ้น {p['need_book']:.1%})" if p["need_book"] > 0 else ""
        text += ("" if p["ratio"] > LIMIT else " แต่รอบนี้เคยเกินแล้ว") + (f" ถ้า S&P กลับไปจุดเดิม (ต้องขึ้นอีก {p['need_spy']:.1%}) "
                f"แล้วพอร์ตยังตามไม่ทัน{need} จะเปลี่ยนตัวหลักเป็นแบบง่าย")
    top = (f"อยู่ในช่วงเตือน: ตั้งแต่ {since} พอร์ตลงลึกเป็น {p['ratio']:.2f} เท่าของ S&P 500 เกินเกณฑ์ {LIMIT}" if p["state"] == "warning" else "")
    return text, top


# ---------------- what daily.py calls ----------------
def agreed(e, seen, now):
    """an earlier download, WAIT minutes ago or more, gave the same verdict"""
    then = [x for x in seen or [] if x["day"] == e["day"] and x["kind"] == e["kind"]]
    return bool(then) and (now - dt.datetime.fromisoformat(then[0]["seen"].replace("Z", "+00:00"))).total_seconds() >= WAIT * 60


def update(official, data, paper, asof, now, write=True, seen=None):
    """J["stop"]; a verdict that may not be written yet (a month end is missing, or no second download) waits as "pending".
    seen: "pending" of the last J["stop"], the verdicts that wait for a second download; "any" = do not wait"""
    if asof < day(json.loads(BASE.read_text())["dates"][0]):
        return None
    L, stored, dead = levels(official, data, paper, asof), events(official), {e["day"] for e in filed(official) if e.get("cancelled")}
    if not all(math.isfinite(v) for _, x in L for v in x.values()):
        raise ValueError("a level of the stop rule is not a number")
    p, new = walk(L, stored, dead)
    if new and (not write or seen != "any" and not all(agreed(e, seen, now) for e in new)):
        p, _ = walk([x for x in L if str(x[0]) < new[0]["day"]], stored, dead)      # as it stood on the day before
        p["text"], p["top"] = words(p, stored)
        first = lambda e: next((x["seen"] for x in seen or [] if seen != "any" and (x["day"], x["kind"]) == (e["day"], e["kind"])), now.strftime("%Y-%m-%dT%H:%M:%SZ"))
        p["pending"] = [dict(day=e["day"], kind=e["kind"], seen=first(e)) for e in new]
        what = "S&P 500 กลับถึงจุดเดิมและพอร์ตนำอยู่ การเตือนกำลังจะจบ" if new[0]["kind"] == "ahead" else "เข้าเงื่อนไขเปลี่ยนตัวหลักแล้ว"
        p["text"] = f"ราคาปิด {D.thai_day(new[0]['day'])}: {what} กำลังดึงราคาอีกรอบเพื่อยืนยันก่อนตัดสิน"
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in p.items()}
    if new:
        for e in new:
            t, late = D.trade_plan(day(e["day"]), now)
            e.update(trade=str(t), late=late, written=now.strftime("%Y-%m-%dT%H:%M:%SZ"), reason=reason(e))
        official.mkdir(parents=True, exist_ok=True)
        tmp = official / ".stop.json.tmp"
        tmp.write_text(json.dumps(dict(events=filed(official) + new), ensure_ascii=False, indent=1))
        stored = stored + new
        os.replace(tmp, official / "stop.json")
    p["text"], p["top"] = words(p, stored)
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in p.items()}


def seats_for(official, offs, view):
    """the 12 seats and their members, from the latest official decision, else from the last view"""
    if offs and (official / str(offs[-1]) / "seats12.json").exists():
        return json.loads((official / str(offs[-1]) / "seats12.json").read_text())["seats"]
    return [dict(seat=s["id"], members=s["members"]) for s in view["seats"]]


def main_book(J, official):
    """after the change: J["official"] (what to do) is FIX60 from the next close on, reset at each month end's next close;
    the model's own decision moves to J["logged"]"""
    e = next((e for e in events(official) if e["kind"] != "ahead"), None)
    if not e or not J.get("view"):
        return
    offs = D.official_list(official)
    after = [d for d in offs if str(d) >= e["day"]]
    seats = seats_for(official, offs, J["view"])
    w = D.exact_shares(D.fix60(dict(seats=seats)))
    members = {q: len(s["members"]) for s in seats for q in s["members"]}
    why = {a: "ส่วนพักเงิน 40% แบ่งสามส่วนเท่ากัน" if a in D.PARK else
           "หุ้น 60% แบ่งให้ 12 กลุ่มเท่ากัน กลุ่มละ 5%" + (f" แล้วแบ่งเท่ากันในกลุ่ม {members[a]} ตัว" if members[a] > 1 else "") for a in w}
    holdings = [dict(asset=a, name=D.ASSET_NAME.get(a, a), share=w[a], why=why[a]) for a in sorted(w, key=lambda a: (a in D.PARK, -w[a], a))]
    seatview = [dict(s, inside=True, half=False, money=.05, note="", flip="") for s in J["view"]["seats"]]
    cur = dict(fix60=True, main=True, holdings=holdings, seats=seatview, book=dict(J["view"]["book"], parked=.4), inputs_old=[])
    info = D.meta(official, after[-1]) if after else None
    if info and info["trade"] > e["trade"]:                                    # a month-end reset after the change
        cur.update(decision=str(after[-1]), trade=info["trade"], late=info["late"], written=info["written"], first=False)
        cur["changes"] = D.changes(cur, cur)
    else:                                                                      # the change itself: from what is held now
        held = [d for d in offs if D.meta(official, d)["trade"] < e["trade"]]
        prev = D.book_from(official / str(held[-1])) if held else None
        cur.update(decision=str(after[-1]) if after else e["day"], trade=e["trade"], late=e["late"], written=e["written"], first=prev is None)
        cur["changes"] = D.changes(prev, cur)
    cur["act_from"], cur["act_until"] = D.window(day(cur["trade"]))
    J["logged"], J["official"], J["preview_changes"] = J.get("official"), cur, None
