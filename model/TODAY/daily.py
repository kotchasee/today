"""python3 daily.py [--asof YYYY-MM-DD] [--skip-fetch]
Daily updater of the page "วันนี้ทำอะไร" (BEST12, the main paper book; the older 13-seat book is kept for the record).
Last completed US session -> fwd/fetch.py + fwd/run.py into fwd/daily/ -> store the month-end decision once in official/ ->
page/today.json -> one line. When something fails or is stale, today.json says so and keeps the last good view.
No questions, no AI. Exit code 0: page/today.json written with a usable view (maybe marked stale); 1: nothing usable."""
import sys, json, argparse, subprocess, os, shutil, re, math, datetime as dt
sys.dont_write_bytecode = True
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "BESTMODEL" / "fwd"
RUN = FWD / "daily"
NY, TH, UTC = ZoneInfo("America/New_York"), ZoneInfo("Asia/Bangkok"), dt.timezone.utc
FIRST = dt.date(2026, 12, 31)          # first official decision
START_MONEY = 10000.0
PARK = ["GLD", "XLP", "XLU"]
UNUSED = {"NG=F", "GC=F", "ZC=F", "^IRX", "^KS11", "^TWII"}      # fetched, but no holding depends on them: leaving them stale changes nothing

# NYSE full-day holidays
HOLIDAYS = {dt.date.fromisoformat(x) for x in """
2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19 2026-07-03 2026-09-07 2026-11-26 2026-12-25
2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25 2027-12-24
2028-01-17 2028-02-21 2028-04-14 2028-05-29 2028-06-19 2028-07-04 2028-09-04 2028-11-23 2028-12-25""".split()}
LAST_TABLE_YEAR = 2028


# ---------------- calendar ----------------
def is_session(d):
    return d.weekday() < 5 and d not in HOLIDAYS


def next_session(d):
    d += dt.timedelta(1)
    while not is_session(d):
        d += dt.timedelta(1)
    return d


def month_end(y, m):
    d = dt.date(y + m // 12, m % 12 + 1, 1) - dt.timedelta(1)
    while not is_session(d):
        d -= dt.timedelta(1)
    return d


def next_decision(asof):
    d = month_end(asof.year, asof.month)
    if d <= asof:
        n = asof.replace(day=1) + dt.timedelta(32)
        d = month_end(n.year, n.month)
    return max(d, FIRST)


def month_ends(a, b):
    """all month-end sessions in [a, b]"""
    out, y, m = [], a.year, a.month
    while (y, m) <= (b.year, b.month):
        d = month_end(y, m)
        if a <= d <= b:
            out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def window(trade):
    """the hours in which the order of trade day `trade` can be placed: from 00:00 Thai time to the New York close"""
    a = dt.datetime.combine(trade, dt.time(0, 0), TH).astimezone(UTC)
    b = dt.datetime.combine(trade, dt.time(16, 0), NY).astimezone(UTC)
    return a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ")


def last_session_yahoo(now):
    import requests
    r = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=1mo&interval=1d", headers={"User-Agent": "Mozilla/5.0"}, timeout=40)
    r.raise_for_status()
    stamps = r.json()["chart"]["result"][0]["timestamp"]
    local = now.astimezone(NY)
    days = [dt.datetime.fromtimestamp(s, NY).date() for s in stamps]
    return max(d for d in days if d < local.date() or (local.hour, local.minute) >= (16, 15))


def last_session_calendar(now):
    local = now.astimezone(NY)
    d = local.date()
    if not (is_session(d) and (local.hour, local.minute) >= (16, 15)):
        d -= dt.timedelta(1)
        while not is_session(d):
            d -= dt.timedelta(1)
    return d


# ---------------- Thai words ----------------
MON = "ม.ค. ก.พ. มี.ค. เม.ย. พ.ค. มิ.ย. ก.ค. ส.ค. ก.ย. ต.ค. พ.ย. ธ.ค.".split()


def thai_day(s):
    d = s if isinstance(s, dt.date) else dt.date.fromisoformat(str(s)[:10])
    return f"{d.day} {MON[d.month - 1]} {d.year}"


SEAT_NAME = dict(MU="Micron (MU)", NVDA="Nvidia (NVDA)", AMD="AMD", AVGO="Broadcom (AVGO)", LRCX="Lam Research (LRCX)", STX="Seagate (STX)",
                 TSLA="Tesla (TSLA)", NFLX="Netflix (NFLX)", FCX="เหมืองโลหะ", VLO="โรงกลั่นน้ำมัน", DHI="สร้างบ้าน", CRUISES="เรือสำราญ", AUTOS="รถยนต์และชิ้นส่วน")
ASSET_NAME = dict(GLD="กองทุนทองคำ", XLP="กองทุนหุ้นของใช้จำเป็น", XLU="กองทุนหุ้นสาธารณูปโภค", MU="Micron", NVDA="Nvidia", AMD="AMD", AVGO="Broadcom",
                  LRCX="Lam Research", STX="Seagate", TSLA="Tesla", NFLX="Netflix", FCX="Freeport-McMoRan", AA="Alcoa", VLO="Valero", MPC="Marathon Petroleum",
                  PSX="Phillips 66", DHI="D.R. Horton", LEN="Lennar", PHM="PulteGroup", KBH="KB Home", NVR="NVR", CCL="Carnival", RCL="Royal Caribbean",
                  NCLH="Norwegian Cruise", F="Ford", GM="General Motors", BWA="BorgWarner", APTV="Aptiv", GT="Goodyear")


def vote_name(raw):
    if raw == "Nanya revenue":
        return "ยอดขาย Nanya"
    if raw == "chip trend":
        return "แนวโน้มชิป"
    if raw.startswith("M5"):
        return "โมเดลคะแนน"
    return {"A": "ข้อมูลธุรกิจ", "B": "งบบริษัท", "C": "แนวโน้มราคา", "D": "ภาวะตลาด"}.get(raw[0], raw)


def minus(s):
    return s.replace("-", "−")


def price_move(text):
    m = re.search(r"flips it: ([+-][\d.]+%)", text)
    if m:
        v = m.group(1)
        return f"ถ้าราคาปิดวันตัดสิน{'ขึ้น' if v[0] == '+' else 'ลง'}จากตอนนี้ราว {v[1:]} เสียงนี้จะเปลี่ยน"
    if "no price move" in text:
        return "ราคาขยับอย่างเดียว (ในช่วง −60% ถึง +80%) ยังไม่ทำให้เสียงนี้เปลี่ยน"
    return ""


def flip_text(raw, text):
    """the engine's distance text in plain Thai; unknown wording gives an empty string, never a guess"""
    out = []
    if raw == "Nanya revenue":
        m = re.search(r"acceleration ([+-][\d.]+), needs (>=|>) ([+-][\d.]+)", text)
        if m:
            out.append(f"อัตราเร่งยอดขายตอนนี้ {minus(m.group(1))} ต้อง{'ได้อย่างน้อย' if m.group(2) == '>=' else 'มากกว่า'} {minus(m.group(3))}")
        out.append("เปลี่ยนได้เมื่อมียอดขายรายเดือนใหม่ (ราววันที่ 10)")
    elif raw == "chip trend":
        parts = re.findall(r"\((yes|no), ([+-][\d.]+)%\)", text)
        names = ["ราคา MU เทียบ 3 เดือนก่อน", "ดัชนีหุ้นชิป SOX เทียบเส้น 210 วัน", "ราคา SK hynix เทียบ 3 เดือนก่อน"]
        if len(parts) == 3:
            out.append("ต้องผ่านครบ 3 ข้อ")
            for n, (yes, v) in zip(names, parts):
                v = float(v)
                out.append(f"{n}: {'ผ่าน' if yes == 'yes' else 'ไม่ผ่าน'} (เปลี่ยนถ้า{'ขึ้น' if v > 0 else 'ลง'}ราว {abs(v):.1f}%)")
    elif raw.startswith("M5"):
        m = re.search(r"score ([+-][\d.]+)", text)
        if m:
            out.append(f"คะแนนตอนนี้ {minus(m.group(1))} ต้องมากกว่า 0")
    elif "forms true" in text:
        m = re.search(r"(\d+) of (\d+) forms true, (\d+) must turn (false|true)", text)
        if m:
            k, n, need, way = m.groups()
            if n == "0" and raw.startswith("A "):                                           # early in a month: the figure is not out yet
                return "ยอดขายรายเดือนล่าสุดจากไต้หวันยังไม่ออก (ราววันที่ 10) ระหว่างนี้ต้องได้ 'ใช่' ทั้ง 2 เสียงที่เหลือ"
            out.append(f"เกณฑ์ย่อยผ่าน {k} จาก {n} ข้อ ถ้า{'ไม่ผ่าน' if way == 'false' else 'ผ่าน'}เพิ่มอีก {need} ข้อ เสียงนี้จะเปลี่ยน")
        if "price move" in text:
            out.append(price_move(text))
        if "monthly revenue" in text:
            out.append("เปลี่ยนได้เมื่อมียอดขายรายเดือนใหม่จากไต้หวัน (ราววันที่ 10)")
        m = re.search(r"last filed (\d{4}-\d\d-\d\d)", text)
        if m:
            out.append(f"เปลี่ยนได้เมื่อมีงบใหม่ (ฉบับล่าสุด {thai_day(m.group(1))})")
        if "VIX" in text:
            out.append("ดูจาก S&P 500 กลุ่มอุตสาหกรรม และ VIX เทียบค่าเฉลี่ยของตัวเอง")
    elif "positive figures" in text:
        items = re.findall(r"\b([A-Z]{1,5}) (\d\.\d\d)", text)
        out.append("สัดส่วนตัวเลขในงบที่ดีขึ้น (เฉลี่ยต้องถึง 50%): " + ", ".join(f"{t} {float(v):.0%}" for t, v in items))
        out.append("เปลี่ยนได้เมื่อมีงบใหม่")
    elif "members' average" in text:
        out.append("ดูแนวโน้มราคาเฉลี่ยของหุ้นในกลุ่ม (ต้องถึง 50%)")
        out.append(price_move(text))
    elif "(flips at" in text:
        unit = next((th for en, th in (("WTI", "ราคาน้ำมันดิบ"), ("gasoline", "ราคาน้ำมันเบนซิน"), ("copper", "ราคาทองแดง"), ("mortgage", "ดอกเบี้ยบ้าน 30 ปี"), ("crack", "ส่วนต่างค่าการกลั่น")) if en in text), "ตัวเลข")
        m = re.search(r"now ([\d.]+):", text)
        if m:
            out.append(f"{unit}ตอนนี้ {m.group(1)} (ต้องผ่าน 2 ใน 3 ช่วง)")
        for n, yes, at in re.findall(r"(\d+)m (yes|no) \(flips at ([\d.]+)", text):
            out.append(f"เทียบ {n} เดือน: {'ผ่าน' if yes == 'yes' else 'ไม่ผ่าน'} (เปลี่ยนที่ระดับ {at})")
    return " · ".join(x for x in out if x)


def seat_view(s, main=False):
    votes = [dict(name=vote_name(v["name"]), yes=v["yes"], flip=flip_text(v["name"], v["distance"])) for v in s["votes"]]
    k = sum(1 for v in votes if v["yes"])
    if not s["has_data"]:
        flip = "ไม่มีข้อมูลพอ"
    elif s["in"]:
        flip = "จะหลุดถ้าเสียง 'ใช่' เปลี่ยนเป็น 'ไม่' 1 เสียง" if k == 2 else f"จะหลุดถ้าเสียง 'ใช่' เปลี่ยนเป็น 'ไม่' {k - 1} เสียง"
    else:
        flip = f"จะเข้าถ้าได้เสียง 'ใช่' เพิ่มอีก {2 - k} เสียง"
    note = ""
    if s["in"]:
        if s["size"] == "half":
            back = -s["m1"] / (1 + s["m1"])
            note = f"ถือครึ่งเดียว เพราะเดือนล่าสุดลง (กลับเป็นเต็มถ้าราคาขึ้นราว {back:.1%})"
        elif s["money"] <= 1e-9:
            note = "ผ่าน แต่คาดการณ์อยู่อันดับท้ายสุด จึงได้เงิน 0"
        elif not main and s["m12"] > 0 and s["m1"] >= 0:                 # BEST12 never halves
            note = f"จะเหลือครึ่งเดียวถ้าราคาลงราว {s['m1'] / (1 + s['m1']):.1%}"
    return dict(id=s["seat"], name=SEAT_NAME.get(s["seat"], s["seat"]), members=s["members"], inside=bool(s["in"]), half=s["size"] == "half",
                money=s["money"], votes=votes, flip=flip, note=note)


def exact_shares(w):
    """shares in steps of 0.01% that add to exactly 100% (largest remainder)"""
    total = sum(w.values())
    raw = {k: v / total * 10000 for k, v in w.items()}
    out = {k: int(v + 1e-9) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:10000 - sum(out.values())]:
        out[k] += 1
    return {k: v / 10000 for k, v in out.items()}


def reasons(seats, holdings, main=False):
    S, B = seats["seats"], seats["book"]
    n_out = sum(1 for s in S if not s["in"])
    n_half = sum(1 for s in S if s["size"] == "half")
    n_zero = sum(1 for s in S if s["in"] and s["money"] <= 1e-9)
    out = {}
    for a in holdings:
        mine = [s for s in S if a in s["held"]]
        if a in PARK:
            why = [f"ที่พักเงินที่ไม่ได้ลงหุ้น เพราะ {n_out} จาก {len(S)} ที่นั่งยังไม่ผ่าน"]
            if n_half:
                why.append(f"{n_half} ที่นั่งถือครึ่งเดียว")
            if B["chips_cut"]:
                why.append("หุ้นชิปเกินเพดาน 45% ส่วนเกินถูกพัก")
            if n_zero and not n_half and not main:                       # BEST12: a zero seat's part goes to the other seats, not to parking
                why.append(f"{n_zero} ที่นั่งผ่านแต่ได้เงิน 0")
        elif mine:
            s = mine[0]
            yes = [vote_name(v["name"]) for v in s["votes"] if v["yes"]]
            why = [f"ผ่าน {len(yes)} จาก {len(s['votes'])} เสียง" + (f" ({', '.join(yes)})" if yes else "")]
            if s["rank"]:
                why.append(f"คาดการณ์อันดับ {s['rank']} จาก {s['ranked']}")
            if s["size"] == "half":
                why.append("ถือครึ่งเดียวเพราะเดือนล่าสุดลง")
            if B["chips_cut"] and s["seat"] in B["chips"]:
                why.append("ถูกลดเพราะเพดานหุ้นชิป 45%")
            if len(s["members"]) > 1:
                why.append(f"แบ่งเท่ากันในกลุ่ม{SEAT_NAME.get(s['seat'], s['seat'])} {len(s['members'])} ตัว")
        else:
            why = []
        out[a] = " · ".join(why)
    return out


def book_from(folder, old=False):
    """holdings, reasons and seats of one run or one official folder: BEST12 (seats12.json) when it is there,
    else, or with old=True, the 13-seat BESTMODEL (seats.json), so that older official folders stay readable"""
    main = not old and (folder / "seats12.json").exists()
    seats = json.loads((folder / ("seats12.json" if main else "seats.json")).read_text())
    h = pd.read_csv(folder / "holdings.csv")
    h = h[h.book == ("BEST12" if main else "BESTMODEL")]
    assert set(h.decision.astype(str)) == {seats["decision"]}, f"{folder}: holdings.csv and seats.json are of different days"
    w = dict(zip(h.asset, h.weight.astype(float)))
    assert abs(sum(w.values()) - 1) < .002, f"{folder}: shares add to {sum(w.values())}"
    w = exact_shares(w)
    why = reasons(seats, w, main)
    order = sorted(w, key=lambda a: (a in PARK, -w[a], a))
    return dict(decision=seats["decision"], main=main, holdings=[dict(asset=a, name=ASSET_NAME.get(a, a), share=w[a], why=why[a]) for a in order],
                seats=[seat_view(s, main) for s in seats["seats"]], book=seats["book"])


def changes(old, new):
    """target of `old` (None = all cash) against target of `new`, by asset"""
    a = {h["asset"]: h["share"] for h in old["holdings"]} if old else {}
    b = {h["asset"]: h["share"] for h in new["holdings"]}
    out = []
    for k in set(a) | set(b):
        x, y = a.get(k, 0), b.get(k, 0)
        what = "ซื้อใหม่" if not x else "ขายหมด" if not y else "ซื้อเพิ่ม" if y > x + 1e-9 else "ขายออกบางส่วน" if y < x - 1e-9 else "เป้าเท่าเดิม"
        out.append(dict(asset=k, name=ASSET_NAME.get(k, k), before=x, after=y, action=what))
    return sorted(out, key=lambda c: (c["after"] >= c["before"], -abs(c["after"] - c["before"]), c["asset"]))   # sells first


# ---------------- prices, warnings, paper record ----------------
def series(data, name, col="adj"):
    d = pd.read_pickle(Path(data) / "px" / f"{name}.pkl")
    s = pd.Series(d[col].values, index=pd.to_datetime(d.date).dt.date)
    return s[~s.index.duplicated(keep="last")].sort_index().dropna()


def warnings_of(data, run, book, asof):
    spy = series(data, "SPY")
    spy = spy[spy.index <= asof]
    mu = json.loads((run / "mu.json").read_text())
    vix = series(data, "IDX_VIX", "close")
    vix = vix[vix.index <= asof]
    b = book
    return [dict(label="S&P 500 เทียบเส้นเฉลี่ย 10 เดือน", value=b["spy_month"] / b["spy_line"] - 1, kind="pct",
                 text="อยู่เหนือเส้น" if b["spy_above"] else "อยู่ใต้เส้น", note="วัดด้วยกองทุน SPY"),
            dict(label="S&P 500 ห่างจากจุดสูงสุดใน 1 ปี", value=float(spy.iloc[-1] / spy.iloc[-252:].max() - 1), kind="pct", text="", note="วัดด้วยกองทุน SPY"),
            dict(label="ดัชนีหุ้นชิป SOX เทียบเส้นเฉลี่ย 210 วัน", value=mu["sox"] / mu["sox_210avg"] - 1, kind="pct",
                 text="อยู่เหนือเส้น" if mu["sox"] > mu["sox_210avg"] else "อยู่ใต้เส้น", note=""),
            dict(label="VIX (ความผันผวนที่ตลาดคาด)", value=float(vix.iloc[-1]), kind="num", text="", note=f"ค่า ณ {thai_day(vix.index[-1])}")]


def cost(a):
    return .0025 if a == "MU" else .001 if a in PARK + ["SPY"] else .0015


def fix60(seats):
    """60% in the 12 seats in equal parts (no TSLA), 40% parked"""
    w = {q: .6 * x for q, x in held12(seats).items()}
    for q in PARK:
        w[q] = w.get(q, 0) + .4 / 3
    return w


def held12(seats):
    """the 12 seats just held: equal parts, members in equal parts, 100% in shares"""
    S = [s for s in seats["seats"] if s["members"] and s["seat"] != "TSLA"]
    w = {}
    for s in S:
        for q in s["members"]:
            w[q] = w.get(q, 0) + 1 / len(S) / len(s["members"])
    return w


def paper_record(official, data, asof):
    """daily value of 10,000 from the official decisions, trade at the close of the next session, after costs"""
    offs = official_list(official)
    empty = dict(start_money=START_MONEY, start=str(trade_day(official, offs[0]) if offs else next_session(FIRST)), dates=[], BEST12=[], BESTMODEL=[], HELD12=[], FIX60=[], SP500=[], filled=[])
    if not offs or not data:
        return empty
    t0 = trade_day(official, offs[0])
    spy = series(data, "SPY")
    days = [d for d in spy.index if t0 <= d <= asof]
    if not days:
        return empty
    plan_of = lambda old: {trade_day(official, d): {h["asset"]: h["share"] for h in book_from(official / str(d), old)["holdings"]} for d in offs}
    read = lambda d, f: json.loads((official / str(d) / f).read_text())
    s12 = {d: read(d, "seats12.json" if (official / str(d) / "seats12.json").exists() else "seats.json") for d in offs}
    # FIX60 and the 12 just held are reset at the first close after EVERY month end, with the members of the latest official decision
    monthly = lambda rule, seats: {max(t0, next_session(m)): rule(seats[max(d for d in offs if d <= m)]) for m in month_ends(offs[0], asof)}
    plans = dict(BEST12=plan_of(False), BESTMODEL=plan_of(True), HELD12=monthly(held12, s12), FIX60=monthly(fix60, s12), SP500={t0: {"SPY": 1.0}})
    assets = sorted({a for p in plans.values() for w in p.values() for a in w})
    px, filled = {}, []
    for a in assets:
        s = series(data, a)
        gaps = [d for d in days if d not in s.index]
        if gaps:
            filled.append(f"{a} ไม่มีราคา {len(gaps)} วัน ใช้ราคาล่าสุดก่อนหน้า")
        px[a] = s.reindex(sorted(set(s.index) | set(days))).ffill().reindex(days)
    out = dict(start_money=START_MONEY, start=str(t0), dates=[str(d) for d in days], filled=filled, before={})      # before: value on a trade day before its costs
    for name, plan in plans.items():
        pos, cash, vals, prev = {}, START_MONEY, [], None
        out["before"][name] = {}
        for d in days:
            if prev is not None:
                pos = {a: v * float(px[a][d] / px[a][prev]) for a, v in pos.items()}
            value = cash + sum(pos.values())
            if d in plan:
                w = plan[d]
                out["before"][name][str(d)] = round(value, 2)
                value -= sum(cost(a) * abs(w.get(a, 0) * value - pos.get(a, 0)) for a in set(w) | set(pos))
                for a, x in w.items():
                    assert x <= 0 or pd.notna(px[a][d]), f"no price for {a} on the trade day {d}"
                pos = {a: value * x for a, x in w.items() if x > 0}
                cash = value - sum(pos.values())
            vals.append(round(cash + sum(pos.values()), 2))
            prev = d
        out[name] = vals
    return out


def freshness(data, run, asof):
    rows, stale = [dict(what="ราคาหุ้นและกองทุน", value=f"ปิดตลาด {thai_day(asof)}")], []
    tw = pd.read_csv(data / "tw_rev.csv", dtype={"firm": str})
    p = pd.Period(tw.month.max(), "M")
    rows.append(dict(what="ยอดขายรายเดือนไต้หวัน", value=f"เดือน {MON[p.month - 1]} {p.year}"))
    st = json.loads((data / "status.json").read_text()) if (data / "status.json").exists() else {}
    filed = [v["last"] for k, v in st.items() if k.startswith("sec ") and v.get("last")]
    if filed:
        rows.append(dict(what="งบบริษัท (ฉบับใหม่สุดที่มี)", value=thai_day(max(filed))))
    m = pd.read_csv(data / "mortgage30.csv").date.max()
    rows.append(dict(what="ดอกเบี้ยบ้านสหรัฐ", value=thai_day(m)))
    eia = sorted({v["last"] for k, v in st.items() if k.startswith("eia ") and not v["ok"] and v.get("last")})
    if eia:
        stale.append(f"ราคาน้ำมันจาก EIA ดึงไม่ได้ ใช้ราคาฟิวเจอร์สแทนหลังวันที่ {thai_day(eia[0])}")
    else:
        rows.append(dict(what="ราคาน้ำมัน (EIA)", value=thai_day(pd.read_csv(data / "EIA_spot_WTI.csv").date.max()[:10])))
    for k, v in st.items():
        if not v["ok"] and not k.startswith("eia "):
            what = k.replace("yahoo ", "ราคา ").replace("sec ", "งบ ").replace("taiwan", "ยอดขายไต้หวัน").replace("mortgage", "ดอกเบี้ยบ้าน")
            stale.append(f"{what}: ดึงล่าสุดไม่ได้ ใช้ค่าเดิม")
    for k, v in json.loads((run / "seats.json").read_text())["book"]["stale"].items():
        if k.startswith("mortgage"):
            stale.append(f"ดอกเบี้ยบ้านเก่า (ล่าสุด {thai_day(v)})")
    return rows, stale


def blocking_stale(seats_book):
    """price series with no close on the decision day; weekly inputs (EIA, mortgage) do not block"""
    return {k: v for k, v in seats_book["stale"].items() if not (k.startswith("EIA_") or k.startswith("mortgage"))}


# ---------------- official decisions and today.json ----------------
def official_list(official):
    if not official.exists():
        return []
    return sorted(dt.date.fromisoformat(p.name) for p in official.iterdir() if re.fullmatch(r"\d{4}-\d\d-\d\d", p.name))


def trade_plan(asof, now):
    """(trade day, late): the next session; when the decision is written after that close, the first session still open to trade"""
    first = t = next_session(asof)
    while now.strftime("%Y-%m-%dT%H:%M:%SZ") > window(t)[1]:
        t = next_session(t)
    return t, t != first


def meta(official, d):
    f = official / str(d) / "meta.json"
    return json.loads(f.read_text()) if f.exists() else dict(trade=str(next_session(d)), late=False, written="", inputs_old=[])


def trade_day(official, d):
    return dt.date.fromisoformat(meta(official, d)["trade"])


def store_official(run, official, asof, now=None, incomplete=()):
    """month-end decision, written once, never overwritten"""
    dest = official / str(asof)
    if dest.exists() or asof < FIRST or asof != month_end(asof.year, asof.month):
        return False
    tmp = official / f".tmp-{asof}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in ("holdings.csv", "seats.json", "REPORT.txt"):
        shutil.copy(run / f, tmp / f)
    for f in ("seats12.json", "seat_weights12.csv"):                   # BEST12; main() has already checked that they are there
        if (run / f).exists():
            shutil.copy(run / f, tmp / f)
    now = now or dt.datetime.now(UTC)
    t, late = trade_plan(asof, now)
    (tmp / "meta.json").write_text(json.dumps(dict(decision=str(asof), trade=str(t), late=late, written=now.strftime("%Y-%m-%dT%H:%M:%SZ"), inputs_old=list(incomplete)), indent=1))
    if (run / "data/status.json").exists():
        shutil.copy(run / "data/status.json", tmp / "status.json")
    os.rename(tmp, dest)
    return True


def build_json(old, run, data, official, asof, problems, now, new_view=True):
    """old: the last today.json (or None). new_view False = keep its view (failed run, or an older --asof)."""
    J = dict(old or {})
    J.pop("logged", None)
    if new_view:
        view = book_from(run)
        J.update(asof=str(asof), view=view, warnings=[w for w in warnings_of(data, run, view["book"], asof) if math.isfinite(w["value"])])
        J["freshness"], J["stale"] = freshness(data, run, asof)
    J.setdefault("asof", None), J.setdefault("view", None), J.setdefault("warnings", []), J.setdefault("freshness", []), J.setdefault("stale", [])
    last = dt.date.fromisoformat(J["asof"]) if J["asof"] else None
    offs = official_list(official)
    J["official"] = None
    if offs:
        cur = book_from(official / str(offs[-1]))
        prev = book_from(official / str(offs[-2])) if len(offs) > 1 else None
        info = meta(official, offs[-1])
        trade = dt.date.fromisoformat(info["trade"])
        cur["late"], cur["written"], cur["inputs_old"] = info["late"], info["written"], info["inputs_old"]
        cur["trade"], (cur["act_from"], cur["act_until"]) = str(trade), window(trade)
        cur["changes"] = changes(prev, cur)
        cur["first"] = prev is None
        J["official"] = cur
    J["preview_changes"] = None
    if J["official"] and J["view"] and J["view"]["decision"] > J["official"]["decision"]:
        J["preview_changes"] = changes(J["official"], J["view"])
    if last:
        nd = next_decision(max(last, offs[-1]) if offs else last)
        missed = [d for d in month_ends(FIRST, max(last, FIRST)) if d <= last and d not in offs]
        J["missed"] = [str(d) for d in missed]
        for d in missed:
            problems.append(f"ยังไม่ได้บันทึกผลตัดสินรอบ {thai_day(d)} ให้รัน: python3 daily.py --asof {d}")
        nt = next_session(nd)
        J["next"] = dict(decision=str(nd), trade=str(nt), act_from=window(nt)[0])
    else:
        J["next"] = dict(decision=str(FIRST), trade=str(next_session(FIRST)), act_from=window(next_session(FIRST))[0])
    J["first_decision"], J["first_trade"] = str(FIRST), str(next_session(FIRST))
    try:
        J["paper"] = paper_record(official, data, last) if last else paper_record(official, None, FIRST)
        if new_view and last:                                                  # the stop rule, on the same prices
            import stop                                                       # here, not above: stop.py imports this file
            wait = any((now.date() - dt.date.fromisoformat(m)).days <= 14 for m in J["missed"])      # update.py still fills these in
            J["stop"] = stop.update(official, data, J["paper"], last, now, write=not wait, seen=(J.get("stop") or {}).get("pending")) or J.get("stop")
    except Exception as e:
        problems.append(f"คำนวณผลพอร์ตกระดาษหรือกติกาหยุดไม่ได้: {plain(e)}")
        J.setdefault("paper", paper_record(official, None, FIRST))
    try:
        import stop
        stop.main_book(J, official)
    except Exception as e:                                                     # the stop rule must never hide the model's decision
        problems.append(f"กติกาเปลี่ยนตัวหลักใช้ไม่ได้ในรอบนี้ รายการที่เห็นเป็นของโมเดลเดิม: {plain(e)}")
    if now.astimezone(NY).year >= LAST_TABLE_YEAR:
        problems.append("ตารางวันหยุดตลาดสิ้นสุดปี 2028 ต้องเพิ่มปีถัดไป")
    J["problems"] = problems
    J["generated"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    return J


def todo(J, now):
    """same rule as the page"""
    t = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    age = (now.astimezone(NY).date() - dt.date.fromisoformat(J["asof"])).days if J.get("asof") else 999
    o = J.get("official")
    if o and o["act_from"] <= t <= o["act_until"]:
        lst = ", ".join(f"{c['action']} {c['asset']} ({c['before']:.1%} -> {c['after']:.1%})" for c in o["changes"] if c["action"] != "เป้าเท่าเดิม")
        return "วันนี้ต้องปรับพอร์ต: " + (lst or "เป้าหมายไม่เปลี่ยน ปรับให้ตรงยอด")
    missed = any(not o or d > o["decision"] for d in J.get("missed", []))
    if (t >= J["next"]["act_from"] and (not o or o["decision"] < J["next"]["decision"])) or age > 4 or not J.get("view") or missed:
        return "ยังบอกไม่ได้ ข้อมูลยังไม่อัปเดต"
    if not o:
        return "รอบแรกยังไม่เริ่ม"
    return "วันนี้ไม่ต้องทำอะไร" + (f" (ปรับพอร์ตวันที่ {thai_day(o['trade'])})" if t < o["act_from"] else "")


def write(page, J):
    page.mkdir(parents=True, exist_ok=True)
    tmp = page / "today.json.tmp"
    tmp.write_text(json.dumps(J, ensure_ascii=False, indent=1, allow_nan=False))
    os.replace(tmp, page / "today.json")


def plain(e):
    """error text for the public page: no folder names of this machine"""
    s = str(e).replace(str(HERE.parent) + os.sep, "").replace(str(Path.home()), "~")
    return re.sub(r"(?:[A-Za-z]:)?(?:/[\w.\-~]+){2,}/", "", s)[:200] or type(e).__name__


def run_step(args, log):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with open(log, "w") as f:
        return subprocess.run([sys.executable, *args], cwd=FWD, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=3600).returncode


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--asof")
    a.add_argument("--skip-fetch", action="store_true")
    A = a.parse_args(argv)
    now = dt.datetime.now(UTC)
    official, page, logs = HERE / "official", HERE / "page", HERE / "logs"
    logs.mkdir(exist_ok=True)
    try:
        old = json.loads((page / "today.json").read_text())
    except (OSError, ValueError):
        old = None
    problems, incomplete, ok, asof = [], [], False, None
    data = RUN / "data"
    if A.skip_fetch and not (data / "px/SPY.pkl").exists():
        data = FWD / "rehearsal/data"
    try:
        if A.asof:
            asof = dt.date.fromisoformat(A.asof)
            assert is_session(asof) and asof <= last_session_calendar(now), f"{asof} is not a completed US session"
        else:
            asof = last_session_yahoo(now)
            expected = last_session_calendar(now)
            if asof < expected:
                problems.append(f"Yahoo ยังไม่มีราคาปิดของ {thai_day(expected)}")
        if not A.skip_fetch:
            if run_step(["fetch.py", str(asof), "--out", str(RUN)], logs / "fetch.log"):
                raise RuntimeError("ดึงข้อมูลไม่สำเร็จ (ดู logs/fetch.log)")
        status = json.loads((data / "status.json").read_text()) if (data / "status.json").exists() else {}
        failed = [k for k, x in status.items() if not x["ok"] and not k.startswith("eia ")]        # EIA has its agreed stand-in
        prices = [k[6:] for k in failed if k.startswith("yahoo ") and k[6:] not in UNUSED]      # UNUSED ones are only listed as stale
        incomplete = [k for k in failed if not k.startswith("yahoo ")]
        if prices:
            raise RuntimeError("ดึงราคาไม่ครบ: " + ", ".join(prices[:8]))
        if run_step(["run.py", str(asof), "--data", str(data), "--out", str(RUN)], logs / "run.log"):
            raise RuntimeError("คำนวณโมเดลไม่สำเร็จ (ดู logs/run.log)")
        seats = json.loads((RUN / "seats.json").read_text())
        assert seats["decision"] == str(asof), "seats.json is not of the day asked"
        main12 = json.loads((RUN / "seats12.json").read_text())
        assert main12["decision"] == str(asof) and (RUN / "seat_weights12.csv").exists(), "seats12.json is not of the day asked"
        bad = {**blocking_stale(seats["book"]), **blocking_stale(main12["book"])}
        if bad:
            raise RuntimeError("ข้อมูลราคาไม่ครบถึงวันล่าสุด: " + ", ".join(f"{k} (ถึง {v})" for k, v in bad.items()))
        ok = True
    except Exception as e:
        problems.append(f"อัปเดตไม่สำเร็จ: {plain(e)} หน้านี้แสดงข้อมูลชุดสุดท้ายที่ใช้ได้")

    # reports, Taiwan revenue or the mortgage rate could not be refreshed: the decision waits for the repeat run, then it is written with a note
    stored = store_official(RUN, official, asof, now, incomplete) if ok and (not incomplete or now.date() > asof) else False
    newer = bool(old and old.get("asof") and asof and old["asof"] > str(asof))       # an older --asof never replaces a newer view
    J = build_json(old, RUN, data, official, asof, problems, now, new_view=ok and not newer)
    J["incomplete"] = incomplete
    write(page, J)

    o = J["official"]
    if stored:
        moved = [c for c in o["changes"] if c["action"] != "เป้าเท่าเดิม"]
        state = f"บันทึกผลตัดสินใหม่ {o['decision']} ({'เปลี่ยน ' + str(len(moved)) + ' รายการ' if moved else 'ไม่เปลี่ยน'})"
    else:
        state = f"ผลตัดสินทางการไม่เปลี่ยน ({o['decision']})" if o else "ยังไม่มีผลตัดสินทางการ"
    print(f"{J['asof'] or 'ไม่มีข้อมูล'} | {state} | {todo(J, now)} | ข้อมูลเก่า/แทน: {'; '.join(J['stale'] + J['problems']) or 'ไม่มี'}")
    return 0 if J["view"] else 1


if __name__ == "__main__":
    sys.exit(main())
