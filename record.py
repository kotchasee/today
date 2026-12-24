"""The log book: what was decided, and what following it would have given. Reads model/TODAY/official/ (written once per month end) and
today.json; writes LOG.md, record/rounds.csv, record/assets.csv and one line per session in record/views.csv. Paper only."""
import csv, json, datetime as dt
import pandas as pd, daily as D

LAST = None                                      # the rounds of this run, for the public page
NAMES = (("BEST12", "โมเดล"), ("HELD12", "ถือ 12 กลุ่มเฉยๆ"), ("BESTMODEL", "รุ่นเดิม (13 ที่นั่ง)"), ("FIX60", "แบบง่าย (หุ้น 60% คงที่)"), ("SP500", "S&P 500"))


def pct(x, sign=True):
    return "–" if x is None else f"{100 * x:{'+' if sign else ''}.1f}%".replace("-", "−")


def money(x):
    return f"{x:+,.0f}".replace("-", "−")


def rounds(official, data, q):
    """one entry per official decision, newest last; money adds up: gains of the holdings − cost = change of the paper value"""
    offs = D.official_list(official); dates = q["dates"]; out = []; prev = None
    value = lambda n, d, before: (q["before"][n].get(d) if before else None) or q[n][dates.index(d)]
    for k, d in enumerate(offs):
        book, info = D.book_from(official / str(d)), D.meta(official, d); t = info["trade"]; r = dict(no=k + 1, decision=str(d), trade=t, late=info["late"], state="รอวันปรับพอร์ต", end=None, result={}, cost=None, picked=None, left=None, why={h["asset"]: h["why"] for h in book["holdings"]}, seats=[(s["name"], s["inside"]) for s in book["seats"]])
        r["assets"] = [dict(asset=c["asset"], name=c["name"], action=c["action"], was=c["before"], share=c["after"], buy=None, last=None, ret=None, gain=None) for c in D.changes(prev, book)]; prev = book; out.append(r)
        if t not in dates:
            continue
        nxt = D.meta(official, offs[k + 1])["trade"] if k + 1 < len(offs) else None; closed = nxt in dates; e = nxt if closed else dates[-1]; r["state"], r["end"] = ("จบแล้ว" if closed else "กำลังนับ"), e
        for n, _ in NAMES:
            r["result"][n] = value(n, e, closed) / value(n, t, True) - 1
        r["start_value"], r["end_value"] = value("BEST12", t, True), value("BEST12", e, closed); base = value("BEST12", t, False); r["cost"] = r["start_value"] - base; a, b = dt.date.fromisoformat(t), dt.date.fromisoformat(e)
        def grow(x, col="adj"):
            s = D.series(data, x, col); s = s[s.index <= b]; return s[s.index <= a].iloc[-1], s.iloc[-1]
        for c in r["assets"]:
            (p0, p1), (c0, c1) = grow(c["asset"]), grow(c["asset"], "close"); c["buy"], c["last"], c["ret"] = float(c0), float(c1), float(p1 / p0 - 1); c["gain"] = base * c["share"] * c["ret"]
        gap = sum(c["gain"] for c in r["assets"]) - r["cost"] - (r["end_value"] - r["start_value"]); assert abs(gap) < 1.5, f"round {k + 1}: holdings and total differ by {gap:.2f}"
        seat = {s["name"]: sum(float(y / x - 1) for x, y in map(grow, s["members"])) / len(s["members"]) for s in book["seats"]}; av = lambda v: sum(v) / len(v) if v else None
        r["picked"], r["left"] = av([seat[n] for n, i in r["seats"] if i]), av([seat[n] for n, i in r["seats"] if not i])
    return out


def score(R):
    done = [r for r in R if r["state"] == "จบแล้ว"]; b = [r for r in done if r["picked"] is not None and r["left"] is not None]
    return dict(done=len(done), won=sum(r["result"]["BEST12"] > r["result"]["FIX60"] for r in done), plus=sum(r["result"]["BEST12"] > 0 for r in done), picks=len(b), right=sum(r["picked"] > r["left"] for r in b))


def table(R):
    L = ["| รอบ | ตัดสิน | สถานะ | โมเดล | ถือ 12 กลุ่มเฉยๆ | แบบง่าย | S&P 500 |", "|---:|---|---|---:|---:|---:|---:|"]
    return L + [f"| {r['no']} | {D.thai_day(r['decision'])}{' (ออกช้า)' if r['late'] else ''} | {r['state']} | {pct(r['result'].get('BEST12'))} | {pct(r['result'].get('HELD12'))} | {pct(r['result'].get('FIX60'))} | {pct(r['result'].get('SP500'))} |" for r in reversed(R)]


def log(R, q, esc):
    day = D.thai_day; L = ["# บันทึกการตัดสินของโมเดล\n"]; p = L.append
    if not R:
        p(f"ยังไม่มีคำตัดสิน รอบแรกคือ **{day(D.FIRST)}** ปรับพอร์ต **{day(D.next_session(D.FIRST))}** จากนั้นหน้านี้จะจดเองทุกรอบ\n")
    if q["dates"]:
        p(f"ถ้าทำตามทุกครั้งด้วยเงิน {q['start_money']:,.0f} ตั้งแต่ {day(q['start'])} ถึง {day(q['dates'][-1])}\n"); p("| | เป็นเงิน | ผลรวม | ลงหนักสุด |\n|---|---:|---:|---:|")
        for n, name in NAMES:
            top, low = q["start_money"], 0
            for x in q[n]:
                top = max(top, x); low = min(low, x / top - 1)
            p(f"| {name} | {q[n][-1]:,.0f} | {pct(q[n][-1] / q['start_money'] - 1)} | {pct(low, False)} |")
        p("")
    if R:
        s = score(R); p("## ทุกรอบ\n"); p("\n".join(table(R)) + "\n")
        if s["done"]:
            p(f"จบแล้ว {s['done']} รอบ · โมเดลชนะแบบง่าย {s['won']} รอบ · ได้กำไร {s['plus']} รอบ" + (f" · หุ้นที่เลือกทำได้ดีกว่าหุ้นที่ไม่เลือก {s['right']} จาก {s['picks']} รอบ" if s["picks"] else "") + "\n")
        p("ผลไม่กี่รอบยังแยกฝีมือจากโชคไม่ได้\n")
    for r in reversed(R):
        p(f"## รอบที่ {r['no']}: ตัดสิน {day(r['decision'])}\n"); p(f"ปรับพอร์ต {day(r['trade'])}{' (ออกช้ากว่าปกติ)' if r['late'] else ''} · **{r['state']}**" + (f" · นับถึง {day(r['end'])}" if r["end"] else "") + "\n")
        if r["end"]:
            p(f"เงิน {r['start_value']:,.0f} → **{r['end_value']:,.0f}** ({pct(r['result']['BEST12'])}) หลังหักค่าธรรมเนียม {r['cost']:,.0f} · ถือ 12 กลุ่มเฉยๆ {pct(r['result']['HELD12'])} · แบบง่าย {pct(r['result']['FIX60'])} · S&P 500 {pct(r['result']['SP500'])}\n"); p("| ตัว | ทำอะไร | สัดส่วน | ราคาวันปรับ | ราคาล่าสุด | ผลของตัวนี้ | ได้/เสีย |\n|---|---|---:|---:|---:|---:|---:|")
            for c in sorted(r["assets"], key=lambda c: (-c["share"], c["asset"])):
                p(f"| **{c['asset']}** | {c['action']} | {pct(c['share'], False)} | {c['buy']:,.2f} | {c['last']:,.2f} | {pct(c['ret'])} | {money(c['gain']) if c['share'] else '–'} |")
            if any(not c["share"] for c in r["assets"]):
                p("\nตัวที่ขายหมด: ผลที่เห็นคือราคาหลังขาย ถ้าติดลบแปลว่าขายถูก")
            p(f"\nหุ้นที่เลือกเฉลี่ย {pct(r['picked'])} · หุ้นที่ไม่เลือกเฉลี่ย {pct(r['left'])}\n")
        else:
            p("| ตัว | ทำอะไร | จาก | เป็น |\n|---|---|---:|---:|"); [p(f"| **{c['asset']}** | {c['action']} | {pct(c['was'], False)} | {pct(c['share'], False)} |") for c in r["assets"]]; p("")
        p("<details><summary>เหตุผลตอนตัดสิน</summary>\n"); [p(f"- **{a}**: {esc(w)}") for a, w in r["why"].items()]; p("- ไม่เลือก: " + esc(", ".join(n for n, i in r["seats"] if not i))); p("\n</details>\n")
    p("---\nผลรวมปันผลแล้ว ราคาในตารางคือราคาปิดจริง · หักค่าธรรมเนียมแล้ว (MU 0.25%, กองทุนพัก 0.10%, หุ้นอื่น 0.15%) · ยังเป็นพอร์ตกระดาษ · ไม่ใช่คำแนะนำการลงทุน  \nไฟล์ตาราง: [record/rounds.csv](record/rounds.csv) · [record/assets.csv](record/assets.csv) · [record/views.csv](record/views.csv) (ภาพรายวัน)\n\n[กลับหน้าแรก](README.md)")
    return "\n".join(L) + "\n"


def write(root, J, esc):
    """returns the lines for README.md"""
    global LAST
    LAST = None
    T = root / "model/TODAY"; data = D.RUN / "data"; q = J["paper"]; rec = root / "record"; rec.mkdir(exist_ok=True); v = J.get("view")
    f = rec / "views.csv"; seen = {x.split(",")[0] for x in f.read_text().splitlines()} if f.exists() else set()
    if v and not J["problems"] and v["decision"] not in seen:                       # one line per session, never changed
        with open(f, "a", newline="") as h:
            w = csv.writer(h); seen or w.writerow(["session", "written_utc", "holdings", "seats_in"]); w.writerow([v["decision"], J["generated"], " ".join(f"{x['asset']}:{x['share']:.4f}" for x in v["holdings"]), " ".join(s["id"] for s in v["seats"] if s["inside"])])
    if q["dates"] and not (data / "px/SPY.pkl").exists():
        x = pd.read_csv(rec / "rounds.csv").astype(object); x = x.where(x.notna(), None)  # no prices on this machine: repeat the last stored table
        return "\n".join(table([dict(no=r["round"], decision=r["decision"], late=r["late"], state=r["state"], result={n: r[n] for n, _ in NAMES}) for r in x.to_dict("records")][-6:]))
    R = rounds(T / "official", data, q); LAST = R; (root / "LOG.md").write_text(log(R, q, esc))
    pd.DataFrame([dict(round=r["no"], decision=r["decision"], trade=r["trade"], end=r["end"], state=r["state"], late=r["late"], **{n: r["result"].get(n) for n, _ in NAMES}, cost=r["cost"], picked_avg=r["picked"], not_picked_avg=r["left"]) for r in R], columns=["round", "decision", "trade", "end", "state", "late", *[n for n, _ in NAMES], "cost", "picked_avg", "not_picked_avg"]).round(6).to_csv(rec / "rounds.csv", index=False)
    pd.DataFrame([dict(round=r["no"], decision=r["decision"], **{k: c[k] for k in ("asset", "action", "was", "share", "buy", "last", "ret", "gain")}) for r in R for c in r["assets"]], columns=["round", "decision", "asset", "action", "was", "share", "buy", "last", "ret", "gain"]).round(6).to_csv(rec / "assets.csv", index=False)
    return "\n".join(table(R[-6:])) if R else "ยังไม่มีคำตัดสิน จะเริ่มจดรอบแรก " + D.thai_day(D.FIRST)
