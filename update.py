"""Plain program, no AI. python3 update.py [--asof YYYY-MM-DD] [--force] [--text-only]
1. runs model/TODAY/daily.py when a US session has closed since the last good update (or --force)
2. fills in a month-end decision that was missed, while its trade day is not over yet
3. writes README.md, the page to read, from model/TODAY/page/today.json"""
import sys, json, argparse, subprocess, traceback, datetime as dt
from pathlib import Path
R = Path(__file__).resolve().parent; T = R / "model/TODAY"; sys.path.insert(0, str(T)); sys.dont_write_bytecode = True
import daily as D, record, public_site

MONEY = 10000


def load():
    try:
        return json.loads((T / "page/today.json").read_text())
    except (OSError, ValueError):
        return None


def run(*args):
    return subprocess.run([sys.executable, "daily.py", *args], cwd=T).returncode


def esc(s):
    return str(s).replace("|", "/").replace("\n", " ").replace("<", "&lt;")


def pct(x, sign=False):
    return f"{100 * x:{'+' if sign else ''}.1f}%".replace("-", "−")


def readme(J, now):
    t = now.strftime("%Y-%m-%dT%H:%M:%SZ"); day = D.thai_day; o, v, nx = J.get("official"), J.get("view"), J["next"]; L = []; p = L.append
    say = D.todo(J, now).split(":")[0].split(" (")[0].replace("วันนี้", ""); act = bool(o) and o["act_from"] <= t <= o["act_until"]; soon = bool(o) and t < o["act_from"]; local = now.astimezone(D.TH)
    if soon and say.startswith("ไม่ต้องทำอะไร"):
        say = f"ยังไม่ต้องทำอะไร ปรับพอร์ตวันที่ {day(o['trade'])}"
    p(f"# {day(local.date())}: {say}\n"); p(f"เขียนเมื่อ **{day(local.date())} {local:%H:%M} น.** (เวลาไทย) · ข้อมูลถึงปิดตลาดสหรัฐ **{day(J['asof'])}**  "); p(f"ตัดสินรอบหน้า **{day(nx['decision'])}** · ปรับพอร์ต **{day(nx['trade'])}** · ยังเป็นพอร์ตกระดาษ ไม่ใช่เงินจริง\n"); p("> ถ้าวันที่เขียนข้างบนเก่ากว่า 4 วัน แปลว่าระบบหยุด อย่าใช้ตัวเลขในหน้านี้\n")
    if (J.get("stop") or {}).get("top"):
        p(f"**{J['stop']['top']}**\n")
    for x in J["problems"]:
        p(f"> **มีปัญหา:** {esc(x)}\n")
    if o and (act or soon):
        p(f"## รายการปรับพอร์ตวันที่ {day(o['trade'])}\n"); end = dt.datetime.fromisoformat(o["act_until"].replace("Z", "+00:00")).astimezone(D.TH); p(f"ทำก่อนตลาดสหรัฐปิด: {day(end.date())} เวลา {end:%H:%M} น. (เวลาไทย)\n"); p("**คำตัดสินรอบนี้ออกช้า** เพราะระบบพลาดวันจริง จึงเลื่อนวันปรับพอร์ต\n" if o.get("late") else ""); p("ข้อมูลบางส่วนเก่าตอนตัดสิน: " + esc(", ".join(o["inputs_old"])) + "\n" if o.get("inputs_old") else ""); p("| ทำอะไร | ตัว | จาก | เป็น |\n|---|---|---:|---:|")
        for c in o["changes"]:
            if c["action"] != "เป้าเท่าเดิม":
                p(f"| {c['action']} | **{c['asset']}** {esc(c['name'])} | {pct(c['before'])} | {pct(c['after'])} |")
        p("")
    src = o or v
    if src:
        p("## ควรถืออะไร\n"); p("เป็นตัวอย่างจากข้อมูลล่าสุด ยังไม่ใช่คำตัดสิน\n" if not o else f"ตามคำตัดสินวันที่ {day(o['decision'])}\n"); p(f"| ตัว | สัดส่วน | เงินจาก {MONEY:,} |\n|---|---:|---:|")
        for h in src["holdings"]:
            p(f"| **{h['asset']}** {esc(h['name']) if h['name'] != h['asset'] else ''} | {pct(h['share'])} | {MONEY * h['share']:,.0f} |")
        p("\n### เพราะอะไร\n"); [p(f"- **{h['asset']}**: {esc(h['why'])}") for h in src["holdings"]]; p("")
    if J.get("preview_changes") is not None:
        ch = [c for c in J["preview_changes"] if abs(c["after"] - c["before"]) >= .0005]; p("## ถ้าตัดสินวันนี้ จะเปลี่ยนอะไร\n"); p("ดูล่วงหน้าเท่านั้น ไม่ใช่คำสั่ง\n" if ch else "ไม่เปลี่ยน\n")
        if ch:
            p("| ตัว | ตอนนี้ | จะเป็น |\n|---|---:|---:|"); [p(f"| {c['asset']} | {pct(c['before'])} | {pct(c['after'])} |") for c in ch]; p("")
    if v:
        p(f"## {len(v['seats'])} ที่นั่ง ใครเข้า ใครออก\n"); p("เข้าเมื่อได้เสียง \"ใช่\" อย่างน้อย 2 จาก 3\n"); p("| ที่นั่ง | สถานะ | เสียง | จะพลิกเมื่อ |\n|---|---|---|---|")
        for s in v["seats"]:
            state = "ออก" if not s["inside"] else "เข้าครึ่งเดียว" if s["half"] else "เข้า"; p(f"| {esc(s['name'])} | {('**' + state + '** ' + (pct(s['money']) if s['money'] > 0 else 'แต่ได้ 0% (คาดการณ์อันดับท้าย)')) if s['inside'] else state} | {'<br>'.join(('✓ ' if q['yes'] else '✗ ') + esc(q['name']) for q in s['votes'])} | {esc(s['flip'])} |")
        p("\n<details><summary>อะไรจะทำให้แต่ละเสียงเปลี่ยน</summary>\n"); [p(f"- **{esc(s['name'])}**\n" + "\n".join(f"  - {esc(q['name'])}: {esc(q['flip'])}" for q in s["votes"])) for s in v["seats"]]; p("\n</details>\n")
    if J["warnings"]:
        p("## ป้ายเตือน (ดูประกอบ ไม่ใช่คำสั่ง)\n"); p("| | | |\n|---|---:|---|"); [p(f"| {esc(w['label'])} | {pct(w['value'], True) if w['kind'] == 'pct' else format(w['value'], '.1f')} | {esc(w['text'])} |") for w in J["warnings"]]; p("\nยังไม่มีสัญญาณเตือนวิกฤตตัวไหนผ่านการทดสอบของเรา อย่าซื้อหรือขายเพราะป้ายเหล่านี้\n")
    q = J["paper"]; p("## ผลบนกระดาษ\n")
    if len(q["dates"]) >= 2:
        p(f"ตั้งแต่ {day(q['start'])} ถึง {day(q['dates'][-1])} หักค่าธรรมเนียมแล้ว\n"); p(f"| | จาก {q['start_money']:,.0f} เป็น | ผลรวม | ลงหนักสุด |\n|---|---:|---:|---:|")
        for k, n in (("BEST12", "**โมเดล**"), ("HELD12", "ถือ 12 กลุ่มเฉยๆ"), ("BESTMODEL", "รุ่นเดิม 13 ที่นั่ง"), ("FIX60", "แบบง่าย (หุ้น 60% คงที่)"), ("SP500", "S&P 500")):
            if not q.get(k):
                continue
            top = q["start_money"]; low = 0
            for x in q[k]:
                top = max(top, x); low = min(low, x / top - 1)
            p(f"| {n} | {q[k][-1]:,.0f} | {pct(q[k][-1] / q['start_money'] - 1, True)} | {pct(low)} |")
        p("")
    else:
        p(f"เริ่มนับ {day(q['start'])}\n")
    try:
        lines = record.write(R, J, esc)
    except Exception as e:                                                  # the log book must never stop today's sentence
        traceback.print_exc(); lines = f"จดบันทึกรอบนี้ไม่สำเร็จ: {esc(e)[:120]}"
    p("## บันทึกการตัดสิน\n"); p(lines or "ดูในหน้าบันทึก"); p("\nดูครบทุกตัวว่าได้หรือเสียเท่าไร: [LOG.md](LOG.md)\n")
    p("## พูดตรงๆ\n\n- ฝีมือของโมเดลยังพิสูจน์ไม่ได้ ผลย้อนหลังใช้หุ้นที่เลือกตอนรู้ผลแล้ว\n- อาจลงหนัก 35–45% จากจุดสูงสุด (ประเมิน)\n- ไม่ใช่คำแนะนำการลงทุน\n"); p("## ข้อมูลสดแค่ไหน\n"); [p(f"- {esc(f['what'])}: {esc(f['value'])}") for f in J["freshness"]]; [p(f"- ⚠ {esc(x)}") for x in J["stale"]]
    p("\n---\nหน้านี้เขียนโดยโปรแกรม ไม่ใช้ AI · อัปเดตเองทุกวันทำการ · วิธีทำงานอยู่ใน [HOW.md](HOW.md)")
    (R / "README.md").write_text("\n".join(L) + "\n")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--asof"); a.add_argument("--force", action="store_true"); a.add_argument("--text-only", action="store_true"); a.add_argument("--check", action="store_true"); A = a.parse_args()
    if A.check:                                                            # last step of the job: a failed update must look failed
        J = load(); bad = (J or {}).get("problems", ["no page"]); print("\n".join(bad) or "ok"); return 1 if bad else 0
    now = dt.datetime.now(D.UTC); J = load(); code = 0
    fresh = J and J.get("asof") == str(D.last_session_calendar(now)) and not J["problems"] and not J.get("incomplete") and not J.get("missed")
    pending = bool(((J or {}).get("stop") or {}).get("pending"))               # a change of the main book waits for a second download
    fresh = fresh and not pending
    if J and (J["problems"] or pending) and not A.text_only:                  # the last run failed, or must be confirmed: download everything again
        (R / "model/BESTMODEL/fwd/daily/data/status.json").unlink(missing_ok=True)
    if A.asof:
        code = run("--asof", A.asof)
    elif not A.text_only and (A.force or not fresh):
        code = run()
        for d in (load() or {}).get("missed", []):
            if (now.date() - dt.date.fromisoformat(d)).days <= 14:             # written late and marked so; traded at the next close still open
                code = run("--asof", d)
    J = load()
    if not (J and J.get("view")):
        print("nothing usable"); return 1
    readme(J, dt.datetime.now(D.UTC))
    try:
        public_site.write(R, J, record.LAST, record.score(record.LAST or []))
    except Exception:                                                       # the public copy keeps its last state; the job turns red
        traceback.print_exc(); code = code or 1
    return code


if __name__ == "__main__":
    sys.exit(main())
