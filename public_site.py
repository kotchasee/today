"""site/: the only folder meant for the public. The page and its numbers, without the owner's amount, code or files. Any static host can serve it."""
import copy, json

SHOW = 10000                                     # neutral amount; every visitor types their own, it stays in their browser
HEADERS = "/*\n  X-Robots-Tag: noindex\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: no-referrer\n/today.json\n  Cache-Control: no-store\n"
KEEP = ("no", "decision", "trade", "late", "state", "end", "result", "picked", "left")


def write(root, J, rounds, score):
    """rounds None: this run had no prices, the last published log stays"""
    S = root / "site"; S.mkdir(exist_ok=True); f = S / "today.json"; P = copy.deepcopy(J); q = P["paper"]; k = SHOW / q["start_money"]
    q.pop("before", None); q["start_money"] = SHOW
    for n in ("BEST12", "BESTMODEL", "HELD12", "FIX60", "SP500"):
        if n in q:
            q[n] = [round(v * k, 2) for v in q[n]]
    if rounds is None:
        P["log"] = json.loads(f.read_text()).get("log") if f.exists() else None
    else:
        P["log"] = dict(score=score, rounds=[dict({x: r[x] for x in KEEP}, assets=[{x: c[x] for x in ("asset", "action", "was", "share", "buy", "last", "ret")} for c in r["assets"]]) for r in rounds])
    html = (root / "model/TODAY/page/index.html").read_text().replace("10000", str(SHOW)).replace('<meta charset="utf-8">', '<meta charset="utf-8">\n<meta name="robots" content="noindex">')
    fixed = {n: (root / "model/TODAY/page" / n).read_text() for n in ("models.json", "history.json", "ladder.json")}      # what each model listens to; the past portfolios
    extra = root / "model/TODAY/page/stats.html"      # the statistics page: finished HTML, made by hand-started code, not by the daily run
    if extra.exists():
        fixed["stats.html"] = extra.read_text().replace('<meta charset="utf-8">', '<meta charset="utf-8">\n<meta name="robots" content="noindex">')
        assert "/home/" not in fixed["stats.html"] and "@" not in fixed["stats.html"].replace("@media", "").replace("wght@62.5", ""), "private text in stats.html"
    text = json.dumps(P, ensure_ascii=False, indent=1, allow_nan=False)
    for bad in ("@", "/home/"):
        assert bad not in text and (bad == "@" or bad not in html), f"{bad} must not be published"
    (S / "index.html").write_text(html); f.write_text(text); [(S / n).write_text(x) for n, x in fixed.items()]; (S / "_headers").write_text(HEADERS); (S / "robots.txt").write_text("User-agent: *\nDisallow: /\n")
