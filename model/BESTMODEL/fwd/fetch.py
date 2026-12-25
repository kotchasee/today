"""Refresh every input. python3 fetch.py YYYY-MM-DD [--out DIR] [--force]
Writes DIR/data/ (default fwd/YYYY-MM/data/), DIR/data/fetch.log and status.json. Starts from copies of the frozen raw files, so an
item that cannot be fetched keeps its last values (listed as STALE). Run it AFTER the US close of the given day. Resumable."""
import sys, json, time, argparse, datetime as dt, gzip, io, re
sys.dont_write_bytecode = True
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd, requests
import common as C

a = argparse.ArgumentParser(); a.add_argument("asof"); a.add_argument("--out"); a.add_argument("--force", action="store_true"); A = a.parse_args()
ASOF = pd.Timestamp(A.asof); OUT = Path(A.out).resolve() if A.out else C.FWD / f"{ASOF:%Y-%m}"
assert C.FWD in OUT.parents, "output must stay under fwd/"
D = C.seed(OUT / "data"); RAW = D / "raw"; RAW.mkdir(exist_ok=True)
LOG = open(D / "fetch.log", "a"); SF = D / "status.json"; ST = json.loads(SF.read_text()) if SF.exists() else {}
CLOSE = (ASOF + pd.Timedelta(hours=21, minutes=30)).to_pydatetime().replace(tzinfo=dt.timezone.utc)   # after the US close


def log(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); print(dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), s, file=LOG, flush=True)


def done(k):
    s = ST.get(k)
    if A.force or not s:
        return False
    if not s.get("ok"):          # a source that refused twice is left alone for 6 hours (--force asks again)
        return k.startswith("eia ") and (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(s["at"])).total_seconds() < 6 * 3600
    t = dt.datetime.fromisoformat(s["at"])
    return t >= CLOSE or (dt.datetime.now(dt.timezone.utc) < CLOSE and (dt.datetime.now(dt.timezone.utc) - t).total_seconds() < 6 * 3600)


def mark(k, ok, note="", last=""):
    ST[k] = dict(ok=ok, at=dt.datetime.now(dt.timezone.utc).isoformat(), note=note, last=str(last)); SF.write_text(json.dumps(ST, indent=1))


def get(url, ua, timeout=40, wait=8):
    """At most two tries. Returns (bytes or None, code)."""
    code = None
    for t in (1, 2):
        try:
            r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"}, timeout=timeout); code = r.status_code
            if code == 200:
                return r.content, code
            if code == 404:
                return None, code
        except requests.RequestException as e:
            code = type(e).__name__
        if t == 1:
            time.sleep(wait)
    return None, code


# ---------------- Yahoo: one request at a time, 2.7 s apart ----------------
def yahoo():
    bad = 0
    syms = list(dict.fromkeys(C.YAHOO + C.T3SYMS))
    for s in syms:
        k = "yahoo " + s
        if done(k):
            continue
        if bad >= 5:
            log("STALE", k, "Yahoo stopped after 5 refused items"); mark(k, False, "stopped"); continue
        u = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(s, safe="") + f"?period1=946684800&period2={int(time.time()) + 86400}&interval=1d&events=div%2Csplits&includeAdjustedClose=true"
        b, code = get(u, "Mozilla/5.0")
        time.sleep(2.7)
        if b is None:
            bad += 1; log("STALE", k, "refused", code, "-> last values kept"); mark(k, False, f"refused {code}"); continue
        (RAW / (C.name(s) + ".json")).write_bytes(b)
        try:
            o = json.loads(b)["chart"]["result"][0]; filled = last_bar_from_quote(s, o); gap = repair_gaps(s, o); cut(o); gap += no_close(s, o); q = o["indicators"]["quote"][0]; adj = o["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])
            d = pd.DataFrame(dict(date=pd.to_datetime(o["timestamp"], unit="s").normalize(), close=q["close"], adj=adj, vol=q.get("volume", [0] * len(adj)))).dropna(subset=["close"])
        except Exception as e:
            log("STALE", k, "unreadable", e); mark(k, False, "unreadable"); continue
        note = ""
        if s in C.YAHOO:
            f = D / "px" / (C.name(s) + ".pkl")
            if f.exists():
                old = pd.read_pickle(f)
                if len(d) >= .97 * len(old) and d.date.max() < old.date.max():          # only the newest days missing: keep them from the last fetch
                    tail = old[old.date > d.date.max()]; d = pd.concat([d.assign(date=d.date.astype(old.date.dtype)), tail], ignore_index=True); note = f"newest days kept from the earlier file: {len(tail)}"; log("CHECK", k, note)
                if len(d) < .97 * len(old):
                    log("STALE", k, f"new series shorter ({len(d)} rows to {d.date.max().date()} against {len(old)} to {old.date.max().date()}) -> old kept"); mark(k, False, "shorter", old.date.max().date()); continue
                d["date"] = d.date.astype(old.date.dtype)
            d.to_pickle(f)
            if s == "^VIX":
                d[["date", "close", "adj"]].to_pickle(D / "IDX_VIX_alloc.pkl")
        if s in C.T3SYMS:
            note = t3_extend(s, o) or note
        if filled:
            note = (note + " newest close from the quote").strip()
        if gap and not minor(s):                                    # a day without a close that could not be repaired: daily.py then keeps the last good view
            log("GAP", k, "no close on", ", ".join(gap)); mark(k, False, "no close on " + ", ".join(gap), d.date.max().date()); continue
        mark(k, True, note, d.date.max().date())


def last_bar_from_quote(s, o):
    """Yahoo sometimes lists the newest US day with an empty close for some hours. After 16:00 New York the quote's last price is that close."""
    m = o["meta"]; q = o["indicators"]["quote"][0]; ts = o.get("timestamp") or []
    if not ts or q["close"][-1] is not None or m.get("exchangeTimezoneName") not in ("America/New_York", "America/Chicago") or not m.get("regularMarketPrice"):
        return False
    when = pd.Timestamp(m["regularMarketTime"], unit="s", tz="UTC").tz_convert("America/New_York"); bar = pd.Timestamp(ts[-1], unit="s", tz="UTC").tz_convert("America/New_York")
    if when.date() != bar.date() or when.hour < 16:
        return False
    q["close"][-1] = m["regularMarketPrice"]
    if o["indicators"].get("adjclose"):
        o["indicators"]["adjclose"][0]["adjclose"][-1] = m["regularMarketPrice"]
    log("QUOTE", s, "close of", bar.date(), "taken from the quote:", m["regularMarketPrice"])
    return True


def minor(s):
    """context series that may lack a day (bond holidays, other hours); the models carry their last value forward"""
    return "=" in s or s in ("^TNX", "^IRX", "DX-Y.NYB")


def local_days(o):
    return [t.date() for t in pd.to_datetime(o.get("timestamp") or [], unit="s", utc=True).tz_convert(o["meta"]["exchangeTimezoneName"])]


def cut(o):
    """drop every bar after ASOF: during a session the newest bar is only a price of the moment"""
    keep = [i for i, d in enumerate(local_days(o)) if d <= ASOF.date()]; q = o["indicators"]["quote"][0]
    for g in [q] + o["indicators"].get("adjclose", []):
        for k in list(g):
            g[k] = [g[k][i] for i in keep]
    o["timestamp"] = [o["timestamp"][i] for i in keep]


def no_close(s, o):
    """[ASOF] when a US share, fund, ^SOX or ^VIX has no close on ASOF itself"""
    if o["meta"].get("exchangeTimezoneName") not in ("America/New_York", "America/Chicago"):
        return []
    d = local_days(o); c = o["indicators"]["quote"][0]["close"]
    return [] if d and d[-1] == ASOF.date() and c[-1] is not None else [str(ASOF.date())]


def repair_gaps(s, o, days=15):
    """While a session runs, Yahoo lists the day before with an empty close. Fill empty closes of the last bars: the day before the newest bar
    from the quote's previous close, else from our own earlier file (only final closes, scaled on the bar before, so splits and dividends stay right).
    Returns the days that stay empty."""
    if o["meta"].get("exchangeTimezoneName") not in ("America/New_York", "America/Chicago"):
        return []
    ts = o["timestamp"]; c = o["indicators"]["quote"][0]["close"]; n = len(c); aj = o["indicators"].get("adjclose", [{}])[0].get("adjclose")
    f = D / "px" / (C.name(s) + ".pkl"); old = pd.read_pickle(f).assign(date=lambda x: pd.to_datetime(x.date)).set_index("date") if f.exists() else None; left = []
    def final(day):                                              # a stored last bar counts only when it was fetched after that day's close
        t = ST.get("yahoo " + s, {}); return day < old.index.max() or (t.get("ok") and pd.Timestamp(t["at"]).tz_convert(None) >= day + pd.Timedelta(hours=21, minutes=30))
    for i in range(max(1, n - days), n - 1):
        if c[i] is not None or c[i - 1] is None:
            if c[i] is None:
                left.append(str(pd.Timestamp(ts[i], unit="s").date()))
            continue
        day, before = pd.Timestamp(ts[i], unit="s").normalize(), pd.Timestamp(ts[i - 1], unit="s").normalize(); how = ""
        if i == n - 2 and c[n - 1] is not None:
            b, code = get("https://query1.finance.yahoo.com/v8/finance/chart/" + quote(s, safe="") + "?range=1d&interval=1d", "Mozilla/5.0"); time.sleep(2.7)
            r = json.loads(b)["chart"]["result"][0] if b else {}; v = r.get("meta", {}).get("chartPreviousClose"); t = r.get("timestamp") or []
            if v and t and pd.Timestamp(t[-1], unit="s").normalize() == pd.Timestamp(ts[-1], unit="s").normalize():
                c[i] = float(v); how = "the quote's previous close"
                if aj:                                              # a dividend on the newest day lowers all earlier adjusted closes
                    ev = [e.get("date") for g in (o.get("events") or {}).values() for e in g.values()]
                    j = i - 1 if any(pd.Timestamp(e, unit="s").normalize() == pd.Timestamp(ts[-1], unit="s").normalize() for e in ev if e) else n - 1
                    aj[i] = float(v) * aj[j] / c[j]
        if not how and old is not None and day in old.index and before in old.index and final(day):
            c[i] = float(old.close[day] * c[i - 1] / old.close[before]); how = "our earlier file"
            if aj:
                aj[i] = float(old.adj[day] * aj[i - 1] / old.adj[before])
        if how:
            log("REPAIR", s, "close of", day.date(), "from", how + ":", round(c[i], 4))
        else:
            left.append(str(day.date()))
    return left


def t3_extend(s, o):
    """Append only days after the last one in the MU-model files (history there is never rewritten)."""
    zone = o["meta"]["exchangeTimezoneName"]; q = o["indicators"]["quote"][0]["close"]; adj = o["indicators"].get("adjclose", [{}])[0].get("adjclose", q)
    z = pd.DataFrame(dict(date=pd.to_datetime(o["timestamp"], unit="s", utc=True).tz_convert(zone).strftime("%Y-%m-%d"), close=q, adjclose=adj)).dropna(subset=["close"]).drop_duplicates("date", keep="last")
    f, key = (D / "t3/prices.csv", "ticker") if s in ("MU", "SPY") else (D / "t3/context_market_close.csv", "symbol") if s in C.CTX else (D / "t3/memory_peer_close.csv", "symbol")
    old = pd.read_csv(f, low_memory=False); last = C.T3_LAST[s]
    if not (old[key] == s).any():                                          # no history kept: the whole series as it is given today
        z[key] = s; pd.concat([old, z[[c for c in z.columns if c in old.columns]]], ignore_index=True).to_csv(f, index=False)
        log("REBUILT", s, "history of the MU-model file taken anew from", z.date.min()); return "history rebuilt"
    old = old[~((old[key] == s) & (old.date > last))]; g = old[(old[key] == s)].sort_values("date")      # the part after the frozen file is always rebuilt
    over = z[z.date.isin(g.date)].tail(20).set_index("date"); col = "adjclose" if "adjclose" in old.columns else "close"
    ratio = (g.set_index("date").loc[over.index, col] / over[col]).astype(float)
    k = float(ratio.iloc[-6:-1].median()) if s in ("MU", "SPY") else 1.0
    drift = float((ratio / ratio.median() - 1).abs().max()); note = ""
    if drift > .02:
        note = f"overlap with the old MU-model file differs up to {drift:.1%} (split, dividend or revision): check"; log("CHECK", s, note)
    new = z[z.date > last].copy()
    if not len(new):
        return note
    new[key] = s
    if s in ("MU", "SPY"):
        new["adjclose"] *= k
    pd.concat([old, new[[c for c in new.columns if c in old.columns]]], ignore_index=True).to_csv(f, index=False)
    return note


# ---------------- SEC company facts ----------------
def sec():
    src = (C.WORK / "PREDICT/code/us_feat.py").read_text(); tags = (C.WORK / "PREDICT/code/fetch_facts.py").read_text()
    ns = dict(np=np, pd=pd, json=json, R=D / "sec", U=None)
    exec(tags[tags.index('TAGS = """'):tags.index("u = pd.read_csv")], ns)
    exec(src[src.index("D = pd.Timestamp; REVT"):src.index("Fd = pd.concat([z for z")], ns)
    (D / "sec/facts").mkdir(parents=True, exist_ok=True)
    cik = pd.read_csv(C.WORK / "US500/cik.csv", dtype=str).dropna(subset=["cik"]).drop_duplicates("ticker").set_index("ticker").cik
    cik = pd.concat([cik, pd.Series({"AA": "0001675149"}).drop(cik.index, errors="ignore")])     # not in cik.csv; the entity name is checked below
    bad = 0
    for t in C.FIRMS:
        k = "sec " + t
        if done(k):
            continue
        if t not in cik.index:
            log("STALE", k, "no CIK known -> last filing rows kept"); mark(k, False, "no CIK"); continue
        if bad >= 5:
            log("STALE", k, "SEC stopped after 5 refused items"); mark(k, False, "stopped"); continue
        b, code = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik[t].zfill(10)}.json", "research-project contact@example.com", 60, 5)
        time.sleep(1.0)
        if b is None:
            bad += code != 404; log("STALE", k, "refused", code, "-> last filing rows kept"); mark(k, False, f"refused {code}"); continue
        if b[:2] == b"\x1f\x8b":
            b = gzip.decompress(b)
        j = json.loads(b); g = j.get("facts", {}).get("us-gaap", {})
        if t == "AA" and "alcoa" not in str(j.get("entityName", "")).lower():
            log("STALE", k, "CIK gives", j.get("entityName")); mark(k, False, "wrong entity"); continue
        (D / f"sec/facts/{t}.json").write_text(json.dumps({x: g[x]["units"] for x in ns["TAGS"] if x in g}))
        try:
            z = ns["firm"](t)
        except Exception as e:
            z = None; log("CHECK", k, "could not build rows", repr(e)[:100])
        f = D / f"fund/{t}.pkl"; old = pd.read_pickle(f) if f.exists() else pd.DataFrame()
        if z is None or not len(z):
            log("STALE", k, "no quarterly rows from the facts -> last filing rows kept"); mark(k, False, "no rows"); continue
        add = z if not len(old) else z[(z.filed > old.filed.max()) & (z.q_end > old.q_end.max())]   # history rows stay as they were
        if len(add):
            pd.concat([old, add], ignore_index=True).to_pickle(f); log("new filing", t, [str(v.date()) for v in add.filed])
            last = add.filed.max()
        else:
            last = old.filed.max()
        mark(k, True, "", pd.Timestamp(last).date())


# ---------------- Taiwan monthly revenue (open government data) ----------------
NAMES = {"2408": "Nanya", "2344": "Winbond", "2337": "Macronix", "2451": "Transcend", "3260": "ADATA", "8299": "Phison"}


def num(v):
    v = v.replace(",", "").strip()
    return float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v) else np.nan


OPEN = ("https://openapi.twse.com.tw/v1/opendata/t187ap05_L", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O")   # Taiwan's open government data (licence version 1)


def mops_page(month):
    """{firm: (revenue, same month a year before)} from the two open-data lists, which hold the newest month only; None if refused or another month."""
    out, want = {}, f"{month.year - 1911}{month.month:02d}"
    for url in OPEN:
        b, code = get(url, "research-project", 100); time.sleep(3)
        rows = json.loads(b) if b is not None else []
        if not rows or {r["資料年月"] for r in rows} != {want}:
            return None
        for r in rows:
            out[r["公司代號"]] = (num(r["營業收入-當月營收"]), num(r["營業收入-去年當月營收"]))
    return out


def taiwan():
    tw = pd.read_csv(D / "tw_rev.csv", dtype={"firm": str}); mem = pd.read_csv(D / "t3/mops_memory_revenue.csv", dtype={"ticker": str})
    want = ASOF.to_period("M") - (1 if ASOF.day >= 10 else 2)
    have = min(pd.Period(tw.month.max(), "M"), pd.Period(mem.revenue_month.max(), "M"))
    m = have + 1
    while m <= want:
        page = mops_page(m)
        if page is None:
            log("STALE taiwan revenue", m, "refused or unreadable -> last months kept"); mark("taiwan", False, "refused", have); return
        firms = sorted(tw.firm.unique())
        miss = [f for f in firms if f not in page] + [f for f in NAMES if f not in page]
        if miss:
            log("CHECK taiwan", m, "firms missing on the page:", miss)
        add = pd.DataFrame([(f, str(m), *page[f]) for f in firms if f in page and f not in set(tw[tw.month == str(m)].firm)], columns=["firm", "month", "revenue", "ly"])
        tw = pd.concat([tw, add], ignore_index=True)
        avail = (m + 1).to_timestamp() + pd.Timedelta(days=9)
        while avail.weekday() >= 5:
            avail += pd.Timedelta(days=1)
        add = pd.DataFrame([dict(ticker=f, name=NAMES[f], revenue_month=str(m), revenue_ntd_thousand=page[f][0], available_date=str(avail.date()), source_file="mops") for f in NAMES if f in page and f not in set(mem[mem.revenue_month == str(m)].ticker)])
        mem = pd.concat([mem, add], ignore_index=True)
        tw.to_csv(D / "tw_rev.csv", index=False); mem.to_csv(D / "t3/mops_memory_revenue.csv", index=False); log("taiwan revenue added for", m); have = m; m += 1
    mark("taiwan", have >= want, "", have)


# ---------------- EIA spot prices and the mortgage rate ----------------
def eia():
    for n, (code_, fut, mult) in C.EIA.items():
        k = "eia " + n
        if done(k):
            continue
        b, code = get(f"https://www.eia.gov/dnav/pet/hist_xls/{code_}.xls", "research-project", 60); time.sleep(2.5)
        f = D / (n + ".csv"); real = D / (n + "_eia_only.csv")          # last file that came from EIA itself (no futures rows)
        if not real.exists():
            import shutil; shutil.copy(f, real)
        old = pd.read_csv(real, parse_dates=["date"])
        if b is not None:
            try:
                x = pd.read_excel(io.BytesIO(b), sheet_name="Data 1", skiprows=2).iloc[:, :2]; x.columns = ["date", "value"]; x = x.dropna(); x["date"] = pd.to_datetime(x.date)
                assert len(x) > .97 * len(old) and x.date.max() >= old.date.max()
                x.to_csv(f, index=False); x.to_csv(real, index=False); mark(k, True, "", x.date.max().date()); continue
            except Exception as e:
                code = "unreadable " + repr(e)[:80]
        p = pd.read_pickle(D / f"px/{fut}.pkl"); p = p[(pd.to_datetime(p.date) > old.date.max()) & (pd.to_datetime(p.date) <= ASOF)]
        pd.concat([old, pd.DataFrame(dict(date=pd.to_datetime(p.date), value=p.close * mult))]).to_csv(f, index=False)
        log("FALLBACK", k, "not fetched", code, f"-> futures {fut} after {old.date.max().date()}"); mark(k, False, f"futures {fut} fallback", old.date.max().date())


def mortgage():
    k = "mortgage"
    if done(k):
        return
    f = D / "mortgage30.csv"; old = pd.read_csv(f)
    for url, kind in (("https://www.freddiemac.com/pmms/docs/historicalweeklydata.xlsx", "xlsx"), ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US", "csv")):
        b, code = get(url, "research-project", 60); time.sleep(2.5)
        if b is None:
            log("mortgage source refused", url.split("/")[2], code); continue
        try:
            if kind == "csv":
                x = pd.read_csv(io.BytesIO(b)); x.columns = ["date", "rate"]; x["date"] = pd.to_datetime(x.date, format="%Y-%m-%d")
            else:
                v = pd.read_excel(io.BytesIO(b), sheet_name="Full History", header=None); x = pd.DataFrame(dict(date=pd.to_datetime(v.iloc[:, 0], errors="coerce"), rate=pd.to_numeric(v.iloc[:, 1], errors="coerce")))
            x = x.dropna(); x["rate"] = pd.to_numeric(x.rate, errors="coerce"); x["date"] = pd.to_datetime(x.date).dt.strftime("%Y-%m-%d"); x = x.dropna()
            assert len(x) > 2000
        except Exception as e:
            log("mortgage source unreadable", url.split("/")[2], repr(e)[:80]); continue
        add = x[x.date > old.date.max()] if len(old) else x; new = pd.concat([old, add], ignore_index=True); new.to_csv(f, index=False); mark(k, True, url.split("/")[2], new.date.max()); return
    log("STALE mortgage rate -> last value kept", old.date.max()); mark(k, False, "both sources failed", old.date.max())


if __name__ == "__main__":
    if dt.datetime.now(dt.timezone.utc) < CLOSE:
        log("WARNING: the US market has not closed for", ASOF.date(), "- the last bar may be partial; fetch again after 21:30 UTC")
    log("fetch for", ASOF.date(), "into", D)
    for step in (yahoo, sec, taiwan, eia, mortgage):
        try:
            step()
        except Exception as e:
            log("FAILED", step.__name__, repr(e)[:200])
    bad = {k: v for k, v in ST.items() if not v["ok"]}
    log("DONE. items", len(ST), "| stale or fallback:", len(bad), {k: v["note"] for k, v in bad.items()})
