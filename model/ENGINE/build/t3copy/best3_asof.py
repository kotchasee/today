"""Strict BEST3 point-in-time features and verifiable post-freeze source receipts."""
import csv
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlparse

import exchange_calendars as xc
import numpy as np
import pandas as pd

import combo_lab

ROOT = Path(__file__).resolve().parent
FROZEN = "2026-11-30"
MOPS = "data/mops_memory_revenue.csv"
ASIA = {"000660.KS", "2408.TW", "005930.KS", "2344.TW", "KRW=X"}
# Columns bound by row digests. Unrelated symbols do not contribute signal values.
SOURCES = {
    "data/prices.csv": ("ticker", {"MU","SPY"}, ["close","adjclose"]),
    "data/memory_peer_close.csv": ("symbol", {"000660.KS","2408.TW"}, ["close"]),
    "data/context_market_close.csv": ("symbol", {"^TNX","^VIX","^SOX","DX-Y.NYB","HG=F",
                                                   "005930.KS","2344.TW","KRW=X"}, ["close"]),
    "data/reserve_assets_close.csv": ("symbol", {"GLD","XLP","XLU"}, ["adjclose"]),
    MOPS: ("ticker", {"2337","2344","2408","2451","3260","8299"}, ["revenue_ntd_thousand","available_date"]),
}
FROZEN_HASH = {
    "data/prices.csv": "1d1a800a40badba5c03002912aed7061fb33cfb3bbabb0f352adc89b4cf65156",
    "data/memory_peer_close.csv": "3643680ea65954afc2cd4908e666b1a9778df03224f7f603a7347733c5f4fedd",
    "data/context_market_close.csv": "f9b6d160f2e311e59fb8d05270428a73c9e63bde9ccde17675fcc0bd75dcb6d1",
    "data/reserve_assets_close.csv": "ede9d06d733d9a3cefa0c806696bec26a07b55fa584ec2096c7d83d187075027",
    MOPS: "cdba94bfc9c4242c738ca298602667053eeb30cd53d4b76598319df1452c5860",
}
FIELDS = ["source","series","period","value_sha256","available_utc","observed_utc","url","evidence_sha256"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def revenue_features(raw, decisions):
    """Calculate each rolling component only from the releases visible at that decision.

    The 6-month peak used in K6 is applied downstream to the *as-of* Nanya
    accelerations, never retroactively filled from a later month's snapshot.
    """
    d = raw.copy()
    d["ticker"] = d.ticker.astype(str)
    d["m"] = pd.PeriodIndex(d.revenue_month, freq="M")
    d["available_date"] = pd.to_datetime(d.available_date)
    check(d.available_date.notna().all() and d.m.notna().all(), "missing revenue date")
    check(not d.duplicated(["ticker","m"]).any(), "ambiguous revenue revision")
    check((d.available_date.dt.to_period("M") > d.m).all(), "premature revenue release")
    rows = []
    # Gather only the twelve months used in the four 3-month sums. An older
    # component published later stays missing, even if the newest is present.
    offsets = np.r_[0:6,12:18]
    for ticker, g in d.groupby("ticker"):
        g = g.sort_values("m")
        months = g.m.array.asi8
        dates = g.available_date.to_numpy()
        values = g.revenue_ntd_thousand.to_numpy(dtype=float)
        check(np.isfinite(values).all() and (values>0).all(), "invalid revenue")
        valid = dates[None,:] <= decisions.to_numpy()[:,None]
        end = np.where(valid, months, -10000).max(axis=1)
        desired = end[:,None]-offsets
        ids = np.searchsorted(months, desired)
        complete = ((months[ids]==desired) & (dates[ids] <= decisions.to_numpy()[:,None])
                    & ((decisions.to_period("M").asi8-end)[:,None]<=3))
        windows = np.where(complete, values[ids], np.nan).reshape(-1,4,3).sum(axis=2)
        a,b,c,e = windows.T
        yoy = np.log(a/c)
        rows.append(pd.DataFrame({"acc":yoy-np.log(b/e),"yoy":yoy,"mom3":np.log(a/b)},index=decisions))
    check(rows and "2408" in set(d.ticker), "missing Nanya")
    grouped = pd.concat(rows, axis=1, keys=sorted(d.ticker.unique())).swaplevel(axis=1)
    out = pd.DataFrame(index=decisions)
    for k in ["acc","yoy","mom3"]:
        block = grouped[k]
        out[k+"_mem"] = block.mean(axis=1).where(block.notna().sum(axis=1)>=3)
    out["acc_nanya"] = grouped["acc"]["2408"]
    return out


def build_panel(day):
    # The legacy panel supplies prices/labels only. Replace every legacy revenue
    # column before the panel reaches training, inference or any vote.
    raw = pd.read_csv(ROOT/MOPS, dtype={"ticker":str})
    panel, daily = combo_lab.build_panel(decision_cutoff=day)
    features = revenue_features(raw, panel.index)
    check(set(features.columns)=={k for k,_ in combo_lab.FAMILIES["revenue"]}, "revenue schema")
    panel[features.columns] = features
    return panel, daily


def receipt_path(day):
    return f"data/best3_receipts/{pd.Timestamp(day).date()}.csv"


def _market(symbol):
    """Calendar and Yahoo daily-bar timezone, independent of supplied observations."""
    if symbol.endswith(".KS"):
        return "XKRX", "Asia/Seoul"
    if symbol.endswith(".TW"):
        return "XTAI", "Asia/Taipei"
    if symbol == "KRW=X":
        return "24/5", "Europe/London"
    if symbol in {"^VIX","^TNX"}:
        return "XNYS", "America/Chicago"
    return {"HG=F":"CMES","DX-Y.NYB":"ICEUS"}.get(symbol,"XNYS"), "America/New_York"


@lru_cache(maxsize=24)
def _calendar(name, day):
    return xc.get_calendar(name, start="2026-10-01", end=day+pd.Timedelta(days=70))


def expected_sessions(symbol, day):
    cal = _calendar(_market(symbol)[0],day)
    last = day-pd.Timedelta(days=int(symbol in ASIA))
    return cal.sessions_in_range("2026-12-01",last)


def _coverage(required, day):
    # Strict proxies for FX, indices and futures. Block a discrepant vendor
    # calendar for review, never infer a holiday from a gap in received rows.
    expected = set()
    for source,(_,symbols,_) in SOURCES.items():
        for symbol in symbols:
            if source==MOPS:
                labels = map(str,pd.period_range("2026-11",day.to_period("M")-1,freq="M"))
            else:
                labels = expected_sessions(symbol,day).strftime("%Y-%m-%d")
            expected.update((source,symbol,label) for label in labels)
    missing, unexpected = expected-set(required), set(required)-expected
    check(not missing and not unexpected,
          f"coverage mismatch: missing {len(missing)} {sorted(missing)[:3]}, unexpected {len(unexpected)} {sorted(unexpected)[:3]}")


def split_snapshot(root, day, hashes, *, values=None):
    """Pin training history and enumerate required live rows without trusting file order."""
    required, frozen = {}, {}
    for source,(key,symbols,fields) in SOURCES.items():
        data = (root/source).read_bytes()
        check(hashes.get(source)==sha256(data).hexdigest(), "snapshot changed "+source)
        month = source==MOPS
        period = "revenue_month" if month else "date"
        df = pd.read_csv(StringIO(data.decode("utf-8-sig")), dtype=str, keep_default_na=False)
        if month:
            check(set(df[key])==symbols, "MOPS universe changed")
        df = df.loc[df[key].isin(symbols),[key,period,*fields]].sort_values([key,period])
        check(not df.duplicated([key,period]).any(), "ambiguous revision "+source)
        parsed = pd.to_datetime(df[period], format="%Y-%m" if month else "%Y-%m-%d")
        check(df[period].eq(parsed.dt.strftime("%Y-%m" if month else "%Y-%m-%d")).all(), "period format")
        old = df[period] <= ("2026-10" if month else FROZEN)
        frozen[source] = sha256(df.loc[old].to_csv(index=False,lineterminator="\n").encode()).hexdigest()
        for symbol, date, *vals in df.loc[~old].itertuples(index=False,name=None):
            last = str(day.to_period("M")-1) if month else str((day-pd.Timedelta(days=int(symbol in ASIA))).date())
            if date>last:
                continue
            numeric = np.asarray(vals[:1] if month else vals, dtype=float)
            check(np.isfinite(numeric).all() and (numeric>0).all(), "invalid observation")
            digest = sha256("\x1f".join([source,symbol,date,*vals]).encode()).hexdigest()
            required[(source,symbol,date)] = (digest,vals[-1] if month else None)
            if values is not None:
                values[(source,symbol,date)] = tuple(numeric)
    if day>pd.Timestamp(FROZEN):
        _coverage(required,day)
    return frozen,required


def _utc(s):
    t = pd.Timestamp(s)
    check(t.tzinfo is not None and t.utcoffset()==pd.Timedelta(0), "receipt needs UTC timezone")
    return t.tz_convert("UTC")


def _unique(pairs):
    check(len(dict(pairs))==len(pairs),"duplicate JSON field")
    return dict(pairs)


def _chart(blob,symbol,*,with_watermark=False):
    try:
        chart = json.loads(blob,object_pairs_hook=_unique)["chart"]
        check(chart["error"] is None and len(chart["result"])==1, "unexpected chart response")
        data = chart["result"][0]
        meta = data["meta"]
        zone = _market(symbol)[1]
        check(meta["symbol"]==symbol and meta["exchangeTimezoneName"]==zone and
              meta["dataGranularity"]=="1d","wrong evidence symbol, zone or interval")
        bars = data["timestamp"]
        check(all(type(t) is int for t in bars),"invalid bar time")
        index = pd.to_datetime(bars,unit="s",utc=True).tz_convert(zone).strftime("%Y-%m-%d")
        fields = data["indicators"]
        close, = fields["quote"]
        adjusted, = fields.get("adjclose",[{"adjclose":[None]*len(index)}])
        check(index.is_unique and index.is_monotonic_increasing and
              len(close["close"])==len(adjusted["adjclose"])==len(index),"ambiguous chart bars")
        result = dict(zip(index,zip(bars,close["close"],adjusted["adjclose"])))
        if with_watermark:
            watermark = meta.get("regularMarketTime")
            check(type(watermark) is int,"missing or invalid market watermark")
            return result,pd.Timestamp(watermark,unit="s",tz="UTC")
        return result
    except (KeyError,TypeError,IndexError,ValueError) as exc:
        raise ValueError("invalid Yahoo chart evidence: "+str(exc)) from exc


def _evidence(cache,root,r,values,observed):
    """Check content against vendor wire formats. Offline files are not signed provenance."""
    source,symbol,period = r["source"],r["series"],r["period"]
    h = r["evidence_sha256"]
    url = urlparse(r["url"])
    check(url.scheme=="https" and not url.fragment and not url.params,"receipt URL")
    if h not in cache:
        archive = root/"data/best3_receipts/evidence"/h
        check(archive.is_file(),"missing source evidence")
        raw = archive.read_bytes()
        check(raw and sha256(raw).hexdigest()==h,"changed source evidence")
        parsed = raw.decode("big5",errors="replace") if source==MOPS else _chart(raw,symbol,with_watermark=True)
        cache[h] = (r["url"],observed,parsed)
    saved_url,stamp,payload = cache[h]
    check(saved_url==r["url"] and stamp==observed,"conflicting source receipt for same evidence")
    if source==MOPS:
        market,title = ("otc","上櫃") if symbol in {"3260","8299"} else ("sii","上市")
        m = pd.Period(period,"M")
        year = m.year-1911
        path = f"/nas/t21/{market}/t21sc03_{year}_{m.month}"
        check(url.netloc=="mopsov.twse.com.tw" and not url.query and
              url.path in {path+"_0.html",path+".html"},"MOPS receipt URL")
        check(f"{title}公司{year}年{m.month}月份(累計與當月)營業收入統計表" in payload
              and "單位：千元" in payload,"wrong MOPS period, market or units")
        rows = re.findall(r"<td align=center>\s*"+symbol+r"\s*</td>\s*<td align=left>[^<]*</td>\s*<td nowrap>\s*([\d,]+)\s*</td>",payload,re.I)
        check(len(rows)==1 and int(rows[0].replace(",",""))==values[0],"MOPS evidence mismatch")
        return
    query = parse_qs(url.query,keep_blank_values=True,strict_parsing=True)
    check(url.netloc=="query1.finance.yahoo.com" and unquote(url.path)=="/v8/finance/chart/"+symbol
          and query.get("interval")==["1d"],"Yahoo receipt URL")
    payload,watermark = payload
    # A late download cannot turn an earlier intraday snapshot into a close.
    # This is a necessary consistency check, not independent timestamp evidence.
    session = pd.Timestamp(period)
    floor = _calendar(_market(symbol)[0],session+pd.offsets.MonthEnd(0)).session_close(session)
    if symbol in {"^TNX","DX-Y.NYB","HG=F","^VIX"}:
        minutes = 975 if symbol=="^VIX" else 1020
        floor = max(floor,session.tz_localize("America/New_York")+pd.Timedelta(minutes=minutes))
    check(_utc(r["available_utc"])>=floor, "premature close timestamp")
    check(floor<=watermark<=observed,"market watermark outside close-to-observation window")
    check(period in payload,"missing chart period")
    epoch,close,adj = payload[period]
    check(epoch<=watermark.timestamp(),"bar dated after market watermark")
    for key,test in [("period1",lambda t:t<=epoch),("period2",lambda t:t>epoch)]:
        if key in query:
            check(len(query[key])==1 and test(int(query[key][0])),"chart range mismatch")
    row = {"close":close,"adjclose":adj}
    for field,value in zip(SOURCES[source][2],values,strict=True):
        check(type(row[field]) in (int,float) and row[field]==value,"chart evidence mismatch "+field)


def _verified_history(root, day, cutoff, text, required, values):
    cal = xc.get_calendar("XNYS", start="2026-10-01", end=day+pd.Timedelta(days=70))
    check(cal.is_session(day) and cal.next_session(day).month!=day.month, "not final session")
    check(cal.session_close(day)<=cutoff<cal.session_open(cal.next_session(day)), "receipt window")
    dates = cal.sessions_in_range("2026-12-01",day)
    decisions = dates[~dates.to_period("M").duplicated(keep="last")]
    reader = csv.DictReader(StringIO(text))
    check(reader.fieldnames==FIELDS, "invalid receipt header")
    seen, archives, entries = set(), {}, []
    for r in reader:
        check(None not in r and all(r.values()), "incomplete source receipt")
        key = r["source"],r["series"],r["period"]
        check(key in required and key not in seen, "unknown or repeated source receipt")
        seen.add(key)
        digest, declared = required[key]
        check(r["value_sha256"]==digest, "revised observation "+str(key))
        h = r["evidence_sha256"]
        check(re.fullmatch("[a-f0-9]{64}",h), "invalid evidence digest")
        source,symbol,period = key
        released, observed = _utc(r["available_utc"]), _utc(r["observed_utc"])
        if source==MOPS:
            period_end = pd.Period(period,"M").end_time.date()
            public_day = released.tz_convert("Asia/Taipei").date()
            # The monthly page has no signed publication time. Use observation
            # time itself as a conservative upper bound, never an assumed 10th.
            check(released==observed and period_end < public_day <= day.date() and declared==str(public_day),
                  "revenue availability mismatch")
            eligible = pd.Timestamp(declared)
        else:
            session = pd.Timestamp(period)
            eligible = session+pd.Timedelta(days=int(symbol in ASIA))
        pos = int(decisions.searchsorted(eligible))
        check(pos<len(decisions), "source later than decision")
        check(released<=observed<cutoff and observed<cal.session_open(cal.next_session(decisions[pos])),
              "source not known before cutoff "+str(key))
        _evidence(archives,root,r,values[key],observed)
        entries.append((pos,tuple(r[k] for k in FIELDS)))
    check(seen and seen==set(required), "missing observation receipts")
    # A later decision must preserve all committed prefixes. Hash sorted
    # receipt contents, not provider row order or CSV quoting conventions.
    history = {}
    for i,d in enumerate(decisions):
        rows = sorted(c for p,c in entries if p<=i)
        history[str(d.date())] = sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
    return history


def verify_sources(root, day, cutoff, hashes):
    """Verify published and observed times before PAPER, never on historical replay."""
    root, day, cutoff = Path(root), pd.Timestamp(day), _utc(cutoff)
    check(day.tzinfo is None and day==day.normalize() and day>pd.Timestamp(FROZEN), "live day required")
    path = receipt_path(day)
    check((root/path).is_file(), "missing evidence "+path)
    blob = (root/path).read_bytes()
    sha = sha256(blob).hexdigest()
    check(path not in hashes or hashes[path]==sha, "receipt changed")
    values = {}
    frozen, required = split_snapshot(root, day, hashes, values=values)
    check(frozen==FROZEN_HASH, "frozen training data revised")
    history = _verified_history(root, day, cutoff, blob.decode("utf-8-sig"), required, values)
    return dict(decision=str(day.date()),cutoff_utc=cutoff.isoformat(),receipt_sha256=sha,
                frozen_through=FROZEN,observations=len(required),receipt_history=history)


def template(day):
    """Emit only required keys and digests. Blank fields can never pass validation."""
    import sys
    hashes = {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    frozen, required = split_snapshot(ROOT, pd.Timestamp(day), hashes)
    check(frozen==FROZEN_HASH, "frozen training data revised")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(FIELDS)
    for key,(digest,_) in sorted(required.items()):
        writer.writerow([*key,digest,"","","",""])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template",required=True,metavar="YYYY-MM-DD")
    template(parser.parse_args().template)
