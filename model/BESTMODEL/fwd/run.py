"""python3 run.py YYYY-MM-DD [--data DIR] [--out DIR] [--m5 live|frozen] [--rehearsal]
Rebuilds all books (BEST12, the main paper book, and the older 13-seat books) for a decision at the close of the given day from raw inputs only (no cached pickle).
How: a throw-away copy of the frozen code and of the inputs (cut at that day) is made in OUT/root/, paths are pointed there,
and the four date constants are replaced. Nothing outside fwd/ is written."""
import sys, argparse, shutil, subprocess, os, json, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd
import common as C

a = argparse.ArgumentParser(); a.add_argument("asof"); a.add_argument("--data"); a.add_argument("--out"); a.add_argument("--m5", default="live", choices=["live", "frozen"]); a.add_argument("--rehearsal", action="store_true"); A = a.parse_args()
ASOF = pd.Timestamp(A.asof)
default = C.FWD / ("rehearsal" if A.rehearsal else f"{ASOF:%Y-%m}")
OUT = Path(A.out).resolve() if A.out else default
DATA = Path(A.data).resolve() if A.data else OUT / "data"
assert C.FWD in OUT.parents, "output must stay under fwd/"
assert (DATA / "px/SPY.pkl").exists(), f"no data in {DATA}: run fetch.py first"
ROOT = OUT / "root"
if ROOT.exists():
    shutil.rmtree(ROOT)
T0 = time.time()

# ---------- the code copy ----------
DEC_YEAR = (ASOF + pd.offsets.MonthBegin(1)).year                    # decision year Y learns windows finished before its January
LIMIT = f'"{DEC_YEAR - 1}-09-01"'
iso = f'"{ASOF.date()}"'


def copy(rel, subs=()):
    s = ((C.HOME.parent if rel.startswith("BESTMODEL/") else C.WORK) / rel).read_text()
    for old, new, n in [("/home/user/cre/work", str(ROOT), None), *subs]:
        got = s.count(old)
        assert n is None or got == n, f"{rel}: expected {n} x {old!r}, found {got}"
        s = s.replace(old, new)
    p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(s)


for f in ("features", "features2", "drivers", "stable", "round6", "round8b"):
    copy(f"STABLE/code/{f}.py")
copy("STABLE/code/guard.py", [("pd.Timestamp(2026, 11, 30) if", f"pd.Timestamp({ASOF.year}, {ASOF.month}, {ASOF.day}) if", 1)])
copy("RACE/code/compare.py", [('"2026-11-30"', iso, 3)])
copy("RACE/code/choose.py", [('"2026-11-30"', iso, 2)])
copy("SMARTALLOC/code/alloc2.py"); copy("SMARTALLOC/code/round2.py")
copy("SMARTALLOC/code/round3.py", [("for g in KEY}", "for g in ['autos', 'builders', 'cruises', 'metals', 'refiners']}", 1), ('Q.d < "2025-10-01"', "Q.d < " + LIMIT, 1), ("range(2005, 2028)", "range(2005, 2101)", 1)])
copy("BEST/code/stepb.py"); copy("BESTMODEL/code/build.py")
copy("BESTMODEL/code/build2.py", [('Q.d < "2025-10-01"', "Q.d < " + LIMIT, 1), ("range(2005, 2028)", "range(2005, 2101)", 1)])
copy("ENGINE/code/states.py")
for f in ("best3_asof", "capture_lab", "capture_lab_data", "capture_lab_r2", "combo_lab"):
    copy(f"ENGINE/build/t3copy/{f}.py")
for d in ("RACE/build", "RACE/out", "BEST/build", "BESTMODEL/build", "STABLE/build"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
shutil.copy(C.HOME / "build/final.json", ROOT / "BESTMODEL/build/final.json")
(ROOT / "STABLE/GO_EXAM.txt").write_text("copy for the month-end runner\n")

# ---------- the inputs, everything after the decision day removed ----------
E = ROOT / "STABLE/exam"
for d in (E / "px", E / "fund", ROOT / "US500/px", ROOT / "US500/fund", ROOT / "SMARTALLOC/raw", ROOT / "ENGINE/build/t3copy/data"):
    d.mkdir(parents=True, exist_ok=True)
for f in sorted((DATA / "px").glob("*.pkl")):
    d = pd.read_pickle(f); d = d[pd.to_datetime(d.date) <= ASOF]
    d.to_pickle(E / "px" / f.name); d.to_pickle(ROOT / "US500/px" / f.name)
spy = pd.read_pickle(E / "px/SPY.pkl")
assert pd.to_datetime(spy.date).max() == ASOF, f"SPY has no close on {ASOF.date()} (last {pd.to_datetime(spy.date).max().date()}): fetch after that close, or give the last trading day"
for f in sorted((DATA / "fund").glob("*.pkl")):
    d = pd.read_pickle(f)
    if "filed" in d.columns:
        d = d[pd.to_datetime(d.filed) <= ASOF]
    d.to_pickle(E / "fund" / f.name); d.to_pickle(ROOT / "US500/fund" / f.name)
v = pd.read_pickle(DATA / "IDX_VIX_alloc.pkl"); v[pd.to_datetime(v.date) <= ASOF].to_pickle(ROOT / "SMARTALLOC/raw/IDX_VIX.pkl")
tw = pd.read_csv(DATA / "tw_rev.csv", dtype={"firm": str}); tw[pd.PeriodIndex(tw.month, freq="M").to_timestamp() + pd.offsets.MonthBegin(1) + pd.Timedelta(days=9) <= ASOF].to_csv(E / "tw_rev.csv", index=False)
for n in [k + ".csv" for k in C.EIA] + ["mortgage30.csv"]:
    x = pd.read_csv(DATA / n); x[pd.to_datetime(x.date) <= ASOF].to_csv(E / n, index=False)
T3O = ROOT / "ENGINE/build/t3copy/data"
for n, col in (("prices.csv", "date"), ("context_market_close.csv", "date"), ("memory_peer_close.csv", "date"), ("mops_memory_revenue.csv", "available_date")):
    x = pd.read_csv(DATA / "t3" / n, dtype=str, keep_default_na=False); x[pd.to_datetime(x[col]) <= ASOF].to_csv(T3O / n, index=False)
# files features.load() opens but the books never use (watcher E): empty on purpose
pd.DataFrame(dict(date_E=pd.to_datetime([]))).to_pickle(E / "e_panel.pkl"); pd.DataFrame(index=pd.DatetimeIndex([])).to_pickle(E / "e_px.pkl")
pd.DataFrame(dict(firm=pd.Series([], dtype=str), M=pd.PeriodIndex([], freq="M"), vote=pd.Series([], dtype=float), date_t=pd.Series([], dtype="datetime64[ns]"))).to_pickle(ROOT / "STABLE/build/e_scores.pkl")

env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")


def step(label, *cmd, cwd=ROOT):
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd, env=env, capture_output=True, text=True)
    (OUT / f"log_{label}.txt").write_text(r.stdout + r.stderr)
    if r.returncode:
        print(r.stderr[-3000:]); raise SystemExit(f"step {label} failed, see {OUT}/log_{label}.txt")
    print(f"  {label}: ok ({time.time() - T0:.0f} s)", flush=True)


OUT.mkdir(parents=True, exist_ok=True)
for f in ("seats12.json", "seat_weights12.csv"):          # never leave an earlier run's BEST12 files beside a failed run
    (OUT / f).unlink(missing_ok=True)
step("mu_votes", C.FWD / "mu.py", ROOT, ASOF.date(), A.m5, OUT)
step("states", ROOT / "RACE/code/compare.py")
step("books", C.FWD / "engine.py", ROOT, ASOF.date(), OUT, "REHEARSAL, NOT A DECISION" if A.rehearsal else "")
step("books12", C.FWD / "engine12.py", ROOT, ASOF.date(), OUT, "REHEARSAL, NOT A DECISION" if A.rehearsal else "")   # BEST12, adds to the files of "books"
print((OUT / "REPORT.txt").read_text())
