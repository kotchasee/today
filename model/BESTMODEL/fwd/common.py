"""Shared paths and the list of raw inputs. The frozen tree (../../) is read only; everything written stays under fwd/."""
import sys, shutil
sys.dont_write_bytecode = True
from pathlib import Path
import pandas as pd
FWD = Path(__file__).resolve().parent
HOME = FWD.parent                                                     # this BESTMODEL (code, build, out)
WORK = next(p for p in FWD.parents if (p / "STABLE/code").is_dir())     # the other code folders, read only
T3D = WORK / "ENGINE/build/t3copy/data"
SEED = FWD / "_seed"

GROUP = "CCL RCL NCLH F GM BWA APTV GT FCX AA DHI LEN PHM KBH NVR VLO MPC PSX".split()
STOCKS = "MU NVDA AMD AVGO LRCX STX TSLA FCX VLO DHI NFLX".split()
FUNDS = "SPY QQQ SOXX GLD XLP XLU XLK XLY XLB XLE ITB SHY IEF TLT".split()
OTHER = ["^VIX", "^IRX", "^TNX", "DX-Y.NYB", "CL=F", "HG=F", "NG=F", "GC=F", "ZC=F", "RB=F", "HO=F"]
FIRMS = sorted(set(STOCKS + GROUP))                                   # company shares: prices and SEC filings
YAHOO = sorted(set(FIRMS + FUNDS)) + OTHER
EIA = dict(EIA_spot_WTI=("RWTCd", "CL_F", 1.0), EIA_spot_NYH_gasoline=("EER_EPMRU_PF4_Y35NY_DPGd", "RB_F", 1.0), EIA_spot_NYH_heatingoil=("EER_EPD2F_PF4_Y35NY_DPGd", "HO_F", 1.0))
CTX = ["^SOX", "^TNX", "^VIX", "DX-Y.NYB", "HG=F", "005930.KS", "2344.TW", "KRW=X"]      # MU vote 3 (M5)
PEERS = ["000660.KS", "^KS11", "2408.TW", "^TWII"]
T3SYMS = ["MU", "SPY"] + CTX + PEERS
T3_LAST = {'MU': '2026-12-02', 'SPY': '2026-12-02', '^SOX': '2026-12-04', '^TNX': '2026-12-04', '^VIX': '2026-12-04', 'DX-Y.NYB': '2026-12-04', 'HG=F': '2026-12-04', '005930.KS': '2026-12-04', '2344.TW': '2026-12-04', 'KRW=X': '2026-12-04', '000660.KS': '2026-12-04', '^KS11': '2026-12-04', '2408.TW': '2026-12-04', '^TWII': '2026-12-04'}   # last day of the frozen MU-model history of each series (days only)
T3_FILES = {"prices.csv": "ticker,date,close,adjclose", "context_market_close.csv": "date,close,adjclose,symbol", "memory_peer_close.csv": "date,close,symbol"}


def name(s):
    return {"^VIX": "IDX_VIX", "^IRX": "IDX_IRX", "^TNX": "_TNX", "DX-Y.NYB": "DX-Y_NYB"}.get(s, s.replace("=", "_"))


def seed(dest):
    """A data folder made only of the frozen raw files (copies). fetch.py starts from it, test.py uses it as is."""
    dest = Path(dest)
    for d in ("px", "fund", "t3"):
        (dest / d).mkdir(parents=True, exist_ok=True)
    def cp(a, b):
        if not b.exists() and a.exists():                             # raw prices and the mortgage rate are not in the public copy: fetch.py keeps them in its data folder
            shutil.copy(a, b)
    for f in (WORK / "STABLE/exam/px").glob("*.pkl"):
        cp(f, dest / "px" / f.name)
    for f in (WORK / "US500/px").glob("*.pkl"):
        cp(f, dest / "px" / f.name)
    for f in (WORK / "US500/fund").glob("*.pkl"):
        cp(f, dest / "fund" / f.name)
    cp(WORK / "SMARTALLOC/raw/IDX_VIX.pkl", dest / "IDX_VIX_alloc.pkl")
    for n in ["tw_rev.csv", "mortgage30.csv"] + [k + ".csv" for k in EIA]:
        cp(WORK / "STABLE/exam" / n, dest / n)
    for f in T3D.glob("*.csv"):
        cp(f, dest / "t3" / f.name)
    for n, head in list({"t3/" + k: v for k, v in T3_FILES.items()}.items()) + [("mortgage30.csv", "date,rate")]:
        if not (dest / n).exists():                                   # nothing kept: an empty file, which fetch.py fills with the whole history
            (dest / n).write_text(head + "\n")
    return dest
