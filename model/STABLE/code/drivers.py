"""ROUND 4: one driver per industry (ROUNDS.md). vote(name, see) -> 1/0 per decision; GROUPS: driver -> shares."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, guard, features as F
GROUPS = {"airlines": "DAL LUV UAL AAL ALK", "cruises": "CCL RCL NCLH", "parcels": "JBHT CHRW FDX UPS ODFL", "building": "HD LOW MAS SHW WHR MHK", "banks": "JPM BAC WFC C USB PNC KEY RF FITB CMA", "lifeins": "MET PRU LNC AFL PFG UNM",
          "oil": "COP EOG DVN APA OXY HES MRO", "oilserv": "SLB HAL BKR NOV", "gas": "EQT RRC COG CTRA AR CHK SWN", "fert_corn": "CF MOS", "fert_gas": "CF", "gold": "NEM", "chem": "LYB DOW EMN CE", "metals": "FCX AA", "autos": "F GM BWA APTV GT",
          "solar": "FSLR ENPH", "reits": "SPG PLD EQR AVB PSA", "brokers": "SCHW MS GS TROW BLK AMP", "steel": "NUE STLD", "food": "GIS K CPB HSY TSN", "retail": "TGT ROST TJX BBY KSS M", "builders": "DHI LEN PHM KBH TOL NVR", "refiners": "VLO MPC PSX"}
def votes(see, exam=False):
    base = Path(guard.data_dir(exam)); last = guard.last_day(see); d = F.load(see, exam=exam); days = F.decisions(F.calendar(d))
    px = lambda t: (lambda x: x[x.index <= last])(pd.read_pickle(guard.safe(base / f"px/{t}.pkl", exam)).drop_duplicates("date", keep="last").set_index("date").sort_index().close)
    s = {k: F.asof(px(t), days, 14) for k, t in dict(oil="CL_F", copper="HG_F", gas="NG_F", gold="GC_F", corn="ZC_F", dxy="DX-Y_NYB", y10="_TNX", bill="IDX_IRX", vix="IDX_VIX").items()}
    s["gasoline"] = F.asof(px("RB_F"), days, 14); s["mort"] = F.asof(d["mortgage"], days, 21); s["curve"] = s["y10"] - s["bill"]; s["oilgas"] = s["oil"] / s["gas"]
    crack = ((2 * 42 * d["gas"] + 42 * d["ho"]) / 3 - d["wti"]).dropna(); s["crack"] = F.asof(crack, days - pd.Timedelta(days=7), 14).set_axis(days)
    up = lambda k, n: F.flag(s[k] > s[k].shift(n), s[k], s[k].shift(n)); down = lambda k, n: F.flag(s[k] < s[k].shift(n), s[k], s[k].shift(n)); above = lambda k, n: F.above_avg(s[k], n)
    V = dict(airlines=down("oil", 6), cruises=down("oil", 6), parcels=down("oil", 6), building=down("mort", 6), banks=up("curve", 6), lifeins=up("y10", 6), oil=above("oil", 3), oilserv=above("oil", 12), gas=above("gas", 3), fert_corn=above("corn", 6), fert_gas=down("gas", 6),
             gold=above("gold", 6), chem=above("oilgas", 12), metals=above("copper", 3), autos=down("gasoline", 6), solar=down("y10", 6), reits=down("y10", 6), brokers=1 - above("vix", 12), steel=down("dxy", 6), food=down("corn", 6), retail=down("gasoline", 6), builders=down("mort", 6), refiners=1 - above("crack", 3))
    return V, days, s
