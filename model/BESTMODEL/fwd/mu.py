"""MU's three votes (Nanya revenue, chip trend, M5) -> STABLE/exam/mu_states.csv in the sandbox.
Decisions up to 2026-11-30 are the recorded ones (ENGINE/build/states.csv); later ones are computed with the same code.
--m5 live (default): the MU model as its owner runs it, M5 refitted each month (T3/REPRO.md). frozen: labels stop at 2025-12-31."""
import sys, json, warnings
sys.dont_write_bytecode = True
from pathlib import Path
ROOT, ASOF, MODE, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, str(ROOT / "ENGINE/code")); sys.path.insert(0, str(ROOT / "ENGINE/build/t3copy"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import states as S, best3_asof as asof, combo_lab as combo
import common as C

day = pd.Timestamp(ASOF); LASTREC = pd.Timestamp("2026-11-30")
rec = pd.read_csv(C.WORK / "ENGINE/build/states.csv", parse_dates=["decision"]).set_index("decision")
raw = S.load_raw(); s = S.compute(raw, last=day); s.index.name = "decision"
assert s.index[-1] == day, f"MU-model data end {s.index[-1].date()}, not {day.date()}"
p, _ = asof.build_panel(day)
live = combo.walk_forward(p).M5_stack
q = p.copy(); q.loc[~(q.fill.shift(-3) <= pd.Timestamp("2025-12-31")), "y3"] = np.nan
froz = combo.walk_forward(q).M5_stack
s["m5"] = live.reindex(s.index); s["m5_frozen"] = froz.reindex(s.index)
assert np.isfinite(s.m5.iloc[-1]), "M5 has no value on the decision day (missing input)"
use = s.m5 if MODE == "live" else s.m5_frozen
s["m5_used"] = use
s["votes_frozen"] = s.k6 + s.trend + (use > 0).astype(int)
s["best3_on_frozen"] = (s.votes_frozen >= 2).astype(int)
old = rec[rec.index <= min(day, LASTREC)]
new = s[s.index > LASTREC]
diff = [str(d.date()) for d in old.index if d in s.index and (s.k6[d], s.trend[d], int(s.m5[d] > 0)) != (old.k6[d], old.trend[d], int(old.m5[d] > 0))]
cols = [c for c in rec.columns if c in s.columns]
out = pd.concat([old, new[cols]]); out.index.name = "decision"
out.to_csv(ROOT / "STABLE/exam/mu_states.csv")

# what it would take to switch, at the decision day
d = day; t3 = raw["t3"]; ix = t3.index; sox = raw["sox"].reindex(ix); hx = raw["hynix"].reindex(ix - pd.Timedelta(days=1), method="ffill").set_axis(ix)
i = ix.get_loc(d); avg = float(sox.iloc[i - 209:i + 1].mean())
need_sox = float(sox.iloc[i - 209:i].sum() / 209)
info = dict(day=ASOF, m5_mode=MODE, nanya_acc=float(s.k6_acc[d]), nanya_needed=float(max(0, .5 * s.k6_peak6[d])), k6=int(s.k6[d]),
            nanya_next="Nanya revenue of the month, published about the 10th of the next month",
            mu=float(t3.MU.iloc[i]), mu_63ago=float(t3.MU.iloc[i - 63]), sox=float(sox.iloc[i]), sox_210avg=avg, sox_needed=need_sox,
            hynix=float(hx.iloc[i]), hynix_63ago=float(hx.iloc[i - 63]), trend_mu=int(s.trend_mu_up_63d[d]), trend_sox=int(s.trend_sox_above_210d[d]), trend_hynix=int(s.trend_hynix_up_63d[d]), trend=int(s.trend[d]),
            m5=float(s.m5[d]), m5_frozen=float(s.m5_frozen[d]), m5_used=float(use[d]), votes=int(s.votes_frozen[d]), on=int(s.best3_on_frozen[d]),
            on_other_m5=int(s.k6[d] + s.trend[d] + int((s.m5_frozen if MODE == "live" else s.m5)[d] > 0) >= 2),
            history_recompute_differs=diff)
(OUT / "mu.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
