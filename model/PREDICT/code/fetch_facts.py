"""SEC companyfacts for US firms that have prices; keeps selected tags only. 2 requests/s, generic User-Agent, resumable."""
import json, time, urllib.request, urllib.error
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent; S = R.parent / "SEMIS_EV"; D = R / "facts"
TAGS = """Revenues RevenueFromContractWithCustomerExcludingAssessedTax RevenueFromContractWithCustomerIncludingAssessedTax SalesRevenueNet SalesRevenueGoodsNet GrossProfit CostOfRevenue CostOfGoodsAndServicesSold CostOfGoodsSold
OperatingIncomeLoss NetIncomeLoss EarningsPerShareDiluted InventoryNet Assets StockholdersEquity ResearchAndDevelopmentExpense NetCashProvidedByUsedInOperatingActivities PaymentsToAcquirePropertyPlantAndEquipment
DeferredRevenueCurrent ContractWithCustomerLiabilityCurrent RevenueRemainingPerformanceObligation AccountsReceivableNetCurrent""".split()
u = pd.read_csv(S / "universe/firms.csv", dtype=str).dropna(subset=["primary_ticker"]).drop_duplicates("primary_ticker")
have = {f.stem for f in (S / "prices").glob("*.csv")}; u = u[u.primary_ticker.isin(have)]; print("firms", len(u)); bad = 0
for n, (c, t) in enumerate(zip(u.cik, u.primary_ticker)):
    f = D / f"{t}.json"
    if f.exists(): continue
    try:
        j = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c.zfill(10)}.json", headers={"User-Agent": "research-project contact@example.com"}), timeout=60).read()); bad = 0
        g = j.get("facts", {}).get("us-gaap", {}); f.write_text(json.dumps({k: g[k]["units"] for k in TAGS if k in g}))
    except urllib.error.HTTPError as e:
        print(t, e.code, flush=True)
        if e.code == 404: f.write_text("{}")
        else:
            bad += 1; time.sleep(5)
            if bad >= 5: raise SystemExit("stop: 5 errors")
    time.sleep(0.5)
print("DONE", len(list(D.glob("*.json"))))
