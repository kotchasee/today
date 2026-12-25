# BEST12, frozen rules, main paper portfolio from the decision of 2026-12-31 (trade 2027-01-04)
Decided 2026-12-24. The owner took TSLA out; the rest is what the recipe itself chose on data to 31 December 2025.
1. 12 seats: MU, NVDA, AMD, AVGO, LRCX, STX, NFLX, metals (FCX AA), refiners (VLO MPC PSX), builders (DHI LEN PHM KBH NVR), cruises (CCL RCL NCLH), autos (F GM BWA APTV GT). A group's money is split equally over its members.
2. A seat is in with at least 2 of 3 votes. Votes: own business data, company reports, price trend (NFLX: reports, trend, market). MU: Nanya's sales acceleration above 0; MU, SOX and SK hynix trends all up; the four-model score above 0. Drivers: crack spread (contrarian, averages), copper (averages), mortgage rate (contrarian, averages), oil and gasoline (contrarian, changes).
3. A seat = 1/12. Among the seats in (at least 3) the growth forecast ranks them: money from 0x (weakest) to 2x (strongest), total unchanged. The forecast is refitted each January on finished 3-month windows.
4. No halving in a correction, no size-up, no chip cap. The rest: GLD, XLP, XLU in equal parts.
5. Vote shares and forecast are rounded to 9 decimals; ties go by the order of the seats above.
6. Month-end close decides, next close trades. An official decision is written once and never changed.
7. **How long these settings last** (director, 25 December 2026; changes DECISIONS_005, which gave no end date). The record shown for 2016-25 (31.7% a year / -27) chose votes and money rules anew every December; so must the live book. The decision of 31 December 2026 runs on the settings locked on data to 31 December 2025. From the decision of 29 January 2027 the unchanged recipe (DIRECTOR/J_WEIGHTS/code/notsla.py), trained to 31 December 2026, takes over WHATEVER it looks like, on one condition: the same program first reproduces LOCK_2025 exactly. If it does not, the old settings stay and the page says so. The same each January.
8. **Stop rule** (DECISIONS_001 point 1, unchanged, nobody softens it). In an S&P 500 fall of 10% or more the book may fall at most 1.5 times as deep, and must be ahead of the S&P on the day the S&P is whole again. It is on warning in the fall that began on 6 October 2026: deepest -22.9% against -11.6 (1.97 times); on 21 December -15.5 against -5.8. If it is not ahead on the day the S&P is whole, or breaks the limit in the next fall too, FIX60 becomes the main paper book that day. No emergency selling before.
9. **FIX60** = 60% in the same 12 seats in equal parts, 40% GLD, XLP, XLU, reset at the first close after each month end (without Tesla from the first official decision on, order 19).
10. **Mortgage rate**: withdrawn the same day, before any decision used it. The owner decided on 25 December 2026 to go on downloading; the builders' rate vote stays exactly as locked.
Logged beside it: the old BESTMODEL (rules below), the 12 just held in equal parts, FIX60, S&P 500.
Label: "falls less: well supported; earns more: may be luck". Planning (judgement): 10-18% a year, falls of 35-45%.
Code: BESTMODEL/fwd/engine12.py.

---
# The old BESTMODEL (13 seats), kept for the record beside BEST12
1. Seats and votes as MAIN13/FORWARD.md (13 seats, whole groups, 2 of 3 votes, MU its own votes). A seat = 1/13.
2. A seat that is in but in a correction (12-month return above 0, last month's below 0) gets half.
3. Among the seats in (at least 3): the growth forecast ranks them; money from 0x (weakest) to 2x (strongest), total unchanged.
4. If the S&P 500 closed the month above its 10-month average, all seats x 1.25 (never above 100% in shares).
5. Chips and hardware (MU NVDA AMD AVGO LRCX STX) together at most 45% of the money; what is cut is parked.
6. The rest: GLD, XLP, XLU in equal parts. Month-end decision, trade at the next close.
Forecast: ridge, refitted for every January decision year on all finished 3-month windows. From the 2026-12-31 decision on, 2026 may be learned (its exam is over): in a dated copy of forecast() move the limit "2025-10-01" to "2026-09-01".
Code: BESTMODEL/code/build2.py (config build/final.json). Judged against TILT13, equal money, ENGINE_50, S&P 500. No rule changes; a new rule is a new book.
## Running it at a month end (order matters)
0. Work in a dated folder BESTMODEL/fwd/YYYY-MM/; never write into the frozen files, the old build/ files or STABLE/exam.
1. Refresh the data to the last close: prices (all seats, GLD XLP XLU SPY QQQ SOXX SHY IEF TLT, sector funds, VIX), futures, mortgage rate, EIA spots, Taiwan revenue (month M-1), SEC filings, MU votes.
2. Rebuild from the start, no cached files: STABLE features (last_day must be the new month end, not 2026-11-30), RACE states, round3 states, vote shares, m1/m12, forecast (limit moved each January: decision year Y learns windows finished before Y), then build2.book with final.json.
3. Check: with the data cut at 2026-11-30 the runner must reproduce out/final_now.csv exactly.
4. Ledger row BEFORE the trade day; then page and message to the user.
Review range for planning: 10-18% a year, falls 35-45% (judgement).
## Runner (accepted by the lead after his own run of the tests, see fwd/test.py)
After 16:00 New York on the last trading day: `cd /home/user/cre/work/BESTMODEL/fwd`, `python3 fetch.py 2026-12-31` in the background until DONE, then `python3 run.py 2026-12-31`; read 2026-12/REPORT.txt and every line with !!!. MU's M5 vote: live (refitted monthly, as the owner's model was made); the frozen form only protected the 2026 exam. EIA refuses: futures CL RB HO stand in after 2026-12-15. TILT02 = TILT13 with 0-2x money.
