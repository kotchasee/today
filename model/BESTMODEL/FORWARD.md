# BESTMODEL (final), frozen rules, main paper portfolio from the 2027-01-04 trade day if the review passes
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
