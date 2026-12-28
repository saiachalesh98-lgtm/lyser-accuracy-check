# lyser acuracy check

Separate overnight/session accuracy-testing project for the `lyser` quantitative stock model.
It is **not** part of the `lyser` app — it reuses the same 10-metric per-stock Ridge engine to
measure how closely 40-minute-ahead price predictions match actual traded prices.

## Test design

- **10 stocks** (`data/tickers.json`): `TSLA, GOOGL, BLK, AAPL, AMD, NVDA, ORCL, WIT, MSFT, META`
- **US regular session**: 9:30 AM – 4:00 PM ET (6.5 hours)
- **Cycle**: every 40 minutes, fetch the live price + 5-minute OHLCV history for each stock,
  compute the 10 custom metrics, fit the per-stock Ridge model, and save the predicted price
  40 minutes ahead (plus an 80% confidence band).
- **Settlement**: 40 minutes later, fetch the actual traded price from 1-minute bars and record
  absolute/percentage error, direction hit/miss, and whether the actual price landed in the band.
- **Outputs** in `data/runs/`:
  - `<YYYY-MM-DD>_et.csv` — one row per stock per prediction (appended as predictions settle)
  - `<YYYY-MM-DD>_et.jsonl` — raw JSON log
  - `pending_<YYYY-MM-DD>_et.json` — in-flight predictions (survives restarts)
  - `summary_<YYYY-MM-DD>_et.json` — overall and per-stock MAE, RMSE, bias, direction accuracy, band capture
  - `report_<YYYY-MM-DD>_et.html` — visual report (open in a browser)

## Run

```powershell
python -m src.launch   # detached runner + watchdog (recommended)
python run_check.py    # foreground, visible console
# or double-click run_check.bat / status.bat
```

If launched before 9:30 AM ET, the runner waits until market open automatically. To target a
specific session date (ET) or tickers:

```powershell
python -m src.runner --date 2026-12-28
python -m src.runner --date 2026-12-28 --tickers AAPL MSFT NVDA
```

**Check live status anytime:** `python -m src.status` (or `status.bat`, or VS Code task
*Check run status*). It prints the Task Scheduler state, Python PIDs, recent log lines, and
how many predictions have been logged/settled.

## Scheduled run & watchdog

- A Windows Task Scheduler job (`lyser acuracy check - 2026-12-28`) launches the runner at
  **8:30 AM IST on 2026-12-28**, before the 9:30 AM ET (8:00 PM IST) US market open.
  It uses **`pythonw.exe`** (no console window) with `DontStopOnIdleEnd` so it isn't killed
  by idle/console-close signals (`0xC000013A`).
- `src/watchdog.py` monitors the runner PID every 30 s and automatically relaunches it if it
  dies, until 2:35 AM IST on 2026-12-29. Start it with `python -m src.launch` or the VS Code
  task *Start accuracy check + watchdog*.
- Because both run as headless `pythonw.exe` background processes, they have no visible window
  and may not appear in phone/desktop "running apps" widgets — check `python -m src.status`
  instead.

The run goes through 4:00 PM ET (2:30 AM IST on 2026-12-29), settles the final 40-minute
predictions, and writes the summary + HTML report.

**Keep the laptop awake and online during the session** (plugged in, no sleep/hibernation) —
the runner needs live Yahoo Finance data.

## Storing results in VS Code / GitHub

All data lives inside this VS Code project under `data/runs/` (ignored by git during the run so
logs don't churn the repo). At session end the runner publishes the day's `csv`, `jsonl`,
`summary_*.json`, and `report_*.html` to GitHub (`main`) so you can open them from your phone.
To publish manually at any time:

```powershell
python -m src.publish 2026-12-28
```

## Live bar-graph dashboard

A warm cream / crimson / gold / terracotta frontend for the validation data, with bar graphs for
MAE by stock, direction accuracy by stock, error by 40-minute cycle, and predicted vs actual for
the latest cycle, plus the full settled table (auto-refreshes every 30 s).

```powershell
dashboard.bat                       # live server at http://127.0.0.1:8010
python -m src.dashboard             # write static web/dashboard.html only
python -m src.dashboard --serve     # live server + static copy
```

## Data source

Yahoo Finance chart API (`query1.finance.yahoo.com`), 5-minute bars for features and 1-minute
bars for settlement. Model analytics only — not financial advice.
