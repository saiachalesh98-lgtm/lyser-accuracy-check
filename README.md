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
python run_check.py
# or double-click run_check.bat
```

If launched before 9:30 AM ET, the runner waits until market open automatically. To target a
specific session date (ET) or tickers:

```powershell
python -m src.runner --date 2026-12-28
python -m src.runner --date 2026-12-28 --tickers AAPL MSFT NVDA
```

## Scheduled run

A Windows Task Scheduler job (`lyser acuracy check - 2026-12-28`) launches the runner at
**8:30 AM IST on 2026-12-28**, which is before the 9:30 AM ET (8:00 PM IST) US market open.
It waits until the session opens, runs through 4:00 PM ET (2:30 AM IST on 2026-12-29), settles
the final 40-minute predictions, and writes the summary + HTML report.

**Keep the laptop awake and online during the session** (plugged in, no sleep/hibernation) —
the runner needs live Yahoo Finance data.

## Data source

Yahoo Finance chart API (`query1.finance.yahoo.com`), 5-minute bars for features and 1-minute
bars for settlement. Model analytics only — not financial advice.
