"""Fetch and cache historical 5-minute US regular-session bars for ML training.

Yahoo Finance's free chart API caps 5-minute intraday history at ~30 calendar days.
Longer 40-minute verification history is collected live, one trading day at a time,
by the 90-day collection runner (src/collect90.py).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import DATA_DIR, ET, SESSION_END, SESSION_START, load_tickers

ML_DIR = DATA_DIR / 'ml'
RAW_DIR = ML_DIR / 'raw'
BARS_CSV = ML_DIR / 'bars_5m.csv'
OHLCV = ['Open', 'High', 'Low', 'Close', 'Volume']
USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
CHART_URL = 'https://query1.finance.yahoo.com/v8/finance/chart/{ticker}'
MAX_5M_DAYS = 29  # Yahoo returns 422 for 5m older than ~30 calendar days


def _fetch_5m(ticker: str, days: int = MAX_5M_DAYS, retries: int = 4) -> pd.DataFrame:
    now = int(datetime.now(timezone.utc).timestamp())
    start = now - min(days, MAX_5M_DAYS) * 86400
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(
                CHART_URL.format(ticker=ticker),
                params={'interval': '5m', 'period1': start, 'period2': now},
                headers={'User-Agent': USER_AGENT},
                timeout=25,
            )
            r.raise_for_status()
            res = ((r.json().get('chart') or {}).get('result') or [None])[0]
            if not res or not res.get('timestamp'):
                raise RuntimeError('empty chart result')
            q = ((res.get('indicators') or {}).get('quote') or [{}])[0]
            df = pd.DataFrame({
                'Open': q.get('open'), 'High': q.get('high'), 'Low': q.get('low'),
                'Close': q.get('close'), 'Volume': q.get('volume'),
            })
            idx = pd.to_datetime(res['timestamp'], unit='s', utc=True).tz_convert(ET).tz_localize(None)
            df.index = pd.DatetimeIndex(idx, name='Date')
            for col in OHLCV:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            return df[OHLCV]
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f'5m fetch failed for {ticker}: {last_err}')


def _clean_session(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    df = df[(df['Close'] > 0) & (df['High'] >= df['Low']) & (df['Volume'] > 0)]
    idx = df.index
    start_min = SESSION_START[0] * 60 + SESSION_START[1]
    end_min = SESSION_END[0] * 60 + SESSION_END[1]
    mins = idx.hour * 60 + idx.minute
    keep = (idx.day_of_week < 5) & (mins >= start_min) & (mins < end_min) & (idx.minute % 5 == 0)
    return df[keep].sort_index()


def fetch_ticker_history(ticker: str, days_back: int = MAX_5M_DAYS, refresh: bool = False) -> pd.DataFrame:
    """Latest 5m regular-session bars for one ticker, cached per symbol."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f'{ticker}.csv'
    if cache.exists() and not refresh:
        cached = _clean_session(pd.read_csv(cache, parse_dates=['Date'], index_col='Date'))
        cutoff = datetime.now(ET).replace(tzinfo=None) - timedelta(days=2)
        if len(cached) > 200 and cached.index.max() >= cutoff:
            return cached
    clean = _clean_session(_fetch_5m(ticker, days_back))
    if len(clean) < 80:
        raise RuntimeError(f'Not enough 5m bars for {ticker} ({len(clean)})')
    clean.to_csv(cache, encoding='utf-8')
    return clean


def build_history(days_back: int = MAX_5M_DAYS, tickers: list[str] | None = None,
                  refresh: bool = False, workers: int = 5) -> pd.DataFrame:
    """Build combined `data/ml/bars_5m.csv` from the available 5m window."""
    from concurrent.futures import ThreadPoolExecutor

    tickers = tickers or load_tickers()
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_ticker_history, t, days_back, refresh): t for t in tickers}
        for fut, t in futs.items():
            try:
                df = fut.result()
                df.insert(0, 'ticker', t)
                out.append(df)
                print(f'[HISTORY] {t}: {len(df)} bars ({df.index.min().date()} .. {df.index.max().date()})', flush=True)
            except Exception as e:
                print(f'[HISTORY] {t} FAILED: {e}', flush=True)
    if not out:
        raise RuntimeError('No history data collected')
    combined = pd.concat(out).sort_values(['ticker', 'Date'])
    ML_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(BARS_CSV, encoding='utf-8')
    print(f'[HISTORY] wrote {BARS_CSV.name}: {len(combined)} bars', flush=True)
    return combined


def main() -> None:
    p = argparse.ArgumentParser(description='Fetch available 5-minute regular-session history for ML bootstrap.')
    p.add_argument('--days', type=int, default=MAX_5M_DAYS, help='Calendar days back (Yahoo 5m cap ~29)')
    p.add_argument('--refresh', action='store_true', help='Ignore per-ticker cache')
    p.add_argument('--tickers', nargs='*', default=None)
    args = p.parse_args()
    build_history(args.days, args.tickers, args.refresh)


if __name__ == '__main__':
    main()
