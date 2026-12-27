"""Intraday 5-minute OHLCV + live price fetch for accuracy checks."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd
import requests

USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
YAHOO_CHART_URL = 'https://query1.finance.yahoo.com/v8/finance/chart/{ticker}'
_OHLCV = ['Open', 'High', 'Low', 'Close', 'Volume']


def _chart(ticker: str, interval: str, rng: str, timeout: int = 15) -> dict:
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(
                YAHOO_CHART_URL.format(ticker=ticker),
                params={'interval': interval, 'range': rng},
                headers={'User-Agent': USER_AGENT},
                timeout=timeout,
            )
            r.raise_for_status()
            results = (r.json().get('chart') or {}).get('result') or []
            if results:
                return results[0]
            last_err = RuntimeError('empty chart result')
        except Exception as e:
            last_err = e
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f'Yahoo chart fetch failed for {ticker}: {last_err}')


def fetch_intraday(ticker: str, interval: str = '5m', rng: str = '5d') -> pd.DataFrame:
    """Adjusted 5-minute OHLCV aligned to NY session time (naive)."""
    res = _chart(ticker, interval, rng)
    ts = res.get('timestamp')
    quotes = (res.get('indicators') or {}).get('quote') or []
    if not ts or not quotes:
        raise RuntimeError(f'No intraday bars for {ticker}')
    q = quotes[0]
    df = pd.DataFrame({
        'Open': q.get('open'), 'High': q.get('high'), 'Low': q.get('low'),
        'Close': q.get('close'), 'Volume': q.get('volume'),
    })
    idx = pd.to_datetime(ts, unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    df.index = pd.DatetimeIndex(idx, name='Date')
    for col in _OHLCV:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df[_OHLCV].dropna()
    df = df[(df['Close'] > 0) & (df['High'] >= df['Low']) & (df['Volume'] > 0)]
    if len(df) < 80:
        raise RuntimeError(f'Not enough intraday bars for {ticker} ({len(df)})')
    return df


def fetch_live_price(ticker: str) -> tuple[float, datetime]:
    """Latest regular-market price and its UTC timestamp."""
    meta = _chart(ticker, '1m', '1d').get('meta') or {}
    price = meta.get('regularMarketPrice')
    mtime = meta.get('regularMarketTime')
    if price is None:
        raise RuntimeError(f'No live price for {ticker}')
    ts = datetime.fromtimestamp(int(mtime), tz=timezone.utc) if mtime else datetime.now(timezone.utc)
    return float(price), ts


def fetch_price_at(ticker: str, target_utc: datetime) -> tuple[float, datetime]:
    """Actual traded price at/nearest after target_utc using 1m bars."""
    res = _chart(ticker, '1m', '1d')
    meta = res.get('meta') or {}
    ts = res.get('timestamp') or []
    closes = ((res.get('indicators') or {}).get('quote') or [{}])[0].get('close') or []
    target_ts = int(target_utc.timestamp())
    for t, c in zip(ts, closes):
        if c is not None and t >= target_ts - 30 and float(c) > 0:
            return float(c), datetime.fromtimestamp(int(t), tz=timezone.utc)
    price = meta.get('regularMarketPrice')
    mtime = meta.get('regularMarketTime')
    if price is not None:
        return float(price), datetime.fromtimestamp(int(mtime), tz=timezone.utc)
    raise RuntimeError(f'No price at target for {ticker}')
