"""One-click launcher for the lyser acuracy check session runner."""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

from src.config import ET, load_tickers, session_bounds, utc_now
from src.runner import SessionRunner


def main() -> None:
    now_et = utc_now().astimezone(ET)
    day = now_et.date()
    start, end = session_bounds(day)
    if now_et >= end:
        day += timedelta(days=1)
        start, end = session_bounds(day)
    tickers = load_tickers()
    print('lyser acuracy check', flush=True)
    print(f'Session date (ET): {day.isoformat()} | {start.strftime("%I:%M %p")} - {end.strftime("%I:%M %p")} ET', flush=True)
    print(f'Tickers ({len(tickers)}): {", ".join(tickers)}', flush=True)
    print('Predict +40 min every 40 min, then compare with actual traded price.', flush=True)
    SessionRunner(day, tickers).run()


if __name__ == '__main__':
    sys.exit(main())
