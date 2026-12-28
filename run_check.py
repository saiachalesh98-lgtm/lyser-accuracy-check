"""One-click launcher for the lyser acuracy check session runner."""
from __future__ import annotations

import sys
from datetime import timedelta

from src.config import ET, RUNS_DIR, load_tickers, session_bounds, utc_now
from src.runner import SessionRunner


class _Tee:
    """Mirror prints to console and a persistent log file (works under Task Scheduler)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for s in self.streams:
            try:
                s.write(text)
                s.flush()
            except Exception:
                pass
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUNS_DIR / 'session_2026-12-28.log'
    log = log_path.open('a', buffering=1, encoding='utf-8')
    sys.stdout = _Tee(sys.__stdout__, log)
    sys.stderr = _Tee(sys.__stderr__, log)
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
