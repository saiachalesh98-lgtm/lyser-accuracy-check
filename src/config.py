"""Configuration for the lyser accuracy check (40-minute forward price test)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
RUNS_DIR = DATA_DIR / 'runs'
TICKERS_FILE = DATA_DIR / 'tickers.json'
ET = ZoneInfo('America/New_York')

LEAD_MINUTES = 40          # Predict 40 minutes ahead
CYCLE_MINUTES = 40         # New prediction every 40 minutes
BAR_MINUTES = 5            # 5-minute OHLCV bars (8 bars = 40 minutes)
SETTLE_GRACE_SECONDS = 75  # Allow the target-time bar to publish
SESSION_START = (9, 30)    # US regular session (ET)
SESSION_END = (16, 0)

DEFAULT_TICKERS = [
    'TSLA',   # Tesla
    'GOOGL',  # Google
    'BLK',    # BlackRock
    'AAPL',   # Apple
    'AMD',    # AMD
    'NVDA',   # Nvidia
    'ORCL',   # Oracle
    'WIT',    # Wipro (US ADR)
    'MSFT',   # Microsoft
    'META',   # Meta
]


@dataclass(frozen=True)
class Horizon:
    raw: str
    kind: str = 'intraday'
    minutes: float = LEAD_MINUTES

    @property
    def label(self) -> str:
        return self.raw

    @property
    def hours(self) -> float:
        return self.minutes / 60.0


def parse_horizon(value: str) -> Horizon:
    v = value.strip().lower()
    if v.endswith('m') and not v.endswith('hm'):
        minutes = float(v[:-1])
        if minutes <= 0:
            raise ValueError('Horizon must be positive.')
        return Horizon(raw=v, minutes=minutes)
    if v.endswith('h'):
        return Horizon(raw=v, minutes=float(v[:-1]) * 60.0)
    raise ValueError("Use a minute horizon like '40m'.")


def horizon_to_bars(h: Horizon, bar_hours: float = BAR_MINUTES / 60.0) -> int:
    return max(1, int(round(h.minutes / 60.0 / bar_hours)))


def load_tickers() -> list[str]:
    if TICKERS_FILE.exists():
        data = json.loads(TICKERS_FILE.read_text(encoding='utf-8'))
        tickers = data.get('tickers') if isinstance(data, dict) else data
        if tickers:
            return [str(t).strip().upper() for t in tickers]
    return list(DEFAULT_TICKERS)


def session_bounds(day: date) -> tuple[datetime, datetime]:
    """Return session start/end as aware ET datetimes for a given date."""
    start = datetime(day.year, day.month, day.day, SESSION_START[0], SESSION_START[1], tzinfo=ET)
    end = datetime(day.year, day.month, day.day, SESSION_END[0], SESSION_END[1], tzinfo=ET)
    return start, end


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
