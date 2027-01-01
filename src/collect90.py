"""90-trading-day 40-minute live data collection + verification and weekly ML retraining.

Designed to be launched once per US trading day at 9:25 AM ET by Windows Task Scheduler
(`--run-day`), or continuously with no flags. Every settled prediction is verified
against the actual traded price and appended to data/ml/live_90d.csv with its features,
so the dataset grows by ~90 verified examples per day (9 cycles x 10 stocks).
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from .config import ET, load_tickers, utc_now
from .dataset import FEATURE_COLUMNS, build_dataset
from .history import ML_DIR
from .ml import train
from .runner import SessionRunner

LIVE_CSV = ML_DIR / 'live_90d.csv'
STATE_FILE = ML_DIR / 'collect90_state.json'
TARGET_DAYS = 90
RETRAIN_EVERY = 7
_FIELDS = [
    'ticker', 'day_et', 'cycle_id', 'as_of_et', 'target_et',
    'close', 'target_price', 'forward_return', 'forward_return_pct', 'direction',
    'model', 'predicted_price', 'error_pct', 'direction_hit', 'in_band',
] + FEATURE_COLUMNS

NYSE_HOLIDAYS = {
    '2026-12-25', '2027-01-01', '2027-01-18', '2027-02-15', '2027-04-02',
    '2027-05-31', '2027-06-18', '2027-07-05', '2027-09-06', '2027-11-25', '2027-12-24',
}


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in NYSE_HOLIDAYS


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding='utf-8'))
        except Exception:
            pass
    return {'started': utc_now().astimezone(ET).date().isoformat(),
            'target_days': TARGET_DAYS, 'completed': [], 'last_retrain': ''}


def save_state(state: dict) -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding='utf-8')


class LiveRecorder:
    def __init__(self):
        self._lock = threading.Lock()
        self.seen: set[tuple[str, str]] = set()
        if LIVE_CSV.exists():
            with LIVE_CSV.open('r', newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    self.seen.add((r['ticker'], r['as_of_et']))
        else:
            with LIVE_CSV.open('w', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=_FIELDS).writeheader()

    def on_settled(self, row: dict) -> None:
        feats = row.get('features') or {}
        if row.get('status') != 'settled' or not feats or any(feats.get(k) is None for k in FEATURE_COLUMNS):
            return
        key = (row['ticker'], row['predicted_at_et'])
        with self._lock:
            if key in self.seen:
                return
            entry = float(row['live_price'])
            actual = float(row['actual_price'])
            fwd = actual / entry - 1.0
            pred_price = float(row['predicted_price'])
            out = {
                'ticker': row['ticker'],
                'day_et': row['predicted_at_et'][:10],
                'cycle_id': row['cycle_id'],
                'as_of_et': row['predicted_at_et'],
                'target_et': row['target_time_et'],
                'close': round(entry, 4),
                'target_price': round(actual, 4),
                'forward_return': fwd,
                'forward_return_pct': round(fwd * 100.0, 5),
                'direction': 1 if fwd > 0 else 0,
                'model': row.get('model', ''),
                'predicted_price': round(pred_price, 4),
                'error_pct': row.get('error_pct', ''),
                'direction_hit': row.get('direction_hit', ''),
                'in_band': row.get('in_band', ''),
                **{k: float(feats[k]) for k in FEATURE_COLUMNS},
            }
            with LIVE_CSV.open('a', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=_FIELDS).writerow(out)
            self.seen.add(key)


def combine_dataset() -> Path:
    """Merge historical 5m replay with live verified rows into data/ml/dataset.csv."""
    import pandas as pd
    from .dataset import DATASET_CSV

    frames = []
    if DATASET_CSV.exists():
        frames.append(pd.read_csv(DATASET_CSV))
    if LIVE_CSV.exists():
        live = pd.read_csv(LIVE_CSV)
        if not live.empty:
            live['as_of_et'] = live['as_of_et'].astype(str)
            live['day_et'] = live['day_et'].astype(str)
            live['cycle_id'] = live['cycle_id'].astype(int)
            live['target_et'] = live['target_et'].astype(str)
            live = live[['ticker', 'day_et', 'cycle_id', 'as_of_et', 'target_et',
                         'close', 'target_price', 'forward_return', 'direction'] + FEATURE_COLUMNS]
            frames.append(live)
    if not frames:
        build_dataset()
    else:
        ds = pd.concat(frames, ignore_index=True)
        ds = ds.drop_duplicates(subset=['ticker', 'as_of_et'], keep='last').sort_values(['day_et', 'ticker', 'as_of_et'])
        ds.to_csv(DATASET_CSV, index=False, encoding='utf-8')
        print(f'[COLLECT90] combined dataset: {len(ds)} rows', flush=True)
    return DATASET_CSV


def retrain(state: dict, force: bool = False) -> None:
    n = len(state['completed'])
    if not force and (n == 0 or n % RETRAIN_EVERY != 0):
        return
    print(f'[COLLECT90] retraining ML model after {n} collected days', flush=True)
    combine_dataset()
    train()
    state['last_retrain'] = utc_now().astimezone(ET).date().isoformat()
    save_state(state)


def run_day(day: date | None = None, rebuild: bool = False) -> dict:
    day = day or utc_now().astimezone(ET).date()
    state = load_state()
    if rebuild:
        state['completed'] = []
    if day.isoformat() in state['completed']:
        print(f'[COLLECT90] {day} already collected', flush=True)
        return state
    recorder = LiveRecorder()
    print(f'[COLLECT90] starting {day.isoformat()} · {len(state["completed"])}/{state["target_days"]} days completed', flush=True)
    SessionRunner(day, load_tickers(), on_settled=recorder.on_settled, predict_features=True).run()
    state['completed'] = sorted(set(state['completed']) | {day.isoformat()})
    save_state(state)
    retrain(state)
    print(f'[COLLECT90] done {day} · {len(state["completed"])}/{state["target_days"]} days', flush=True)
    return state


def next_trading_day(from_day: date) -> date:
    d = from_day + timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def run_continuous(target_days: int = TARGET_DAYS) -> None:
    state = load_state()
    state['target_days'] = target_days
    save_state(state)
    while len(state['completed']) < target_days:
        now_et = utc_now().astimezone(ET)
        day = now_et.date()
        if is_trading_day(day) and day.isoformat() not in state['completed'] and now_et.hour < 15:
            pass
        else:
            day = next_trading_day(day)
        open_et = datetime(day.year, day.month, day.day, 9, 25, tzinfo=ET)
        wait = (open_et - utc_now().astimezone(ET)).total_seconds()
        if wait > 0:
            print(f'[COLLECT90] waiting {wait/60:.0f} min until {day} 9:25 AM ET', flush=True)
            while wait > 0:
                chunk = min(wait, 120)
                time.sleep(chunk)
                wait = (open_et - utc_now().astimezone(ET)).total_seconds()
        state = run_day(day)
    print('[COLLECT90] 90-day collection complete', flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description='90-day 40-min live data collection, verification and weekly ML retraining.')
    p.add_argument('--run-day', action='store_true', help='Run a single trading-day session (for Task Scheduler)')
    p.add_argument('--date', default=None, help='ET date YYYY-MM-DD for --run-day')
    p.add_argument('--rebuild', action='store_true', help='Reset collected-day state')
    p.add_argument('--days', type=int, default=TARGET_DAYS, help='Target trading days')
    p.add_argument('--retrain-now', action='store_true', help='Combine datasets and retrain immediately')
    args = p.parse_args()
    if args.retrain_now:
        state = load_state()
        retrain(state, force=True)
    elif args.run_day:
        run_day(date.fromisoformat(args.date) if args.date else None, rebuild=args.rebuild)
    else:
        run_continuous(args.days)


if __name__ == '__main__':
    main()
