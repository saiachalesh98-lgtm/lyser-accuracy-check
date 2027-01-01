"""Run the 40-minute forward price accuracy test across the 9:30-4:00 PM ET session."""
from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from .config import (
    CYCLE_MINUTES, ET, LEAD_MINUTES, RUNS_DIR, SETTLE_GRACE_SECONDS,
    load_tickers, session_bounds, utc_now,
)
from .data import fetch_price_at
from .engine import predict_many
from .store import append_row, run_paths
from .summary import summarize, write_summary


def _fmt_et(dt: datetime) -> str:
    return dt.astimezone(ET).isoformat()


def _settle_one(item: dict[str, Any], force: bool = False) -> dict[str, Any] | None:
    target = datetime.fromisoformat(item['target_time_utc'])
    if not force and utc_now() < target + timedelta(seconds=SETTLE_GRACE_SECONDS):
        return None
    row = dict(item)
    try:
        actual, actual_ts = fetch_price_at(item['ticker'], target)
        pred = float(item['predicted_price'])
        live = float(item['live_price'])
        row.update({
            'actual_price': round(actual, 4),
            'actual_time_utc': actual_ts.isoformat(),
            'error_abs': round(actual - pred, 4),
            'error_pct': round((actual / pred - 1.0) * 100.0, 5),
            'abs_error_pct': round(abs(actual / pred - 1.0) * 100.0, 5),
            'direction_hit': (actual - live) * (pred - live) > 0,
            'in_band': float(item['lower_price']) <= actual <= float(item['upper_price']),
            'status': 'settled',
        })
    except Exception as e:
        row['status'] = f'error: {str(e)[:150]}'
    return row


class SessionRunner:
    def __init__(self, day_et: date, tickers: list[str], confidence: float = 0.8,
                 on_settled: Callable[[dict[str, Any]], None] | None = None,
                 predict_features: bool = False):
        self.day_et = day_et
        self.tickers = tickers
        self.confidence = confidence
        self.on_settled = on_settled
        self.predict_features = predict_features
        self.start, self.end = session_bounds(day_et)
        self.csv_path, self.jsonl_path, self.pending_path = run_paths(day_et.isoformat())
        self.pending: list[dict[str, Any]] = []
        if self.pending_path.exists():
            try:
                self.pending = json.loads(self.pending_path.read_text(encoding='utf-8'))
            except Exception:
                self.pending = []
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def _save_pending(self) -> None:
        self.pending_path.write_text(json.dumps(self.pending, indent=2), encoding='utf-8')

    def _wait(self, seconds: float) -> None:
        """Wait in short chunks so clock jumps / sleep-resume are handled safely."""
        end = time.monotonic() + max(0.0, seconds)
        while not self._stop.is_set():
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            self._stop.wait(min(remaining, 60.0))

    def _settle_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                settled = []
                remaining = []
                for item in self.pending:
                    row = _settle_one(item)
                    if row is not None:
                        settled.append(row)
                    else:
                        remaining.append(item)
                self.pending = remaining
                if settled:
                    self._save_pending()
                    for row in settled:
                        append_row(self.csv_path, self.jsonl_path, row)
                        if self.on_settled:
                            try:
                                self.on_settled(row)
                            except Exception as e:
                                print(f'[SETTLE HOOK] {e}', flush=True)
                        print(f"[SETTLE] {row['ticker']} pred {row['predicted_price']} actual {row.get('actual_price')} err {row.get('error_pct')}%", flush=True)
            self._stop.wait(20)

    def _predict_cycle(self, cycle_id: int, now_et: datetime) -> None:
        target_utc = utc_now() + timedelta(minutes=LEAD_MINUTES)
        target_et = target_utc.astimezone(ET)
        print(f"[CYCLE {cycle_id}] {now_et.strftime('%I:%M %p ET')} -> target {target_et.strftime('%I:%M %p ET')} ({len(self.tickers)} stocks)", flush=True)
        preds = predict_many(self.tickers, include_features=self.predict_features)
        rows = []
        for p in preds:
            row = {
                'cycle_id': cycle_id,
                'ticker': p['ticker'],
                'features': p.get('features', {}),
                'model': p.get('model', ''),
                'predicted_at_utc': p.get('predicted_at_utc', utc_now().isoformat()),
                'predicted_at_et': _fmt_et(utc_now()),
                'live_price': p.get('live_price', ''),
                'predicted_price': p.get('predicted_price', ''),
                'predicted_return_pct': p.get('predicted_return_pct', ''),
                'lower_price': p.get('lower_price', ''),
                'upper_price': p.get('upper_price', ''),
                'confidence': self.confidence,
                'bars_ahead': p.get('bars_ahead', ''),
                'n_train': p.get('n_train', ''),
                'top_driver': p.get('top_driver', ''),
                'target_time_utc': target_utc.isoformat(),
                'target_time_et': target_et.isoformat(),
                'status': 'pending' if p.get('predicted_price') is not None else f"error: {p.get('error','')[:150]}",
            }
            rows.append(row)
        with self._lock:
            self.pending.extend([r for r in rows if r['status'] == 'pending'])
            self._save_pending()
            for r in rows:
                if r['status'] != 'pending':
                    append_row(self.csv_path, self.jsonl_path, r)

    def run(self) -> dict:
        t = threading.Thread(target=self._settle_loop, daemon=True)
        t.start()
        try:
            now_et = utc_now().astimezone(ET)
            if now_et < self.start:
                wait = (self.start - now_et).total_seconds()
                print(f"Waiting {wait/60:.1f} min until {self.start.strftime('%I:%M %p ET')} session open", flush=True)
                self._wait(wait)

            slot = self.start
            cycle_id = 1
            while True:
                now_utc = utc_now()
                now_et = now_utc.astimezone(ET)
                if now_et >= self.end:
                    break
                while slot < now_et - timedelta(minutes=1):
                    slot += timedelta(minutes=CYCLE_MINUTES)
                    cycle_id += 1
                if slot + timedelta(minutes=LEAD_MINUTES) > self.end:
                    break
                self._predict_cycle(cycle_id, slot)
                slot += timedelta(minutes=CYCLE_MINUTES)
                cycle_id += 1
                sleep = (slot - utc_now().astimezone(ET)).total_seconds()
                if sleep > 0:
                    self._wait(min(sleep, (self.end - utc_now().astimezone(ET)).total_seconds()))

            # Wait for the final target + grace, then settle anything still pending.
            if self.pending:
                latest_target = max(datetime.fromisoformat(r['target_time_utc']) for r in self.pending)
                wait = (latest_target + timedelta(seconds=SETTLE_GRACE_SECONDS) - utc_now()).total_seconds()
                if wait > 0:
                    print(f"Waiting {wait/60:.1f} min for final target settlement", flush=True)
                    self._wait(wait)
            with self._lock:
                remaining = list(self.pending)
                self.pending = []
                for item in remaining:
                    row = _settle_one(item, force=True)
                    if row:
                        append_row(self.csv_path, self.jsonl_path, row)
                        if self.on_settled:
                            try:
                                self.on_settled(row)
                            except Exception as e:
                                print(f'[SETTLE HOOK] {e}', flush=True)
                self._save_pending()
        finally:
            self._stop.set()
            t.join(timeout=5)

        summary = summarize(self.csv_path)
        summary['day_et'] = self.day_et.isoformat()
        summary['tickers'] = self.tickers
        summary['csv'] = str(self.csv_path)
        out = write_summary(self.csv_path, summary)
        print(f"Done. Settled {summary['total_settled']} predictions. Summary -> {out}", flush=True)
        try:
            from .report import write_report
            print(f"Report -> {write_report(self.csv_path, summary)}", flush=True)
        except Exception as e:
            print(f"Report generation skipped: {e}", flush=True)
        try:
            from .publish import publish
            publish(self.day_et.isoformat())
        except Exception as e:
            print(f"GitHub publish skipped: {e}", flush=True)
        return summary


def main() -> None:
    p = argparse.ArgumentParser(description='Run the 40-minute accuracy check for the US market session.')
    p.add_argument('--date', default=utc_now().astimezone(ET).date().isoformat(), help='Session date in ET (YYYY-MM-DD)')
    p.add_argument('--confidence', type=float, default=0.8)
    p.add_argument('--tickers', nargs='*', default=None, help='Override tickers')
    args = p.parse_args()
    day = date.fromisoformat(args.date)
    tickers = [t.upper() for t in args.tickers] if args.tickers else load_tickers()
    SessionRunner(day, tickers, confidence=args.confidence).run()


if __name__ == '__main__':
    main()
