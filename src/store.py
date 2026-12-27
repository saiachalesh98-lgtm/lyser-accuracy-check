"""Append-only CSV / JSONL storage for accuracy-check runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import RUNS_DIR

FIELDS = [
    'cycle_id', 'ticker', 'predicted_at_utc', 'predicted_at_et',
    'live_price', 'predicted_price', 'predicted_return_pct',
    'lower_price', 'upper_price', 'confidence', 'bars_ahead', 'n_train', 'top_driver',
    'target_time_utc', 'target_time_et',
    'actual_price', 'actual_time_utc', 'error_abs', 'error_pct', 'abs_error_pct',
    'direction_hit', 'in_band', 'status',
]


def run_paths(day_et: str) -> tuple[Path, Path, Path]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f'{day_et}_et'
    return RUNS_DIR / f'{stem}.csv', RUNS_DIR / f'{stem}.jsonl', RUNS_DIR / f'pending_{stem}.json'


def ensure_csv(csv_path: Path) -> None:
    if not csv_path.exists():
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()


def append_row(csv_path: Path, jsonl_path: Path, row: dict[str, Any]) -> None:
    ensure_csv(csv_path)
    clean = {k: row.get(k, '') for k in FIELDS}
    with csv_path.open('a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(clean)
    with jsonl_path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_rows(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    with csv_path.open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))
