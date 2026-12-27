"""Summarize accuracy results overall and per stock."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from .store import read_rows


def summarize(csv_path: Path) -> dict:
    rows = [r for r in read_rows(csv_path) if r.get('actual_price')]
    by_ticker: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ticker[r['ticker']].append(r)

    def stats(items: list[dict]) -> dict:
        if not items:
            return {'samples': 0}
        errors = [float(r['error_pct']) for r in items if r.get('error_pct') not in ('', None)]
        abs_err = [abs(e) for e in errors]
        hits = [r['direction_hit'] for r in items if r.get('direction_hit') not in ('', None)]
        in_band = [r['in_band'] for r in items if r.get('in_band') not in ('', None)]
        n = max(1, len(errors))
        return {
            'samples': len(items),
            'mae_pct': round(sum(abs_err) / n, 4),
            'rmse_pct': round(math.sqrt(sum(e * e for e in errors) / n), 4),
            'bias_pct': round(sum(errors) / n, 4),
            'mean_abs_dollar': round(
                sum(abs(float(r['error_abs'])) for r in items if r.get('error_abs') not in ('', None)) / len(items), 4
            ),
            'direction_accuracy_pct': round(100.0 * sum(1 for h in hits if str(h).lower() == 'true') / max(1, len(hits)), 1),
            'band_capture_pct': round(100.0 * sum(1 for h in in_band if str(h).lower() == 'true') / max(1, len(in_band)), 1),
        }

    return {
        'total_settled': len(rows),
        'overall': stats(rows),
        'per_ticker': {t: stats(items) for t, items in sorted(by_ticker.items())},
    }


def write_summary(csv_path: Path, summary: dict) -> Path:
    out = csv_path.parent / f'summary_{csv_path.stem}.json'
    out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return out
