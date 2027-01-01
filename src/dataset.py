"""Build the labeled 40-minute ML dataset from cached 5-minute bars.

No future leakage: features at 9:30 + 40k minutes use only bars up to that time;
the label is the actual return 8 bars (40 minutes) later, within the same session.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BAR_MINUTES, CYCLE_MINUTES, ET, LEAD_MINUTES, SESSION_END, SESSION_START
from .history import BARS_CSV, ML_DIR, build_history
from .metrics import METRIC_COLUMNS, compute_metrics

DATASET_CSV = ML_DIR / 'dataset.csv'
BARS_AHEAD = int(LEAD_MINUTES / BAR_MINUTES)  # 8 bars = 40 minutes
CYCLE_BARS = int(CYCLE_MINUTES / BAR_MINUTES)  # 8 bars

EXTRA_FEATURES = [
    'time_sin', 'time_cos', 'ret_1bar', 'ret_5bar',
    'vol_20', 'vol_ratio', 'range_pct',
]
FEATURE_COLUMNS = METRIC_COLUMNS + EXTRA_FEATURES


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 10 lyser metrics plus safe intraday features (trailing only)."""
    out = compute_metrics(df)
    close = df['Close']
    ret = close.pct_change()
    mins = df.index.hour * 60 + df.index.minute
    start_min = SESSION_START[0] * 60 + SESSION_START[1]
    end_min = SESSION_END[0] * 60 + SESSION_END[1]
    tod = (mins - start_min) / max(1, end_min - start_min)
    out['time_sin'] = np.sin(2 * np.pi * tod)
    out['time_cos'] = np.cos(2 * np.pi * tod)
    out['ret_1bar'] = ret
    out['ret_5bar'] = close.pct_change(5)
    out['vol_20'] = ret.rolling(20).std()
    out['vol_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean().replace(0, np.nan)
    out['range_pct'] = (df['High'] - df['Low']) / close.replace(0, np.nan)
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out[FEATURE_COLUMNS]


def build_dataset(bars_path: Path = BARS_CSV, out_path: Path = DATASET_CSV) -> pd.DataFrame:
    if not bars_path.exists():
        build_history()
    bars = pd.read_csv(bars_path, parse_dates=['Date'])
    bars = bars.sort_values(['ticker', 'Date'])
    rows = []
    horizon = pd.Timedelta(minutes=LEAD_MINUTES)
    for ticker, g in bars.groupby('ticker', sort=True):
        g = g.set_index('Date').sort_index()
        # Compute metrics on the continuous series so 60-bar rolling windows warm up
        # exactly as they do in live inference (which fetches 5 days of 5m bars).
        feats = compute_features(g)
        close = g['Close']
        dates = g.index.date
        day_positions: dict = defaultdict(list)
        for pos, d in enumerate(dates):
            day_positions[d].append(pos)
        for day, positions in day_positions.items():
            if len(positions) < BARS_AHEAD + CYCLE_BARS:
                continue
            # Cycle slots: 9:30, 10:10, ... (every 8 bars = 40 minutes)
            for cycle, local_i in enumerate(range(0, len(positions) - BARS_AHEAD, CYCLE_BARS), start=1):
                i = positions[local_i]
                j = positions[local_i + BARS_AHEAD]
                as_of, target = g.index[i], g.index[j]
                if target - as_of != horizon:
                    continue
                f = feats.iloc[i]
                if f.isna().any():
                    continue
                entry = float(close.iloc[i])
                actual = float(close.iloc[j])
                fwd = actual / entry - 1.0
                rows.append({
                    'ticker': ticker,
                    'day_et': str(day),
                    'cycle_id': cycle,
                    'as_of_et': as_of.isoformat(),
                    'target_et': target.isoformat(),
                    'close': round(entry, 4),
                    'target_price': round(actual, 4),
                    'forward_return': fwd,
                    'forward_return_pct': round(fwd * 100.0, 5),
                    'direction': 1 if fwd > 0 else 0,
                    **{k: float(v) for k, v in f.items()},
                })
    ds = pd.DataFrame(rows)
    if ds.empty:
        raise RuntimeError('No dataset rows built from cached bars')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_csv(out_path, index=False, encoding='utf-8')
    n_days = ds['day_et'].nunique()
    print(f'[DATASET] {len(ds)} rows · {ds["ticker"].nunique()} tickers · {n_days} trading days · {len(FEATURE_COLUMNS)} features -> {out_path.name}', flush=True)
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description='Build 40-minute forward-return ML dataset.')
    p.add_argument('--days', type=int, default=132, help='Calendar days to fetch if cache is missing')
    args = p.parse_args()
    build_dataset()


if __name__ == '__main__':
    main()
