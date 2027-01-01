"""One-command ML pipeline: fetch history -> dataset (+ live verified rows) -> train -> verify."""
from __future__ import annotations

import argparse

from .collect90 import combine_dataset
from .dataset import build_dataset
from .history import MAX_5M_DAYS, build_history
from .ml import train


def main() -> None:
    p = argparse.ArgumentParser(description='Build 40-min dataset and train/verify the ML model.')
    p.add_argument('--days', type=int, default=MAX_5M_DAYS, help='Calendar days of 5m bootstrap history (Yahoo cap ~29)')
    p.add_argument('--refresh', action='store_true', help='Refetch cached 5m history')
    p.add_argument('--tickers', nargs='*', default=None)
    p.add_argument('--no-fetch', action='store_true', help='Skip history fetch; rebuild from existing CSVs')
    args = p.parse_args()
    if not args.no_fetch:
        build_history(args.days, args.tickers, args.refresh)
        build_dataset()
    combine_dataset()
    train()


if __name__ == '__main__':
    main()
