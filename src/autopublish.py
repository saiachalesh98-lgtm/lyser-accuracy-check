"""Periodically push the day's results CSV/summary/report to GitHub during the session."""
from __future__ import annotations

import time
from datetime import datetime

from .config import ET, RUNS_DIR
from .publish import publish
from .watchdog import END_AT, _log as _wd_log


def main() -> None:
    day = '2026-12-28'
    interval = 600  # 10 minutes
    while datetime.now(ET) < END_AT:
        try:
            publish(day)
        except Exception as e:
            _wd_log(f'[AUTOPUBLISH] error: {str(e)[:150]}')
        time.sleep(interval)
    try:
        publish(day)
    except Exception as e:
        _wd_log(f'[AUTOPUBLISH] final error: {str(e)[:150]}')
    _wd_log('[AUTOPUBLISH] session over, exiting.')


if __name__ == '__main__':
    main()
