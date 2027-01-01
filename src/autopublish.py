"""Periodically push the current day's accuracy-check + ML artifacts to GitHub."""
from __future__ import annotations

import time

from .config import ET, utc_now
from .publish import publish


def main() -> None:
    interval = 600  # 10 minutes
    while True:
        day = utc_now().astimezone(ET).date().isoformat()
        try:
            publish(day)
        except Exception as e:
            print(f'[AUTOPUBLISH] error: {str(e)[:150]}', flush=True)
        time.sleep(interval)


if __name__ == '__main__':
    main()
