"""Print/check the live status of the accuracy-check run."""
from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

from .config import ET, ROOT, RUNS_DIR, utc_now
from .store import read_rows


def _ps() -> str:
    cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe' OR Name='python.exe'\" | "
        "Where-Object { $_.CommandLine -like '*lyser-accuracy-check*' -or $_.CommandLine -like '*src.watchdog*' } | "
        "Select-Object ProcessId, Name, CreationDate, CommandLine | Format-List | Out-String"
    )
    try:
        return subprocess.check_output(['powershell', '-NoProfile', '-Command', cmd], text=True, timeout=15).strip()
    except Exception as e:
        return f'process query failed: {e}'


def _task() -> str:
    cmd = (
        "Get-ScheduledTask -TaskName 'lyser acuracy check - 2026-12-28' -ErrorAction SilentlyContinue | "
        "Select-Object State; Get-ScheduledTaskInfo -TaskName 'lyser acuracy check - 2026-12-28' -ErrorAction SilentlyContinue | "
        "Select-Object LastRunTime, LastTaskResult | Format-List | Out-String"
    )
    try:
        return subprocess.check_output(['powershell', '-NoProfile', '-Command', cmd], text=True, timeout=15).strip()
    except Exception as e:
        return f'task query failed: {e}'


def main() -> None:
    print(f'Now: {utc_now().astimezone(ET).isoformat()} (ET) / {datetime.now().astimezone().isoformat()} (local)')
    print('\nScheduled task:\n' + _task())
    print('Python processes:\n' + _ps())
    log = RUNS_DIR / 'session_2026-12-28.log'
    print(f'Session log ({log.name}):')
    if log.exists():
        print('\n'.join(log.read_text(encoding='utf-8').splitlines()[-12:]))
    else:
        print('  (no log yet)')
    csv = RUNS_DIR / '2026-12-28_et.csv'
    rows = read_rows(csv)
    settled = [r for r in rows if r.get('actual_price')]
    print(f'\nCSV: {csv.name} -> {len(rows)} rows ({len(settled)} settled)')
    wd = RUNS_DIR / 'watchdog_2026-12-28.log'
    if wd.exists():
        print('\nWatchdog (last 5):\n' + '\n'.join(wd.read_text(encoding='utf-8').splitlines()[-5:]))


if __name__ == '__main__':
    main()
