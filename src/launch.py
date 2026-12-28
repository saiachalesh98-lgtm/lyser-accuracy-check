"""Detached launcher: starts the watchdog (which starts/guards the runner)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import ROOT, RUNS_DIR
from .watchdog import END_AT, LOG_FILE, PID_FILE, PYW, _alive

WATCHDOG_PID_FILE = RUNS_DIR / 'watchdog.pid'


def _pid_from_file(path: Path) -> int:
    try:
        return int(path.read_text(encoding='utf-8').strip())
    except Exception:
        return 0


def _watchdog_alive() -> bool:
    pid = _pid_from_file(WATCHDOG_PID_FILE)
    if _alive(pid):
        return True
    # Also detect a watchdog launched outside this helper.
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             "(Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe'\" | "
             "Where-Object { $_.CommandLine -like '*src.watchdog*' } | "
             "Select-Object -First 1 -ExpandProperty ProcessId)"],
            text=True, timeout=15).strip()
        return out.isdigit()
    except Exception:
        return False


def main() -> None:
    from datetime import datetime
    from .config import ET
    if datetime.now(ET) >= END_AT:
        print('Session window already ended.')
        return
    if _watchdog_alive():
        print(f'Watchdog already alive (PID {_pid_from_file(WATCHDOG_PID_FILE)}); runner PID {_pid_from_file(PID_FILE)}.')
        return
    exe = str(PYW) if PYW.exists() else None
    cmd = [exe, '-m', 'src.watchdog'] if exe else [None, '-m', 'src.watchdog']
    if exe is None:
        import sys
        cmd[0] = sys.executable
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen(cmd, cwd=str(ROOT), creationflags=flags,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    WATCHDOG_PID_FILE.write_text(str(p.pid), encoding='utf-8')
    print(f'Watchdog launched (PID {p.pid}); log -> {LOG_FILE}')


if __name__ == '__main__':
    main()
