"""Keep the accuracy-check runner alive through the US session (restart if killed)."""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from .config import ET, ROOT, RUNS_DIR

PYW = Path(r'C:\Users\Divya Rajaram\AppData\Local\Programs\Python\Python314\pythonw.exe')
SCRIPT = ROOT / 'run_check.py'
PID_FILE = RUNS_DIR / 'runner.pid'
LOG_FILE = RUNS_DIR / 'watchdog_2026-12-28.log'
END_AT = datetime(2026, 12, 29, 2, 35, tzinfo=ET)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _log(msg: str) -> None:
    stamp = datetime.now(ET).isoformat(timespec='seconds')
    line = f'[{stamp}] {msg}\n'
    with LOG_FILE.open('a', encoding='utf-8') as f:
        f.write(line)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def _launch() -> int:
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    cmd = [str(PYW), str(SCRIPT)] if PYW.exists() else [sys.executable, str(SCRIPT)]
    p = subprocess.Popen(cmd, cwd=str(ROOT), creationflags=flags,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    PID_FILE.write_text(str(p.pid), encoding='utf-8')
    _log(f'Relaunched run_check.py -> PID {p.pid}')
    return p.pid


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pid = int(PID_FILE.read_text(encoding='utf-8').strip()) if PID_FILE.exists() else 0
    _log(f'Watchdog started; watching PID {pid}; ends {END_AT.isoformat()}')
    last_beat = 0.0
    while datetime.now(ET) < END_AT:
        if not _alive(pid):
            _log(f'PID {pid} is gone -> restarting')
            pid = _launch()
        now = time.monotonic()
        if now - last_beat >= 600:
            _log(f'Heartbeat: runner PID {pid} alive')
            last_beat = now
        time.sleep(30)
    _log('Session window over; watchdog exiting.')


if __name__ == '__main__':
    main()
