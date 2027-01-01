"""Commit and push the day's accuracy-check results to GitHub."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import ROOT


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True, text=True, timeout=180)


def publish(day_et: str) -> bool:
    stem = f'{day_et}_et'
    candidates = [
        f'data/runs/{stem}.csv',
        f'data/runs/{stem}.jsonl',
        f'data/runs/summary_{stem}.json',
        f'data/runs/report_{stem}.html',
    ]
    files = [f for f in candidates if (ROOT / f).exists()]
    ml_candidates = [
        'data/ml/dataset.csv', 'data/ml/verify_90d.csv', 'data/ml/live_90d.csv',
        'data/ml/metrics.json', 'data/ml/summary_verify_90d.json', 'data/ml/summary_90d_ml.json',
        'data/ml/collect90_state.json',
    ]
    files += [f for f in ml_candidates if (ROOT / f).exists()]
    if not files:
        return False
    r = _git('add', '-f', *files)
    if r.returncode:
        print(f'[PUBLISH] git add failed: {r.stderr.strip()}', flush=True)
        return False
    staged = _git('diff', '--cached', '--quiet')
    if staged.returncode == 0:
        print('[PUBLISH] no new results to commit', flush=True)
        return True
    r = _git('commit', '-m', f'Add accuracy-check results for {day_et}')
    if r.returncode:
        print(f'[PUBLISH] git commit failed: {r.stderr.strip()}', flush=True)
        return False
    r = _git('push', 'origin', 'HEAD')
    if r.returncode:
        print(f'[PUBLISH] git push failed: {r.stderr.strip()}', flush=True)
        return False
    print(f'[PUBLISH] pushed {len(files)} result files to GitHub', flush=True)
    return True


if __name__ == '__main__':
    import sys
    from .config import utc_now
    day = sys.argv[1] if len(sys.argv) > 1 else utc_now().astimezone().date().isoformat()
    ok = publish(day)
    raise SystemExit(0 if ok else 1)
