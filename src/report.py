"""Generate a standalone HTML report from settled accuracy-check rows."""
from __future__ import annotations

import html
from pathlib import Path

from .store import read_rows


def write_report(csv_path: Path, summary: dict) -> Path:
    rows = [r for r in read_rows(csv_path) if r.get('actual_price')]
    ov = summary.get('overall', {})
    cards = [
        ('Settled predictions', str(summary.get('total_settled', 0))),
        ('Mean abs error', f"{ov.get('mae_pct', 0):.3f}%"),
        ('RMSE', f"{ov.get('rmse_pct', 0):.3f}%"),
        ('Bias', f"{ov.get('bias_pct', 0):+.3f}%"),
        ('Direction hit', f"{ov.get('direction_accuracy_pct', 0):.1f}%"),
        ('Band capture', f"{ov.get('band_capture_pct', 0):.1f}%"),
    ]
    card_html = ''.join(
        f'<div class="rounded-2xl bg-white border border-slate-200 p-4 shadow-sm"><div class="text-[11px] uppercase tracking-wider text-slate-500">{html.escape(label)}</div><div class="mt-1 text-2xl font-bold text-slate-900">{html.escape(val)}</div></div>'
        for label, val in cards
    )
    per_ticker = ''.join(
        f'<tr class="border-b border-slate-100"><td class="py-2 font-bold font-mono">{html.escape(t)}</td>'
        f'<td class="py-2">{s.get("samples",0)}</td><td class="py-2 font-mono">{s.get("mae_pct",0):.3f}%</td>'
        f'<td class="py-2 font-mono">{s.get("rmse_pct",0):.3f}%</td>'
        f'<td class="py-2 font-mono">{s.get("bias_pct",0):+.3f}%</td>'
        f'<td class="py-2 font-mono">{s.get("direction_accuracy_pct",0):.1f}%</td></tr>'
        for t, s in summary.get('per_ticker', {}).items()
    )
    detail = ''.join(
        f'<tr class="border-b border-slate-100 text-xs"><td class="py-1.5 font-mono">#{html.escape(r.get("cycle_id",""))}</td>'
        f'<td class="py-1.5 font-bold font-mono">{html.escape(r.get("ticker",""))}</td>'
        f'<td class="py-1.5 font-mono">{html.escape(r.get("predicted_at_et",""))[5:16]}</td>'
        f'<td class="py-1.5 font-mono">${float(r["live_price"]):.2f}</td>'
        f'<td class="py-1.5 font-mono">${float(r["predicted_price"]):.2f}</td>'
        f'<td class="py-1.5 font-mono">${float(r["actual_price"]):.2f}</td>'
        f'<td class="py-1.5 font-mono {"text-rose-600" if float(r["error_pct"])<0 else "text-emerald-600"}">{float(r["error_pct"]):+.3f}%</td>'
        f'<td class="py-1.5">{"✓" if str(r.get("direction_hit")).lower()=="true" else "✗"}</td></tr>'
        for r in rows
    )
    doc = f'''<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>lyser acuracy check — {html.escape(summary.get("day_et",""))}</title>
<script src="../web/tailwind.local.js"></script>
<style>body{{font-family:Inter,system-ui,sans-serif}}</style></head>
<body class="bg-slate-50 text-slate-900 p-6"><div class="max-w-6xl mx-auto space-y-6">
<header class="rounded-2xl bg-white border border-slate-200 p-6 shadow-sm">
<div class="inline-flex px-2.5 py-1 rounded-full text-xs font-semibold bg-indigo-50 text-indigo-700 border border-indigo-200">lyser acuracy check</div>
<h1 class="text-2xl font-bold mt-2">40-Minute Price Forecast Accuracy — {html.escape(summary.get("day_et",""))}</h1>
<p class="text-xs text-slate-500 mt-1">US regular session 9:30 AM–4:00 PM ET • 10 stocks • predict +40 min, then compare with actual price. Model analytics, not financial advice.</p>
</header>
<div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">{card_html}</div>
<section class="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm"><h2 class="text-base font-bold mb-3">Per-stock accuracy</h2>
<div class="overflow-x-auto"><table class="w-full text-sm text-left"><thead class="text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200"><tr><th class="py-2">Ticker</th><th class="py-2">N</th><th class="py-2">MAE %</th><th class="py-2">RMSE %</th><th class="py-2">Bias %</th><th class="py-2">Direction</th></tr></thead><tbody>{per_ticker}</tbody></table></div></section>
<section class="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm"><h2 class="text-base font-bold mb-3">Settled predictions</h2>
<div class="overflow-x-auto"><table class="w-full text-left"><thead class="text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200"><tr><th class="py-2">Cycle</th><th class="py-2">Ticker</th><th class="py-2">Predicted at</th><th class="py-2">Live</th><th class="py-2">Predicted</th><th class="py-2">Actual</th><th class="py-2">Error</th><th class="py-2">Dir</th></tr></thead><tbody>{detail}</tbody></table></div></section>
</div></body></html>'''
    out = csv_path.parent / f'report_{csv_path.stem}.html'
    out.write_text(doc, encoding='utf-8')
    return out
