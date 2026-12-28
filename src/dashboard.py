"""Live bar-graph frontend for the accuracy-check validation data."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import ET, ROOT, RUNS_DIR
from .store import read_rows
from .summary import summarize

COLOR = {
    'bg': '#f2f2e8',
    'surface': '#fdfcf6',
    'stone': '#c5c5bc',
    'line': '#d8d2c4',
    'crimson': '#c21924',
    'oxblood': '#371614',
    'gold': '#d4a03e',
    'terracotta': '#c66d3c',
    'sienna': '#a2692b',
    'brown': '#67513e',
    'sand': '#d8d2c4',
}

PALETTE = [COLOR['crimson'], COLOR['gold'], COLOR['terracotta'], COLOR['sienna'], COLOR['brown'], COLOR['stone']]


def build_data(day_et: str) -> dict:
    csv_path = RUNS_DIR / f'{day_et}_et.csv'
    rows = [r for r in read_rows(csv_path) if r.get('actual_price')]
    summary = summarize(csv_path)
    pending_path = RUNS_DIR / f'pending_{day_et}_et.json'
    pending = []
    if pending_path.exists():
        try:
            pending = json.loads(pending_path.read_text(encoding='utf-8'))
        except Exception:
            pending = []

    by_cycle: dict[str, list[dict]] = defaultdict(list)
    by_ticker_latest: dict[str, dict] = {}
    for r in rows:
        by_cycle[r['cycle_id']].append(r)
        by_ticker_latest[r['ticker']] = r

    cycles = []
    for cid in sorted(by_cycle, key=lambda x: int(x) if str(x).isdigit() else 0):
        items = by_cycle[cid]
        errs = [abs(float(r['abs_error_pct'])) for r in items if r.get('abs_error_pct') not in ('', None)]
        cycles.append({
            'cycle': int(cid),
            'time_et': items[0].get('predicted_at_et', '')[5:16],
            'mae_pct': round(sum(errs) / max(1, len(errs)), 3),
            'n': len(items),
        })

    latest_rows = list(by_ticker_latest.values())
    return {
        'day_et': day_et,
        'summary': summary,
        'cycles': cycles,
        'pending_count': len(pending),
        'latest': [
            {
                'ticker': r['ticker'],
                'live': float(r['live_price']),
                'predicted': float(r['predicted_price']),
                'actual': float(r['actual_price']),
                'error_pct': float(r['error_pct']),
                'abs_error_pct': float(r['abs_error_pct']),
                'direction_hit': str(r.get('direction_hit')).lower() == 'true',
                'in_band': str(r.get('in_band')).lower() == 'true',
                'time_et': r.get('predicted_at_et', '')[5:16],
            }
            for r in latest_rows
        ],
        'rows': [
            {
                'cycle': int(r['cycle_id']) if str(r['cycle_id']).isdigit() else 0,
                'ticker': r['ticker'],
                'time_et': r.get('predicted_at_et', '')[5:16],
                'live': float(r['live_price']),
                'predicted': float(r['predicted_price']),
                'actual': float(r['actual_price']),
                'error_pct': float(r['error_pct']),
                'abs_error_pct': float(r['abs_error_pct']),
                'direction_hit': str(r.get('direction_hit')).lower() == 'true',
                'in_band': str(r.get('in_band')).lower() == 'true',
            }
            for r in rows
        ],
    }


def render_html(data: dict) -> str:
    payload = json.dumps(data, separators=(',', ':'))
    c = COLOR
    return '''<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>lyser acuracy check — Data Validation</title>
<style>
:root{--bg:__C_BG__;--surface:__C_SURFACE__;--stone:__C_STONE__;--line:__C_LINE__;--crimson:__C_CRIMSON__;--oxblood:__C_OXBLOOD__;--gold:__C_GOLD__;--terracotta:__C_TERRACOTTA__;--sienna:__C_SIENNA__;--brown:__C_BROWN__;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--oxblood);font-family:Inter,'Segoe UI',system-ui,sans-serif;padding:28px}
.wrap{max-width:1220px;margin:0 auto}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:16px;border-bottom:2px solid var(--oxblood);padding-bottom:18px;margin-bottom:24px}
.badge{display:inline-block;background:var(--crimson);color:#fff;font-size:11px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;padding:5px 10px;border-radius:3px}
h1{font-size:28px;margin:10px 0 4px;letter-spacing:-.02em}
.sub{font-size:13px;color:var(--brown)}
.live{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:600;color:var(--brown)}
.dot{width:9px;height:9px;border-radius:50%;background:var(--crimson);box-shadow:0 0 0 4px rgba(194,25,36,.16);animation:pulse 1.6s infinite}
@keyframes pulse{50%{opacity:.4}}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:14px;margin-bottom:22px}
.kpi{background:var(--surface);border:1px solid var(--line);border-top:3px solid var(--crimson);padding:16px 18px}
.kpi:nth-child(2){border-top-color:var(--gold)}.kpi:nth-child(3){border-top-color:var(--terracotta)}
.kpi:nth-child(4){border-top-color:var(--sienna)}.kpi:nth-child(5){border-top-color:var(--brown)}
.kpi:nth-child(6){border-top-color:var(--stone)}
.kpi .label{font-size:11px;text-transform:uppercase;letter-spacing:.11em;color:var(--brown);font-weight:600}
.kpi .val{font-size:28px;font-weight:800;margin-top:6px;font-variant-numeric:tabular-nums}
.kpi .hint{font-size:11px;color:var(--brown);margin-top:3px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--line);padding:18px 20px}
.card h2{font-size:14px;margin:0 0 3px;text-transform:uppercase;letter-spacing:.1em}
.card .cap{font-size:11px;color:var(--brown);margin-bottom:16px}
.bars{display:flex;flex-direction:column;gap:9px}
.bar-row{display:grid;grid-template-columns:62px 1fr 62px;align-items:center;gap:10px;font-size:12px}
.bar-row .name{font-weight:700;letter-spacing:.03em}
.track{height:16px;background:var(--bg);border:1px solid var(--line);position:relative;overflow:hidden}
.fill{height:100%;transition:width .4s ease}
.bar-row .num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;color:var(--brown)}
.vbars{display:flex;align-items:flex-end;gap:10px;height:190px;padding-top:10px;border-bottom:2px solid var(--oxblood)}
.vcol{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%;gap:5px}
.vstack{width:100%;display:flex;align-items:flex-end;justify-content:center;gap:3px;flex:1;min-height:0}
.vbar{width:44%;min-width:10px;transition:height .4s ease}
.vbar.pred{background:var(--gold)}.vbar.act{background:var(--crimson)}
.vbar.single{width:62%;background:var(--terracotta)}
.vcol .lab{font-size:10px;color:var(--brown);white-space:nowrap;font-weight:600}
.vcol .top{font-size:10px;font-weight:700;font-variant-numeric:tabular-nums}
.baseline{position:relative;height:0;border-top:1px dashed var(--brown);opacity:.5;margin-top:-95px;margin-bottom:95px}
.legend{display:flex;gap:16px;font-size:11px;color:var(--brown);margin-top:10px}
.sw{display:inline-block;width:10px;height:10px;margin-right:5px;vertical-align:-1px}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th{text-align:left;font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:var(--brown);border-bottom:2px solid var(--oxblood);padding:8px 6px}
td{padding:7px 6px;border-bottom:1px solid var(--line)}
tr:hover td{background:var(--bg)}
.neg{color:var(--crimson);font-weight:700}.pos{color:var(--sienna);font-weight:700}
.scroll{max-height:340px;overflow:auto}
footer{font-size:11px;color:var(--brown);margin-top:20px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
button{background:var(--oxblood);color:#fff;border:none;padding:7px 12px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;cursor:pointer}
</style></head>
<body><div class="wrap">
<header><div><span class="badge">lyser acuracy check</span><h1>Data Validation — 40-Minute Price Forecast</h1>
<div class="sub" id="sub">Loading…</div></div>
<div class="live"><span class="dot"></span><span id="status">Live</span><button onclick="load()">Refresh</button></div></header>
<div class="kpis" id="kpis"></div>
<div class="grid">
  <div class="card"><h2>Mean Absolute Error by Stock</h2><div class="cap">Average |predicted − actual| %, lower is better</div><div class="bars" id="mae"></div></div>
  <div class="card"><h2>Direction Accuracy by Stock</h2><div class="cap">Did the model call the up/down move correctly? (50% = coin flip)</div><div class="bars" id="dir"></div></div>
</div>
<div class="grid">
  <div class="card"><h2>Error by 40-Minute Cycle</h2><div class="cap">Mean absolute error % across all 10 stocks per cycle</div><div id="cyc"></div></div>
  <div class="card"><h2>Predicted vs Actual — Latest Cycle</h2><div class="cap">Last settled price check per stock (USD)</div><div id="pv"></div><div class="legend"><span><i class="sw" style="background:var(--gold)"></i>Predicted</span><span><i class="sw" style="background:var(--crimson)"></i>Actual</span></div></div>
</div>
<div class="card"><h2>Settled Predictions</h2><div class="cap">Every 40-minute forecast checked against the actual traded price</div>
<div class="scroll"><table><thead><tr><th>Cycle</th><th>ET</th><th>Ticker</th><th>Live</th><th>Predicted</th><th>Actual</th><th>Error %</th><th>Dir</th><th>Band</th></tr></thead><tbody id="rows"></tbody></table></div></div>
<footer><span id="foot"></span><span>Model analytics, not financial advice.</span></footer>
</div>
<script>
const C = __C_JSON__, P = __P_JSON__;
let DATA = __D_JSON__;
const esc = s => String(s).replace(/[&<>]/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[m]));
const fmt = (v,n=2) => Number(v).toFixed(n);
function kpis(){
  const o = DATA.summary.overall || {};
  const items = [
    ['Settled predictions', DATA.summary.total_settled || 0, DATA.pending_count + ' in flight'],
    ['Mean abs error', fmt(o.mae_pct || 0,3) + '%', 'lower is better'],
    ['RMSE', fmt(o.rmse_pct || 0,3) + '%', 'root mean squared error'],
    ['Bias', (o.bias_pct || 0) > 0 ? '+' + fmt(o.bias_pct,3) + '%' : fmt(o.bias_pct || 0,3) + '%', 'pred vs actual drift'],
    ['Direction hit', fmt(o.direction_accuracy_pct || 0,1) + '%', '50% = random'],
    ['Band capture', fmt(o.band_capture_pct || 0,1) + '%', '80% confidence band'],
  ];
  document.getElementById('kpis').innerHTML = items.map(([l,v,h]) => `<div class="kpi"><div class="label">${esc(l)}</div><div class="val">${esc(v)}</div><div class="hint">${esc(h)}</div></div>`).join('');
}
function hbar(el, items, maxVal, colorFn, suffix, baseline){
  document.getElementById(el).innerHTML = items.map((it,i) => {
    const w = Math.max(1, Math.min(100, (it.v / Math.max(0.001,maxVal)) * 100));
    const col = colorFn(it, i);
    let extra = '';
    if(baseline !== undefined){
      const bx = (baseline / Math.max(0.001,maxVal)) * 100;
      extra = `<div style="position:absolute;left:${bx}%;top:0;bottom:0;border-left:1px dashed var(--brown);opacity:.55"></div>`;
    }
    return `<div class="bar-row"><div class="name">${esc(it.k)}</div><div class="track">${extra}<div class="fill" style="width:${w}%;background:${col}"></div></div><div class="num">${fmt(it.v,2)}${suffix}</div></div>`;
  }).join('');
}
function drawBars(){
  const pt = DATA.summary.per_ticker || {};
  const mae = Object.entries(pt).map(([k,s]) => ({k, v:s.mae_pct || 0})).sort((a,b)=>b.v-a.v);
  const mMax = Math.max(0.5, ...mae.map(x=>x.v)) * 1.12;
  hbar('mae', mae, mMax, (it,i) => P[Math.min(P.length-1, Math.floor((it.v/mMax)*P.length))], '%');
  const dir = Object.entries(pt).map(([k,s]) => ({k, v:s.direction_accuracy_pct || 0})).sort((a,b)=>b.v-a.v);
  hbar('dir', dir, 100, it => it.v >= 50 ? C['sienna'] : C['crimson'], '%', 50);

  const cyc = DATA.cycles || [];
  const cMax = Math.max(0.5, ...cyc.map(x=>x.mae_pct)) * 1.18;
  document.getElementById('cyc').innerHTML = `<div class="vbars">` + cyc.map(x => {
    const h = Math.max(2, (x.mae_pct / cMax) * 100);
    return `<div class="vcol"><div class="top">${fmt(x.mae_pct,2)}%</div><div class="vstack"><div class="vbar single" style="height:${h}%;background:${x.mae_pct > 1.2 ? C['crimson'] : C['terracotta']}"></div></div><div class="lab">C${x.cycle}</div></div>`;
  }).join('') + `</div><div class="legend"><span>Cycle = 40-min prediction batch · time ET: ${cyc.map(x=>'C'+x.cycle+' '+x.time_et).slice(-3).join(', ')}</span></div>`;

  const latest = DATA.latest || [];
  document.getElementById('pv').innerHTML = `<div class="vbars">` + latest.map(x => {
    const base = Math.min(x.predicted, x.actual) * 0.97;
    const top = Math.max(x.predicted, x.actual) * 1.03;
    const span = Math.max(0.0001, top - base);
    const ph = Math.max(6, ((x.predicted-base)/span)*100);
    const ah = Math.max(6, ((x.actual-base)/span)*100);
    return `<div class="vcol"><div class="top">${x.error_pct>=0?'+':''}${fmt(x.error_pct,2)}%</div><div class="vstack"><div class="vbar pred" style="height:${ph}%" title="Predicted $${fmt(x.predicted)}"></div><div class="vbar act" style="height:${ah}%" title="Actual $${fmt(x.actual)}"></div></div><div class="lab">${esc(x.ticker)}</div></div>`;
  }).join('') + `</div>`;
}
function drawRows(){
  document.getElementById('rows').innerHTML = (DATA.rows || []).slice().reverse().map(r =>
    `<tr><td>C${r.cycle}</td><td>${esc(r.time_et)}</td><td><b>${esc(r.ticker)}</b></td><td>$${fmt(r.live)}</td>`+
    `<td>$${fmt(r.predicted)}</td><td>$${fmt(r.actual)}</td>`+
    `<td class="${r.error_pct<0?'neg':'pos'}">${r.error_pct>=0?'+':''}${fmt(r.error_pct,3)}%</td>`+
    `<td>${r.direction_hit?'✓':'✗'}</td><td>${r.in_band?'✓':'✗'}</td></tr>`).join('');
}
function render(d){
  DATA = d;
  document.getElementById('sub').textContent = `${d.day_et} (ET) · US regular session 9:30 AM–4:00 PM · ${d.cycles.length} cycles collected · ${d.summary.total_settled} settled · ${d.pending_count} in flight`;
  document.getElementById('foot').textContent = `Last updated ${new Date().toLocaleTimeString()} · auto-refresh 30s · data/runs/${d.day_et}_et.csv`;
  kpis(); drawBars(); drawRows();
}
async function load(){
  try{
    const r = await fetch('/api/data', {cache:'no-store'});
    if(r.ok){ render(await r.json()); return; }
  }catch(e){}
  render(DATA);
}
render(DATA);
setInterval(load, 30000);
</script></body></html>'''.replace('__C_JSON__', json.dumps(c)).replace('__P_JSON__', json.dumps(PALETTE)).replace('__D_JSON__', payload).replace('__C_BG__', c['bg']).replace('__C_SURFACE__', c['surface']).replace('__C_STONE__', c['stone']).replace('__C_LINE__', c['line']).replace('__C_CRIMSON__', c['crimson']).replace('__C_OXBLOOD__', c['oxblood']).replace('__C_GOLD__', c['gold']).replace('__C_TERRACOTTA__', c['terracotta']).replace('__C_SIENNA__', c['sienna']).replace('__C_BROWN__', c['brown']).replace('__C_SAND__', c['sand'])

def main() -> None:
    p = argparse.ArgumentParser(description='Bar-graph frontend for accuracy-check validation data.')
    p.add_argument('--date', default='2026-12-28')
    p.add_argument('--serve', action='store_true', help='Serve live on 127.0.0.1:8010 with auto-refresh')
    p.add_argument('--port', type=int, default=8010)
    args = p.parse_args()
    out = ROOT / 'web' / 'dashboard.html'
    out.parent.mkdir(parents=True, exist_ok=True)

    if not args.serve:
        out.write_text(render_html(build_data(args.date)), encoding='utf-8')
        print('Wrote web/dashboard.html')
        return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith('/api/data'):
                body = json.dumps(build_data(args.date)).encode('utf-8')
                ctype = 'application/json'
            else:
                body = render_html(build_data(args.date)).encode('utf-8')
                ctype = 'text/html; charset=utf-8'
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    out.write_text(render_html(build_data(args.date)), encoding='utf-8')
    print(f'Serving at http://127.0.0.1:{args.port}  (static copy: web/dashboard.html)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
