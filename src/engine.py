"""40-minute forward price prediction for one ticker using lyser's 10-metric engine."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .config import LEAD_MINUTES, Horizon, horizon_to_bars, utc_now
from .data import fetch_intraday, fetch_live_price
from .metrics import METRIC_COLUMNS, compute_metrics
from .model import predict_for_stock

HORIZON = Horizon(raw=f'{LEAD_MINUTES}m', minutes=LEAD_MINUTES)


def predict_one(ticker: str, confidence: float = 0.8) -> dict[str, Any]:
    t = ticker.strip().upper()
    live_price, live_ts = fetch_live_price(t)
    df = fetch_intraday(t)
    metrics = compute_metrics(df)
    pred = predict_for_stock(t, df, metrics, HORIZON, confidence=confidence)
    latest = metrics[METRIC_COLUMNS].iloc[-1]
    # Use the live quote price as the reference entry price for this cycle.
    pred_price = live_price * (1.0 + pred.predicted_return)
    band_scale = live_price / max(1e-9, pred.last_price)
    return {
        'ticker': t,
        'predicted_at_utc': utc_now().isoformat(),
        'live_price': round(live_price, 4),
        'live_price_time_utc': live_ts.isoformat(),
        'bar_last_price': round(pred.last_price, 4),
        'predicted_price': round(pred_price, 4),
        'predicted_return_pct': round(pred.predicted_return * 100.0, 5),
        'lower_price': round(pred.lower_price * band_scale, 4),
        'upper_price': round(pred.upper_price * band_scale, 4),
        'confidence': confidence,
        'bars_ahead': horizon_to_bars(HORIZON),
        'n_train': pred.n_train,
        'as_of': pred.as_of,
        'top_driver': pred.drivers[0]['metric'] if pred.drivers else None,
    }


def predict_many(tickers: list[str], workers: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(predict_one, t): t for t in tickers}
        for fut, t in futures.items():
            try:
                out.append(fut.result())
            except Exception as e:
                out.append({'ticker': t, 'error': str(e), 'predicted_at_utc': utc_now().isoformat()})
    return out
