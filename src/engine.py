"""40-minute forward price prediction for one ticker using lyser's 10-metric engine."""
from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

from .config import LEAD_MINUTES, Horizon, horizon_to_bars, utc_now
from .data import fetch_intraday, fetch_live_price
from .dataset import compute_features
from .metrics import METRIC_COLUMNS, compute_metrics
from .ml import METRICS_FILE, MODEL_FILE, predict_live
from .model import predict_for_stock

HORIZON = Horizon(raw=f'{LEAD_MINUTES}m', minutes=LEAD_MINUTES)


@lru_cache(maxsize=1)
def _ml_bundle() -> dict | None:
    if not MODEL_FILE.exists():
        return None
    try:
        with MODEL_FILE.open('rb') as f:
            return pickle.load(f)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _top_feature() -> str | None:
    if not METRICS_FILE.exists():
        return None
    try:
        import json
        imp = json.loads(METRICS_FILE.read_text(encoding='utf-8')).get('feature_importance') or []
        return imp[0]['feature'] if imp else None
    except Exception:
        return None


def predict_one(ticker: str, confidence: float = 0.8, include_features: bool = False) -> dict[str, Any]:
    t = ticker.strip().upper()
    live_price, live_ts = fetch_live_price(t)
    df = fetch_intraday(t)
    metrics = compute_metrics(df)
    pred = predict_for_stock(t, df, metrics, HORIZON, confidence=confidence)

    pred_ret = pred.predicted_return
    lo_q = pred.lower_price / max(1e-9, pred.last_price) - 1.0 - pred_ret
    hi_q = pred.upper_price / max(1e-9, pred.last_price) - 1.0 - pred_ret
    model_label = pred.model
    top_driver = pred.drivers[0]['metric'] if pred.drivers else None

    bundle = _ml_bundle()
    if bundle is not None:
        try:
            ml = predict_live(bundle, compute_features(df))
            pred_ret = ml['predicted_return']
            lo_q = ml['lower_ret'] - pred_ret
            hi_q = ml['upper_ret'] - pred_ret
            model_label = f"90d ML ({ml['price_model']}+{ml['direction_model']})"
            top_driver = _top_feature() or top_driver
        except Exception:
            pass

    # Use the live quote price as the reference entry price for this cycle.
    pred_price = live_price * (1.0 + pred_ret)
    band_scale = live_price / max(1e-9, pred.last_price)
    return {
        'ticker': t,
        'predicted_at_utc': utc_now().isoformat(),
        'live_price': round(live_price, 4),
        'live_price_time_utc': live_ts.isoformat(),
        'bar_last_price': round(pred.last_price, 4),
        'predicted_price': round(pred_price, 4),
        'predicted_return_pct': round(pred_ret * 100.0, 5),
        'lower_price': round(pred.lower_price * band_scale, 4) if bundle is None else round(live_price * (1.0 + pred_ret + lo_q), 4),
        'upper_price': round(pred.upper_price * band_scale, 4) if bundle is None else round(live_price * (1.0 + pred_ret + hi_q), 4),
        'confidence': confidence,
        'bars_ahead': horizon_to_bars(HORIZON),
        'n_train': pred.n_train,
        'as_of': pred.as_of,
        'model': model_label,
        'top_driver': top_driver,
        **({'features': {k: float(v) for k, v in compute_features(df).iloc[-1].items()}} if include_features else {}),
    }


def predict_many(tickers: list[str], workers: int = 8, include_features: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(predict_one, t, 0.8, include_features): t for t in tickers}
        for fut, t in futures.items():
            try:
                out.append(fut.result())
            except Exception as e:
                out.append({'ticker': t, 'error': str(e), 'predicted_at_utc': utc_now().isoformat()})
    return out
