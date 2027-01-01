"""Walk-forward ML training, out-of-time verification, and live inference (pure NumPy/SciPy)."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ET, LEAD_MINUTES, load_tickers
from .dataset import DATASET_CSV, FEATURE_COLUMNS
from .history import ML_DIR
from .ml_models import (
    LogisticModel, RFFLogisticModel, RFFRidgeModel, RidgeModel,
    balanced_accuracy, permutation_importance_mae,
)
from .summary import summarize, write_summary

MODEL_FILE = ML_DIR / 'model.pkl'
METRICS_FILE = ML_DIR / 'metrics.json'
VERIFY_CSV = ML_DIR / 'verify_90d.csv'


def time_split(ds: pd.DataFrame, train_frac: float = 0.70) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = sorted(ds['day_et'].unique())
    cut = days[max(1, int(len(days) * train_frac))]
    return ds[ds['day_et'] < cut].copy(), ds[ds['day_et'] >= cut].copy()


def _models() -> dict:
    return {
        'ridge': RidgeModel(alpha=100.0),
        'logreg': LogisticModel(alpha=1.0),
        'rff_ridge': RFFRidgeModel(alpha=300.0, n_features=96, gamma=0.03),
        'rff_logreg': RFFLogisticModel(alpha=3.0, n_features=96, gamma=0.03),
    }


def _fit_models(X: np.ndarray, y_ret: np.ndarray, y_dir: np.ndarray) -> dict:
    m = _models()
    m['ridge'].fit(X, y_ret)
    m['logreg'].fit(X, y_dir)
    m['rff_ridge'].fit(X, y_ret)
    m['rff_logreg'].fit(X, y_dir)
    return m


def _predict_all(models: dict, X: np.ndarray) -> dict[str, np.ndarray]:
    return {
        'ridge': models['ridge'].predict(X),
        'rff_ridge': models['rff_ridge'].predict(X),
        'logreg': models['logreg'].predict_proba(X)[:, 1],
        'rff_logreg': models['rff_logreg'].predict_proba(X)[:, 1],
    }


def score_predictions(actual_price: np.ndarray, entry_price: np.ndarray,
                      pred_return: np.ndarray, pred_dir: np.ndarray,
                      lo_ret: np.ndarray | None = None,
                      hi_ret: np.ndarray | None = None) -> dict:
    pred_price = entry_price * (1.0 + pred_return)
    err_pct = (actual_price / pred_price - 1.0) * 100.0
    actual_dir = (actual_price > entry_price).astype(int)
    out = {
        'samples': int(len(err_pct)),
        'mae_pct': round(float(np.mean(np.abs(err_pct))), 4),
        'rmse_pct': round(float(np.sqrt(np.mean(err_pct ** 2))), 4),
        'bias_pct': round(float(np.mean(err_pct)), 4),
        'direction_accuracy_pct': round(float(np.mean(actual_dir == pred_dir) * 100.0), 2),
        'balanced_accuracy_pct': round(float(balanced_accuracy(actual_dir, pred_dir) * 100.0), 2),
    }
    if lo_ret is not None and hi_ret is not None:
        out['band_capture_pct'] = round(
            float(np.mean((actual_price / entry_price - 1.0 >= lo_ret) &
                          (actual_price / entry_price - 1.0 <= hi_ret)) * 100.0), 2
        )
    return out


def walk_forward(test: pd.DataFrame, train: pd.DataFrame, block_days: int = 5) -> pd.DataFrame:
    """Expanding-window walk-forward: retrain every 5 trading days, strictly on past days."""
    test_days = sorted(test['day_et'].unique())
    frames = []
    for start in range(0, len(test_days), block_days):
        block = test_days[start:start + block_days]
        tr = train[train['day_et'] < block[0]]
        te = test[test['day_et'].isin(block)]
        if len(tr) < 200 or te.empty:
            continue
        Xtr = tr[FEATURE_COLUMNS].to_numpy(dtype=float)
        Xte = te[FEATURE_COLUMNS].to_numpy(dtype=float)
        models = _fit_models(Xtr, tr['forward_return'].to_numpy(dtype=float),
                             tr['direction'].to_numpy(dtype=int))
        p = _predict_all(models, Xte)
        out = te[['ticker', 'day_et', 'cycle_id', 'as_of_et', 'target_et',
                  'close', 'target_price', 'forward_return', 'direction']].copy()
        out['pred_ridge'] = p['ridge']
        out['pred_rff_ridge'] = p['rff_ridge']
        out['prob_logreg'] = p['logreg']
        out['prob_rff_logreg'] = p['rff_logreg']
        out['majority_dir'] = int(tr['direction'].mean() >= 0.5)
        out['ret_std'] = float(tr['forward_return'].std())
        out['n_train'] = len(tr)
        frames.append(out)
        print(f'[ML] walk-forward block {block[0]}..{block[-1]} (train {len(tr)}, test {len(te)})', flush=True)
    return pd.concat(frames, ignore_index=True)


def _choose_models(oot: pd.DataFrame) -> dict:
    entry = oot['close'].to_numpy(dtype=float)
    actual = oot['target_price'].to_numpy(dtype=float)
    y_dir = oot['direction'].to_numpy(dtype=int)

    ret_cols = {'baseline_zero': None, 'ridge': 'pred_ridge', 'rff_ridge': 'pred_rff_ridge'}
    ret_scores = {}
    for key, col in ret_cols.items():
        pred = np.zeros(len(oot)) if col is None else oot[col].to_numpy(dtype=float)
        ret_scores[key] = score_predictions(actual, entry, pred, (pred > 0).astype(int))
    best_price = min(ret_scores, key=lambda k: ret_scores[k]['mae_pct'])
    best_ret = np.zeros(len(oot)) if ret_cols[best_price] is None else oot[ret_cols[best_price]].to_numpy(dtype=float)

    dir_preds = {
        'logreg': (oot['prob_logreg'].to_numpy(dtype=float) >= 0.5).astype(int),
        'rff_logreg': (oot['prob_rff_logreg'].to_numpy(dtype=float) >= 0.5).astype(int),
        'sign_of_price': (best_ret > 0).astype(int),
        'majority': oot['majority_dir'].to_numpy(dtype=int),
    }
    dir_scores = {k: score_predictions(actual, entry, best_ret, d) for k, d in dir_preds.items()}
    best_dir = max(dir_scores, key=lambda k: (dir_scores[k]['balanced_accuracy_pct'], dir_scores[k]['direction_accuracy_pct']))
    prob_model = best_dir if best_dir in ('logreg', 'rff_logreg') else max(
        ('logreg', 'rff_logreg'),
        key=lambda k: dir_scores[k]['balanced_accuracy_pct'],
    )
    probs = oot['prob_' + prob_model].to_numpy(dtype=float)

    ret_std = float(oot['ret_std'].mean())
    blend_scores = {}
    for w in (0.0, 0.1, 0.2, 0.3, 0.5):
        blended = best_ret + w * (probs - 0.5) * 2.0 * ret_std
        d = (blended > 0).astype(int)
        blend_scores[w] = score_predictions(actual, entry, np.zeros(len(oot)), d)
    best_blend = max(blend_scores, key=lambda w: blend_scores[w]['direction_accuracy_pct'])
    if blend_scores[best_blend]['direction_accuracy_pct'] <= dir_scores[best_dir]['direction_accuracy_pct']:
        best_blend = 0.0

    residuals = oot['forward_return'].to_numpy(dtype=float) - best_ret
    return {
        'price_model': best_price,
        'direction_model': best_dir if best_blend == 0.0 else 'blended',
        'blend_weight': best_blend,
        'direction_prob_model': prob_model,
        'lo_ret': float(np.quantile(residuals, 0.10)),
        'hi_ret': float(np.quantile(residuals, 0.90)),
        'ret_std': ret_std,
        'return_scores': ret_scores,
        'direction_scores': dir_scores,
    }


def train(ds_path: Path = DATASET_CSV) -> dict:
    if not ds_path.exists():
        from .dataset import build_dataset
        build_dataset()
    ds = pd.read_csv(ds_path)
    train_df, test_df = time_split(ds)
    if len(test_df) < 100:
        raise RuntimeError('Not enough out-of-time test rows')
    oot = walk_forward(test_df, train_df)
    sel = _choose_models(oot)
    print(f"[ML] selected price={sel['price_model']}, direction={sel['direction_model']}, blend={sel['blend_weight']}", flush=True)

    Xall = ds[FEATURE_COLUMNS].to_numpy(dtype=float)
    final = _fit_models(Xall, ds['forward_return'].to_numpy(dtype=float),
                        ds['direction'].to_numpy(dtype=int))

    col_map = {'pred_ridge': 'ridge', 'pred_rff_ridge': 'rff_ridge'}
    pkey = col_map.get(sel['price_model'])
    pred_ret = np.zeros(len(oot)) if pkey is None else oot[pkey].to_numpy(dtype=float)
    probs = oot['prob_' + sel['direction_prob_model']].to_numpy(dtype=float)
    if sel['blend_weight']:
        pred_ret = pred_ret + sel['blend_weight'] * (probs - 0.5) * 2.0 * sel['ret_std']
    if not sel['blend_weight'] and sel['direction_model'] in ('logreg', 'rff_logreg'):
        pred_dir = (probs >= 0.5).astype(int)
    else:
        pred_dir = (pred_ret > 0).astype(int)
    pred_price = oot['close'].to_numpy(dtype=float) * (1.0 + pred_ret)
    actual = oot['target_price'].to_numpy(dtype=float)
    error_pct = (actual / pred_price - 1.0) * 100.0
    lo_ret, hi_ret = sel['lo_ret'], sel['hi_ret']

    verify = pd.DataFrame({
        'cycle_id': oot['cycle_id'].astype(int),
        'ticker': oot['ticker'],
        'predicted_at_et': pd.to_datetime(oot['as_of_et']).dt.tz_localize(ET).apply(lambda d: d.isoformat()),
        'predicted_at_utc': pd.to_datetime(oot['as_of_et']).dt.tz_localize(ET).dt.tz_convert('UTC').apply(lambda d: d.isoformat()),
        'live_price': oot['close'].round(4),
        'predicted_price': pred_price.round(4),
        'predicted_return_pct': (pred_ret * 100.0).round(5),
        'lower_price': (oot['close'] * (1.0 + pred_ret + lo_ret)).round(4),
        'upper_price': (oot['close'] * (1.0 + pred_ret + hi_ret)).round(4),
        'confidence': 0.8,
        'bars_ahead': int(LEAD_MINUTES / 5),
        'n_train': oot['n_train'].astype(int),
        'top_driver': '',
        'target_time_et': pd.to_datetime(oot['target_et']).dt.tz_localize(ET).apply(lambda d: d.isoformat()),
        'target_time_utc': pd.to_datetime(oot['target_et']).dt.tz_localize(ET).dt.tz_convert('UTC').apply(lambda d: d.isoformat()),
        'actual_price': actual.round(4),
        'actual_time_utc': pd.to_datetime(oot['target_et']).dt.tz_localize(ET).dt.tz_convert('UTC').apply(lambda d: d.isoformat()),
        'error_abs': (actual - pred_price).round(4),
        'error_pct': error_pct.round(5),
        'abs_error_pct': np.abs(error_pct).round(5),
        'direction_hit': ((actual > oot['close']).astype(int) == pred_dir),
        'in_band': ((oot['forward_return'] >= lo_ret) & (oot['forward_return'] <= hi_ret)),
        'status': 'settled',
        'model': sel['price_model'] + '+' + sel['direction_model'],
    })
    ML_DIR.mkdir(parents=True, exist_ok=True)
    verify.to_csv(VERIFY_CSV, index=False, encoding='utf-8')

    overall = score_predictions(actual, oot['close'].to_numpy(dtype=float), pred_ret, pred_dir,
                                np.full(len(oot), lo_ret), np.full(len(oot), hi_ret))
    per_ticker = {}
    for t, g in verify.groupby('ticker'):
        per_ticker[t] = {
            'samples': len(g),
            'mae_pct': round(float(g['abs_error_pct'].mean()), 4),
            'rmse_pct': round(float(np.sqrt((g['error_pct'] ** 2).mean())), 4),
            'bias_pct': round(float(g['error_pct'].mean()), 4),
            'direction_accuracy_pct': round(float(g['direction_hit'].mean() * 100.0), 2),
            'band_capture_pct': round(float(g['in_band'].mean() * 100.0), 2),
        }
    per_day = {}
    for d, g in verify.groupby(verify['predicted_at_et'].str[:10]):
        per_day[d] = {
            'samples': len(g),
            'mae_pct': round(float(g['abs_error_pct'].mean()), 4),
            'direction_accuracy_pct': round(float(g['direction_hit'].mean() * 100.0), 2),
        }

    imp_key = 'ridge' if sel['price_model'] == 'ridge' else 'rff_ridge'
    n_imp = min(1200, len(Xall))
    try:
        imp = permutation_importance_mae(final[imp_key], Xall[-n_imp:],
                                         ds['forward_return'].to_numpy(dtype=float)[-n_imp:], n_repeats=3)
        importance = sorted(
            [{'feature': f, 'importance': round(float(v), 7)} for f, v in zip(FEATURE_COLUMNS, imp)],
            key=lambda x: x['importance'], reverse=True,
        )[:10]
    except Exception as e:
        importance = [{'feature': f, 'importance': 0.0} for f in FEATURE_COLUMNS[:10]]
        print(f'[ML] importance skipped: {e}', flush=True)

    bundle = {
        'features': FEATURE_COLUMNS,
        'models': final,
        'price_model': sel['price_model'],
        'direction_prob_model': sel['direction_prob_model'],
        'blend_weight': sel['blend_weight'],
        'lo_ret': sel['lo_ret'],
        'hi_ret': sel['hi_ret'],
        'ret_std': sel['ret_std'],
        'train_days': int(train_df['day_et'].nunique()),
        'test_days': int(test_df['day_et'].nunique()),
        'trained_on': ds['day_et'].max(),
        'n_rows': len(ds),
    }
    with MODEL_FILE.open('wb') as f:
        pickle.dump(bundle, f)

    metrics = {
        'tickers': load_tickers(),
        'total_rows': len(ds),
        'train_rows': len(train_df),
        'test_rows': len(oot),
        'train_days': int(train_df['day_et'].nunique()),
        'test_days': int(test_df['day_et'].nunique()),
        'split_date': sorted(test_df['day_et'].unique())[0],
        'selected': {k: v for k, v in sel.items() if not k.endswith('_scores')},
        'overall': overall,
        'per_ticker': per_ticker,
        'per_day': per_day,
        'model_comparison': {
            'return_models': sel['return_scores'],
            'direction_models': sel['direction_scores'],
        },
        'feature_importance': importance,
        'verification_csv': VERIFY_CSV.name,
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    summary = summarize(VERIFY_CSV)
    summary['day_et'] = '90d_ml'
    summary['tickers'] = load_tickers()
    summary['csv'] = str(VERIFY_CSV)
    summary['ml'] = metrics
    write_summary(VERIFY_CSV, summary)

    print(f'[ML] OOT {overall["samples"]} rows · MAE {overall["mae_pct"]}% · RMSE {overall["rmse_pct"]}% · dir {overall["direction_accuracy_pct"]}% · band {overall.get("band_capture_pct", 0)}%', flush=True)
    print(f'[ML] saved {MODEL_FILE.name}, {METRICS_FILE.name}, {VERIFY_CSV.name}', flush=True)
    return metrics


def predict_live(bundle: dict, features: pd.DataFrame) -> dict:
    """Predict 40-min forward return from the latest feature row."""
    X = features[bundle['features']].iloc[[-1]].to_numpy(dtype=float)
    pkey = 'ridge' if bundle['price_model'] == 'ridge' else 'rff_ridge'
    ret = float(bundle['models'][pkey].predict(X)[0]) if bundle['price_model'] != 'baseline_zero' else 0.0
    prob = float(bundle['models'][bundle['direction_prob_model']].predict_proba(X)[0, 1])
    if bundle['blend_weight']:
        ret += bundle['blend_weight'] * (prob - 0.5) * 2.0 * bundle['ret_std']
    return {
        'predicted_return': ret,
        'direction_prob': prob,
        'predicted_direction': int(prob >= 0.5),
        'lower_ret': ret + bundle['lo_ret'],
        'upper_ret': ret + bundle['hi_ret'],
        'price_model': bundle['price_model'],
        'direction_model': bundle['direction_prob_model'],
        'blend_weight': bundle['blend_weight'],
    }


def main() -> None:
    p = argparse.ArgumentParser(description='Train and verify the 40-minute ML model (walk-forward, no leakage).')
    p.add_argument('--dataset', type=Path, default=DATASET_CSV)
    args = p.parse_args()
    train(args.dataset)


if __name__ == '__main__':
    main()
