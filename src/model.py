from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BAR_MINUTES, Horizon, horizon_to_bars
from .metrics import METRIC_COLUMNS


@dataclass
class PredictionResult:
    ticker: str
    horizon: str
    as_of: str
    last_price: float
    predicted_return: float
    predicted_price: float
    lower_price: float
    upper_price: float
    confidence: float
    model: str
    n_train: int
    drivers: list[dict]


class PerStockRidge:
    """Standardized Ridge regression implemented with numpy (no sklearn dependency)."""

    def __init__(self, alpha: float = 1.0, clip_z: float = 5.0):
        self.alpha = alpha
        self.clip_z = clip_z
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = X.mean(axis=0)
            self.scale_ = X.std(axis=0)
            self.scale_[self.scale_ < 1e-9] = 1.0
        assert self.mean_ is not None and self.scale_ is not None
        Z = (X - self.mean_) / self.scale_
        return np.clip(Z, -self.clip_z, self.clip_z)

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> 'PerStockRidge':
        Xa = np.asarray(X, dtype=float)
        ya = np.asarray(y, dtype=float)
        Z = self._standardize(Xa, fit=True)
        n, p = Z.shape
        Zb = np.column_stack([np.ones(n), Z])
        reg = np.eye(p + 1) * self.alpha
        reg[0, 0] = 0.0  # don't penalize intercept
        beta = np.linalg.solve(Zb.T @ Zb + reg, Zb.T @ ya)
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        Z = self._standardize(np.asarray(X, dtype=float), fit=False)
        return self.intercept_ + Z @ self.coef_


def _target_return(close: pd.Series, bars_ahead: int) -> pd.Series:
    future = close.shift(-bars_ahead)
    return (future / close) - 1.0


def _walk_forward_residuals(X: pd.DataFrame, y: pd.Series, min_train: int = 120, step: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward residual estimation; step should be >= bars ahead to avoid overlap."""
    """Simple walk-forward to estimate out-of-sample residuals for confidence band."""
    preds = []
    actuals = []
    n = len(X)
    start = min_train
    if n < min_train + 20:
        start = max(40, n // 2)
    for i in range(start, n - 1, step):
        Xtr, ytr = X.iloc[:i], y.iloc[:i]
        Xte, yte = X.iloc[i:i + 1], y.iloc[i:i + 1]
        if len(ytr) < 30:
            continue
        model = PerStockRidge()
        model.fit(Xtr, ytr)
        p = float(model.predict(Xte)[0])
        preds.append(p)
        actuals.append(float(yte.iloc[0]))
    return np.array(actuals), np.array(preds)


def _feature_drivers(model: PerStockRidge, feature_names: list[str], latest_row: pd.Series) -> list[dict]:
    assert model.coef_ is not None and model.mean_ is not None and model.scale_ is not None
    scaled = (latest_row.values - model.mean_) / model.scale_
    scaled = np.clip(np.nan_to_num(scaled), -model.clip_z, model.clip_z)
    contrib = model.coef_ * scaled
    items = [
        {'metric': name, 'value': float(v), 'contribution': float(c)}
        for name, c, v in zip(feature_names, contrib, latest_row.values)
    ]
    items.sort(key=lambda x: abs(x['contribution']), reverse=True)
    return items


def predict_for_stock(
    ticker: str,
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    horizon: Horizon,
    confidence: float = 0.8,
    residual_step: int | None = None,
) -> PredictionResult:
    bars_ahead = horizon_to_bars(horizon, bar_hours=BAR_MINUTES / 60.0)
    close = df['Close']
    y = _target_return(close, bars_ahead)

    features = metrics[METRIC_COLUMNS].replace([np.inf, -np.inf], np.nan)
    data = features.join(y.rename('target')).dropna()
    if len(data) < 80:
        raise RuntimeError(f'Not enough history for {ticker} after feature/target alignment ({len(data)} rows).')
    if features.iloc[-1].isna().any():
        raise RuntimeError(f'Latest feature row for {ticker} has NaN values.')

    X = data[METRIC_COLUMNS]
    y = data['target']
    latest_X = features.iloc[[-1]]

    # Walk-forward residuals for confidence interval (per-stock)
    step = residual_step if residual_step is not None else max(5, bars_ahead)
    actuals, preds = _walk_forward_residuals(X, y, step=step)
    if len(actuals) >= 10:
        residuals = actuals - preds
        alpha = (1.0 - confidence) / 2.0
        lo_q = float(np.quantile(residuals, alpha))
        hi_q = float(np.quantile(residuals, 1.0 - alpha))
    else:
        vol = float(y.std())
        z = 1.28 if confidence <= 0.8 else 1.64
        lo_q, hi_q = -z * vol, z * vol

    # Fit final model on all available data (per-stock customization)
    model = PerStockRidge(alpha=10.0)
    model.fit(X, y)

    pred_ret = float(model.predict(latest_X)[0])

    as_of_idx = features.index[-1]
    last_price = float(close.loc[as_of_idx])
    pred_price = last_price * (1.0 + pred_ret)
    lower_price = last_price * (1.0 + pred_ret + lo_q)
    upper_price = last_price * (1.0 + pred_ret + hi_q)

    drivers = _feature_drivers(model, METRIC_COLUMNS, features.iloc[-1])[:5]
    as_of = str(as_of_idx)

    return PredictionResult(
        ticker=ticker,
        horizon=horizon.label,
        as_of=as_of,
        last_price=last_price,
        predicted_return=pred_ret,
        predicted_price=pred_price,
        lower_price=lower_price,
        upper_price=upper_price,
        confidence=confidence,
        model='per-stock Ridge (walk-forward calibrated)',
        n_train=len(X),
        drivers=drivers,
    )

