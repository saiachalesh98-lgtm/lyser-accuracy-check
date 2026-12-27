from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _rolling_autocorr(series: pd.Series, window: int) -> pd.Series:
    """Vectorized rolling lag-1 autocorrelation (matches Series.autocorr(lag=1))."""
    a = series.to_numpy(dtype=float)
    n = len(a)
    out = np.full(n, np.nan, dtype=float)
    k = window - 1
    if k >= 2 and n > k + 1:
        x = sliding_window_view(a[:-1], k)
        y = sliding_window_view(a[1:], k)
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        num = np.einsum('ij,ij->i', x, y)
        den = np.sqrt(np.einsum('ij,ij->i', x, x) * np.einsum('ij,ij->i', y, y))
        out[window - 1:] = num / np.where(den > 0, den, np.nan)
    return pd.Series(out, index=series.index)


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Vectorized rolling OLS slope against 0..window-1 (matches polyfit degree 1)."""
    a = series.to_numpy(dtype=float)
    n = len(a)
    out = np.full(n, np.nan, dtype=float)
    if n >= window:
        idx = np.arange(window, dtype=float)
        k = idx - idx.mean()
        denom = float(np.dot(k, k))
        out[window - 1:] = np.convolve(np.nan_to_num(a), k[::-1], mode='valid') / denom
    return pd.Series(out, index=series.index)


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    # not used as a final metric (too common) but handy internally if needed
    delta = series.diff()
    up = delta.clip(lower=0).rolling(period).mean()
    down = (-delta.clip(upper=0)).rolling(period).mean()
    rs = up / (down.replace(0, np.nan))
    return 100 - (100 / (1 + rs))


def adaptive_trend_efficiency(close: pd.Series, window: int = 20) -> pd.Series:
    """Kaufman Efficiency Ratio: net move / path length. 0=chop, 1=clean trend."""
    direction = (close - close.shift(window)).abs()
    volatility = close.diff().abs().rolling(window).sum()
    return (direction / volatility.replace(0, np.nan)).clip(0, 1)


def volatility_normalized_momentum(close: pd.Series, window: int = 20) -> pd.Series:
    """Z-Momentum: return over window normalized by realized vol."""
    ret = close.pct_change(window)
    vol = close.pct_change().rolling(window).std() * np.sqrt(window)
    return ret / vol.replace(0, np.nan)


def momentum_deceleration(close: pd.Series, short: int = 10, medium: int = 30) -> pd.Series:
    """Acceleration of momentum: short momentum minus medium momentum (normalized)."""
    mom_s = close.pct_change(short)
    mom_m = close.pct_change(medium)
    return (mom_s - mom_m) / (close.pct_change().rolling(medium).std().replace(0, np.nan) + 1e-9)


def mean_reversion_stretch(close: pd.Series, window: int = 60) -> pd.Series:
    """Deviation from rolling mean in units of rolling vol (per-stock calibrated by window)."""
    ma = close.rolling(window).mean()
    sd = close.rolling(window).std()
    z = (close - ma) / sd.replace(0, np.nan)
    # Adaptive half-life proxy: scale by sqrt(half-life) approximated from autocorr
    returns = close.pct_change().dropna()
    # rolling lag-1 autocorr as a stability proxy
    autoc = _rolling_autocorr(close.pct_change(), window)
    half_life = (-np.log(2) / np.log(autoc.clip(lower=1e-3, upper=0.999))).replace([np.inf, -np.inf], np.nan)
    half_life = half_life.clip(1, window)
    return z / np.sqrt(half_life / 5.0).replace(0, np.nan)


def volume_price_conviction_divergence(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    """Divergence between price slope and OBV slope. Positive = volume confirms up move."""
    obv = (np.sign(close.diff()).fillna(0) * volume).cumsum()
    price_slope = _rolling_slope(close, window)
    obv_slope = _rolling_slope(obv, window)
    # normalize both then take difference (conviction gap)
    ps = (price_slope - price_slope.rolling(window * 2).mean()) / (price_slope.rolling(window * 2).std().replace(0, np.nan))
    os = (obv_slope - obv_slope.rolling(window * 2).mean()) / (obv_slope.rolling(window * 2).std().replace(0, np.nan))
    return ps - os


def liquidity_stress(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    """Amihud illiquidity normalized to the stock's own history."""
    dollar_vol = (close * volume).replace(0, np.nan)
    amihud = (close.pct_change().abs() / dollar_vol) * 1e6
    base = amihud.rolling(window * 3).median()
    return amihud.rolling(window).mean() / base.replace(0, np.nan)


def downside_upside_vol_asymmetry(close: pd.Series, window: int = 20) -> pd.Series:
    """Ratio of downside realized vol to upside realized vol."""
    ret = close.pct_change()
    down = ret.where(ret < 0, 0.0)
    up = ret.where(ret > 0, 0.0)
    down_vol = (down.pow(2).rolling(window).mean()).pow(0.5)
    up_vol = (up.pow(2).rolling(window).mean()).pow(0.5)
    return (down_vol / up_vol.replace(0, np.nan)) - 1.0


def drawdown_recovery_pressure(close: pd.Series, window: int = 60) -> pd.Series:
    """Drawdown depth scaled by how quickly this stock typically recovers (rolling)."""
    rolling_max = close.rolling(window, min_periods=2).max()
    dd = (close / rolling_max - 1.0)  # negative
    # recovery speed proxy: fraction of time spent recovering from drawdowns
    in_dd = (dd < 0).astype(float)
    recovery_frac = 1.0 - in_dd.rolling(window).mean()
    # pressure: deep drawdown but historically fast recovery => positive pressure
    return (-dd) * (recovery_frac + 0.1)


def volatility_shock_gap(close: pd.Series, short: int = 10, long: int = 40) -> pd.Series:
    """Expected (EWMA) vol minus realized short vol, normalized. Positive = vol likely to expand."""
    ret = close.pct_change()
    ewma_var = ret.ewm(span=long, adjust=False).var()
    ewma_vol = np.sqrt(ewma_var)
    realized = ret.rolling(short).std()
    return (ewma_vol - realized) / ewma_vol.replace(0, np.nan)


def range_close_pressure(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Close location value + gap behavior, normalized. Higher = persistent buying pressure."""
    high, low, close, open_ = df['High'], df['Low'], df['Close'], df['Open']
    rng = (high - low).replace(0, np.nan)
    clv = ((close - low) - (high - close)) / rng  # -1 to 1
    gap = (open_ - close.shift(1)) / close.shift(1).replace(0, np.nan)
    pressure = clv.rolling(window).mean() + 0.5 * gap.rolling(window).mean()
    return pressure


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 10 custom metrics for a single stock OHLCV dataframe.

    Expects columns: Open, High, Low, Close, Volume.
    Returns a DataFrame with metric columns aligned to df index.
    """
    close = df['Close']
    volume = df['Volume'].replace(0, np.nan)
    out = pd.DataFrame(index=df.index)
    out['m1_trend_efficiency'] = adaptive_trend_efficiency(close)
    out['m2_vol_norm_momentum'] = volatility_normalized_momentum(close)
    out['m3_momentum_deceleration'] = momentum_deceleration(close)
    out['m4_mean_reversion_stretch'] = mean_reversion_stretch(close)
    out['m5_volume_price_divergence'] = volume_price_conviction_divergence(close, volume)
    out['m6_liquidity_stress'] = liquidity_stress(close, volume)
    out['m7_downside_upside_asym'] = downside_upside_vol_asymmetry(close)
    out['m8_drawdown_recovery_pressure'] = drawdown_recovery_pressure(close)
    out['m9_vol_shock_gap'] = volatility_shock_gap(close)
    out['m10_range_close_pressure'] = range_close_pressure(df)
    return out


METRIC_COLUMNS = [
    'm1_trend_efficiency',
    'm2_vol_norm_momentum',
    'm3_momentum_deceleration',
    'm4_mean_reversion_stretch',
    'm5_volume_price_divergence',
    'm6_liquidity_stress',
    'm7_downside_upside_asym',
    'm8_drawdown_recovery_pressure',
    'm9_vol_shock_gap',
    'm10_range_close_pressure',
]

