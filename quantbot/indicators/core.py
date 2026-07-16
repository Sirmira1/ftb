"""Technical indicators, implemented from first principles on pandas.

Wilder-style smoothing is used where the classic definition calls for it
(RSI, ATR, ADX) so values match standard charting platforms.
All functions are pure and vectorized; none look into the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=n).mean()


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def _wilder(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = _wilder(delta.clip(lower=0.0), n)
    loss = _wilder((-delta).clip(lower=0.0), n)
    rs = gain / loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.fillna(100.0).where(loss.notna(), np.nan)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return _wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Returns DataFrame with plus_di, minus_di, adx columns."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)

    atr_n = _wilder(true_range(df), n)
    plus_di = 100.0 * _wilder(plus_dm, n) / atr_n
    minus_di = 100.0 * _wilder(minus_dm, n) / atr_n
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return pd.DataFrame(
        {"plus_di": plus_di, "minus_di": minus_di, "adx": _wilder(dx.fillna(0.0), n)}
    )


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    std = close.rolling(n, min_periods=n).std(ddof=0)
    upper = mid + k * std
    lower = mid - k * std
    bandwidth = (upper - lower) / mid
    zscore = (close - mid) / std.replace(0.0, np.nan)
    return pd.DataFrame(
        {"bb_mid": mid, "bb_upper": upper, "bb_lower": lower,
         "bb_bandwidth": bandwidth, "bb_zscore": zscore}
    )


def vwap(df: pd.DataFrame, window: int = 24) -> pd.Series:
    """Rolling VWAP over `window` bars (session-agnostic, works for 24h markets)."""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0.0, np.nan)
    pv = (typical * vol).rolling(window, min_periods=window).sum()
    v = vol.rolling(window, min_periods=window).sum()
    return (pv / v).fillna(typical.rolling(window, min_periods=window).mean())


def donchian(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Channel of the PRIOR n bars (shifted so the current bar can break it)."""
    upper = df["high"].rolling(n, min_periods=n).max().shift(1)
    lower = df["low"].rolling(n, min_periods=n).min().shift(1)
    return pd.DataFrame({"dc_upper": upper, "dc_lower": lower})


def realized_vol(close: pd.Series, n: int = 24, periods_per_year: int = 24 * 365) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(n, min_periods=n).std(ddof=0) * np.sqrt(periods_per_year)


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    return close.pct_change(n)


def volatility_percentile(vol_series: pd.Series, lookback: int = 200) -> pd.Series:
    """Rank of the current volatility inside its trailing window, in [0, 1]."""
    return vol_series.rolling(lookback, min_periods=lookback // 2).rank(pct=True)
