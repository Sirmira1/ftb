"""Data provider interface and validation.

All providers return a pandas DataFrame with a UTC (tz-naive) DatetimeIndex
and columns: open, high, low, close, volume. Bars are CLOSED bars only —
the engine never acts on a bar that is still forming.
"""
from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataError(Exception):
    pass


class DataProvider(ABC):
    name: str = "base"

    @abstractmethod
    def fetch(
        self,
        symbol: str,
        timeframe: str,
        start: dt.datetime | None = None,
        end: dt.datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return validated OHLCV bars for the symbol."""


def validate_ohlcv(df: pd.DataFrame, symbol: str = "?", min_bars: int = 10) -> pd.DataFrame:
    """Sanitize a raw OHLCV frame: sort, dedupe, drop broken bars.

    Bad data is the silent killer of backtests, so this is strict.
    ``min_bars`` guards against a mostly-broken feed; incremental refreshes
    legitimately fetch only a short tail, so those callers pass a lower bound.
    """
    if df is None or df.empty:
        raise DataError(f"No data returned for {symbol}")
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if "volume" in missing:
        df["volume"] = 0.0
        missing.remove("volume")
    if missing:
        raise DataError(f"{symbol}: missing columns {missing}")
    df = df[OHLCV_COLUMNS]

    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError(f"{symbol}: index must be a DatetimeIndex")
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0)

    # Drop physically impossible bars (high < low, non-positive prices).
    ok = (
        (df["high"] >= df["low"])
        & (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-12)
        & (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-12)
        & (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    )
    dropped = int((~ok).sum())
    if dropped:
        df = df[ok]
    if len(df) < min_bars:
        raise DataError(f"{symbol}: only {len(df)} valid bars after cleaning")
    return df


def drop_forming_bar(df: pd.DataFrame, timeframe: str,
                     now: dt.datetime | None = None) -> pd.DataFrame:
    """Drop the last bar if it is still forming (its close time is in the future).

    Live feeds include the bar currently being built; acting on it would
    violate the closed-bars-only contract above.
    """
    if df.empty:
        return df
    if now is None:
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if df.index[-1].to_pydatetime() + timeframe_to_timedelta(timeframe) > now:
        return df.iloc[:-1]
    return df


def timeframe_to_timedelta(timeframe: str) -> dt.timedelta:
    tf = timeframe.lower().strip()
    units = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
    unit = tf[-1]
    if unit not in units:
        raise ValueError(f"Unsupported timeframe {timeframe!r}")
    return dt.timedelta(**{units[unit]: int(tf[:-1])})


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample to a higher timeframe (e.g. 1h -> 4h/1d) for HTF confirmation."""
    rule = timeframe.lower().replace("m", "min").replace("w", "W")
    out = df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return out.dropna(subset=["open", "high", "low", "close"])
