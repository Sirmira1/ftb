"""Free market data via Yahoo Finance (yfinance).

Covers gold futures (GC=F), major FX pairs, crypto, and ETFs at no cost.
Intraday history is limited by Yahoo (~730 days for 1h), which is enough
for walk-forward research; daily data goes back decades.
"""
from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from quantbot.data.markets import get_spec
from quantbot.data.provider import (
    DataError,
    DataProvider,
    drop_forming_bar,
    validate_ohlcv,
)

log = logging.getLogger(__name__)

_YF_INTERVALS = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "1h", "1d": "1d", "1w": "1wk"}
_MAX_INTRADAY_DAYS = {"5m": 55, "15m": 55, "30m": 55, "1h": 700, "4h": 700}


class YahooProvider(DataProvider):
    name = "yahoo"

    def fetch(self, symbol, timeframe, start=None, end=None, limit=None):
        import yfinance as yf  # deferred: keeps offline mode dependency-free

        spec = get_spec(symbol)
        interval = _YF_INTERVALS.get(timeframe)
        if interval is None:
            raise DataError(f"Timeframe {timeframe!r} not supported by Yahoo provider")

        # A caller-supplied start means an incremental refresh of a cached
        # series: a short result is expected, not a sign of a broken feed.
        incremental = start is not None

        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        max_days = _MAX_INTRADAY_DAYS.get(timeframe)
        if start is None:
            start = now - dt.timedelta(days=max_days or 3650)
        if max_days is not None:
            start = max(start, now - dt.timedelta(days=max_days))

        try:
            raw = yf.download(
                spec.yahoo_ticker,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        except Exception as exc:  # network / API failure
            raise DataError(f"Yahoo fetch failed for {symbol}: {exc}") from exc

        if raw is None or raw.empty:
            raise DataError(f"Yahoo returned no data for {symbol} ({spec.yahoo_ticker})")

        # yfinance >= 0.2 returns MultiIndex columns even for one ticker
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns=str.lower)

        df = validate_ohlcv(raw, symbol, min_bars=1 if incremental else 10)

        if timeframe == "4h":
            from quantbot.data.provider import resample_ohlcv
            df = resample_ohlcv(df, "4h")

        df = drop_forming_bar(df, timeframe, now=now)
        if df.empty:
            raise DataError(f"{symbol}: no closed bars in fetched window")

        if limit:
            df = df.tail(limit)
        log.debug("Fetched %d %s bars for %s", len(df), timeframe, symbol)
        return df


def make_provider(name: str, **kwargs) -> DataProvider:
    if name == "yahoo":
        return YahooProvider()
    if name == "synthetic":
        from quantbot.data.synthetic import SyntheticProvider
        return SyntheticProvider(**kwargs)
    raise ValueError(f"Unknown data provider {name!r}")
