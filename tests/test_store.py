"""Data-layer regression tests: incremental refresh, closed bars, fallback.

The nasty seam: the candle store fetches only the missing tail on refresh,
so providers must accept short results for incremental fetches, and the
store must serve the cache when a refresh fails instead of erroring out.
"""
import datetime as dt

import pandas as pd
import pytest

from quantbot.data.provider import (
    DataError,
    DataProvider,
    drop_forming_bar,
    validate_ohlcv,
)
from quantbot.data.store import CandleStore
from quantbot.data.synthetic import generate_ohlcv


def _flat_bars(n: int, end: dt.datetime) -> pd.DataFrame:
    idx = pd.date_range(end=end, periods=n, freq="1h")
    return pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0},
        index=idx,
    )


def _hourly_bars(n: int, end: dt.datetime) -> pd.DataFrame:
    return generate_ohlcv("XAUUSD", timeframe="1h", seed=3,
                          regime_sequence=[("range", n)], end=end)


def _closed_hours_ago(hours: int) -> dt.datetime:
    now = dt.datetime.now(dt.timezone.utc).replace(
        minute=0, second=0, microsecond=0, tzinfo=None)
    return now - dt.timedelta(hours=hours)


class ScriptedProvider(DataProvider):
    """Returns slices of a fixed frame, like a real provider would."""

    name = "scripted"

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.calls: list = []

    def fetch(self, symbol, timeframe, start=None, end=None, limit=None):
        self.calls.append(start)
        out = self.df if start is None else self.df[self.df.index >= pd.Timestamp(start)]
        return validate_ohlcv(out, symbol, min_bars=1 if start is not None else 10)


class FailingProvider(DataProvider):
    name = "failing"

    def fetch(self, symbol, timeframe, start=None, end=None, limit=None):
        raise DataError("provider offline")


# --------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------- #
def test_validate_rejects_short_full_history():
    with pytest.raises(DataError, match="valid bars after cleaning"):
        validate_ohlcv(_flat_bars(3, dt.datetime(2026, 1, 5, 12)), "XAUUSD")


def test_validate_accepts_short_incremental_tail():
    df = validate_ohlcv(_flat_bars(3, dt.datetime(2026, 1, 5, 12)), "XAUUSD", min_bars=1)
    assert len(df) == 3


def test_drop_forming_bar():
    now = dt.datetime(2026, 1, 5, 12, 30)
    forming = _flat_bars(5, end=dt.datetime(2026, 1, 5, 12))  # 12:00 bar closes 13:00
    assert len(drop_forming_bar(forming, "1h", now=now)) == 4
    closed = _flat_bars(5, end=dt.datetime(2026, 1, 5, 11))  # 11:00 bar closed at 12:00
    assert len(drop_forming_bar(closed, "1h", now=now)) == 5


# --------------------------------------------------------------------- #
# Store refresh behavior
# --------------------------------------------------------------------- #
def test_incremental_refresh_accepts_short_tail():
    """Regression: a refresh fetching < 10 new bars must not error out."""
    df = _hourly_bars(300, end=_closed_hours_ago(1))
    provider = ScriptedProvider(df)
    store = CandleStore(provider, refresh_cooldown_seconds=0)
    store._upsert("T1USD", "1h", df.iloc[:-3])  # cache is 3 closed bars behind

    out = store.get("T1USD", "1h", limit=500)
    assert provider.calls and provider.calls[-1] is not None  # incremental fetch
    assert len(out) == 300
    assert out.index[-1] == df.index[-1]


def test_refresh_failure_serves_cache():
    df = _hourly_bars(50, end=_closed_hours_ago(30))
    store = CandleStore(FailingProvider(), refresh_cooldown_seconds=0)
    store._upsert("T2USD", "1h", df)

    out = store.get("T2USD", "1h")  # stale-but-valid beats an error
    assert len(out) == 50


def test_refresh_failure_with_empty_cache_raises():
    store = CandleStore(FailingProvider(), refresh_cooldown_seconds=0)
    with pytest.raises(DataError):
        store.get("T3USD", "1h")


def test_fresh_cache_skips_provider():
    """No newer closed bar can exist yet -> no provider call at all."""
    df = _hourly_bars(30, end=_closed_hours_ago(1))
    provider = ScriptedProvider(df)
    store = CandleStore(provider, refresh_cooldown_seconds=0)
    store._upsert("T4USD", "1h", df)

    out = store.get("T4USD", "1h")
    assert provider.calls == []
    assert len(out) == 30


def test_refresh_cooldown_throttles_repeated_attempts():
    """A closed market stays 'stale' forever; don't hammer the provider."""
    df = _hourly_bars(30, end=_closed_hours_ago(10))
    provider = ScriptedProvider(df)
    store = CandleStore(provider, refresh_cooldown_seconds=3600)
    store._upsert("T5USD", "1h", df)

    store.get("T5USD", "1h")
    store.get("T5USD", "1h")
    assert len(provider.calls) == 1
