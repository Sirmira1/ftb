"""Candle cache backed by the database.

Avoids hammering the free data source: fetches are cached and only the
missing tail is requested on refresh.
"""
from __future__ import annotations

import datetime as dt
import logging

import pandas as pd
from sqlalchemy import delete, select

from quantbot.data.provider import DataError, DataProvider, timeframe_to_timedelta
from quantbot.db.database import init_db, session_scope
from quantbot.db.models import Candle

log = logging.getLogger(__name__)


class CandleStore:
    def __init__(self, provider: DataProvider, refresh_cooldown_seconds: int = 60):
        self.provider = provider
        # While a market is closed every call looks stale; don't re-ask the
        # provider more often than this (it would return the same bars anyway).
        self.refresh_cooldown = dt.timedelta(seconds=refresh_cooldown_seconds)
        self._last_refresh_attempt: dict[tuple[str, str], dt.datetime] = {}
        init_db()

    def load_cached(self, symbol: str, timeframe: str, limit: int | None = None) -> pd.DataFrame:
        with session_scope() as s:
            q = (
                select(Candle)
                .where(Candle.symbol == symbol, Candle.timeframe == timeframe)
                .order_by(Candle.ts.desc())
            )
            if limit:
                q = q.limit(limit)
            rows = list(s.scalars(q))
        if not rows:
            return pd.DataFrame()
        rows.reverse()
        df = pd.DataFrame(
            [
                {"ts": r.ts, "open": r.open, "high": r.high, "low": r.low,
                 "close": r.close, "volume": r.volume}
                for r in rows
            ]
        ).set_index("ts")
        df.index = pd.DatetimeIndex(df.index)
        return df

    def get(
        self, symbol: str, timeframe: str, limit: int = 2000, refresh: bool = True
    ) -> pd.DataFrame:
        """Return up-to-date bars, fetching only what the cache is missing."""
        cached = self.load_cached(symbol, timeframe, limit=limit)
        bar = timeframe_to_timedelta(timeframe)
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

        # Providers return closed bars only: the last bar opened at T and
        # closed at T+bar, so a newer closed bar can exist only from T+2*bar.
        stale = cached.empty or (now - cached.index[-1].to_pydatetime()) >= 2 * bar
        last_attempt = self._last_refresh_attempt.get((symbol, timeframe))
        throttled = last_attempt is not None and (now - last_attempt) < self.refresh_cooldown

        if refresh and stale and not throttled:
            self._last_refresh_attempt[(symbol, timeframe)] = now
            start = None if cached.empty else cached.index[-1].to_pydatetime() - bar
            try:
                fresh = self.provider.fetch(symbol, timeframe, start=start, limit=limit)
            except DataError as exc:
                if cached.empty:
                    raise
                # Stale-but-valid beats an error: a transient feed problem must
                # not blank out a scan backed by hundreds of good cached bars.
                log.warning("Refresh failed for %s %s — serving %d cached bars (%s)",
                            symbol, timeframe, len(cached), exc)
            else:
                self._upsert(symbol, timeframe, fresh)
                cached = self.load_cached(symbol, timeframe, limit=limit)
        return cached.tail(limit)

    def _upsert(self, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        with session_scope() as s:
            # Replace the overlapping window, then insert fresh rows.
            s.execute(
                delete(Candle).where(
                    Candle.symbol == symbol,
                    Candle.timeframe == timeframe,
                    Candle.ts >= df.index[0].to_pydatetime(),
                )
            )
            s.add_all(
                Candle(
                    symbol=symbol, timeframe=timeframe, ts=ts.to_pydatetime(),
                    open=float(r["open"]), high=float(r["high"]),
                    low=float(r["low"]), close=float(r["close"]),
                    volume=float(r["volume"]),
                )
                for ts, r in df.iterrows()
            )
        log.debug("Cached %d bars for %s %s", len(df), symbol, timeframe)
