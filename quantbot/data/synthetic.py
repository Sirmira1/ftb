"""Synthetic market data: regime-switching geometric Brownian motion.

Used for offline development, deterministic unit tests, and stress-testing
strategies against known regimes (trend up / trend down / range / vol spike).
It is intentionally NOT used to claim performance — only real data counts.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from quantbot.data.provider import DataProvider, validate_ohlcv

# (drift per bar, vol per bar) by regime — tuned for hourly bars
REGIMES = {
    "trend_up": (0.00035, 0.0028),
    "trend_down": (-0.00035, 0.0030),
    "range": (0.0, 0.0018),
    "vol_spike": (0.0, 0.0085),
}
REGIME_KEYS = list(REGIMES)

BASE_PRICES = {
    "XAUUSD": 2400.0, "EURUSD": 1.09, "GBPUSD": 1.27, "USDJPY": 152.0,
    "BTCUSD": 65000.0, "ETHUSD": 3200.0, "SPY": 540.0, "QQQ": 470.0,
}


def generate_ohlcv(
    symbol: str = "XAUUSD",
    bars: int = 5000,
    timeframe: str = "1h",
    seed: int = 42,
    end: dt.datetime | None = None,
    regime_sequence: list[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    """Generate OHLCV bars. Deterministic for a given seed.

    ``regime_sequence`` lets tests force known conditions, e.g.
    ``[("trend_up", 500), ("range", 300)]``.
    """
    rng = np.random.default_rng(seed)
    base = BASE_PRICES.get(symbol.upper(), 100.0)

    if regime_sequence is None:
        regime_sequence = []
        remaining = bars
        while remaining > 0:
            length = int(rng.integers(120, 500))
            # Ranges and trends are common; vol spikes rare.
            regime = rng.choice(REGIME_KEYS, p=[0.3, 0.25, 0.4, 0.05])
            regime_sequence.append((str(regime), min(length, remaining)))
            remaining -= length

    drifts, vols = [], []
    for regime, length in regime_sequence:
        mu, sigma = REGIMES[regime]
        drifts.extend([mu] * length)
        vols.extend([sigma] * length)
    n = len(drifts)

    log_ret = np.array(drifts) + np.array(vols) * rng.standard_normal(n)
    close = base * np.exp(np.cumsum(log_ret))
    open_ = np.empty(n)
    open_[0] = base
    open_[1:] = close[:-1]

    # Intrabar range proportional to bar volatility
    span = np.abs(rng.standard_normal(n)) * np.array(vols) * close
    high = np.maximum(open_, close) + span * 0.6
    low = np.minimum(open_, close) - span * 0.6
    volume = rng.lognormal(mean=10.0, sigma=0.4, size=n) * (1 + 20 * np.array(vols))

    step = pd.Timedelta(timeframe.replace("m", "min") if timeframe.endswith("m") else timeframe)
    end = end or dt.datetime.now(dt.timezone.utc).replace(
        minute=0, second=0, microsecond=0, tzinfo=None)
    idx = pd.date_range(end=end, periods=n, freq=step)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    return validate_ohlcv(df, symbol)


class SyntheticProvider(DataProvider):
    """Provider facade over the generator (for offline mode)."""

    name = "synthetic"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fetch(self, symbol, timeframe, start=None, end=None, limit=None):
        bars = limit or 5000
        df = generate_ohlcv(symbol, bars=bars, timeframe=timeframe,
                            seed=self.seed + hash(symbol) % 1000, end=end)
        if start is not None:
            df = df[df.index >= pd.Timestamp(start)]
        return df
