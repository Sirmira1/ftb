"""Mean-reversion strategy.

Only trades RANGING markets (ADX < 20) where reversion to the mean is
statistically favorable, and only when the reward to the Bollinger
mid-band still clears the minimum R:R after a volatility-based stop.

Entry logic (long; shorts mirrored):
- Regime: ADX(14) < 20 (no trend to fight).
- Stretch: close below the lower Bollinger band (z-score <= -2).
- Exhaustion turning: RSI(14) < 32 and rising vs the previous bar.
- Stop: 1.2 x ATR beyond entry. Target: the Bollinger mid-band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantbot.indicators import adx, atr, bollinger, rsi, vwap
from quantbot.strategies.base import Signal, Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"
    description = "Bollinger + RSI reversion to the mean in ranging (low ADX) markets"
    warmup_bars = 210

    def __init__(self, adx_max: float = 20.0, rsi_low: float = 32.0,
                 rsi_high: float = 68.0, stop_atr: float = 1.2, min_rr: float = 1.5):
        self.adx_max, self.rsi_low, self.rsi_high = adx_max, rsi_low, rsi_high
        self.stop_atr, self.min_rr = stop_atr, min_rr

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out = out.join(bollinger(df["close"], 20, 2.0))
        out["rsi"] = rsi(df["close"], 14)
        out["atr"] = atr(df, 14)
        out["adx"] = adx(df, 14)["adx"]
        out["vwap"] = vwap(df, 24)
        return out

    def signal_at(self, p: pd.DataFrame, i: int) -> Signal | None:
        if i < self.warmup_bars:
            return None
        row, prev = p.iloc[i], p.iloc[i - 1]
        needed = [row["bb_mid"], row["bb_zscore"], row["rsi"], row["atr"], row["adx"]]
        if any(not np.isfinite(v) for v in needed) or row["atr"] <= 0:
            return None
        if row["adx"] >= self.adx_max:
            return None  # trending market: reversion has no edge

        close = float(row["close"])
        z = float(row["bb_zscore"])

        direction = 0
        if z <= -2.0 and row["rsi"] < self.rsi_low and row["rsi"] > prev["rsi"]:
            direction = 1
        elif z >= 2.0 and row["rsi"] > self.rsi_high and row["rsi"] < prev["rsi"]:
            direction = -1
        if direction == 0:
            return None

        stop = close - direction * self.stop_atr * float(row["atr"])
        target = float(row["bb_mid"])  # the mean we are reverting to

        risk = abs(close - stop)
        reward = abs(target - close)
        if risk <= 0 or reward / risk < self.min_rr:
            return None  # not statistically worth taking

        confidence = 0.45 + min(abs(z) - 2.0, 1.0) * 0.25 \
            + (0.1 if (direction == 1) == (close < row["vwap"]) else 0.0)

        side = "long" if direction == 1 else "short"
        return Signal(
            symbol="", direction=direction, strategy=self.name,
            confidence=round(min(confidence, 0.95), 2), entry_hint=close,
            stop_loss=stop, take_profit=target, max_holding_bars=48,
            ts=p.index[i],
            reasons=[
                f"Ranging market: ADX {row['adx']:.1f} < {self.adx_max:.0f}",
                f"Price stretched {abs(z):.1f} std devs {'below' if direction == 1 else 'above'} the 20-bar mean",
                f"RSI {row['rsi']:.1f} {'recovering from oversold' if direction == 1 else 'rolling over from overbought'}",
                f"{side.capitalize()} back to the mean at {target:.5g}; stop {stop:.5g} "
                f"({self.stop_atr:.1f}x ATR), R:R {reward / risk:.2f}",
            ],
        )
