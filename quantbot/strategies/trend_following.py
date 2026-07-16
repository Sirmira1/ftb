"""Trend-following strategy.

Entry logic (long; shorts are mirrored):
- Structural trend filter: close above EMA200 and EMA200 rising
  (a higher-timeframe trend proxy that avoids fighting the tide).
- Trigger: EMA21 crossed above EMA55 within the last 3 bars.
- Momentum confirmation: RSI(14) > 52.
- Trend strength: ADX(14) >= 20.
- Stop: 2 x ATR(14). Target: 2.25 x the stop distance (R:R 2.25).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantbot.indicators import adx, atr, ema, rsi
from quantbot.strategies.base import Signal, Strategy


class TrendFollowing(Strategy):
    name = "trend_following"
    description = "EMA crossover with EMA200 trend filter, ADX strength and RSI confirmation"
    warmup_bars = 210

    def __init__(self, fast: int = 21, slow: int = 55, trend: int = 200,
                 adx_min: float = 20.0, atr_mult: float = 2.0, rr: float = 2.25):
        self.fast, self.slow, self.trend = fast, slow, trend
        self.adx_min, self.atr_mult, self.rr = adx_min, atr_mult, rr

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ema_fast"] = ema(df["close"], self.fast)
        out["ema_slow"] = ema(df["close"], self.slow)
        out["ema_trend"] = ema(df["close"], self.trend)
        out["trend_slope"] = out["ema_trend"].diff(10)
        out["rsi"] = rsi(df["close"], 14)
        out["atr"] = atr(df, 14)
        out["adx"] = adx(df, 14)["adx"]
        out["cross_up"] = (out["ema_fast"] > out["ema_slow"]) & (
            out["ema_fast"].shift(1) <= out["ema_slow"].shift(1))
        out["cross_dn"] = (out["ema_fast"] < out["ema_slow"]) & (
            out["ema_fast"].shift(1) >= out["ema_slow"].shift(1))
        return out

    def signal_at(self, p: pd.DataFrame, i: int) -> Signal | None:
        if i < self.warmup_bars:
            return None
        row = p.iloc[i]
        needed = [row["ema_fast"], row["ema_slow"], row["ema_trend"],
                  row["adx"], row["atr"], row["rsi"]]
        if any(not np.isfinite(v) for v in needed) or row["atr"] <= 0:
            return None
        if row["adx"] < self.adx_min:
            return None

        close = float(row["close"])
        recent = p.iloc[max(0, i - 2): i + 1]

        direction = 0
        if (recent["cross_up"].any() and close > row["ema_trend"]
                and row["trend_slope"] > 0 and row["rsi"] > 52):
            direction = 1
        elif (recent["cross_dn"].any() and close < row["ema_trend"]
              and row["trend_slope"] < 0 and row["rsi"] < 48):
            direction = -1
        if direction == 0:
            return None

        stop_dist = self.atr_mult * float(row["atr"])
        stop = close - direction * stop_dist
        target = close + direction * stop_dist * self.rr

        adx_conf = min((float(row["adx"]) - self.adx_min) / 20.0, 1.0)
        confidence = 0.5 + 0.4 * adx_conf

        side = "long" if direction == 1 else "short"
        return Signal(
            symbol="", direction=direction, strategy=self.name,
            confidence=round(confidence, 2), entry_hint=close,
            stop_loss=stop, take_profit=target, max_holding_bars=96,
            ts=p.index[i],
            reasons=[
                f"Trend filter: price {'above' if direction == 1 else 'below'} rising EMA{self.trend}"
                if direction == 1 else f"Trend filter: price below falling EMA{self.trend}",
                f"EMA{self.fast}/{self.slow} crossed {'up' if direction == 1 else 'down'} within last 3 bars",
                f"ADX {row['adx']:.1f} confirms trend strength (min {self.adx_min:.0f})",
                f"RSI {row['rsi']:.1f} confirms {side} momentum",
                f"Stop {self.atr_mult:.1f}x ATR = {stop:.5g}, target {target:.5g} (R:R {self.rr:.2f})",
            ],
        )
