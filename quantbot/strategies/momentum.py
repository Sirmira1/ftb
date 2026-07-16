"""Momentum / breakout strategy.

Hunts range expansions: a close beyond the prior 20-bar extreme, backed
by above-average volume and expanding volatility. Rides winners with an
ATR trailing stop instead of a fixed target.

Entry logic (long; shorts mirrored):
- Breakout: close above the prior 20-bar high (Donchian).
- Participation: volume > 1.3 x its 20-bar average (skipped for FX where
  Yahoo reports no volume).
- Expansion: ATR(5) > 1.15 x ATR(20) — volatility is waking up, not dying.
- Stop: 2 x ATR. Target: 4 x ATR. Trailing stop: 2 x ATR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantbot.indicators import atr, donchian, sma
from quantbot.strategies.base import Signal, Strategy


class MomentumBreakout(Strategy):
    name = "momentum"
    description = "Donchian breakout with volume + volatility-expansion confirmation, ATR trailing stop"
    warmup_bars = 210

    def __init__(self, channel: int = 20, vol_mult: float = 1.3,
                 expansion: float = 1.15, stop_atr: float = 2.0, target_atr: float = 4.0):
        self.channel, self.vol_mult = channel, vol_mult
        self.expansion, self.stop_atr, self.target_atr = expansion, stop_atr, target_atr

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out = out.join(donchian(df, self.channel))
        out["atr"] = atr(df, 14)
        out["atr_fast"] = atr(df, 5)
        out["atr_slow"] = atr(df, 20)
        out["vol_sma"] = sma(df["volume"], 20)
        return out

    def signal_at(self, p: pd.DataFrame, i: int) -> Signal | None:
        if i < self.warmup_bars:
            return None
        row = p.iloc[i]
        needed = [row["dc_upper"], row["dc_lower"], row["atr"], row["atr_fast"], row["atr_slow"]]
        if any(not np.isfinite(v) for v in needed) or row["atr"] <= 0:
            return None

        close = float(row["close"])
        has_volume = np.isfinite(row["vol_sma"]) and row["vol_sma"] > 0
        volume_ok = (not has_volume) or (row["volume"] >= self.vol_mult * row["vol_sma"])
        expanding = row["atr_fast"] >= self.expansion * row["atr_slow"]

        direction = 0
        if close > row["dc_upper"] and volume_ok and expanding:
            direction = 1
        elif close < row["dc_lower"] and volume_ok and expanding:
            direction = -1
        if direction == 0:
            return None

        a = float(row["atr"])
        stop = close - direction * self.stop_atr * a
        target = close + direction * self.target_atr * a

        expansion_ratio = float(row["atr_fast"] / row["atr_slow"])
        confidence = 0.45 + min(expansion_ratio - self.expansion, 0.5) * 0.6
        if has_volume and row["volume"] > 0:
            confidence += min(float(row["volume"] / row["vol_sma"]) - 1.0, 1.0) * 0.1

        side = "long" if direction == 1 else "short"
        vol_note = (f"Volume {row['volume'] / row['vol_sma']:.1f}x its 20-bar average"
                    if has_volume else "Volume data unavailable for this market (check skipped)")
        return Signal(
            symbol="", direction=direction, strategy=self.name,
            confidence=round(min(confidence, 0.95), 2), entry_hint=close,
            stop_loss=stop, take_profit=target, max_holding_bars=72,
            trail_atr_mult=self.stop_atr, ts=p.index[i],
            reasons=[
                f"{side.capitalize()} breakout of the prior {self.channel}-bar "
                f"{'high' if direction == 1 else 'low'}",
                vol_note,
                f"Volatility expanding: ATR(5) {expansion_ratio:.2f}x ATR(20)",
                f"Stop {self.stop_atr:.0f}x ATR, target {self.target_atr:.0f}x ATR, "
                f"trailing {self.stop_atr:.0f}x ATR",
            ],
        )
