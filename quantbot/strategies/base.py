"""Strategy interface.

Contract every strategy must honor:
- ``prepare(df)`` adds indicator columns; it must be causal (no look-ahead).
- ``signal_at(prepared, i)`` may only use rows ``<= i`` (the engine treats
  bar ``i`` as just closed and will execute at bar ``i+1``'s open).
- Every Signal MUST carry a stop loss, a take profit, and a max holding
  time. The risk engine rejects anything without them.
- Every Signal carries human-readable ``reasons`` so each trade can be
  explained on the dashboard.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Signal:
    symbol: str
    direction: int              # +1 long, -1 short
    strategy: str
    confidence: float           # 0..1, used by the market scanner to rank
    entry_hint: float           # last close when the signal formed
    stop_loss: float
    take_profit: float
    max_holding_bars: int
    reasons: list[str] = field(default_factory=list)
    trail_atr_mult: float | None = None  # optional ATR trailing stop
    ts: pd.Timestamp | None = None

    def risk_reward(self) -> float:
        risk = abs(self.entry_hint - self.stop_loss)
        reward = abs(self.take_profit - self.entry_hint)
        return reward / risk if risk > 0 else 0.0

    def is_sane(self) -> bool:
        if self.direction not in (-1, 1):
            return False
        if self.direction == 1:
            return self.stop_loss < self.entry_hint < self.take_profit
        return self.take_profit < self.entry_hint < self.stop_loss


class Strategy(ABC):
    name: str = "base"
    description: str = ""
    warmup_bars: int = 210  # bars needed before the first valid signal

    @abstractmethod
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of df with the indicator columns this strategy needs."""

    @abstractmethod
    def signal_at(self, prepared: pd.DataFrame, i: int) -> Signal | None:
        """Signal at closed bar ``i`` (rows > i must never be touched)."""

    def latest_signal(self, df: pd.DataFrame) -> Signal | None:
        prepared = self.prepare(df)
        return self.signal_at(prepared, len(prepared) - 1)
