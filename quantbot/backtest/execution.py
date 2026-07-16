"""Execution cost model: spread, slippage, commission.

Fill rules (deliberately pessimistic — a strategy must survive them):
- Signals form on a closed bar and execute at the NEXT bar's open
  (one full bar of latency; no same-bar fills, no look-ahead).
- Market orders (entries, stop exits, timeout exits) pay half the spread
  plus slippage proportional to current ATR.
- Take-profit limit orders fill exactly at the limit price (never better).
- If a bar's range touches both the stop and the take profit, the STOP
  is assumed to have been hit first.
"""
from __future__ import annotations

from dataclasses import dataclass

from quantbot.data.markets import SymbolSpec


@dataclass(frozen=True)
class CostModel:
    spread: float
    commission_pct: float
    slippage_atr_frac: float

    @classmethod
    def from_spec(cls, spec: SymbolSpec) -> "CostModel":
        return cls(
            spread=spec.spread,
            commission_pct=spec.commission_pct,
            slippage_atr_frac=spec.slippage_atr_frac,
        )

    def _slippage(self, atr: float) -> float:
        return max(atr, 0.0) * self.slippage_atr_frac

    def market_fill(self, direction: int, ref_price: float, atr: float) -> float:
        """Fill price for a market order. direction: +1 buying, -1 selling."""
        adverse = self.spread / 2.0 + self._slippage(atr)
        return ref_price + direction * adverse

    def limit_fill(self, price: float) -> float:
        return price

    def commission(self, qty: float, price: float) -> float:
        """One-way commission for a fill."""
        return abs(qty) * price * self.commission_pct / 2.0
