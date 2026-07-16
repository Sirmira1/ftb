"""Tradeable market definitions.

Each symbol carries realistic execution-cost assumptions (spread,
commission, slippage) so backtests and paper trading never pretend
execution is free. Costs are deliberately slightly pessimistic —
if a strategy only works with optimistic fills, it doesn't work.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AssetClass(str, Enum):
    METAL = "metal"
    FOREX = "forex"
    CRYPTO = "crypto"
    EQUITY = "equity"


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str            # internal name, e.g. "XAUUSD"
    yahoo_ticker: str      # free data source ticker
    asset_class: AssetClass
    description: str
    spread: float          # typical full bid/ask spread, in price units
    commission_pct: float  # round-trip commission as fraction of notional
    slippage_atr_frac: float  # slippage per fill as a fraction of ATR(14)
    qty_step: float        # smallest tradeable increment (simulation)
    min_qty: float
    trades_24h: bool       # False => respect equity market hours in live scans


# NOTE: spreads are retail-broker typical values, reviewed 2025.
SYMBOLS: dict[str, SymbolSpec] = {
    "XAUUSD": SymbolSpec(
        "XAUUSD", "GC=F", AssetClass.METAL, "Gold / US Dollar",
        spread=0.40, commission_pct=0.0, slippage_atr_frac=0.03,
        qty_step=0.01, min_qty=0.01, trades_24h=True,
    ),
    "EURUSD": SymbolSpec(
        "EURUSD", "EURUSD=X", AssetClass.FOREX, "Euro / US Dollar",
        spread=0.00012, commission_pct=0.0, slippage_atr_frac=0.02,
        qty_step=1.0, min_qty=1000.0, trades_24h=True,
    ),
    "GBPUSD": SymbolSpec(
        "GBPUSD", "GBPUSD=X", AssetClass.FOREX, "British Pound / US Dollar",
        spread=0.00018, commission_pct=0.0, slippage_atr_frac=0.02,
        qty_step=1.0, min_qty=1000.0, trades_24h=True,
    ),
    "USDJPY": SymbolSpec(
        "USDJPY", "USDJPY=X", AssetClass.FOREX, "US Dollar / Japanese Yen",
        spread=0.015, commission_pct=0.0, slippage_atr_frac=0.02,
        qty_step=1.0, min_qty=1000.0, trades_24h=True,
    ),
    "BTCUSD": SymbolSpec(
        "BTCUSD", "BTC-USD", AssetClass.CRYPTO, "Bitcoin / US Dollar",
        spread=15.0, commission_pct=0.001, slippage_atr_frac=0.05,
        qty_step=0.0001, min_qty=0.0001, trades_24h=True,
    ),
    "ETHUSD": SymbolSpec(
        "ETHUSD", "ETH-USD", AssetClass.CRYPTO, "Ethereum / US Dollar",
        spread=1.2, commission_pct=0.001, slippage_atr_frac=0.05,
        qty_step=0.001, min_qty=0.001, trades_24h=True,
    ),
    "SPY": SymbolSpec(
        "SPY", "SPY", AssetClass.EQUITY, "S&P 500 ETF",
        spread=0.02, commission_pct=0.0, slippage_atr_frac=0.02,
        qty_step=1.0, min_qty=1.0, trades_24h=False,
    ),
    "QQQ": SymbolSpec(
        "QQQ", "QQQ", AssetClass.EQUITY, "Nasdaq-100 ETF",
        spread=0.02, commission_pct=0.0, slippage_atr_frac=0.02,
        qty_step=1.0, min_qty=1.0, trades_24h=False,
    ),
}


def get_spec(symbol: str) -> SymbolSpec:
    key = symbol.upper()
    if key not in SYMBOLS:
        raise KeyError(
            f"Unknown symbol {symbol!r}. Known: {', '.join(sorted(SYMBOLS))}"
        )
    return SYMBOLS[key]
