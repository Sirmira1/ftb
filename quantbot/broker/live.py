"""Live broker gate.

There is intentionally NO working live-order code in this repository.
Connecting real money requires three independent things, all of which are
checked here and none of which can be faked by a config typo:

1. A passing paper-trading readiness report (30+ days, positive
   expectancy, drawdown within limits — see quantbot/paper/readiness.py).
2. QB_LIVE_TRADING_ENABLED=true
3. QB_LIVE_CONFIRM set to the exact phrase in quantbot/config.py.

Once those pass, implement a subclass of LiveBrokerAdapter for your broker
(OANDA, Alpaca, Interactive Brokers, a ccxt exchange, ...) and wire it in.
Store API keys ONLY through quantbot/security/crypto.py (encrypted at rest).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from quantbot.config import LIVE_CONFIRM_PHRASE, get_settings
from quantbot.paper.readiness import evaluate_readiness


class LiveTradingBlocked(RuntimeError):
    pass


class LiveBrokerAdapter(ABC):
    """Implement this against your real broker's API."""

    @abstractmethod
    def submit_order(self, symbol: str, direction: int, qty: float,
                     stop_loss: float, take_profit: float) -> str: ...

    @abstractmethod
    def close_position(self, symbol: str) -> None: ...

    @abstractmethod
    def account_equity(self) -> float: ...


def assert_live_trading_allowed() -> None:
    """Raises LiveTradingBlocked with a precise reason unless every gate passes."""
    settings = get_settings()
    if not settings.live_trading_enabled:
        raise LiveTradingBlocked(
            "Live trading is disabled (QB_LIVE_TRADING_ENABLED=false).")
    if settings.live_confirm != LIVE_CONFIRM_PHRASE:
        raise LiveTradingBlocked(
            "QB_LIVE_CONFIRM does not match the required confirmation phrase "
            f"(expected exactly: {LIVE_CONFIRM_PHRASE!r}).")
    report = evaluate_readiness()
    if not report["ready_for_live"]:
        raise LiveTradingBlocked(
            "Paper-trading validation has not passed:\n" + report["recommendation"])
