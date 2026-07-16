"""Market scanner: compares all configured markets and ranks where the
risk/reward currently looks best.

Score = signal confidence x capped risk/reward x regime fit. No signal,
no score — most scans should find nothing, and that is correct behavior.
"""
from __future__ import annotations

import logging

from quantbot.data.markets import get_spec
from quantbot.data.provider import DataError
from quantbot.strategies.selector import StrategySelector

log = logging.getLogger(__name__)


def scan_markets(store, symbols: list[str], timeframe: str,
                 selector: StrategySelector | None = None, limit: int = 450) -> list[dict]:
    selector = selector or StrategySelector()
    results: list[dict] = []
    for symbol in symbols:
        entry: dict = {"symbol": symbol}
        try:
            spec = get_spec(symbol)
            df = store.get(symbol, timeframe, limit=limit)
            entry["description"] = spec.description
            entry.update(selector.regime_now(df))
            entry["last_close"] = float(df["close"].iloc[-1])
            entry["last_bar"] = df.index[-1].isoformat()

            signal = selector.latest_signal(df)
            if signal is not None:
                signal.symbol = symbol
                rr = signal.risk_reward()
                entry["signal"] = {
                    "direction": "long" if signal.direction == 1 else "short",
                    "strategy": signal.strategy,
                    "confidence": signal.confidence,
                    "risk_reward": round(rr, 2),
                    "entry_hint": signal.entry_hint,
                    "stop_loss": signal.stop_loss,
                    "take_profit": signal.take_profit,
                    "reasons": signal.reasons,
                }
                entry["score"] = round(signal.confidence * min(rr, 3.0) / 3.0, 3)
            else:
                entry["signal"] = None
                entry["score"] = 0.0
        except (DataError, KeyError) as exc:
            entry["error"] = str(exc)
            entry["score"] = 0.0
            log.warning("Scan failed for %s: %s", symbol, exc)
        results.append(entry)

    results.sort(key=lambda e: e.get("score", 0.0), reverse=True)
    return results
