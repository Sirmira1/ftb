"""Paper trading engine: real market data, virtual money, identical rules.

Uses the same strategies, the same risk engine and the same cost model as
the backtester. Every closed bar is processed exactly once. All state is
persisted so a restart resumes the session instead of resetting it.
"""
from __future__ import annotations

import datetime as dt
import logging
import time

import numpy as np
import pandas as pd

from quantbot.backtest.engine import Position, Trade
from quantbot.backtest.execution import CostModel
from quantbot.config import get_settings
from quantbot.data.markets import get_spec
from quantbot.data.provider import DataError
from quantbot.data.store import CandleStore
from quantbot.data.yahoo import make_provider
from quantbot.db.database import init_db, session_scope
from quantbot.db.models import (
    AccountSnapshot,
    BotRun,
    EquityPoint,
    RiskEventRecord,
    TradeRecord,
)
from quantbot.indicators import atr as atr_ind, volatility_percentile
from quantbot.notify.notifier import Notifier, NullNotifier
from quantbot.risk.engine import RiskEngine, RiskLimits, RiskState
from quantbot.scanner import scan_markets
from quantbot.strategies.selector import StrategySelector

log = logging.getLogger(__name__)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class PaperTrader:
    def __init__(self, settings=None, provider=None, notifier: Notifier | None = None):
        self.settings = settings or get_settings()
        self.provider = provider or make_provider(self.settings.data_provider)
        self.store = CandleStore(self.provider)
        self.selector = StrategySelector()
        self.notifier = notifier or NullNotifier()
        self.symbols = self.settings.symbol_list
        self.timeframe = self.settings.timeframe

        self.cash = self.settings.paper_starting_balance
        self.positions: dict[str, Position] = {}
        self.position_db_ids: dict[str, int] = {}
        self.last_bar_ts: dict[str, pd.Timestamp] = {}
        self.last_close: dict[str, float] = {}
        self._persisted_events = 0

        limits = RiskLimits.from_settings(self.settings)
        self.risk = RiskEngine(limits, self.cash)

        self.ml_filters: dict[str, object] = {}
        if self.settings.ml_filter_enabled:
            from quantbot.ml.model import TradeFilterModel

            for symbol in self.symbols:
                model = TradeFilterModel.load(symbol)
                if model is not None:
                    model.threshold = self.settings.ml_threshold
                    self.ml_filters[symbol] = model
                    log.info("ML filter active for %s (%s)", symbol, model.version)

        init_db()
        self.run_id = self._resume_or_create_run()

    # ------------------------------------------------------------------ #
    # Account
    # ------------------------------------------------------------------ #
    def equity(self) -> float:
        unrealized = sum(
            pos.unrealized(self.last_close.get(sym, pos.entry_price))
            for sym, pos in self.positions.items()
        )
        return self.cash + unrealized

    def status(self) -> dict:
        equity = self.equity()
        day_anchor = self.risk.day_start_equity or equity
        return {
            "mode": "paper",
            "run_id": self.run_id,
            "equity": round(equity, 2),
            "cash": round(self.cash, 2),
            "daily_pnl": round(equity - day_anchor, 2),
            "daily_pnl_pct": round((equity / day_anchor - 1.0) * 100, 3) if day_anchor else 0.0,
            "open_positions": [self._position_dict(s, p) for s, p in self.positions.items()],
            "risk": self.risk.snapshot(),
            "symbols": self.symbols,
            "timeframe": self.timeframe,
        }

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self, poll_seconds: int = 300, max_steps: int | None = None) -> None:
        self.notifier.notify(
            "Paper trading started",
            f"Symbols: {', '.join(self.symbols)} | timeframe {self.timeframe} | "
            f"equity {self.equity():,.2f}",
        )
        steps = 0
        while max_steps is None or steps < max_steps:
            try:
                self.step()
            except Exception:
                log.exception("Paper trading step failed")
                self.notifier.notify("Paper trading step failed",
                                     "See logs for the traceback.", "warning")
            steps += 1
            if max_steps is None or steps < max_steps:
                time.sleep(poll_seconds)

    def step(self) -> dict:
        """One full cycle: update data, manage positions, scan, persist."""
        now = _utcnow()
        frames: dict[str, pd.DataFrame] = {}
        max_vol_pct: float | None = None
        max_gap: float | None = None

        for symbol in self.symbols:
            try:
                df = self.store.get(symbol, self.timeframe, limit=450)
            except DataError as exc:
                log.warning("No data for %s: %s", symbol, exc)
                continue
            frames[symbol] = df
            self.last_close[symbol] = float(df["close"].iloc[-1])

            atr14 = atr_ind(df, 14)
            vp = volatility_percentile(atr14, 200).iloc[-1]
            if np.isfinite(vp):
                max_vol_pct = max(max_vol_pct or 0.0, float(vp))
            if len(df) >= 2 and np.isfinite(atr14.iloc[-1]) and atr14.iloc[-1] > 0:
                gap = abs(df["open"].iloc[-1] - df["close"].iloc[-2]) / float(atr14.iloc[-1])
                max_gap = max(max_gap or 0.0, float(gap))

            self._manage_position(symbol, df, now)

        equity = self.equity()
        self.risk.on_bar(now, equity, atr_percentile=max_vol_pct, gap_in_atr=max_gap)

        opened = self._scan_and_enter(frames, now) if self.risk.state == RiskState.ACTIVE else 0

        self._persist_equity(now, equity)
        self._persist_risk_events()
        self._persist_snapshot(now)

        summary = {
            "ts": now.isoformat(), "equity": round(equity, 2),
            "open_positions": len(self.positions), "new_positions": opened,
            "risk_state": self.risk.state.value, "symbols_ok": len(frames),
        }
        log.info("step: %s", summary)
        return summary

    # ------------------------------------------------------------------ #
    # Position management (same conservative rules as the backtester)
    # ------------------------------------------------------------------ #
    def _manage_position(self, symbol: str, df: pd.DataFrame, now: dt.datetime) -> None:
        last_seen = self.last_bar_ts.get(symbol)
        new_bars = df[df.index > last_seen] if last_seen is not None else df.tail(1)
        self.last_bar_ts[symbol] = df.index[-1]

        pos = self.positions.get(symbol)
        if pos is None or new_bars.empty:
            return

        costs = CostModel.from_spec(get_spec(symbol))
        atr14 = atr_ind(df, 14)

        for ts, bar in new_bars.iterrows():
            pos.bars_held += 1
            d = pos.direction
            bar_atr = float(atr14.loc[ts]) if ts in atr14.index and np.isfinite(atr14.loc[ts]) else 0.0

            stop_hit = bar["low"] <= pos.stop_loss if d == 1 else bar["high"] >= pos.stop_loss
            tp_hit = bar["high"] >= pos.take_profit if d == 1 else bar["low"] <= pos.take_profit

            exit_price = exit_reason = None
            if stop_hit:  # stop always wins ambiguity
                raw = pos.stop_loss
                if d == 1 and bar["open"] < raw:
                    raw = float(bar["open"])  # gapped through the stop
                elif d == -1 and bar["open"] > raw:
                    raw = float(bar["open"])
                exit_price = costs.market_fill(-d, raw, bar_atr)
                exit_reason = "stop_loss"
            elif tp_hit:
                exit_price = costs.limit_fill(pos.take_profit)
                exit_reason = "take_profit"
            elif pos.bars_held >= pos.max_holding_bars:
                exit_price = costs.market_fill(-d, float(bar["close"]), bar_atr)
                exit_reason = "max_holding_time"

            if exit_price is not None:
                self._close_position(symbol, pos, exit_price, exit_reason, ts, costs)
                return
            if pos.trail_atr_mult and bar_atr > 0:
                if d == 1:
                    pos.stop_loss = max(pos.stop_loss, float(bar["close"]) - pos.trail_atr_mult * bar_atr)
                else:
                    pos.stop_loss = min(pos.stop_loss, float(bar["close"]) + pos.trail_atr_mult * bar_atr)

    def _close_position(self, symbol: str, pos: Position, exit_price: float,
                        exit_reason: str, ts, costs: CostModel) -> None:
        exit_fee = costs.commission(pos.qty, exit_price)
        gross = pos.direction * (exit_price - pos.entry_price) * pos.qty
        self.cash += gross - exit_fee
        pnl = gross - exit_fee - pos.entry_fees

        trade = Trade(
            symbol=symbol, strategy=pos.strategy, direction=pos.direction, qty=pos.qty,
            entry_time=pos.entry_time, entry_price=pos.entry_price,
            stop_loss=pos.stop_loss, take_profit=pos.take_profit,
            exit_time=ts, exit_price=exit_price, exit_reason=exit_reason,
            pnl=pnl, fees=exit_fee + pos.entry_fees,
            risk_amount=pos.risk_amount, reasons=pos.reasons,
        )
        del self.positions[symbol]
        self.risk.on_trade_closed(pnl, ts=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts)
        self.selector.record_result(pos.strategy, trade.r_multiple)
        self._persist_close(symbol, trade)

        severity = "warning" if pnl < -0.9 * pos.risk_amount else "info"
        self.notifier.notify(
            f"Closed {symbol} {'LONG' if pos.direction == 1 else 'SHORT'} ({exit_reason})",
            f"P&L {pnl:+,.2f} ({trade.r_multiple:+.2f}R) | equity {self.equity():,.2f}",
            severity,
        )

    # ------------------------------------------------------------------ #
    # Entries
    # ------------------------------------------------------------------ #
    def _scan_and_enter(self, frames: dict[str, pd.DataFrame], now: dt.datetime) -> int:
        candidates = []
        for symbol, df in frames.items():
            if symbol in self.positions:
                continue
            signal = self.selector.latest_signal(df)
            if signal is not None:
                signal.symbol = symbol
                candidates.append(signal)
        # Best opportunities first (confidence x capped R:R) — this is how
        # the bot "compares markets and picks the best risk/reward".
        candidates.sort(key=lambda s: s.confidence * min(s.risk_reward(), 3.0), reverse=True)

        opened = 0
        for signal in candidates:
            spec = get_spec(signal.symbol)
            if not self._ml_allows(signal, frames[signal.symbol]):
                continue
            open_risk = sum(p.risk_amount for p in self.positions.values())
            decision = self.risk.evaluate_entry(
                signal, self.equity(), open_risk=open_risk,
                open_positions=len(self.positions), spec=spec, ts=now)
            if not decision.approved:
                log.info("Signal on %s rejected: %s", signal.symbol, "; ".join(decision.reasons))
                continue

            costs = CostModel.from_spec(spec)
            df = frames[signal.symbol]
            bar_atr = float(atr_ind(df, 14).iloc[-1])
            fill = costs.market_fill(signal.direction, float(df["close"].iloc[-1]), bar_atr)
            fee = costs.commission(decision.qty, fill)
            self.cash -= fee

            pos = Position(
                symbol=signal.symbol, strategy=signal.strategy, direction=signal.direction,
                qty=decision.qty, entry_time=df.index[-1], entry_price=fill,
                stop_loss=signal.stop_loss, take_profit=signal.take_profit,
                max_holding_bars=signal.max_holding_bars,
                risk_amount=decision.risk_amount,
                reasons=signal.reasons + decision.reasons,
                trail_atr_mult=signal.trail_atr_mult, entry_fees=fee,
            )
            self.positions[signal.symbol] = pos
            self._persist_open(signal.symbol, pos)
            opened += 1
            self.notifier.notify(
                f"Opened {signal.symbol} {'LONG' if signal.direction == 1 else 'SHORT'} ({signal.strategy})",
                "\n".join(f"- {r}" for r in pos.reasons),
            )
        return opened

    def _ml_allows(self, signal, df: pd.DataFrame) -> bool:
        """Optional ML veto. The model can only block trades, never create them."""
        model = self.ml_filters.get(signal.symbol)
        if model is None:
            return True
        try:
            ok, prob = model.allows(df, signal.direction)
        except Exception as exc:
            log.warning("ML filter failed for %s (%s) — allowing trade", signal.symbol, exc)
            return True
        from quantbot.db.models import MLPredictionRecord

        with session_scope() as s:
            s.add(MLPredictionRecord(
                symbol=signal.symbol, model_version=model.version, probability=prob,
                decision="allow" if ok else "veto",
                features={"direction": signal.direction, "strategy": signal.strategy}))
        if ok:
            signal.reasons.append(f"ML filter: P(profitable long)={prob:.2f} — allowed")
        else:
            log.info("ML filter vetoed %s %s (p=%.2f)", signal.symbol,
                     "long" if signal.direction == 1 else "short", prob)
        return ok

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _resume_or_create_run(self) -> int:
        with session_scope() as s:
            run = (
                s.query(BotRun)
                .filter(BotRun.mode == "paper", BotRun.status == "running")
                .order_by(BotRun.id.desc())
                .first()
            )
            if run is not None:
                snap = (
                    s.query(AccountSnapshot)
                    .filter(AccountSnapshot.run_id == run.id)
                    .order_by(AccountSnapshot.id.desc())
                    .first()
                )
                if snap is not None:
                    self._restore(snap)
                    log.info("Resumed paper run %d at equity %.2f", run.id, snap.equity)
                return run.id
            run = BotRun(mode="paper", config={
                "symbols": self.symbols, "timeframe": self.timeframe,
                "starting_balance": self.settings.paper_starting_balance,
                "risk": {"per_trade": self.settings.risk_per_trade,
                         "daily_loss_limit": self.settings.daily_loss_limit,
                         "max_drawdown": self.settings.max_drawdown},
            })
            s.add(run)
            s.flush()
            return run.id

    def _restore(self, snap: AccountSnapshot) -> None:
        self.cash = snap.cash
        self.risk.peak_equity = snap.peak_equity
        self.risk.day_start_equity = snap.day_start_equity
        try:
            self.risk.current_day = dt.date.fromisoformat(snap.day)
        except ValueError:
            pass
        rs = snap.risk_state or {}
        self.risk.consecutive_losses = rs.get("consecutive_losses", 0)
        if rs.get("state") in [s.value for s in RiskState]:
            self.risk.state = RiskState(rs["state"])
        for p in snap.open_positions or []:
            pos = Position(
                symbol=p["symbol"], strategy=p["strategy"], direction=p["direction"],
                qty=p["qty"], entry_time=pd.Timestamp(p["entry_time"]),
                entry_price=p["entry_price"], stop_loss=p["stop_loss"],
                take_profit=p["take_profit"], max_holding_bars=p["max_holding_bars"],
                risk_amount=p["risk_amount"], reasons=p.get("reasons", []),
                trail_atr_mult=p.get("trail_atr_mult"), bars_held=p.get("bars_held", 0),
                entry_fees=p.get("entry_fees", 0.0),
            )
            self.positions[p["symbol"]] = pos
            if p.get("db_id"):
                self.position_db_ids[p["symbol"]] = p["db_id"]

    def _position_dict(self, symbol: str, pos: Position) -> dict:
        return {
            "symbol": symbol, "strategy": pos.strategy, "direction": pos.direction,
            "qty": pos.qty, "entry_time": str(pos.entry_time), "entry_price": pos.entry_price,
            "stop_loss": pos.stop_loss, "take_profit": pos.take_profit,
            "max_holding_bars": pos.max_holding_bars, "bars_held": pos.bars_held,
            "risk_amount": pos.risk_amount, "reasons": pos.reasons,
            "trail_atr_mult": pos.trail_atr_mult, "entry_fees": pos.entry_fees,
            "unrealized": round(pos.unrealized(self.last_close.get(symbol, pos.entry_price)), 2),
            "db_id": self.position_db_ids.get(symbol),
        }

    def _persist_open(self, symbol: str, pos: Position) -> None:
        with session_scope() as s:
            rec = TradeRecord(
                run_id=self.run_id, mode="paper", symbol=symbol, strategy=pos.strategy,
                direction=pos.direction, qty=pos.qty,
                entry_time=pos.entry_time.to_pydatetime(), entry_price=pos.entry_price,
                stop_loss=pos.stop_loss, take_profit=pos.take_profit,
                fees=pos.entry_fees, risk_amount=pos.risk_amount, reasons=pos.reasons,
            )
            s.add(rec)
            s.flush()
            self.position_db_ids[symbol] = rec.id

    def _persist_close(self, symbol: str, trade: Trade) -> None:
        db_id = self.position_db_ids.pop(symbol, None)
        with session_scope() as s:
            rec = s.get(TradeRecord, db_id) if db_id else None
            if rec is None:
                return
            rec.exit_time = trade.exit_time.to_pydatetime() if hasattr(trade.exit_time, "to_pydatetime") else trade.exit_time
            rec.exit_price = trade.exit_price
            rec.exit_reason = trade.exit_reason
            rec.pnl = trade.pnl
            rec.fees = trade.fees
            rec.stop_loss = trade.stop_loss  # trailing may have moved it

    def _persist_equity(self, ts: dt.datetime, equity: float) -> None:
        dd = 1.0 - equity / self.risk.peak_equity if self.risk.peak_equity > 0 else 0.0
        with session_scope() as s:
            s.add(EquityPoint(run_id=self.run_id, ts=ts, equity=equity, drawdown=max(dd, 0.0)))

    def _persist_risk_events(self) -> None:
        new = self.risk.events[self._persisted_events:]
        if not new:
            return
        with session_scope() as s:
            s.add_all(
                RiskEventRecord(run_id=self.run_id, ts=e.ts, event_type=e.event_type,
                                severity=e.severity, message=e.message, details=e.details)
                for e in new
            )
        for e in new:
            if e.severity in ("warning", "critical"):
                self.notifier.notify(f"Risk event: {e.event_type}", e.message, e.severity)
        self._persisted_events = len(self.risk.events)

    def _persist_snapshot(self, ts: dt.datetime) -> None:
        with session_scope() as s:
            s.add(AccountSnapshot(
                run_id=self.run_id, ts=ts, equity=self.equity(), cash=self.cash,
                peak_equity=self.risk.peak_equity, day_start_equity=self.risk.day_start_equity,
                day=str(self.risk.current_day or ts.date()),
                open_positions=[self._position_dict(sym, p) for sym, p in self.positions.items()],
                risk_state=self.risk.snapshot(),
            ))

    # ------------------------------------------------------------------ #
    def scan(self) -> list[dict]:
        return scan_markets(self.store, self.symbols, self.timeframe, self.selector)
