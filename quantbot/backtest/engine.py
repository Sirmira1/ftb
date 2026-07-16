"""Event-driven backtesting engine.

Bar-by-bar simulation with no vectorized shortcuts that could leak the
future into a decision:

1. A signal forms on the CLOSE of bar i.
2. The risk engine sizes and approves (or rejects) it.
3. The order fills at bar i+1's OPEN, paying spread + slippage.
4. Stops / take profits / holding limits are enforced intrabar with the
   conservative assumption that the stop is hit first when ambiguous.
5. Equity is marked to market on every bar close and fed back to the risk
   engine, which can halt trading mid-backtest exactly like it would live.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantbot.backtest.execution import CostModel
from quantbot.backtest.metrics import compute_metrics
from quantbot.data.markets import SymbolSpec
from quantbot.indicators import atr as atr_ind, volatility_percentile
from quantbot.risk.engine import RiskEngine, RiskEvent
from quantbot.strategies.base import Signal, Strategy

log = logging.getLogger(__name__)


@dataclass
class Position:
    symbol: str
    strategy: str
    direction: int
    qty: float
    entry_time: pd.Timestamp
    entry_price: float
    stop_loss: float
    take_profit: float
    max_holding_bars: int
    risk_amount: float
    reasons: list[str] = field(default_factory=list)
    trail_atr_mult: float | None = None
    bars_held: int = 0
    entry_fees: float = 0.0

    def unrealized(self, price: float) -> float:
        return self.direction * (price - self.entry_price) * self.qty


@dataclass
class Trade:
    symbol: str
    strategy: str
    direction: int
    qty: float
    entry_time: pd.Timestamp
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    pnl: float
    fees: float
    risk_amount: float
    reasons: list[str] = field(default_factory=list)

    @property
    def r_multiple(self) -> float:
        return self.pnl / self.risk_amount if self.risk_amount > 0 else 0.0


@dataclass
class BacktestResult:
    symbol: str
    strategy: str
    equity: pd.Series
    drawdown: pd.Series
    trades: list[Trade]
    metrics: dict
    risk_events: list[RiskEvent]
    rejected_signals: int
    params: dict = field(default_factory=dict)


class Backtester:
    def __init__(
        self,
        spec: SymbolSpec,
        risk_engine: RiskEngine,
        initial_balance: float = 10_000.0,
        cost_model: CostModel | None = None,
    ):
        self.spec = spec
        self.risk = risk_engine
        self.initial_balance = initial_balance
        self.costs = cost_model or CostModel.from_spec(spec)

    def run(self, df: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        prepared = strategy.prepare(df)
        n = len(prepared)
        if n <= strategy.warmup_bars + 2:
            raise ValueError(
                f"Not enough data: {n} bars, strategy needs {strategy.warmup_bars} warmup bars")

        atr14 = atr_ind(df, 14)
        vol_pct = volatility_percentile(atr14, 200)
        opens = df["open"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()
        index = df.index

        cash = self.initial_balance
        position: Position | None = None
        pending: tuple[Signal, float, float] | None = None  # signal, qty, risk_amount
        trades: list[Trade] = []
        equity_vals = np.empty(n)
        rejected = 0
        bars_in_market = 0

        for i in range(n):
            ts = index[i]
            bar_atr = float(atr14.iloc[i]) if np.isfinite(atr14.iloc[i]) else 0.0
            gap = abs(opens[i] - closes[i - 1]) / bar_atr if i > 0 and bar_atr > 0 else None

            # ---- 0. Emergency: a violent gap cancels any queued entry ----
            if (pending is not None and gap is not None
                    and gap >= self.risk.limits.gap_atr_emergency):
                log.info("Pending entry cancelled: %.1fx ATR gap at %s", gap, ts)
                rejected += 1
                pending = None

            # ---- 1. Execute the order queued on the previous close ------
            if pending is not None:
                signal, qty, risk_amount = pending
                pending = None
                fill = self.costs.market_fill(signal.direction, opens[i], bar_atr)
                fee = self.costs.commission(qty, fill)
                cash -= fee
                position = Position(
                    symbol=self.spec.symbol, strategy=signal.strategy,
                    direction=signal.direction, qty=qty, entry_time=ts,
                    entry_price=fill, stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    max_holding_bars=signal.max_holding_bars,
                    risk_amount=risk_amount, reasons=list(signal.reasons),
                    trail_atr_mult=signal.trail_atr_mult, entry_fees=fee,
                )

            # ---- 2. Manage the open position -----------------------------
            if position is not None:
                position.bars_held += 1
                exit_price = exit_reason = None
                d = position.direction

                stop_hit = lows[i] <= position.stop_loss if d == 1 else highs[i] >= position.stop_loss
                tp_hit = highs[i] >= position.take_profit if d == 1 else lows[i] <= position.take_profit

                if stop_hit:  # conservative: stop wins any ambiguity
                    raw = position.stop_loss
                    # A gap through the stop fills at the open, not the stop.
                    if d == 1 and opens[i] < raw:
                        raw = opens[i]
                    elif d == -1 and opens[i] > raw:
                        raw = opens[i]
                    exit_price = self.costs.market_fill(-d, raw, bar_atr)
                    exit_reason = "stop_loss"
                elif tp_hit:
                    exit_price = self.costs.limit_fill(position.take_profit)
                    exit_reason = "take_profit"
                elif position.bars_held >= position.max_holding_bars:
                    exit_price = self.costs.market_fill(-d, closes[i], bar_atr)
                    exit_reason = "max_holding_time"

                if exit_price is not None:
                    exit_fee = self.costs.commission(position.qty, exit_price)
                    gross = d * (exit_price - position.entry_price) * position.qty
                    cash += gross - exit_fee  # entry fee was deducted at entry
                    pnl = gross - exit_fee - position.entry_fees  # net P&L for reporting
                    trades.append(Trade(
                        symbol=position.symbol, strategy=position.strategy,
                        direction=d, qty=position.qty,
                        entry_time=position.entry_time, entry_price=position.entry_price,
                        stop_loss=position.stop_loss, take_profit=position.take_profit,
                        exit_time=ts, exit_price=exit_price, exit_reason=exit_reason,
                        pnl=pnl, fees=exit_fee + position.entry_fees,
                        risk_amount=position.risk_amount, reasons=position.reasons,
                    ))
                    self.risk.on_trade_closed(pnl, ts=ts.to_pydatetime())
                    closed = trades[-1]
                    if hasattr(strategy, "record_result"):
                        # Lets the selector bench sub-strategies that keep losing.
                        strategy.record_result(closed.strategy, closed.r_multiple)
                    position = None
                elif position.trail_atr_mult and bar_atr > 0:
                    # ATR trailing stop: only ever tightens, never loosens.
                    if d == 1:
                        position.stop_loss = max(
                            position.stop_loss, closes[i] - position.trail_atr_mult * bar_atr)
                    else:
                        position.stop_loss = min(
                            position.stop_loss, closes[i] + position.trail_atr_mult * bar_atr)

            # ---- 3. Mark to market, feed the risk state machine ----------
            if position is not None:
                bars_in_market += 1
            equity = cash + (position.unrealized(closes[i]) if position else 0.0)
            equity_vals[i] = equity

            vp = float(vol_pct.iloc[i]) if np.isfinite(vol_pct.iloc[i]) else None
            self.risk.on_bar(ts.to_pydatetime(), equity, atr_percentile=vp, gap_in_atr=gap)

            # ---- 4. Look for a new signal on this close -------------------
            if position is None and pending is None and i >= strategy.warmup_bars and i < n - 1:
                signal = strategy.signal_at(prepared, i)
                if signal is not None:
                    decision = self.risk.evaluate_entry(
                        signal, equity, open_risk=0.0, open_positions=0,
                        spec=self.spec, ts=ts.to_pydatetime())
                    if decision.approved:
                        signal.reasons = signal.reasons + decision.reasons
                        pending = (signal, decision.qty, decision.risk_amount)
                    else:
                        rejected += 1

        # Force-close anything still open so the report accounts for it.
        if position is not None:
            d = position.direction
            last_atr = float(atr14.iloc[-1]) if np.isfinite(atr14.iloc[-1]) else 0.0
            exit_price = self.costs.market_fill(-d, closes[-1], last_atr)
            exit_fee = self.costs.commission(position.qty, exit_price)
            gross = d * (exit_price - position.entry_price) * position.qty
            cash += gross - exit_fee
            pnl = gross - exit_fee - position.entry_fees
            trades.append(Trade(
                symbol=position.symbol, strategy=position.strategy, direction=d,
                qty=position.qty, entry_time=position.entry_time,
                entry_price=position.entry_price, stop_loss=position.stop_loss,
                take_profit=position.take_profit, exit_time=index[-1],
                exit_price=exit_price, exit_reason="end_of_data", pnl=pnl,
                fees=exit_fee + position.entry_fees,
                risk_amount=position.risk_amount, reasons=position.reasons,
            ))
            self.risk.on_trade_closed(pnl, ts=index[-1].to_pydatetime())
            equity_vals[-1] = cash
            position = None

        equity_series = pd.Series(equity_vals, index=index, name="equity")
        peak = equity_series.cummax()
        drawdown = equity_series / peak - 1.0
        metrics = compute_metrics(equity_series, trades, self.initial_balance)
        metrics["rejected_signals"] = rejected
        metrics["exposure"] = bars_in_market / n if n else 0.0

        return BacktestResult(
            symbol=self.spec.symbol, strategy=strategy.name,
            equity=equity_series, drawdown=drawdown, trades=trades,
            metrics=metrics, risk_events=list(self.risk.events),
            rejected_signals=rejected,
        )
