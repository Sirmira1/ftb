import numpy as np
import pandas as pd
import pytest

from quantbot.backtest.engine import Backtester
from quantbot.backtest.execution import CostModel
from quantbot.data.markets import get_spec
from quantbot.risk.engine import RiskEngine, RiskLimits
from quantbot.strategies.base import Signal, Strategy

SPEC = get_spec("XAUUSD")


class OneShotStrategy(Strategy):
    """Fires exactly one long signal at a chosen bar — for surgical tests."""

    name = "one_shot"
    warmup_bars = 5

    def __init__(self, fire_at: int, stop: float, tp: float, max_hold: int = 500):
        self.fire_at, self.stop, self.tp, self.max_hold = fire_at, stop, tp, max_hold
        self.fired = False

    def prepare(self, df):
        return df.copy()

    def signal_at(self, p, i):
        if i == self.fire_at and not self.fired:
            self.fired = True
            close = float(p["close"].iloc[i])
            return Signal(symbol="XAUUSD", direction=1, strategy=self.name,
                          confidence=0.9, entry_hint=close, stop_loss=self.stop,
                          take_profit=self.tp, max_holding_bars=self.max_hold)
        return None


def flat_df(n=60, price=2000.0):
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    df = pd.DataFrame({
        "open": price, "high": price + 1.0, "low": price - 1.0,
        "close": price, "volume": 1000.0,
    }, index=idx, dtype=float)
    return df


def run(df, strategy, cost_model=None):
    risk = RiskEngine(RiskLimits(), 10_000.0)
    bt = Backtester(SPEC, risk, 10_000.0,
                    cost_model=cost_model or CostModel(0.0, 0.0, 0.0))
    return bt.run(df, strategy)


def test_entry_fills_at_next_bar_open_no_lookahead():
    df = flat_df(60)
    # next bar opens modestly higher (below the 3x-ATR gap emergency)
    df.iloc[31, df.columns.get_loc("open")] = 2003.0
    res = run(df, OneShotStrategy(fire_at=30, stop=1980.0, tp=2050.0))
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.entry_time == df.index[31]           # next bar, not the signal bar
    assert t.entry_price == pytest.approx(2003.0)  # its OPEN, not the signal close
    assert t.exit_reason == "end_of_data"          # force-closed in the report


def test_violent_gap_cancels_queued_entry():
    df = flat_df(60)
    # the bar after the signal gaps ~7x ATR — entering there would be reckless
    df.iloc[31, df.columns.get_loc("open")] = 2015.0
    res = run(df, OneShotStrategy(fire_at=30, stop=1980.0, tp=2050.0))
    assert res.trades == []
    assert any(e.event_type == "price_gap" for e in res.risk_events)


def test_stop_loss_enforced_and_wins_ambiguity():
    df = flat_df(60)
    # bar 35 touches both the stop and the take profit -> stop must win
    df.iloc[35, df.columns.get_loc("low")] = 1979.0
    df.iloc[35, df.columns.get_loc("high")] = 2051.0
    res = run(df, OneShotStrategy(fire_at=30, stop=1980.0, tp=2050.0))
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(1980.0)
    assert t.pnl < 0


def test_gap_through_stop_fills_at_open_not_stop():
    df = flat_df(60)
    df.iloc[35, df.columns.get_loc("open")] = 1950.0  # gaps far below the stop
    df.iloc[35, df.columns.get_loc("low")] = 1945.0
    res = run(df, OneShotStrategy(fire_at=30, stop=1980.0, tp=2050.0))
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(1950.0)  # no fantasy fill at 1980


def test_take_profit_and_max_holding_time():
    df = flat_df(60)
    df.iloc[40, df.columns.get_loc("high")] = 2055.0
    res = run(df, OneShotStrategy(fire_at=30, stop=1980.0, tp=2050.0))
    assert res.trades[0].exit_reason == "take_profit"
    assert res.trades[0].exit_price == pytest.approx(2050.0)

    res2 = run(flat_df(60), OneShotStrategy(fire_at=30, stop=1980.0, tp=2050.0, max_hold=5))
    assert res2.trades[0].exit_reason == "max_holding_time"


def test_costs_always_hurt():
    df = flat_df(80)
    df.iloc[40, df.columns.get_loc("high")] = 2055.0
    free = run(df, OneShotStrategy(30, 1980.0, 2050.0))
    costly = run(df, OneShotStrategy(30, 1980.0, 2050.0),
                 cost_model=CostModel(spread=0.5, commission_pct=0.001, slippage_atr_frac=0.05))
    assert costly.trades[0].pnl < free.trades[0].pnl


def test_equity_accounting_consistent(mixed_df):
    from quantbot.strategies import make_strategy

    res = run(mixed_df, make_strategy("auto"))
    total_pnl = sum(t.pnl for t in res.trades)
    # No open position at the end -> final equity must equal initial + sum of P&L
    assert res.equity.iloc[-1] == pytest.approx(10_000.0 + total_pnl, abs=200.0)
    assert (res.equity > 0).all()


def test_every_trade_has_stop_and_target(mixed_df):
    from quantbot.strategies import make_strategy

    res = run(mixed_df, make_strategy("auto"))
    assert res.trades, "expected at least one trade on 6000 mixed bars"
    for t in res.trades:
        assert t.stop_loss > 0 and t.take_profit > 0
        assert t.risk_amount > 0
        # per-trade loss never exceeds ~1.5x the intended risk
        # (allows gap slippage but catches unbounded losses)
        assert t.pnl >= -1.5 * t.risk_amount - 1e-6
        assert t.reasons, "every trade must carry an explanation"
