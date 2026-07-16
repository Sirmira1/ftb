import datetime as dt

import pytest

from quantbot.data.markets import get_spec
from quantbot.risk.engine import RiskEngine, RiskLimits, RiskState
from quantbot.strategies.base import Signal

SPEC = get_spec("XAUUSD")


def make_signal(entry=2000.0, stop=1990.0, tp=2025.0, direction=1, max_hold=48):
    return Signal(symbol="XAUUSD", direction=direction, strategy="test",
                  confidence=0.7, entry_hint=entry, stop_loss=stop,
                  take_profit=tp, max_holding_bars=max_hold)


def engine(equity=10_000.0, **kw):
    return RiskEngine(RiskLimits(**kw), equity)


def test_position_sizing_fixed_fractional():
    e = engine()
    d = e.evaluate_entry(make_signal(), 10_000.0, 0.0, 0, SPEC)
    assert d.approved
    # 0.75% of 10k = $75 risk over a $10 stop distance -> 7.5 units
    assert d.qty == pytest.approx(7.5, abs=0.02)
    assert d.risk_amount <= 10_000.0 * 0.01  # never above the 1% hard cap


def test_rejects_poor_risk_reward():
    d = engine().evaluate_entry(make_signal(tp=2005.0), 10_000.0, 0.0, 0, SPEC)
    assert not d.approved
    assert any("Risk/reward" in r for r in d.reasons)


def test_rejects_signal_without_sane_stops():
    bad = make_signal(stop=2010.0)  # stop above entry on a long
    d = engine().evaluate_entry(bad, 10_000.0, 0.0, 0, SPEC)
    assert not d.approved


def test_rejects_missing_holding_limit():
    d = engine().evaluate_entry(make_signal(max_hold=0), 10_000.0, 0.0, 0, SPEC)
    assert not d.approved


def test_max_open_positions_and_portfolio_risk():
    e = engine()
    assert not e.evaluate_entry(make_signal(), 10_000.0, 0.0, 3, SPEC).approved
    # already 2% of equity at risk -> reject
    assert not e.evaluate_entry(make_signal(), 10_000.0, 200.0, 1, SPEC).approved


def test_losing_streak_halves_risk():
    e = engine()
    base = e.current_risk_fraction()
    for _ in range(3):
        e.on_trade_closed(-50.0)
    assert e.current_risk_fraction() == pytest.approx(base * 0.5)
    for _ in range(3):
        e.on_trade_closed(-50.0)
    # quartered, but never below the configured floor
    assert e.current_risk_fraction() == pytest.approx(
        max(base * 0.25, e.limits.min_risk_per_trade))
    e.on_trade_closed(+80.0)  # a win resets the streak
    assert e.consecutive_losses == 0


def test_risk_never_exceeds_bounds():
    e = engine()
    for _ in range(20):
        e.on_trade_closed(+100.0)  # hot streak
    assert e.current_risk_fraction() <= e.limits.max_risk_per_trade
    for _ in range(20):
        e.on_trade_closed(-100.0)
    assert e.current_risk_fraction() >= e.limits.min_risk_per_trade


def test_daily_loss_limit_halts_until_next_day():
    e = engine()
    day1 = dt.datetime(2025, 1, 6, 9)
    e.on_bar(day1, 10_000.0)
    e.on_bar(day1 + dt.timedelta(hours=1), 9_690.0)  # -3.1% on the day
    assert e.state == RiskState.DAILY_HALT
    assert not e.evaluate_entry(make_signal(), 9_690.0, 0.0, 0, SPEC).approved
    e.on_bar(day1 + dt.timedelta(days=1), 9_690.0)  # next session
    assert e.state == RiskState.ACTIVE


def test_max_drawdown_suspension_is_sticky():
    e = engine()
    ts = dt.datetime(2025, 1, 6, 9)
    e.on_bar(ts, 10_000.0)
    e.on_bar(ts + dt.timedelta(hours=1), 8_900.0)  # -11% from peak
    assert e.state == RiskState.SUSPENDED_DRAWDOWN
    # new day does NOT lift it
    e.on_bar(ts + dt.timedelta(days=2), 8_950.0)
    assert e.state == RiskState.SUSPENDED_DRAWDOWN
    assert e.reset_suspension("human reviewer")
    assert e.state == RiskState.ACTIVE


def test_volatility_block_with_hysteresis():
    e = engine()
    ts = dt.datetime(2025, 1, 6, 9)
    e.on_bar(ts, 10_000.0, atr_percentile=0.98)
    assert e.state == RiskState.VOLATILITY_BLOCK
    e.on_bar(ts + dt.timedelta(hours=1), 10_000.0, atr_percentile=0.95)
    assert e.state == RiskState.VOLATILITY_BLOCK  # still inside hysteresis
    e.on_bar(ts + dt.timedelta(hours=2), 10_000.0, atr_percentile=0.85)
    assert e.state == RiskState.ACTIVE


def test_gap_emergency_blocks_entries():
    e = engine()
    ts = dt.datetime(2025, 1, 6, 9)
    e.on_bar(ts, 10_000.0, gap_in_atr=4.0)
    d = e.evaluate_entry(make_signal(), 10_000.0, 0.0, 0, SPEC, ts=ts + dt.timedelta(hours=1))
    assert not d.approved


def test_leverage_cap():
    e = engine()
    # tiny stop distance would imply a huge position without the cap
    tight = make_signal(entry=2000.0, stop=1999.9, tp=2000.4)
    d = e.evaluate_entry(tight, 10_000.0, 0.0, 0, SPEC)
    if d.approved:
        assert d.qty * 2000.0 <= 10_000.0 * e.limits.max_leverage * 1.001
