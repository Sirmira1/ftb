import numpy as np
import pandas as pd
import pytest

from quantbot.backtest.metrics import compute_metrics, max_drawdown_stats, risk_of_ruin


class T:
    def __init__(self, pnl, fees=0.0, risk=100.0):
        self.pnl, self.fees, self.risk_amount = pnl, fees, risk


def series(values, freq="1D"):
    idx = pd.date_range("2024-01-01", periods=len(values), freq=freq)
    return pd.Series(values, index=idx, dtype=float)


def test_max_drawdown_known_value():
    eq = series([100, 110, 99, 104.5, 121])
    max_dd, _, _ = max_drawdown_stats(eq)
    assert max_dd == pytest.approx(0.10)  # 110 -> 99


def test_drawdown_zero_when_monotonic():
    eq = series(np.linspace(100, 200, 50))
    max_dd, dd, days = max_drawdown_stats(eq)
    assert max_dd == 0.0 and days == 0.0


def test_profit_factor_and_win_rate():
    trades = [T(100), T(-50), T(200), T(-50)]
    m = compute_metrics(series([10_000, 10_200]), trades, 10_000)
    assert m["win_rate"] == 0.5
    assert m["profit_factor"] == pytest.approx(3.0)
    assert m["expectancy"] == pytest.approx(50.0)


def test_sharpe_sign():
    up = series(10_000 * (1.001 ** np.arange(300)))
    noise = np.random.default_rng(1).standard_normal(300) * 5
    m_up = compute_metrics(up + noise, [], 10_000)
    assert m_up["sharpe"] > 1.0
    down = series(10_000 * (0.999 ** np.arange(300)))
    assert compute_metrics(down + noise, [], 10_000)["sharpe"] < 0


def test_risk_of_ruin_negative_edge_is_certain():
    losers = [-100.0] * 30 + [50.0] * 10
    assert risk_of_ruin(losers, 10_000) == 1.0


def test_risk_of_ruin_small_bets_positive_edge():
    # 55% win rate, +/-0.5% of account per trade -> ruin should be rare
    rng = np.random.default_rng(3)
    pnls = [50.0 if rng.random() < 0.55 else -50.0 for _ in range(200)]
    ror = risk_of_ruin(pnls, 10_000)
    assert ror < 0.05


def test_insufficient_trades_returns_nan():
    assert np.isnan(risk_of_ruin([10.0, -5.0], 10_000))
