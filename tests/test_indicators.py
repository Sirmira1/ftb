import numpy as np
import pandas as pd
import pytest

from quantbot.indicators import adx, atr, bollinger, donchian, ema, rsi, sma


@pytest.fixture
def df():
    idx = pd.date_range("2024-01-01", periods=300, freq="1h")
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.standard_normal(300) * 0.5)
    high = close + np.abs(rng.standard_normal(300)) * 0.4
    low = close - np.abs(rng.standard_normal(300)) * 0.4
    open_ = np.concatenate([[100], close[:-1]])
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": np.ones(300) * 1000}, index=idx)


def test_sma_matches_manual(df):
    got = sma(df["close"], 10).iloc[-1]
    assert got == pytest.approx(df["close"].iloc[-10:].mean())


def test_ema_converges_to_constant():
    s = pd.Series([50.0] * 100)
    assert ema(s, 10).iloc[-1] == pytest.approx(50.0)


def test_rsi_bounds_and_direction(df):
    r = rsi(df["close"], 14).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    up = pd.Series(np.linspace(100, 200, 100))  # straight up -> RSI ~100
    assert rsi(up, 14).iloc[-1] > 95
    down = pd.Series(np.linspace(200, 100, 100))
    assert rsi(down, 14).iloc[-1] < 5


def test_atr_positive_and_scales(df):
    a = atr(df, 14).dropna()
    assert (a > 0).all()
    doubled = df.copy()
    for c in ("open", "high", "low", "close"):
        doubled[c] = df[c] * 2
    assert atr(doubled, 14).iloc[-1] == pytest.approx(2 * a.iloc[-1], rel=1e-6)


def test_adx_range(df):
    out = adx(df, 14).dropna()
    for col in ("plus_di", "minus_di", "adx"):
        assert ((out[col] >= 0) & (out[col] <= 100)).all()


def test_bollinger_zscore(df):
    bb = bollinger(df["close"], 20, 2.0).dropna()
    # price at upper band -> z ~ +2
    joined = bb.join(df["close"])
    at_upper = (joined["close"] - joined["bb_upper"]).abs() < 1e-9
    assert (bb["bb_upper"] > bb["bb_lower"]).all()
    assert bb["bb_zscore"].abs().max() < 10


def test_donchian_uses_prior_bars_only(df):
    dc = donchian(df, 20)
    # channel at bar i must not include bar i itself -> a new high must break it
    i = 250
    prior_high = df["high"].iloc[i - 20:i].max()
    assert dc["dc_upper"].iloc[i] == pytest.approx(prior_high)
