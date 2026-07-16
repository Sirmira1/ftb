import pytest

from quantbot.strategies import MeanReversion, MomentumBreakout, TrendFollowing
from quantbot.strategies.selector import (
    REGIME_HIGH_VOL,
    REGIME_MIXED,
    REGIME_RANGING,
    REGIME_TRENDING,
    StrategySelector,
    detect_regime,
)


def collect_signals(strategy, df):
    p = strategy.prepare(df)
    return [s for i in range(len(p)) if (s := strategy.signal_at(p, i)) is not None]


def test_trend_following_goes_long_in_uptrend(trending_up_df):
    signals = collect_signals(TrendFollowing(), trending_up_df)
    assert signals, "no trend signals on a 1200-bar uptrend"
    longs = [s for s in signals if s.direction == 1]
    assert len(longs) / len(signals) > 0.8  # overwhelmingly long


def test_all_signals_are_sane(trending_up_df, ranging_df, mixed_df):
    for strat in (TrendFollowing(), MeanReversion(), MomentumBreakout()):
        for df in (trending_up_df, ranging_df, mixed_df):
            for s in collect_signals(strat, df):
                assert s.is_sane(), f"{strat.name} produced an insane signal"
                assert s.risk_reward() >= 1.0
                assert s.max_holding_bars > 0
                assert len(s.reasons) >= 3, "signals must be explainable"


def test_mean_reversion_only_trades_ranges(ranging_df):
    strat = MeanReversion()
    p = strat.prepare(ranging_df)
    for i in range(len(p)):
        s = strat.signal_at(p, i)
        if s is not None:
            assert p["adx"].iloc[i] < strat.adx_max


def test_regime_detection_mapping():
    assert detect_regime(adx_val=30.0, vol_pct=0.5) == REGIME_TRENDING
    assert detect_regime(adx_val=12.0, vol_pct=0.3) == REGIME_RANGING
    assert detect_regime(adx_val=12.0, vol_pct=0.9) == REGIME_HIGH_VOL
    assert detect_regime(adx_val=22.0, vol_pct=0.7) == REGIME_MIXED
    assert detect_regime(adx_val=float("nan"), vol_pct=0.5) == REGIME_MIXED


def test_selector_benches_losing_strategy(mixed_df):
    sel = StrategySelector()
    for _ in range(6):
        sel.record_result("trend_following", -1.0)
    assert sel.is_benched("trend_following")
    assert not sel.is_benched("mean_reversion")
    for _ in range(10):
        sel.record_result("trend_following", +2.0)
    assert not sel.is_benched("trend_following")


def test_selector_produces_signals_with_regime_context(mixed_df):
    sel = StrategySelector()
    signals = collect_signals(sel, mixed_df)
    assert signals, "selector found no trades in 6000 mixed bars"
    for s in signals:
        assert s.reasons[0].startswith("Regime detected:")


def test_regime_now_summary(mixed_df):
    info = StrategySelector().regime_now(mixed_df)
    assert set(info) == {"regime", "adx", "volatility_percentile", "preferred_strategy"}
