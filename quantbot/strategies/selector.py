"""Strategy Selection AI.

Classifies the current market regime and routes to the strategy with the
best statistical fit, weighted by each strategy's own recent live results:

    strong trend        -> trend following
    quiet range         -> mean reversion
    high volatility     -> momentum breakout
    unclear ("mixed")   -> no trade (missing a trade is free)

A strategy whose last trades have been clearly negative is benched until
newer results improve — live feedback, not just theory.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from quantbot.indicators import adx, atr, volatility_percentile
from quantbot.strategies.base import Signal, Strategy
from quantbot.strategies.mean_reversion import MeanReversion
from quantbot.strategies.momentum import MomentumBreakout
from quantbot.strategies.trend_following import TrendFollowing

REGIME_TRENDING = "trending"
REGIME_RANGING = "ranging"
REGIME_HIGH_VOL = "high_volatility"
REGIME_MIXED = "mixed"


def detect_regime(adx_val: float, vol_pct: float) -> str:
    if not np.isfinite(adx_val) or not np.isfinite(vol_pct):
        return REGIME_MIXED
    if vol_pct >= 0.80:
        return REGIME_HIGH_VOL
    if adx_val >= 25:
        return REGIME_TRENDING
    if adx_val < 20 and vol_pct <= 0.60:
        return REGIME_RANGING
    return REGIME_MIXED


class StrategySelector(Strategy):
    name = "auto"
    description = "Regime-aware router across trend, mean-reversion and momentum strategies"
    warmup_bars = 260

    REGIME_MAP = {
        REGIME_TRENDING: TrendFollowing.name,
        REGIME_RANGING: MeanReversion.name,
        REGIME_HIGH_VOL: MomentumBreakout.name,
    }

    def __init__(self, bench_threshold: float = -0.30, bench_window: int = 10):
        self.strategies: dict[str, Strategy] = {
            s.name: s for s in (TrendFollowing(), MeanReversion(), MomentumBreakout())
        }
        self.bench_threshold = bench_threshold
        self.results: dict[str, deque] = defaultdict(lambda: deque(maxlen=bench_window))
        self._sub_prepared: dict[str, pd.DataFrame] = {}

    # ---- live feedback -------------------------------------------------
    def record_result(self, strategy_name: str, r_multiple: float) -> None:
        if strategy_name in self.strategies:
            self.results[strategy_name].append(r_multiple)

    def is_benched(self, strategy_name: str) -> bool:
        rs = self.results.get(strategy_name)
        if not rs or len(rs) < 5:
            return False
        return float(np.mean(rs)) < self.bench_threshold

    # ---- Strategy interface --------------------------------------------
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        self._sub_prepared = {name: s.prepare(df) for name, s in self.strategies.items()}
        out = df.copy()
        out["adx"] = adx(df, 14)["adx"]
        out["vol_pct"] = volatility_percentile(atr(df, 14), 200)
        return out

    def signal_at(self, p: pd.DataFrame, i: int) -> Signal | None:
        if i < self.warmup_bars:
            return None
        row = p.iloc[i]
        regime = detect_regime(float(row["adx"]), float(row["vol_pct"]))
        chosen = self.REGIME_MAP.get(regime)
        if chosen is None:
            return None  # mixed conditions: standing aside is a position too

        if self.is_benched(chosen):
            return None

        signal = self.strategies[chosen].signal_at(self._sub_prepared[chosen], i)
        if signal is None:
            return None

        rs = self.results.get(chosen)
        perf_note = (f"recent avg R {np.mean(rs):+.2f} over {len(rs)} trades"
                     if rs else "no recent trades yet")
        signal.reasons.insert(
            0,
            f"Regime detected: {regime} (ADX {row['adx']:.0f}, "
            f"volatility {row['vol_pct']:.0%} pct) -> {chosen} ({perf_note})",
        )
        return signal

    def regime_now(self, df: pd.DataFrame) -> dict:
        """Convenience for the dashboard/scanner."""
        adx_val = float(adx(df, 14)["adx"].iloc[-1])
        vol_pct = float(volatility_percentile(atr(df, 14), 200).iloc[-1])
        regime = detect_regime(adx_val, vol_pct)
        return {
            "regime": regime,
            "adx": round(adx_val, 1),
            "volatility_percentile": round(vol_pct, 2),
            "preferred_strategy": self.REGIME_MAP.get(regime, "none (stand aside)"),
        }
