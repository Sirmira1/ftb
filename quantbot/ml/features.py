"""Feature engineering for the ML trade filter.

Every feature is causal (uses only past data). The label is the sign of
the COST-ADJUSTED forward return over a fixed horizon — predicting raw
direction while ignoring spread/slippage is how ML trading models lie.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantbot.indicators import adx, atr, bollinger, ema, rsi, volatility_percentile

FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24",
    "rsi", "adx", "atr_ratio", "bb_zscore", "vol_pct",
    "dist_ema21", "dist_ema55", "dist_ema200",
    "hour_sin", "hour_cos", "dow",
]


def build_dataset(
    df: pd.DataFrame,
    horizon: int = 12,
    cost_frac_of_atr: float = 0.25,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y): features and the binary 'long would have profited' label."""
    close = df["close"]
    a14 = atr(df, 14)

    X = pd.DataFrame(index=df.index)
    for n in (1, 3, 6, 12, 24):
        X[f"ret_{n}"] = close.pct_change(n)
    X["rsi"] = rsi(close, 14) / 100.0
    X["adx"] = adx(df, 14)["adx"] / 100.0
    X["atr_ratio"] = atr(df, 5) / a14.replace(0.0, np.nan)
    X["bb_zscore"] = bollinger(close, 20, 2.0)["bb_zscore"].clip(-4, 4)
    X["vol_pct"] = volatility_percentile(a14, 200)
    for n in (21, 55, 200):
        X[f"dist_ema{n}"] = (close - ema(close, n)) / a14.replace(0.0, np.nan)
    hours = df.index.hour
    X["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    X["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    X["dow"] = df.index.dayofweek / 6.0

    # Label: forward return over `horizon` bars minus an execution-cost
    # haircut expressed as a fraction of ATR.
    fwd_ret = close.shift(-horizon) / close - 1.0
    cost = cost_frac_of_atr * a14 / close
    y = (fwd_ret > cost).astype(int)

    valid = X.notna().all(axis=1) & fwd_ret.notna() & a14.notna() & (a14 > 0)
    return X.loc[valid, FEATURE_COLUMNS], y.loc[valid]
