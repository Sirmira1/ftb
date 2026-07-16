"""Performance metrics for backtests and paper trading.

Includes the full professional set: Sharpe, Sortino, max drawdown and
recovery time, profit factor, expectancy, and a Monte-Carlo risk-of-ruin
estimate based on the actual trade distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _annualization_factor(equity: pd.Series) -> float:
    """Bars per year, inferred from the median bar interval."""
    if len(equity) < 3:
        return 252.0
    deltas = equity.index.to_series().diff().dropna()
    median_sec = deltas.dt.total_seconds().median()
    if median_sec <= 0:
        return 252.0
    return (365.25 * 24 * 3600) / median_sec


def max_drawdown_stats(equity: pd.Series) -> tuple[float, pd.Series, float]:
    """Return (max_drawdown, drawdown_series, longest_recovery_days)."""
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(-dd.min()) if len(dd) else 0.0

    # Longest stretch spent below a previous peak (recovery time).
    below = dd < 0
    longest = pd.Timedelta(0)
    start = None
    for ts, flag in below.items():
        if flag and start is None:
            start = ts
        elif not flag and start is not None:
            longest = max(longest, ts - start)
            start = None
    if start is not None and len(dd):
        longest = max(longest, dd.index[-1] - start)
    return max_dd, dd, longest.total_seconds() / 86400.0


def risk_of_ruin(
    trade_pnls: list[float],
    initial_equity: float,
    ruin_fraction: float = 0.5,
    horizon_trades: int = 500,
    n_sims: int = 2000,
    seed: int = 7,
) -> float:
    """Monte-Carlo probability of losing ``ruin_fraction`` of the account
    within ``horizon_trades`` trades, resampling the realized trade P&Ls."""
    pnls = np.asarray([p for p in trade_pnls if np.isfinite(p)])
    if len(pnls) < 10 or initial_equity <= 0:
        return float("nan")
    if pnls.mean() <= 0:
        return 1.0
    rng = np.random.default_rng(seed)
    samples = rng.choice(pnls, size=(n_sims, horizon_trades), replace=True)
    equity_paths = initial_equity + np.cumsum(samples, axis=1)
    ruined = (equity_paths <= initial_equity * (1 - ruin_fraction)).any(axis=1)
    return float(ruined.mean())


def compute_metrics(
    equity: pd.Series,
    trades: list,
    initial_equity: float,
) -> dict:
    """`trades` is a list of objects with .pnl, .fees, .risk_amount attributes."""
    out: dict = {"initial_equity": initial_equity}
    if equity.empty:
        return out

    final = float(equity.iloc[-1])
    out["final_equity"] = final
    out["total_return"] = final / initial_equity - 1.0

    years = max((equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 24 * 3600), 1e-9)
    out["period_days"] = years * 365.25
    out["cagr"] = (final / initial_equity) ** (1 / years) - 1.0 if final > 0 else -1.0

    rets = equity.pct_change().dropna()
    ann = _annualization_factor(equity)
    if len(rets) > 2 and rets.std(ddof=0) > 0:
        out["sharpe"] = float(rets.mean() / rets.std(ddof=0) * np.sqrt(ann))
        downside = rets[rets < 0]
        ds_std = downside.std(ddof=0) if len(downside) > 1 else 0.0
        out["sortino"] = float(rets.mean() / ds_std * np.sqrt(ann)) if ds_std > 0 else float("inf")
        out["volatility_ann"] = float(rets.std(ddof=0) * np.sqrt(ann))
    else:
        out["sharpe"] = out["sortino"] = out["volatility_ann"] = 0.0

    max_dd, dd_series, recovery_days = max_drawdown_stats(equity)
    out["max_drawdown"] = max_dd
    out["longest_recovery_days"] = recovery_days

    pnls = [t.pnl for t in trades if t.pnl is not None]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    out["num_trades"] = len(pnls)
    out["win_rate"] = len(wins) / len(pnls) if pnls else 0.0
    out["avg_win"] = float(np.mean(wins)) if wins else 0.0
    out["avg_loss"] = float(np.mean(losses)) if losses else 0.0
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    out["profit_factor"] = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    out["expectancy"] = float(np.mean(pnls)) if pnls else 0.0
    out["total_fees"] = float(sum(t.fees for t in trades))

    # Average R multiple: P&L relative to what was risked.
    r_mults = [t.pnl / t.risk_amount for t in trades
               if t.pnl is not None and t.risk_amount and t.risk_amount > 0]
    out["avg_r_multiple"] = float(np.mean(r_mults)) if r_mults else 0.0

    out["risk_of_ruin_50pct"] = risk_of_ruin(pnls, initial_equity)
    return out
