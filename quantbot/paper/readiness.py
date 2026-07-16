"""Live-trading readiness gate.

The ONLY path to live trading runs through this evaluator. It looks at the
actual persisted paper-trading record and checks hard criteria. If any
criterion fails, the verdict is NOT READY and the report says exactly why
and what to do next. There is no override parameter on purpose.
"""
from __future__ import annotations

import math

import pandas as pd

from quantbot.backtest.metrics import compute_metrics
from quantbot.config import get_settings
from quantbot.db.database import init_db, session_scope
from quantbot.db.models import EquityPoint, RiskEventRecord, TradeRecord


class _TradeView:
    """Adapter so DB rows satisfy compute_metrics' interface."""

    def __init__(self, rec: TradeRecord):
        self.pnl = rec.pnl
        self.fees = rec.fees or 0.0
        self.risk_amount = rec.risk_amount or 0.0


MIN_DAYS = 30
MIN_TRADES = 20
MIN_PROFIT_FACTOR = 1.10
MIN_WIN_RATE = 0.35


def evaluate_readiness(run_id: int | None = None) -> dict:
    settings = get_settings()
    init_db()

    with session_scope() as s:
        tq = s.query(TradeRecord).filter(TradeRecord.mode == "paper",
                                         TradeRecord.pnl.isnot(None))
        eq = s.query(EquityPoint)
        rq = s.query(RiskEventRecord).filter(
            RiskEventRecord.event_type == "max_drawdown")
        if run_id is not None:
            tq = tq.filter(TradeRecord.run_id == run_id)
            eq = eq.filter(EquityPoint.run_id == run_id)
            rq = rq.filter(RiskEventRecord.run_id == run_id)
        trades = tq.order_by(TradeRecord.entry_time).all()
        points = eq.order_by(EquityPoint.ts).all()
        dd_suspensions = rq.count()

    checks: list[dict] = []

    def check(name: str, passed: bool, actual: str, required: str) -> None:
        checks.append({"name": name, "passed": bool(passed),
                       "actual": actual, "required": required})

    if not points:
        check("history", False, "no paper trading history", "run the paper trader first")
        return _report(checks, days=0)

    equity = pd.Series(
        [p.equity for p in points],
        index=pd.DatetimeIndex([p.ts for p in points]),
    )
    initial = settings.paper_starting_balance
    metrics = compute_metrics(equity, [_TradeView(t) for t in trades], initial)

    days = (points[-1].ts - points[0].ts).total_seconds() / 86400.0
    check("paper trading duration", days >= MIN_DAYS,
          f"{days:.1f} days", f">= {MIN_DAYS} days")
    check("closed trades", len(trades) >= MIN_TRADES,
          f"{len(trades)} trades", f">= {MIN_TRADES} trades")
    check("expectancy", metrics.get("expectancy", 0.0) > 0,
          f"{metrics.get('expectancy', 0.0):+.2f} per trade", "> 0")
    check("profit factor", metrics.get("profit_factor", 0.0) >= MIN_PROFIT_FACTOR,
          f"{metrics.get('profit_factor', 0.0):.2f}", f">= {MIN_PROFIT_FACTOR}")
    check("win rate sanity", metrics.get("win_rate", 0.0) >= MIN_WIN_RATE,
          f"{metrics.get('win_rate', 0.0):.0%}", f">= {MIN_WIN_RATE:.0%}")
    check("max drawdown", metrics.get("max_drawdown", 1.0) < settings.max_drawdown,
          f"{metrics.get('max_drawdown', 1.0):.1%}", f"< {settings.max_drawdown:.0%}")
    check("no drawdown suspensions", dd_suspensions == 0,
          f"{dd_suspensions} suspension(s)", "0")

    report = _report(checks, days=days)
    report["metrics"] = {
        k: (None if isinstance(v, float) and not math.isfinite(v)
            else round(v, 4) if isinstance(v, float) else v)
        for k, v in metrics.items()
    }
    return report


def _report(checks: list[dict], days: float) -> dict:
    failed = [c for c in checks if not c["passed"]]
    ready = not failed
    if ready:
        recommendation = (
            "READY FOR LIVE CONSIDERATION: all paper-trading criteria passed. "
            "Recommended next steps: continue paper trading in parallel, start live "
            "with the SMALLEST possible size, and keep every risk limit unchanged. "
            "Past performance does not guarantee future results.")
    else:
        remaining = max(0.0, MIN_DAYS - days)
        parts = [f"{c['name']}: {c['actual']} (need {c['required']})" for c in failed]
        recommendation = (
            "NOT READY for live trading. Failing criteria: " + "; ".join(parts) + ". "
            + (f"Keep paper trading at least {remaining:.0f} more days. " if remaining else "")
            + "Do not shortcut this gate — it exists to protect capital.")
    return {"ready_for_live": ready, "checks": checks, "recommendation": recommendation}
