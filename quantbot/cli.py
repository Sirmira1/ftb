"""Command-line interface.

    python -m quantbot backtest --symbol XAUUSD --strategy auto --bars 6000
    python -m quantbot scan
    python -m quantbot paper --poll 300
    python -m quantbot serve
    python -m quantbot readiness
    python -m quantbot mltrain --symbol XAUUSD
    python -m quantbot selftest
"""
from __future__ import annotations

import argparse
import json
import logging
import sys


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def _print_metrics(metrics: dict) -> None:
    order = [
        ("total_return", "Total return", "pct"), ("cagr", "CAGR", "pct"),
        ("sharpe", "Sharpe", "num"), ("sortino", "Sortino", "num"),
        ("max_drawdown", "Max drawdown", "pct"),
        ("longest_recovery_days", "Longest recovery (days)", "num"),
        ("num_trades", "Trades", "int"), ("win_rate", "Win rate", "pct"),
        ("profit_factor", "Profit factor", "num"), ("expectancy", "Expectancy/trade", "usd"),
        ("avg_win", "Average win", "usd"), ("avg_loss", "Average loss", "usd"),
        ("avg_r_multiple", "Average R multiple", "num"),
        ("risk_of_ruin_50pct", "Risk of ruin (-50%, 500 trades)", "pct"),
        ("total_fees", "Commissions paid", "usd"), ("exposure", "Time in market", "pct"),
        ("rejected_signals", "Signals rejected by risk engine", "int"),
    ]
    print("-" * 56)
    for key, label, kind in order:
        v = metrics.get(key)
        if v is None:
            continue
        if isinstance(v, float) and v != v:  # NaN
            text = "n/a"
        elif kind == "pct":
            text = f"{v:+.2%}" if key in ("total_return", "cagr") else f"{v:.2%}"
        elif kind == "usd":
            text = f"{v:+,.2f}"
        elif kind == "int":
            text = f"{int(v)}"
        else:
            text = "inf" if v == float("inf") else f"{v:.2f}"
        print(f"  {label:<34} {text:>18}")
    print("-" * 56)


def cmd_backtest(args) -> int:
    from quantbot.backtest.engine import Backtester
    from quantbot.config import get_settings
    from quantbot.data.markets import get_spec
    from quantbot.data.store import CandleStore
    from quantbot.data.yahoo import make_provider
    from quantbot.risk.engine import RiskEngine, RiskLimits
    from quantbot.strategies import make_strategy

    settings = get_settings()
    provider_name = args.provider or settings.data_provider
    provider = make_provider(provider_name)
    symbol = args.symbol.upper()

    print(f"Backtest: {symbol} | strategy={args.strategy} | {args.bars} bars "
          f"({args.timeframe}) | data={provider_name}")
    if provider_name == "synthetic":
        df = provider.fetch(symbol, args.timeframe, limit=args.bars)
    else:
        df = CandleStore(provider).get(symbol, args.timeframe, limit=args.bars)
    print(f"Data: {df.index[0]} -> {df.index[-1]} ({len(df)} bars)")

    risk = RiskEngine(RiskLimits.from_settings(settings), args.balance)
    result = Backtester(get_spec(symbol), risk, args.balance).run(df, make_strategy(args.strategy))
    _print_metrics(result.metrics)

    critical = [e for e in result.risk_events if e.severity == "critical"]
    if critical:
        print(f"  CRITICAL risk events during test: {len(critical)}")
        for e in critical[:5]:
            print(f"    - {e.ts}: {e.message}")
    if args.trades and result.trades:
        print("\nLast trades:")
        for t in result.trades[-args.trades:]:
            print(f"  {t.entry_time} {t.symbol} {'LONG' if t.direction == 1 else 'SHORT':<5} "
                  f"{t.strategy:<16} exit={t.exit_reason:<16} pnl={t.pnl:+9.2f} ({t.r_multiple:+.2f}R)")
    return 0


def cmd_scan(args) -> int:
    from quantbot.config import get_settings
    from quantbot.data.store import CandleStore
    from quantbot.data.yahoo import make_provider
    from quantbot.scanner import scan_markets

    settings = get_settings()
    store = CandleStore(make_provider(args.provider or settings.data_provider))
    results = scan_markets(store, settings.symbol_list, settings.timeframe)
    for r in results:
        if "error" in r:
            print(f"  {r['symbol']:<8} DATA ERROR: {r['error']}")
            continue
        sig = r.get("signal")
        line = (f"  {r['symbol']:<8} regime={r['regime']:<16} adx={r['adx']:<6} "
                f"vol={r['volatility_percentile']:.0%}  ")
        if sig:
            line += (f"SIGNAL {sig['direction'].upper()} {sig['strategy']} "
                     f"R:R {sig['risk_reward']} conf={sig['confidence']} score={r['score']}")
        else:
            line += "no signal"
        print(line)
    print("\nNo signal on most scans is normal — the bot avoids unnecessary trades.")
    return 0


def cmd_paper(args) -> int:
    from quantbot.config import get_settings
    from quantbot.notify.notifier import Notifier
    from quantbot.paper.trader import PaperTrader

    trader = PaperTrader(notifier=Notifier(get_settings()))
    print(f"Paper trading run #{trader.run_id} | equity {trader.equity():,.2f} | "
          f"poll every {args.poll}s | Ctrl+C to stop")
    try:
        trader.run(poll_seconds=args.poll, max_steps=args.steps)
    except KeyboardInterrupt:
        print("\nStopped. State is persisted; restarting resumes this run.")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from quantbot.config import get_settings

    settings = get_settings()
    if not settings.api_token:
        print("WARNING: QB_API_TOKEN is empty -> API auth is DISABLED. "
              "Fine on localhost, dangerous anywhere else.")
    print(f"Dashboard: http://{settings.host}:{settings.port}  (docs at /api/docs)")
    uvicorn.run("quantbot.api.server:app", host=settings.host, port=settings.port,
                log_level="info")
    return 0


def cmd_readiness(args) -> int:
    from quantbot.paper.readiness import evaluate_readiness

    report = evaluate_readiness()
    for c in report["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['name']:<28} actual={c['actual']:<22} required={c['required']}")
    print("\n" + report["recommendation"])
    return 0 if report["ready_for_live"] else 1


def cmd_mltrain(args) -> int:
    from quantbot.config import get_settings
    from quantbot.data.store import CandleStore
    from quantbot.data.yahoo import make_provider
    from quantbot.ml.model import TradeFilterModel

    settings = get_settings()
    provider_name = args.provider or settings.data_provider
    provider = make_provider(provider_name)
    symbol = args.symbol.upper()
    if provider_name == "synthetic":
        df = provider.fetch(symbol, settings.timeframe, limit=args.bars)
    else:
        df = CandleStore(provider).get(symbol, settings.timeframe, limit=args.bars)

    model = TradeFilterModel(model_type=args.model)
    print(f"Walk-forward validation on {len(df)} bars of {symbol}...")
    report = model.walk_forward_validate(df)
    print(json.dumps(report.to_dict(), indent=2))
    if not report.usable:
        print("\nVerdict: model shows NO reliable out-of-sample edge -> NOT saved. "
              "This is the honest outcome; do not force it.")
        return 1
    model.fit(df)
    path = model.save(symbol)
    print(f"\nVerdict: usable. Model saved to {path}. Enable with QB_ML_FILTER_ENABLED=true "
          f"(it can only VETO trades, never create them).")
    return 0


def cmd_selftest(args) -> int:
    import pytest

    print("Running the full test suite before trusting the system...")
    return pytest.main(["-q", "tests/"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantbot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backtest", help="run a backtest with realistic costs")
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--strategy", default="auto",
                   help="auto | trend_following | mean_reversion | momentum")
    p.add_argument("--bars", type=int, default=6000)
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--balance", type=float, default=10_000.0)
    p.add_argument("--provider", choices=["yahoo", "synthetic"], default=None)
    p.add_argument("--trades", type=int, default=8, help="how many recent trades to print")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("scan", help="scan and rank all configured markets")
    p.add_argument("--provider", choices=["yahoo", "synthetic"], default=None)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("paper", help="run the paper trader on live data")
    p.add_argument("--poll", type=int, default=300, help="seconds between scans")
    p.add_argument("--steps", type=int, default=None, help="stop after N steps (default: forever)")
    p.set_defaults(func=cmd_paper)

    p = sub.add_parser("serve", help="start the API + dashboard")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("readiness", help="evaluate live-trading readiness from paper results")
    p.set_defaults(func=cmd_readiness)

    p = sub.add_parser("mltrain", help="walk-forward validate + train the ML trade filter")
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--bars", type=int, default=8000)
    p.add_argument("--model", choices=["random_forest", "gradient_boosting"], default="random_forest")
    p.add_argument("--provider", choices=["yahoo", "synthetic"], default=None)
    p.set_defaults(func=cmd_mltrain)

    p = sub.add_parser("selftest", help="run the test suite")
    p.set_defaults(func=cmd_selftest)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
