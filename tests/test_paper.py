from quantbot.notify.notifier import NullNotifier
from quantbot.paper.readiness import evaluate_readiness
from quantbot.paper.trader import PaperTrader


def test_paper_trader_steps_and_persists():
    trader = PaperTrader(notifier=NullNotifier())
    assert abs(trader.equity() - 10_000.0) < 1e-6  # configured virtual balance
    summary = None
    for _ in range(3):
        summary = trader.step()
    assert summary["symbols_ok"] >= 1
    assert trader.equity() > 0
    status = trader.status()
    assert status["mode"] == "paper"
    assert status["risk"]["state"] in (
        "active", "volatility_block", "daily_halt", "suspended_drawdown")


def test_paper_trader_resumes_same_run():
    t1 = PaperTrader(notifier=NullNotifier())
    t1.step()
    run_id, equity = t1.run_id, t1.equity()

    t2 = PaperTrader(notifier=NullNotifier())  # fresh instance, same DB
    assert t2.run_id == run_id
    assert abs(t2.equity() - equity) < 1.0
    assert len(t2.positions) == len(t1.positions)


def test_readiness_report_json_serializable_with_history():
    """Regression: NaN metrics (e.g. risk-of-ruin with <10 trades) must not
    leak into the report — the API serializes it as JSON."""
    import json

    trader = PaperTrader(notifier=NullNotifier())
    trader.step()  # ensures at least one equity point exists
    report = evaluate_readiness()
    json.dumps(report)  # raises ValueError if NaN/inf slipped through
    assert "metrics" in report


def test_readiness_not_ready_without_history():
    report = evaluate_readiness()
    assert report["ready_for_live"] is False
    failing = {c["name"] for c in report["checks"] if not c["passed"]}
    assert failing  # at least one failing criterion, precisely named
    assert "Do not shortcut this gate" in report["recommendation"]
