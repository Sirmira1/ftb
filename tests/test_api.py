import pytest
from fastapi.testclient import TestClient

HEADERS = {"X-API-Key": "test-token"}


@pytest.fixture(scope="module")
def client():
    from quantbot.api import server

    server._rate.clear()
    with TestClient(server.create_app()) as c:
        yield c
    server._rate.clear()


def test_health_is_public(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_api_requires_token(client):
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/trades").status_code == 401
    assert client.post("/api/bot/start", json={}).status_code == 401


def test_wrong_token_rejected(client):
    r = client.get("/api/status", headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_status_with_token(client):
    r = client.get("/api/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "paper"
    assert body["auth_enabled"] is True
    assert body["bot_running"] is False


def test_risk_limits_exposed(client):
    r = client.get("/api/risk/limits", headers=HEADERS)
    assert r.status_code == 200
    limits = r.json()
    assert limits["max_risk_per_trade"] <= 0.02
    assert limits["daily_loss_limit"] <= 0.10


def test_strategies_listed(client):
    r = client.get("/api/strategies", headers=HEADERS)
    names = {s["name"] for s in r.json()}
    assert {"auto", "trend_following", "mean_reversion", "momentum"} <= names


def test_backtest_endpoint_runs(client):
    r = client.post("/api/backtest", headers=HEADERS, json={
        "symbol": "XAUUSD", "strategy": "auto", "bars": 2000, "provider": "synthetic"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["metrics"]["num_trades"] >= 0
    assert len(body["equity"]) > 100
    for t in body["trades"]:
        assert t["reasons"]


def test_readiness_endpoint(client):
    r = client.get("/api/readiness", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["ready_for_live"] is False


def test_rate_limiting(client):
    from quantbot.api import server

    server._rate.clear()
    last = None
    for _ in range(130):  # /api/health is exempt; protected routes are limited
        last = client.get("/api/risk/limits", headers=HEADERS)
    assert last.status_code == 429
    server._rate.clear()


def test_bot_autostart(monkeypatch):
    """QB_BOT_AUTOSTART starts the paper bot with the server (unattended mode)."""
    from quantbot import config
    from quantbot.api import server
    from quantbot.db.database import session_scope
    from quantbot.db.models import BotRun

    monkeypatch.setenv("QB_BOT_AUTOSTART", "true")
    config.get_settings.cache_clear()
    server._rate.clear()
    try:
        with TestClient(server.create_app()) as c:
            r = c.get("/api/status", headers=HEADERS)
            assert r.status_code == 200
            assert r.json()["bot_running"] is True
        assert server.bot.running is False  # stopped gracefully on shutdown
    finally:
        config.get_settings.cache_clear()
        server._rate.clear()
        # Leave no 'running' paper run behind for other tests to resume.
        with session_scope() as s:
            for run in s.query(BotRun).filter(BotRun.status == "running"):
                run.status = "stopped"
