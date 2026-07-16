"""FastAPI application: REST API + dashboard.

Security:
- All /api routes (except /api/health) require the X-API-Key header to
  match QB_API_TOKEN (constant-time comparison).
- Simple per-IP rate limiting (120 requests/minute).
- Sensitive actions (bot start/stop, suspension reset) are audit-logged.
"""
from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from quantbot import __version__
from quantbot.config import get_settings
from quantbot.db.database import init_db, session_scope
from quantbot.db.models import AuditLog, BotRun, EquityPoint, RiskEventRecord, TradeRecord

log = logging.getLogger(__name__)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


# --------------------------------------------------------------------- #
# Bot lifecycle (paper trader in a background thread)
# --------------------------------------------------------------------- #
class BotManager:
    def __init__(self):
        self.trader = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.poll_seconds = 300
        self.last_summary: dict | None = None
        self.last_error: str | None = None
        self.started_at: float | None = None
        self.lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, poll_seconds: int = 300) -> dict:
        with self.lock:
            if self.running:
                raise HTTPException(409, "Bot is already running")
            from quantbot.notify.notifier import Notifier
            from quantbot.paper.trader import PaperTrader

            settings = get_settings()
            if settings.mode == "live":
                # Hard gate: live mode must pass the readiness + config checks.
                from quantbot.broker.live import assert_live_trading_allowed
                assert_live_trading_allowed()
                raise HTTPException(400, (
                    "Live gates passed, but no live broker adapter is configured. "
                    "Implement quantbot.broker.live.LiveBrokerAdapter for your broker."))

            self.trader = PaperTrader(notifier=Notifier(settings))
            self.poll_seconds = max(30, int(poll_seconds))
            self.stop_event.clear()
            self.last_error = None
            self.started_at = time.time()
            self.thread = threading.Thread(target=self._loop, daemon=True, name="paper-trader")
            self.thread.start()
            return {"running": True, "poll_seconds": self.poll_seconds,
                    "run_id": self.trader.run_id}

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.last_summary = self.trader.step()
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.exception("Bot step failed")
            self.stop_event.wait(self.poll_seconds)

    def stop(self) -> dict:
        with self.lock:
            if not self.running:
                return {"running": False}
            self.stop_event.set()
            self.thread.join(timeout=30)
            return {"running": self.running}


bot = BotManager()


# --------------------------------------------------------------------- #
# Auth + rate limiting
# --------------------------------------------------------------------- #
_rate: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()
RATE_LIMIT = 120  # requests per minute per IP


def _rate_limited(ip: str) -> bool:
    now = time.time()
    with _rate_lock:
        q = _rate[ip]
        while q and q[0] < now - 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return True
        q.append(now)
        return False


async def require_auth(request: Request) -> None:
    if _rate_limited(request.client.host if request.client else "unknown"):
        raise HTTPException(429, "Rate limit exceeded")
    token = get_settings().api_token
    if not token:
        return  # auth disabled (local use); /api/status surfaces a warning
    provided = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(provided, token):
        raise HTTPException(401, "Invalid or missing X-API-Key header")


def _audit(action: str, details: dict, actor: str = "api") -> None:
    with session_scope() as s:
        s.add(AuditLog(actor=actor, action=action, details=details))


# --------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------- #
class StartRequest(BaseModel):
    poll_seconds: int = Field(300, ge=30, le=3600)


class BacktestRequest(BaseModel):
    symbol: str = "XAUUSD"
    strategy: str = "auto"
    bars: int = Field(4000, ge=500, le=20000)
    timeframe: str = "1h"
    provider: str | None = None  # default: settings.data_provider
    initial_balance: float = Field(10_000.0, gt=0)


class ResetSuspensionRequest(BaseModel):
    actor: str = Field(min_length=2, max_length=64)


# --------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------- #
def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Unattended devices: QB_BOT_AUTOSTART starts (and resumes) the paper
        # bot with the server. Failures are logged, never fatal to the API.
        if get_settings().bot_autostart and not bot.running:
            try:
                result = await run_in_threadpool(bot.start, bot.poll_seconds)
                _audit("bot_start", result, actor="autostart")
                log.info("Paper bot autostarted (QB_BOT_AUTOSTART=true)")
            except Exception as exc:
                bot.last_error = f"Autostart failed: {exc}"
                log.exception("Paper bot autostart failed")
        yield
        if bot.running:
            await run_in_threadpool(bot.stop)

    app = FastAPI(title="QuantBot", version=__version__, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", lifespan=lifespan)
    init_db()
    protected = [Depends(require_auth)]

    # ---------------- health / status ----------------
    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/status", dependencies=protected)
    async def status():
        settings = get_settings()
        out = {
            "version": __version__,
            "mode": settings.mode,
            "bot_running": bot.running,
            "poll_seconds": bot.poll_seconds if bot.running else None,
            "uptime_seconds": int(time.time() - bot.started_at) if bot.running and bot.started_at else 0,
            "last_step": bot.last_summary,
            "last_error": bot.last_error,
            "data_provider": settings.data_provider,
            "symbols": settings.symbol_list,
            "timeframe": settings.timeframe,
            "auth_enabled": bool(settings.api_token),
            "ml_filter_enabled": settings.ml_filter_enabled,
        }
        if not settings.api_token:
            out["warning"] = "QB_API_TOKEN is empty — API auth is DISABLED. Set it before exposing this server."
        if bot.trader is not None:
            out["account"] = bot.trader.status()
        return out

    # ---------------- bot control ----------------
    @app.post("/api/bot/start", dependencies=protected)
    async def bot_start(req: StartRequest):
        result = await run_in_threadpool(bot.start, req.poll_seconds)
        _audit("bot_start", result)
        return result

    @app.post("/api/bot/stop", dependencies=protected)
    async def bot_stop():
        result = await run_in_threadpool(bot.stop)
        _audit("bot_stop", result)
        return result

    # ---------------- account / trades ----------------
    @app.get("/api/account", dependencies=protected)
    async def account():
        if bot.trader is None:
            raise HTTPException(404, "Bot has not been started in this session yet")
        return bot.trader.status()

    @app.get("/api/positions", dependencies=protected)
    async def positions():
        if bot.trader is None:
            return []
        return bot.trader.status()["open_positions"]

    @app.get("/api/trades", dependencies=protected)
    async def trades(limit: int = 100, mode: str | None = None):
        limit = min(limit, 1000)
        with session_scope() as s:
            q = s.query(TradeRecord).order_by(TradeRecord.id.desc()).limit(limit)
            if mode:
                q = q.filter(TradeRecord.mode == mode)
            rows = q.all()
        return [
            {
                "id": r.id, "run_id": r.run_id, "mode": r.mode, "symbol": r.symbol,
                "strategy": r.strategy, "direction": r.direction, "qty": r.qty,
                "entry_time": r.entry_time.isoformat() if r.entry_time else None,
                "entry_price": r.entry_price, "stop_loss": r.stop_loss,
                "take_profit": r.take_profit,
                "exit_time": r.exit_time.isoformat() if r.exit_time else None,
                "exit_price": r.exit_price, "exit_reason": r.exit_reason,
                "pnl": r.pnl, "fees": r.fees, "risk_amount": r.risk_amount,
                "reasons": r.reasons,
            }
            for r in rows
        ]

    @app.get("/api/equity", dependencies=protected)
    async def equity(run_id: int | None = None, limit: int = 2000):
        with session_scope() as s:
            if run_id is None:
                latest = (s.query(BotRun).filter(BotRun.mode == "paper")
                          .order_by(BotRun.id.desc()).first())
                run_id = latest.id if latest else None
            q = s.query(EquityPoint).order_by(EquityPoint.ts)
            if run_id is not None:
                q = q.filter(EquityPoint.run_id == run_id)
            rows = q.all()
        step = max(1, len(rows) // min(limit, 5000))
        rows = rows[::step]
        return {"run_id": run_id,
                "points": [{"ts": r.ts.isoformat(), "equity": r.equity,
                            "drawdown": r.drawdown} for r in rows]}

    # ---------------- risk ----------------
    @app.get("/api/risk/events", dependencies=protected)
    async def risk_events(limit: int = 100):
        with session_scope() as s:
            rows = (s.query(RiskEventRecord).order_by(RiskEventRecord.id.desc())
                    .limit(min(limit, 500)).all())
        return [{"id": r.id, "ts": r.ts.isoformat(), "type": r.event_type,
                 "severity": r.severity, "message": r.message, "details": r.details}
                for r in rows]

    @app.get("/api/risk/limits", dependencies=protected)
    async def risk_limits():
        s = get_settings()
        return {
            "risk_per_trade": s.risk_per_trade, "max_risk_per_trade": s.max_risk_per_trade,
            "min_risk_per_trade": s.min_risk_per_trade, "daily_loss_limit": s.daily_loss_limit,
            "max_drawdown": s.max_drawdown, "max_open_positions": s.max_open_positions,
            "max_total_open_risk": s.max_total_open_risk,
            "losing_streak_threshold": s.losing_streak_threshold,
            "min_risk_reward": s.min_risk_reward,
        }

    @app.post("/api/risk/reset-suspension", dependencies=protected)
    async def reset_suspension(req: ResetSuspensionRequest):
        if bot.trader is None:
            raise HTTPException(404, "Bot has not been started in this session")
        ok = bot.trader.risk.reset_suspension(req.actor)
        _audit("risk_suspension_reset", {"actor": req.actor, "applied": ok}, actor=req.actor)
        if not ok:
            raise HTTPException(400, "System is not in a drawdown suspension")
        return {"reset": True, "risk": bot.trader.risk.snapshot()}

    # ---------------- research ----------------
    @app.get("/api/scan", dependencies=protected)
    async def scan(fresh: bool = False):
        from quantbot import cache

        if not fresh:
            cached = cache.get("market_scan")
            if cached is not None:
                return cached

        def _scan():
            from quantbot.data.store import CandleStore
            from quantbot.data.yahoo import make_provider
            from quantbot.scanner import scan_markets

            settings = get_settings()
            if bot.trader is not None:
                return bot.trader.scan()
            store = CandleStore(make_provider(settings.data_provider))
            return scan_markets(store, settings.symbol_list, settings.timeframe)

        result = await run_in_threadpool(_scan)
        cache.put("market_scan", result, ttl_seconds=60)
        return result

    @app.get("/api/strategies", dependencies=protected)
    async def strategies():
        from quantbot.strategies import ALL_STRATEGIES
        from quantbot.strategies.selector import StrategySelector

        return [{"name": "auto", "description": StrategySelector.description}] + [
            {"name": name, "description": cls.description}
            for name, cls in ALL_STRATEGIES.items()
        ]

    @app.get("/api/candles", dependencies=protected)
    async def candles(symbol: str = "XAUUSD", limit: int = 300):
        def _load():
            from quantbot.data.store import CandleStore
            from quantbot.data.yahoo import make_provider

            settings = get_settings()
            store = CandleStore(make_provider(settings.data_provider))
            df = store.get(symbol.upper(), settings.timeframe, limit=min(limit, 1000))
            return [{"ts": ts.isoformat(), "open": float(r["open"]), "high": float(r["high"]),
                     "low": float(r["low"]), "close": float(r["close"]),
                     "volume": float(r["volume"])} for ts, r in df.iterrows()]

        return await run_in_threadpool(_load)

    @app.post("/api/backtest", dependencies=protected)
    async def backtest(req: BacktestRequest):
        def _run():
            from quantbot.backtest.engine import Backtester
            from quantbot.data.markets import get_spec
            from quantbot.data.store import CandleStore
            from quantbot.data.yahoo import make_provider
            from quantbot.risk.engine import RiskEngine, RiskLimits
            from quantbot.strategies import make_strategy

            settings = get_settings()
            provider = make_provider(req.provider or settings.data_provider)
            symbol = req.symbol.upper()
            spec = get_spec(symbol)
            if (req.provider or settings.data_provider) == "synthetic":
                df = provider.fetch(symbol, req.timeframe, limit=req.bars)
            else:
                df = CandleStore(provider).get(symbol, req.timeframe, limit=req.bars)
            risk = RiskEngine(RiskLimits.from_settings(settings), req.initial_balance)
            bt = Backtester(spec, risk, req.initial_balance)
            result = bt.run(df, make_strategy(req.strategy))

            eq = result.equity
            step = max(1, len(eq) // 1500)
            return {
                "symbol": symbol, "strategy": req.strategy, "bars": len(df),
                "start": str(df.index[0]), "end": str(df.index[-1]),
                "metrics": {k: (None if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf")))
                                else v) for k, v in result.metrics.items()},
                "equity": [{"ts": str(ts), "equity": round(float(v), 2),
                            "drawdown": round(float(result.drawdown.loc[ts]), 5)}
                           for ts, v in eq.iloc[::step].items()],
                "trades": [
                    {"symbol": t.symbol, "strategy": t.strategy, "direction": t.direction,
                     "qty": round(t.qty, 6), "entry_time": str(t.entry_time),
                     "entry_price": t.entry_price, "exit_time": str(t.exit_time),
                     "exit_price": t.exit_price, "exit_reason": t.exit_reason,
                     "pnl": round(t.pnl, 2), "r_multiple": round(t.r_multiple, 2),
                     "reasons": t.reasons}
                    for t in result.trades[-200:]
                ],
                "risk_events": len(result.risk_events),
            }

        try:
            out = await run_in_threadpool(_run)
        except Exception as exc:
            raise HTTPException(400, f"Backtest failed: {exc}")
        _audit("backtest", {"symbol": req.symbol, "strategy": req.strategy, "bars": req.bars})
        return out

    @app.get("/api/readiness", dependencies=protected)
    async def readiness():
        from quantbot.paper.readiness import evaluate_readiness

        return await run_in_threadpool(evaluate_readiness)

    @app.get("/api/ml/validate", dependencies=protected)
    async def ml_validate(symbol: str = "XAUUSD", bars: int = 6000, provider: str | None = None):
        def _run():
            from quantbot.data.store import CandleStore
            from quantbot.data.yahoo import make_provider
            from quantbot.ml.model import TradeFilterModel

            settings = get_settings()
            prov = make_provider(provider or settings.data_provider)
            if (provider or settings.data_provider) == "synthetic":
                df = prov.fetch(symbol.upper(), settings.timeframe, limit=bars)
            else:
                df = CandleStore(prov).get(symbol.upper(), settings.timeframe, limit=bars)
            return TradeFilterModel().walk_forward_validate(df).to_dict()

        try:
            return await run_in_threadpool(_run)
        except Exception as exc:
            raise HTTPException(400, f"Validation failed: {exc}")

    # ---------------- dashboard ----------------
    if DASHBOARD_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(str(DASHBOARD_DIR / "index.html"))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("Unhandled API error: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    return app


app = create_app()
