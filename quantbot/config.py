"""Central configuration.

All settings come from environment variables (prefix ``QB_``) or a local
``.env`` file. Defaults are deliberately conservative: paper mode, small
per-trade risk, hard circuit breakers.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LIVE_CONFIRM_PHRASE = "I understand live trading risks real money"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QB_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- infrastructure ---
    database_url: str = "sqlite:///quantbot.db"
    redis_url: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    api_token: str = ""
    encryption_key: str = ""
    log_level: str = "INFO"

    # --- mode ---
    mode: Literal["paper", "live"] = "paper"
    live_trading_enabled: bool = False
    live_confirm: str = ""
    # Start the paper bot together with the server (for unattended devices);
    # otherwise it waits for "Start paper bot" / POST /api/bot/start.
    bot_autostart: bool = False

    # --- account / universe ---
    paper_starting_balance: float = 10_000.0
    symbols: str = "XAUUSD,EURUSD,GBPUSD,USDJPY,BTCUSD,SPY"
    timeframe: str = "1h"
    data_provider: Literal["yahoo", "synthetic"] = "yahoo"

    # --- risk limits (fractions of equity) ---
    risk_per_trade: float = Field(0.0075, gt=0, le=0.02)
    max_risk_per_trade: float = Field(0.01, gt=0, le=0.02)
    min_risk_per_trade: float = Field(0.0025, gt=0, le=0.01)
    daily_loss_limit: float = Field(0.03, gt=0, le=0.10)
    max_drawdown: float = Field(0.10, gt=0, le=0.30)
    max_open_positions: int = Field(3, ge=1, le=10)
    max_total_open_risk: float = Field(0.02, gt=0, le=0.05)
    losing_streak_threshold: int = Field(3, ge=2)
    min_risk_reward: float = Field(1.5, ge=1.0)

    # --- ML filter (optional; disabled until walk-forward validation passes) ---
    ml_filter_enabled: bool = False
    ml_threshold: float = Field(0.55, ge=0.5, le=0.8)

    # --- notifications ---
    discord_webhook: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    alert_email: str | None = None

    @field_validator("max_risk_per_trade")
    @classmethod
    def _cap_risk(cls, v: float) -> float:
        # Belt and braces: never allow more than 2% per trade no matter what
        # the environment says.
        return min(v, 0.02)

    @property
    def symbol_list(self) -> list[str]:
        return [s.strip().upper() for s in self.symbols.split(",") if s.strip()]

    def live_trading_unlocked(self) -> bool:
        """Live trading needs BOTH the flag and the exact confirmation phrase."""
        return self.live_trading_enabled and self.live_confirm == LIVE_CONFIRM_PHRASE


@lru_cache
def get_settings() -> Settings:
    return Settings()
