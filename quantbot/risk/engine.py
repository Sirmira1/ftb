"""Risk management engine — the most important module in the platform.

Responsibilities:
- Fixed-fractional position sizing (default 0.75% of equity, hard cap 1%).
- Rejecting any order without a stop loss / take profit / holding limit.
- Dynamic de-risking on losing streaks; cautious re-risking on good runs.
- Daily loss circuit breaker (halt for the rest of the day).
- Maximum drawdown suspension (sticky: requires manual review to resume).
- Volatility emergency block with hysteresis, and price-gap detection.
- Portfolio caps: max open positions, max total open risk, leverage cap.

The engine is deliberately conservative: when any check is ambiguous the
trade is rejected. Missing a trade costs nothing; a blown account is fatal.
"""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from enum import Enum

from quantbot.strategies.base import Signal

log = logging.getLogger(__name__)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class RiskState(str, Enum):
    ACTIVE = "active"
    DAILY_HALT = "daily_halt"               # daily loss limit hit; resets next day
    SUSPENDED_DRAWDOWN = "suspended_drawdown"  # sticky; manual review required
    VOLATILITY_BLOCK = "volatility_block"   # auto-recovers when vol normalizes


@dataclass
class RiskEvent:
    ts: dt.datetime
    event_type: str
    severity: str  # info | warning | critical
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class RiskLimits:
    risk_per_trade: float = 0.0075
    max_risk_per_trade: float = 0.01
    min_risk_per_trade: float = 0.0025
    daily_loss_limit: float = 0.03
    max_drawdown: float = 0.10
    max_open_positions: int = 3
    max_total_open_risk: float = 0.02
    losing_streak_threshold: int = 3
    min_risk_reward: float = 1.5
    max_leverage: float = 3.0          # position notional <= equity * this
    vol_block_enter: float = 0.97      # ATR percentile that triggers the block
    vol_block_exit: float = 0.90       # ... and where it releases (hysteresis)
    gap_atr_emergency: float = 3.0     # open gaps > 3x ATR block new entries

    @classmethod
    def from_settings(cls, s) -> "RiskLimits":
        return cls(
            risk_per_trade=s.risk_per_trade,
            max_risk_per_trade=s.max_risk_per_trade,
            min_risk_per_trade=s.min_risk_per_trade,
            daily_loss_limit=s.daily_loss_limit,
            max_drawdown=s.max_drawdown,
            max_open_positions=s.max_open_positions,
            max_total_open_risk=s.max_total_open_risk,
            losing_streak_threshold=s.losing_streak_threshold,
            min_risk_reward=s.min_risk_reward,
        )


@dataclass
class RiskDecision:
    approved: bool
    qty: float = 0.0
    risk_amount: float = 0.0
    risk_fraction: float = 0.0
    reasons: list[str] = field(default_factory=list)


class RiskEngine:
    def __init__(self, limits: RiskLimits, initial_equity: float):
        self.limits = limits
        self.initial_equity = initial_equity
        self.peak_equity = initial_equity
        self.day_start_equity = initial_equity
        self.current_day: dt.date | None = None
        self.state = RiskState.ACTIVE
        self.consecutive_losses = 0
        self.recent_results: list[float] = []  # last N trade P&Ls
        self.events: list[RiskEvent] = []
        self.gap_block_until: dt.datetime | None = None

    # ------------------------------------------------------------------ #
    # State machine driven by every new bar
    # ------------------------------------------------------------------ #
    def on_bar(
        self,
        ts: dt.datetime,
        equity: float,
        atr_percentile: float | None = None,
        gap_in_atr: float | None = None,
    ) -> None:
        # Day rollover: new day lifts a daily halt and resets the anchor.
        day = ts.date()
        if day != self.current_day:
            self.current_day = day
            self.day_start_equity = equity
            if self.state == RiskState.DAILY_HALT:
                self._set_state(ts, RiskState.ACTIVE, "New session — daily halt lifted")

        # Peak / drawdown tracking. Drawdown suspension is sticky.
        self.peak_equity = max(self.peak_equity, equity)
        drawdown = 1.0 - equity / self.peak_equity if self.peak_equity > 0 else 0.0
        if drawdown >= self.limits.max_drawdown and self.state != RiskState.SUSPENDED_DRAWDOWN:
            self._emit(ts, "max_drawdown", "critical",
                       f"Drawdown {drawdown:.1%} breached limit "
                       f"{self.limits.max_drawdown:.0%} — system suspended, manual review required",
                       {"drawdown": drawdown, "equity": equity, "peak": self.peak_equity})
            self.state = RiskState.SUSPENDED_DRAWDOWN
            return
        if self.state == RiskState.SUSPENDED_DRAWDOWN:
            return  # only reset_suspension() can leave this state

        # Daily loss circuit breaker.
        day_loss = 1.0 - equity / self.day_start_equity if self.day_start_equity > 0 else 0.0
        if day_loss >= self.limits.daily_loss_limit and self.state == RiskState.ACTIVE:
            self._emit(ts, "daily_loss_limit", "critical",
                       f"Daily loss {day_loss:.1%} hit the {self.limits.daily_loss_limit:.0%} "
                       f"limit — trading halted until next session",
                       {"day_loss": day_loss})
            self.state = RiskState.DAILY_HALT
            return
        if self.state == RiskState.DAILY_HALT:
            return

        # Volatility emergency with hysteresis.
        if atr_percentile is not None:
            if self.state == RiskState.ACTIVE and atr_percentile >= self.limits.vol_block_enter:
                self._emit(ts, "volatility_spike", "warning",
                           f"Volatility at {atr_percentile:.0%} percentile — new entries blocked",
                           {"atr_percentile": atr_percentile})
                self.state = RiskState.VOLATILITY_BLOCK
            elif self.state == RiskState.VOLATILITY_BLOCK and atr_percentile <= self.limits.vol_block_exit:
                self._set_state(ts, RiskState.ACTIVE, "Volatility normalized — entries re-enabled")

        # Price-gap emergency (news events, liquidity holes): short cool-off.
        if gap_in_atr is not None and gap_in_atr >= self.limits.gap_atr_emergency:
            self.gap_block_until = ts + dt.timedelta(hours=4)
            self._emit(ts, "price_gap", "warning",
                       f"Price gapped {gap_in_atr:.1f}x ATR — entries paused 4h",
                       {"gap_in_atr": gap_in_atr})

    # ------------------------------------------------------------------ #
    # Dynamic per-trade risk
    # ------------------------------------------------------------------ #
    def current_risk_fraction(self) -> float:
        base = self.limits.risk_per_trade
        streak = self.limits.losing_streak_threshold

        # De-risk on losing streaks — fast and aggressive.
        if self.consecutive_losses >= 2 * streak:
            base *= 0.25
        elif self.consecutive_losses >= streak:
            base *= 0.5

        # Re-risk slowly and only on solid recent evidence.
        elif len(self.recent_results) >= 10:
            recent = self.recent_results[-10:]
            wins = [r for r in recent if r > 0]
            losses = [abs(r) for r in recent if r < 0]
            win_rate = len(wins) / len(recent)
            profit_factor = (sum(wins) / sum(losses)) if losses else 2.0
            if win_rate >= 0.6 and profit_factor >= 1.5:
                base *= 1.15

        return min(max(base, self.limits.min_risk_per_trade), self.limits.max_risk_per_trade)

    # ------------------------------------------------------------------ #
    # Order gate
    # ------------------------------------------------------------------ #
    def evaluate_entry(
        self,
        signal: Signal,
        equity: float,
        open_risk: float,          # sum of risk_amount across open positions
        open_positions: int,
        spec,                      # SymbolSpec
        ts: dt.datetime | None = None,
    ) -> RiskDecision:
        reasons: list[str] = []

        if self.state != RiskState.ACTIVE:
            return RiskDecision(False, reasons=[f"Trading blocked: risk state is {self.state.value}"])
        if ts is not None and self.gap_block_until is not None and ts < self.gap_block_until:
            return RiskDecision(False, reasons=["Trading paused after price gap emergency"])
        if not signal.is_sane():
            return RiskDecision(False, reasons=["Signal rejected: stop/take-profit not on the correct side of entry"])
        if signal.max_holding_bars <= 0:
            return RiskDecision(False, reasons=["Signal rejected: missing max holding time"])
        if open_positions >= self.limits.max_open_positions:
            return RiskDecision(False, reasons=[f"Max open positions ({self.limits.max_open_positions}) reached"])

        rr = signal.risk_reward()
        if rr < self.limits.min_risk_reward:
            return RiskDecision(False, reasons=[
                f"Risk/reward {rr:.2f} below minimum {self.limits.min_risk_reward:.2f}"])

        risk_fraction = self.current_risk_fraction()
        risk_amount = equity * risk_fraction

        if open_risk + risk_amount > equity * self.limits.max_total_open_risk:
            return RiskDecision(False, reasons=[
                f"Portfolio risk cap: {open_risk / equity:.2%} already at risk, "
                f"limit {self.limits.max_total_open_risk:.2%}"])

        stop_distance = abs(signal.entry_hint - signal.stop_loss)
        if stop_distance <= 0:
            return RiskDecision(False, reasons=["Zero stop distance"])

        qty = risk_amount / stop_distance

        # Leverage cap: notional must stay within max_leverage x equity.
        max_notional = equity * self.limits.max_leverage
        if qty * signal.entry_hint > max_notional:
            qty = max_notional / signal.entry_hint
            risk_amount = qty * stop_distance
            reasons.append(f"Size capped by {self.limits.max_leverage:.0f}x leverage limit")

        # Round to the instrument's step; enforce minimum size.
        if spec.qty_step > 0:
            qty = (qty // spec.qty_step) * spec.qty_step
        if qty < spec.min_qty:
            return RiskDecision(False, reasons=[
                f"Position of {qty:g} below the minimum tradeable size {spec.min_qty:g}"])
        risk_amount = qty * stop_distance

        if self.consecutive_losses >= self.limits.losing_streak_threshold:
            reasons.append(
                f"Risk reduced after {self.consecutive_losses} consecutive losses "
                f"({risk_fraction:.2%} per trade)")
        reasons.append(f"Risking {risk_amount:.2f} ({risk_amount / equity:.2%} of equity), R:R {rr:.2f}")
        return RiskDecision(True, qty=qty, risk_amount=risk_amount,
                            risk_fraction=risk_fraction, reasons=reasons)

    # ------------------------------------------------------------------ #
    # Feedback / control
    # ------------------------------------------------------------------ #
    def on_trade_closed(self, pnl: float, ts: dt.datetime | None = None) -> None:
        self.recent_results.append(pnl)
        self.recent_results = self.recent_results[-50:]
        if pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses == self.limits.losing_streak_threshold:
                self._emit(ts or _utcnow(), "losing_streak", "warning",
                           f"{self.consecutive_losses} consecutive losses — per-trade risk halved",
                           {"streak": self.consecutive_losses})
        else:
            self.consecutive_losses = 0

    def reset_suspension(self, actor: str) -> bool:
        """Manual acknowledgment after a max-drawdown suspension."""
        if self.state != RiskState.SUSPENDED_DRAWDOWN:
            return False
        self.state = RiskState.ACTIVE
        self.peak_equity = max(self.day_start_equity, 1e-9)  # re-anchor the peak
        self._emit(_utcnow(), "suspension_reset", "info",
                   f"Drawdown suspension manually cleared by {actor}", {"actor": actor})
        return True

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "peak_equity": self.peak_equity,
            "day_start_equity": self.day_start_equity,
            "current_day": str(self.current_day) if self.current_day else None,
            "consecutive_losses": self.consecutive_losses,
            "current_risk_fraction": self.current_risk_fraction(),
        }

    # ------------------------------------------------------------------ #
    def _set_state(self, ts: dt.datetime, state: RiskState, msg: str) -> None:
        self.state = state
        self._emit(ts, "state_change", "info", msg, {"state": state.value})

    def _emit(self, ts: dt.datetime, event_type: str, severity: str, message: str, details: dict) -> None:
        event = RiskEvent(ts=ts, event_type=event_type, severity=severity,
                          message=message, details=details)
        self.events.append(event)
        log.log(logging.CRITICAL if severity == "critical" else logging.WARNING
                if severity == "warning" else logging.INFO, "RISK %s: %s", event_type, message)
