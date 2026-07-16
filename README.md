# QuantBot — a risk-first automated trading research platform

QuantBot analyzes markets (gold, major FX, crypto, ETFs), finds trade
opportunities with explainable strategies, sizes every position with strict
risk rules, backtests with realistic costs, and paper-trades on live data —
all with free/open-source tools.

**What this is NOT:** a money printer. Nothing here guarantees profits.
The system is designed the way professional desks think about the problem:

1. Protect capital
2. Avoid large losses
3. Earn consistent *risk-adjusted* returns
4. Avoid unnecessary trades
5. Survive long enough for any edge to matter

Live trading is **disabled by default** and locked behind a paper-trading
validation gate that cannot be bypassed by a config flag alone.

---

## Architecture

```
quantbot/
├── config.py          # all settings via QB_* env vars / .env
├── cache.py           # Redis or in-process TTL cache
├── scanner.py         # ranks markets by current risk/reward
├── data/              # PHASE 1 — data engine
│   ├── markets.py     #   symbol specs w/ realistic spread & slippage
│   ├── provider.py    #   provider interface + strict OHLCV validation
│   ├── yahoo.py       #   free market data (yfinance)
│   ├── synthetic.py   #   regime-switching generator for offline tests
│   └── store.py       #   SQL candle cache
├── indicators/        # PHASE 2 — EMA, RSI(Wilder), ATR, ADX, Bollinger, VWAP, Donchian
├── backtest/          # PHASE 2 — event-driven engine, costs, full metrics
├── strategies/        # PHASE 3 — trend / mean-reversion / momentum + regime selector
├── risk/              # PHASE 4 — sizing, circuit breakers, drawdown suspension
├── paper/             # PHASE 5 — paper trader + live-readiness gate
├── db/                # SQLAlchemy models (SQLite default, PostgreSQL supported)
├── ml/                # PHASE 7 — optional ML trade filter, walk-forward validated
├── api/               # PHASE 6 — FastAPI: auth, rate limiting, audit log
├── dashboard/         # PHASE 6 — dark professional dashboard (no build step)
├── notify/            # Discord webhook + email alerts
├── security/          # Fernet encryption for broker credentials
└── broker/            # live-trading gate (no live code until it passes)
tests/                 # 50+ unit/integration tests
```

## Quick start (Windows / macOS / Linux)

```bash
# 1. Python 3.12+ virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows      (source .venv/bin/activate on unix)

# 2. Install
pip install -r requirements.txt

# 3. Configure
copy .env.example .env            # (cp on unix) — then set QB_API_TOKEN!
python -c "import secrets; print(secrets.token_urlsafe(32))"   # make a token

# 4. Let the system test itself first
python -m quantbot selftest

# 5. Try a backtest (real gold data from Yahoo; use --provider synthetic offline)
python -m quantbot backtest --symbol XAUUSD --strategy auto --bars 6000

# 6. Start the dashboard + API
python -m quantbot serve          # -> http://127.0.0.1:8000
```

In the dashboard, paste your `QB_API_TOKEN` (⚿ button), then press
**Start paper bot**. It scans every 5 minutes, trades a $10,000 virtual
account on live prices, and explains every decision.

### Docker (with PostgreSQL + Redis)

```bash
cp .env.example .env   # set QB_API_TOKEN
docker compose up --build     # dashboard on http://127.0.0.1:8000
```

### Running unattended (always-on device)

The bot is designed to run 24/7 on a small always-on machine (Raspberry Pi,
mini PC, VPS). All state is persisted, so restarts resume the paper session
instead of resetting it. Two things to set up:

1. `QB_BOT_AUTOSTART=true` in `.env` — the paper bot then starts together
   with the server after every boot/crash, with no dashboard click needed.
2. Something that restarts the process itself: `docker compose up -d`
   (already configured with `restart: unless-stopped`) or a systemd unit
   running `python -m quantbot serve`.

The device must stay awake — a laptop that sleeps stops the bot. Data
refreshes tolerate feed hiccups: if the provider fails, the bot keeps
working on cached bars and retries on the next cycle.

## CLI reference

| Command | What it does |
|---|---|
| `python -m quantbot backtest --symbol XAUUSD --strategy auto --bars 6000` | Backtest with spread/slippage/commission and next-bar fills |
| `python -m quantbot scan` | Compare all markets, rank current opportunities |
| `python -m quantbot paper --poll 300` | Run the paper trader in the terminal |
| `python -m quantbot serve` | API + dashboard |
| `python -m quantbot readiness` | Are the paper results good enough for live? |
| `python -m quantbot mltrain --symbol XAUUSD` | Walk-forward validate (and maybe save) the ML filter |
| `python -m quantbot selftest` | Run the whole test suite |

Strategies: `auto` (regime selector), `trend_following`, `mean_reversion`, `momentum`.

## The strategies

| Strategy | Trades when | Core logic |
|---|---|---|
| **Trend following** | ADX ≥ 20, clear trend | EMA21/55 cross + rising/falling EMA200 filter + RSI confirmation; 2×ATR stop, 2.25R target |
| **Mean reversion** | ADX < 20 quiet ranges | Bollinger z-score ≥ 2 stretch + RSI exhaustion turn; target = the mean; skips trades that can't pay ≥1.5R |
| **Momentum breakout** | Volatility expansion | 20-bar Donchian breakout + volume + ATR(5)/ATR(20) expansion; 2×ATR trailing stop |

The **selector** classifies the regime (trending / ranging / high-volatility /
mixed) from ADX and the ATR percentile, routes to the matching strategy, and
**benches** any strategy whose recent live results are clearly negative.
In "mixed" conditions it deliberately does nothing.

## The risk engine (the part that matters)

- **Position sizing:** 0.75% of equity risked per trade (hard cap 1%, floor
  0.25%). $10,000 account → roughly $75 at risk per trade.
- **Every order** must carry a stop loss, a take profit and a max holding
  time or it is rejected.
- **Losing streaks:** 3 consecutive losses → risk halved; 6 → quartered.
  Re-risking requires 10-trade evidence (win rate ≥ 60%, PF ≥ 1.5).
- **Daily loss limit:** −3% in a day → trading halts until the next session.
- **Max drawdown:** −10% from peak → system suspends and *stays* suspended
  until a human acknowledges review (audited).
- **Market emergencies:** entries blocked while volatility is above its 97th
  percentile (hysteresis release at 90th); a >3×ATR price gap cancels queued
  orders and pauses entries for 4 hours.
- **Portfolio caps:** max 3 open positions, max 2% total equity at risk,
  max 3× leverage per position.

## Backtesting honestly

Fills happen at the **next bar's open** (never the signal bar), paying half
the spread plus ATR-proportional slippage; take-profits fill only at the
limit price; when a bar touches both stop and target, **the stop wins**;
gaps through a stop fill at the (worse) open price. Metrics include Sharpe,
Sortino, max drawdown + recovery time, profit factor, expectancy, average R,
and a Monte-Carlo **risk of ruin** estimate from your actual trade
distribution.

If a strategy only makes money without costs, it doesn't make money.

## Paper trading → live gate

The paper trader uses identical rules on live data and persists everything
(trades, equity, risk events, account snapshots — restarts resume). Live
trading requires **all** of:

1. ≥ 30 days of paper trading, ≥ 20 closed trades
2. Positive expectancy, profit factor ≥ 1.1, win rate ≥ 35%
3. Max drawdown < 10% and zero drawdown suspensions
4. `QB_LIVE_TRADING_ENABLED=true` **and** the exact confirmation phrase in
   `QB_LIVE_CONFIRM` (see `quantbot/config.py`)
5. You implementing a broker adapter (`quantbot/broker/live.py`) — the
   repository ships **no** live-order code on purpose.

Broker API keys are stored Fernet-encrypted (`quantbot/security/crypto.py`),
never in plaintext, never logged.

## ML module (optional, off by default)

`python -m quantbot mltrain` builds causal features (returns, RSI, ADX, ATR
ratio, EMA distances, time-of-day), labels **cost-adjusted** forward returns,
and runs strict walk-forward validation with an embargo gap against label
leakage. The model is saved **only** if out-of-sample AUC ≥ 0.53 with an
overfit gap ≤ 15% — otherwise it tells you there is no edge and refuses.
Even when enabled it can only **veto** strategy signals, never create trades.

## Security

- API token auth on every endpoint (constant-time compare) + rate limiting
- Secrets via environment / `.env` (never committed; `.gitignore` included)
- Encrypted-at-rest broker credentials; audit log for sensitive actions
- Server binds to `127.0.0.1` by default

## Notifications

Set `QB_DISCORD_WEBHOOK` and/or SMTP settings in `.env` for alerts on trade
opens/closes, risk events (losing streaks, halts, suspensions) and errors.
Email is reserved for warnings/critical events.

## Testing

```bash
python -m quantbot selftest        # or: pytest tests/ -q
```

53 tests cover indicator math, sizing arithmetic, every circuit breaker,
no-look-ahead execution, stop-first ambiguity, gap handling, cost drag,
equity accounting, strategy sanity, the readiness gate, API auth and rate
limiting.

## Disclaimer

This is research software for educational use. Markets can and will take
your money; past performance (including backtests and paper trading) does
not guarantee future results. Nothing in this repository is financial
advice. If you connect real funds, you do so at your own risk — start
smaller than feels reasonable.
