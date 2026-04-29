# Execution — IBKR order submission, portfolio, and risk

Stage 4 of the unified pipeline. Reads the `backtest_report.json` produced by
[`strategy/`](../strategy/), sizes the resulting orders against a tracked
portfolio, runs them through portfolio-level risk checks, and either prints
(dry-run) or submits (paper / live) them to Interactive Brokers via
`ib_insync`.

This stage was originally the standalone `ibkr-trading-agent` repo; it has been
re-rooted under [`execution/`](.) for the unified pipeline. The package name is
still `ibkr_trading_agent`.

## What this stage does

1. The top-level pipeline calls
   [`backtest_report_to_orders`](../pipeline/adapters.py) to convert the trade
   log into a list of `OrderIntent` objects (one BUY per most-recent trade per
   symbol, capped at `max_orders=5`).
2. A `PositionSizer` (configured via `SIZING_*` env vars) decides the share
   count per order — replacing the old hard-coded `--default-quantity 10`.
3. For each order, the `RiskManager` runs both per-order and portfolio-level
   checks against the live `PortfolioService`.
4. Approved orders are submitted to IBKR (paper or live) and the local
   portfolio is updated with the fill so subsequent orders in the same run see
   the new exposure.
5. A `portfolio_snapshot.json` is persisted to `data/run_<ts>/`.

## Layout

```
execution/
├── pyproject.toml
├── src/ibkr_trading_agent/
│   ├── app.py                              # TradingApplication: wires everything together
│   ├── cli.py                              # `python -m ibkr_trading_agent.cli buy AAPL [10] ...`
│   ├── config.py                           # Settings.from_env(): all env-driven config
│   ├── models.py                           # OrderRequest, RiskDecision, Position,
│   │                                       # PortfolioSnapshot, SizingConfig
│   ├── broker/ibkr_client.py               # ib_insync connection wrapper
│   ├── execution/order_service.py          # risk-check → place market/limit IBKR order
│   ├── risk/manager.py                     # per-order + portfolio-level risk checks
│   ├── portfolio/
│   │   ├── portfolio_service.py            # cash, positions, fills, daily P&L, snapshot
│   │   └── position_sizing.py              # fixed_quantity / fixed_notional / equal_risk
│   ├── monitoring/alerts.py                # PLACEHOLDER (NotImplementedError)
│   └── strategy/base.py                    # PLACEHOLDER abstract TradingStrategy
└── tests/
    ├── test_order_service.py
    ├── test_portfolio_service.py
    ├── test_position_sizing.py
    └── test_risk_manager.py
```

## Module reference

### `models.py` — typed dataclasses

| Class | Purpose |
|---|---|
| `OrderRequest(symbol, side, quantity, order_type, limit_price, reference_price, current_position_quantity, stop_loss_pct, take_profit_pct)` | A single order intent. When either `stop_loss_pct` or `take_profit_pct` is set the request is treated as a bracket and executes parent + children. |
| `RiskDecision(approved, reason)` | Outcome of `RiskManager.evaluate()`. |
| `Position(symbol, quantity, avg_cost, market_price)` | Single-symbol position with `market_value` and `unrealized_pnl` properties. |
| `PortfolioSnapshot(timestamp, cash, positions, realized_daily_pnl)` | Immutable view of the portfolio. Exposes `equity`, `gross_exposure`, `net_exposure`, `gross_leverage`, `concentration_pct(symbol)`. Serializable via `.to_dict()`. |
| `SizingConfig(mode, fixed_quantity, fixed_notional, risk_per_trade_pct, default_vol_pct, min_quantity)` | Configures the `PositionSizer`. |

### `portfolio/portfolio_service.py` — `PortfolioService`

Tracks cash, positions, and realized daily P&L. Two modes:

- **Offline** — `PortfolioService(broker=None, starting_cash=...)`. In-memory
  only; used by tests, demo runs, and any path that hasn't installed
  `ib_insync`.
- **Live** — `PortfolioService(broker=IBKRClient(...))`. `refresh_from_broker()`
  pulls real positions and `TotalCashValue` from IBKR.

| Method | Purpose |
|---|---|
| `apply_fill(symbol, side, quantity, price) -> realized_pnl` | Update local state after a fill. Handles open / add / partial close / full close / flip. Returns realized P&L from this fill (0 for opens). |
| `update_market_price(symbol, price)` | Mark-to-market a single position. |
| `get_position_quantity(symbol) -> int` | Signed share quantity (long > 0, short < 0). |
| `refresh_from_broker()` | Pull positions + `TotalCashValue` from IBKR. No-op if broker is offline. |
| `snapshot() -> PortfolioSnapshot` | Immutable view. Implicitly rolls daily P&L at midnight UTC. |
| `save_snapshot(path)` | Write `snapshot().to_dict()` as JSON. |
| `cash`, `realized_daily_pnl` | Convenience accessors. |

P&L convention: realized P&L is booked when the fill *reduces* an existing
position (the close leg of a round-trip). Adding to an existing position
re-weights `avg_cost`. A flip from +N long to -M short fully closes the long
and opens M short at fill price.

### `portfolio/position_sizing.py` — `PositionSizer`

```python
sizer = PositionSizer(SizingConfig(mode="equal_risk", risk_per_trade_pct=0.005),
                     portfolio=portfolio_service)
qty = sizer.size(symbol="AAPL", side="BUY", reference_price=200.0,
                 vol_estimate=0.025)
```

| Mode | Formula |
|---|---|
| `fixed_quantity` | `cfg.fixed_quantity` (default 10) |
| `fixed_notional` | `floor(cfg.fixed_notional / reference_price)` (default $5k) |
| `equal_risk` | `floor((equity × risk_per_trade_pct) / (vol × reference_price))`. Vol comes from `vol_estimate` arg, else `cfg.default_vol_pct`. |

All modes clamp to `cfg.min_quantity`.

### `execution/order_service.py` — `OrderService`

Submits orders to IBKR after risk approval. Two paths:

- **Single-leg** (default): one `MarketOrder` or `LimitOrder`.
- **Bracket** (when `OrderRequest.is_bracket`): the parent entry plus optional
  stop-loss (`StopOrder`) and/or take-profit (`LimitOrder`) child orders.
  Children share an OCA group so the moment one fills, the other cancels. The
  parent's `transmit` flag is held off until the last child is queued so IBKR
  receives the full bracket atomically.

Bracket prices are derived from `reference_price` and the percentages on
`OrderRequest`:

| Side | Stop-loss price | Take-profit price |
|---|---|---|
| BUY (open long) | `ref × (1 - stop_loss_pct)` | `ref × (1 + take_profit_pct)` |
| SELL (open short) | `ref × (1 + stop_loss_pct)` | `ref × (1 - take_profit_pct)` |

Children always offset the parent (BUY parent → SELL children, and vice versa)
and carry the same quantity, so a single fill at either child closes the full
position.

The unified pipeline ([adapters.py](../pipeline/adapters.py)) auto-fills
`stop_loss_pct` / `take_profit_pct` from the chosen `strategy_spec.params`, so
if the backtest selected `stop_loss=0.05` every emitted order arrives as a
bracket.

### `risk/manager.py` — `RiskManager`

Per-order checks (always applied):

- kill switch
- positive quantity
- price reference present
- `quantity × price ≤ max_order_notional`
- `|resulting_position| × price ≤ max_position_notional`
- `realized_daily_pnl > -max_daily_loss`

Portfolio-level checks (only when a `PortfolioService` is attached):

- single-symbol concentration ≤ `max_concentration_pct` of equity
- gross leverage (post-trade) ≤ `max_gross_leverage`
- `realized_daily_pnl` is pulled from the portfolio (not the caller)
- `current_position_quantity` is pulled from the portfolio (so the same order
  fired twice in one run will fail the second time)

```python
risk = RiskManager(limits, portfolio=portfolio_service)
decision = risk.evaluate(order)  # → RiskDecision(approved, reason)
```

### `app.py` — `TradingApplication`

Top-level wiring. Constructs `IBKRClient` → `PortfolioService` → `RiskManager`
→ `PositionSizer` → `OrderService` from a `Settings` object.

| Method | Purpose |
|---|---|
| `connect()` | Open IBKR connection and call `portfolio.refresh_from_broker()`. |
| `submit_order(order) -> Trade` | Risk-check, submit to IBKR, then `apply_fill` locally so subsequent orders see the new exposure. |
| `disconnect()` | Close IBKR connection. |
| `save_portfolio_snapshot(path)` | Persist a JSON snapshot. |
| `portfolio`, `sizer` | Accessors for advanced callers. |

### `cli.py` — `python -m ibkr_trading_agent.cli`

```bash
# Quantity decided by configured PositionSizer
python -m ibkr_trading_agent.cli buy AAPL --reference-price 200

# Explicit quantity overrides the sizer
python -m ibkr_trading_agent.cli buy AAPL 25 --order-type market --reference-price 200

# Limit order
python -m ibkr_trading_agent.cli sell MSFT 5 --order-type limit --limit-price 410

# Bracket: 5% stop-loss, 10% take-profit attached as IBKR child orders
python -m ibkr_trading_agent.cli buy AAPL --reference-price 200 \
    --stop-loss-pct 0.05 --take-profit-pct 0.10

# Dry-run: runs sizer + risk but skips IBKR
python -m ibkr_trading_agent.cli buy AAPL --reference-price 200 --dry-run
```

### `config.py` — `Settings.from_env()`

Loads `.env` and returns a `Settings`. Every field is overridable.

## Environment variables

```env
# IBKR connection
IBKR_HOST=127.0.0.1
IBKR_PORT=7497                     # 7497 paper TWS, 7496 live TWS, 4002/4001 IB Gateway
IBKR_CLIENT_ID=1
IBKR_ACCOUNT=                      # optional

# Per-order risk
RISK_MAX_ORDER_NOTIONAL=25000
RISK_MAX_POSITION_NOTIONAL=100000
RISK_MAX_DAILY_LOSS=2000

# Portfolio-level risk (require PortfolioService)
RISK_MAX_GROSS_LEVERAGE=2.0
RISK_MAX_CONCENTRATION_PCT=0.25    # single-name cap, 0.25 = 25% of equity

RISK_ENABLE_KILL_SWITCH=true

# Portfolio
PORTFOLIO_STARTING_CASH=100000     # offline starting cash; ignored when live broker is attached

# Position sizing
SIZING_MODE=fixed_quantity         # fixed_quantity | fixed_notional | equal_risk
SIZING_FIXED_QUANTITY=10
SIZING_FIXED_NOTIONAL=5000
SIZING_RISK_PER_TRADE_PCT=0.005
SIZING_DEFAULT_VOL_PCT=0.02
SIZING_MIN_QUANTITY=1
```

## Setup

```bash
pip install -e .
cp .env.example .env   # then edit
```

TWS / IB Gateway must be running with API access enabled (Configure → API →
Settings → Enable ActiveX and Socket Clients, add `127.0.0.1` to Trusted IPs).

## Pipeline integration

[`pipeline/run_pipeline.py`](../pipeline/run_pipeline.py) drives this stage in
three modes (`--execute-mode`):

| Mode | Behavior |
|---|---|
| `dry-run` (default) | Runs sizing + portfolio updates locally; never contacts IBKR. |
| `paper` | Submits to a paper TWS / Gateway. |
| `live` | Submits to a live IBKR account. **Requires `CONFIRM_LIVE=yes`** in env to actually fire — otherwise refuses. |

Per-run artifacts (in `data/run_<ts>/`):

- `orders.json` — every emitted `OrderIntent`
- `portfolio_snapshot.json` — cash, equity, exposures, positions, realized P&L

## Testing

```bash
pytest tests/
```

27 tests covering:

- `PortfolioService`: open / add / partial close / full close / flip /
  mark-to-market / leverage calculation
- `PositionSizer`: all three modes + min-quantity clamp + price validation
- `RiskManager`: per-order checks + portfolio-driven concentration / gross
  leverage / daily-loss / position-override
- `OrderService` (bracket): single-leg fallback, parent + TP + SL placement
  with shared OCA group, stop-loss-only bracket, short-side bracket using BUY
  child orders

## Gaps / known limitations

These are intentional for the current scaffold and tracked in the top-level
gap analysis:

- **No order-state monitoring** — `submit_order` returns the IBKR `Trade` and
  exits; there's no fill watcher, no partial-fill handling, no cancel-on-stale.
- **No alerting** — `monitoring/alerts.py` still raises `NotImplementedError`.
- **No sector / correlation limits** — concentration is per-symbol only;
  there's no sector classification or correlation-bucket cap.
- **Mark-to-market is manual** — `update_market_price` exists but the pipeline
  doesn't call it (uses entry price). Live mode should poll IBKR `tickers()`.
- **No persistence between runs** — `PortfolioService` resets on each pipeline
  invocation. Live mode partially mitigates this via `refresh_from_broker()`,
  but daily-P&L and weighted avg-cost history are lost on restart.

## License

MIT
