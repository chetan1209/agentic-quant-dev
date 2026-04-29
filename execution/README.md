# IBKR Trading Agent

A Python starter repo for connecting to Interactive Brokers (IBKR), submitting orders, and enforcing basic risk management before execution.

This repository is intentionally structured for extension. Core pieces are implemented for:

- connecting to IBKR via `ib_insync`
- validating orders with a risk manager
- submitting market or limit orders
- loading configuration from environment variables

Future features are scaffolded with placeholders so the project can grow into a fuller agent framework.

## Features

- IBKR connection wrapper
- Simple risk controls
- Order execution service
- CLI entrypoint for demo order submission
- Placeholder modules for strategy, portfolio, and monitoring
- Unit tests for core risk checks

## Project Structure

```text
ibkr-trading-agent/
├── README.md
├── pyproject.toml
├── .env.example
├── src/ibkr_trading_agent/
│   ├── app.py
│   ├── cli.py
│   ├── config.py
│   ├── models.py
│   ├── broker/
│   │   └── ibkr_client.py
│   ├── execution/
│   │   └── order_service.py
│   ├── monitoring/
│   │   └── alerts.py
│   ├── portfolio/
│   │   └── portfolio_service.py
│   ├── risk/
│   │   └── manager.py
│   └── strategy/
│       └── base.py
└── tests/
    └── test_risk_manager.py
```

## Requirements

- Python 3.11+
- IBKR Trader Workstation (TWS) or IB Gateway running locally
- API access enabled in TWS / IB Gateway

Recommended TWS API settings:

- Enable ActiveX and Socket Clients
- Port `7497` for paper trading or `7496` for live trading
- Add `127.0.0.1` to trusted IPs when needed

## Setup

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install the package:

   ```bash
   pip install -e .
   ```

3. Copy environment variables:

   ```bash
   cp .env.example .env
   ```

4. Update `.env` with your IBKR settings.

## Environment Variables

```env
IBKR_HOST=127.0.0.1
IBKR_PORT=7497
IBKR_CLIENT_ID=1
IBKR_ACCOUNT=
RISK_MAX_ORDER_NOTIONAL=25000
RISK_MAX_POSITION_NOTIONAL=100000
RISK_MAX_DAILY_LOSS=2000
RISK_ENABLE_KILL_SWITCH=true
```

## Usage

Submit a paper-trading order:

```bash
python -m ibkr_trading_agent.cli buy AAPL 10 --order-type market --reference-price 210
```

Submit a limit order:

```bash
python -m ibkr_trading_agent.cli buy MSFT 5 --order-type limit --limit-price 410
```

## How It Works

1. The CLI loads config from environment variables.
2. The app creates an IBKR client and connects to TWS / Gateway.
3. The risk manager validates the proposed order.
4. If approved, the order service submits it to IBKR.
5. Returned trade metadata is printed for the operator.

## Risk Controls Included

- Rejects non-positive quantities
- Rejects marketable orders with missing price context
- Rejects orders above max order notional
- Rejects resulting position exposure above configured limits
- Optional kill switch to stop all trading

This is a starter implementation, not a complete institutional-grade risk stack.

## Extension Points

The following modules are included as placeholders for future expansion:

- `strategy/base.py`: strategy interface and signal generation
- `portfolio/portfolio_service.py`: position accounting and exposure aggregation
- `monitoring/alerts.py`: alerts, notifications, and health checks

You can extend this repo with:

- stop-loss / take-profit logic
- portfolio-level factor limits
- trade journaling and persistence
- broker failover
- scheduled agent workflows
- LLM-based research or execution assistants

## Testing

Run tests with:

```bash
pytest
```

## Notes

- Default settings are suitable for IBKR paper trading only.
- Review IBKR API permissions before using a live account.
- Always test with paper trading before enabling production capital.

## License

MIT
