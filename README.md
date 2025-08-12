# US Options Recommender

A comprehensive options strategy recommendation system focused on calendar and double calendar spread strategies for US equity options.

## Overview

The US Options Recommender analyzes market data, volatility conditions, and other signals to recommend optimal option strategies with a focus on calendar and double calendar spreads. It provides explainable recommendations with risk metrics, payoff charts, and clear lifecycle management rules.

### Key Features

- **Vendor-agnostic adapters** for market data, options data, news, and events
- **Volatility analysis** including IV rank, IV percentile, term structure, and regime detection
- **Smart strategy selection** based on current market conditions and volatility regimes
- **Risk assessment** with probability of profit, max gain/loss, and expected value
- **Calendar-spread focus** with specialized modeling for calendar and double calendar strategies
- **Explainable recommendations** with charts, citations, and lifecycle management rules
- **Mock mode** for demo purposes without API keys
- **Comprehensive test coverage** with unit, contract, and integration tests

## Architecture

```
app/
├── adapters/       # Data source adapters (market, options, news, events)
├── api/            # FastAPI endpoints
├── core/           # Core business logic
│   ├── models/     # Strategy models and selector
│   ├── pricer/     # Option pricing engine
│   ├── risk/       # Risk analysis
│   ├── signals/    # Signal generation
│   └── vol/        # Volatility analysis
├── pipeline/       # End-to-end recommendation pipeline
└── utils/          # Utilities and helpers
```

## Requirements

- Python 3.11+
- Poetry for dependency management
- FastAPI for the API layer
- NumPy, Pandas, and SciPy for numerical computations
- Matplotlib and Plotly for visualization

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/us-options-recommender.git
   cd us-options-recommender
   ```

2. Install dependencies using Poetry:
   ```bash
   poetry install
   ```

3. Activate the virtual environment:
   ```bash
   poetry shell
   ```

## Usage

### Run the API server

```bash
uvicorn app.main:app --reload
```

The API will be available at http://localhost:8000 with Swagger documentation at http://localhost:8000/docs.

### Run the demo

```bash
python -m app.main
```

Visit http://localhost:8000/demo?tickers=SPY,QQQ,AAPL to see demo recommendations.

### Run with Docker

```bash
docker-compose up
```

## API Endpoints

- `GET /api/v1/strategies` - List available strategy types
- `POST /api/v1/recommendations` - Get option strategy recommendations
- `GET /demo` - Generate demo recommendations for specified tickers

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage report:

```bash
pytest tests/ --cov=app --cov-report=term
```

## Configuration

See [CONFIG.md](./CONFIG.md) for detailed configuration options.

## Disclaimer

This project is for educational and research purposes only. See [DISCLAIMER.md](./DISCLAIMER.md) for important legal information.

## License

MIT
