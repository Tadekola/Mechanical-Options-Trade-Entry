# Configuration Guide

This document provides detailed configuration information for the US Options Recommender system.

## Environment Variables

The system uses the following environment variables:

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `PORT` | Port to run the API server on | 8000 | No |
| `MOCK_MODE` | Run in mock mode with synthetic data | false | No |
| `LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR) | INFO | No |
| `DATA_CACHE_DIR` | Directory to cache data files | ./cache | No |

### Data Provider Configuration

To use real market data instead of mock data, you'll need to configure the following API keys:

#### Market Data Provider

```
MARKET_DATA_PROVIDER=yourprovider  # Options: 'alpha_vantage', 'polygon', 'mock'
MARKET_DATA_API_KEY=yourapikey
```

#### Options Data Provider

```
OPTIONS_DATA_PROVIDER=yourprovider  # Options: 'tdameritrade', 'occ', 'mock'
OPTIONS_DATA_API_KEY=yourapikey
```

#### News Data Provider

```
NEWS_DATA_PROVIDER=yourprovider  # Options: 'newsapi', 'alpaca', 'mock'
NEWS_DATA_API_KEY=yourapikey
```

#### Events Data Provider

```
EVENTS_DATA_PROVIDER=yourprovider  # Options: 'benzinga', 'alpha_vantage', 'mock'
EVENTS_DATA_API_KEY=yourapikey
```

## Configuration File

The system also supports a YAML configuration file (`config.yaml`) for more detailed settings:

```yaml
# Server configuration
server:
  port: 8000
  workers: 4
  cors_origins: ["http://localhost:3000"]

# Data sources
data_sources:
  market_data:
    provider: "mock"  # Or "alpha_vantage", "polygon", etc.
    cache_ttl: 3600  # Cache time-to-live in seconds
  options_data:
    provider: "mock"  # Or "tdameritrade", "occ", etc.
    cache_ttl: 3600
  news_data:
    provider: "mock"  # Or "newsapi", "alpaca", etc.
    cache_ttl: 7200
  events_data:
    provider: "mock"  # Or "benzinga", "alpha_vantage", etc.
    cache_ttl: 86400  # 24 hours

# Strategy configuration
strategies:
  enabled:
    - calendar_spread
    - double_calendar_spread
    - iron_condor
    - iron_butterfly
  default_params:
    top_n: 5
    min_pop: 0.5
    min_rr_ratio: 0.5

# Risk analysis
risk:
  simulation_iterations: 1000
  confidence_interval: 0.95
  scenario_count: 21

# Caching
cache:
  enabled: true
  directory: "./cache"
  max_size_mb: 500
```

## Custom Adapter Configuration

To implement your own custom data adapter, follow these steps:

1. Create a new adapter class in the appropriate directory (e.g., `app/adapters/market_data/my_provider.py`)
2. Implement all required methods from the base adapter interface
3. Register your adapter in the adapter factory (`app/adapters/factory.py`)

Example for a custom market data adapter:

```python
from app.adapters.base.market_data import MarketDataAdapter

class MyProviderAdapter(MarketDataAdapter):
    def __init__(self, api_key=None, **kwargs):
        super().__init__()
        self.api_key = api_key
        # Your initialization code here

    def get_quotes(self, tickers):
        # Your implementation here
        pass

    # Implement all other required methods
    # ...
```

## Docker Configuration

The Dockerfile and docker-compose.yml files are configured to use the following build targets:

- `dev`: Development build with all dependencies
- `test`: Test build for running tests
- `prod`: Production build with minimal dependencies

Example custom docker-compose override:

```yaml
version: '3.8'

services:
  api:
    environment:
      - MARKET_DATA_PROVIDER=alpha_vantage
      - MARKET_DATA_API_KEY=your_api_key
    volumes:
      - ./custom_config.yaml:/app/config.yaml
```

## Testing Configuration

The testing framework is configured in `pytest.ini` and supports the following custom options:

- `--cov=app`: Measure code coverage
- `--cov-report=term`: Display coverage report in terminal
- `--cov-report=html`: Generate HTML coverage report
- `--cov-fail-under=80`: Fail if coverage is below 80%

## Performance Tuning

For production deployments, consider the following performance optimizations:

1. Increase the cache TTL values for less frequently changing data
2. Adjust the number of workers based on available CPU cores
3. Enable the response compression middleware
4. Use a production-grade ASGI server like Uvicorn behind Nginx
