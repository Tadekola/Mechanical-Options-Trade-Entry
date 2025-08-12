"""
Mock market data adapter implementation.
"""
from datetime import date, datetime, timedelta
import random
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from app.adapters.base import MarketDataAdapter


class MockMarketDataAdapter(MarketDataAdapter):
    """Mock implementation of MarketDataAdapter for development and testing."""
    
    def __init__(self):
        """Initialize with default universe of tickers."""
        self.universe = {
            "SPY": {"name": "SPDR S&P 500 ETF", "type": "etf", "sector": "broad_market"},
            "QQQ": {"name": "Invesco QQQ Trust", "type": "etf", "sector": "technology"},
            "IWM": {"name": "iShares Russell 2000 ETF", "type": "etf", "sector": "small_cap"},
            "DIA": {"name": "SPDR Dow Jones Industrial Average ETF", "type": "etf", "sector": "large_cap"},
            "XLF": {"name": "Financial Select Sector SPDR Fund", "type": "etf", "sector": "financials"},
            "XLE": {"name": "Energy Select Sector SPDR Fund", "type": "etf", "sector": "energy"},
            "XLK": {"name": "Technology Select Sector SPDR Fund", "type": "etf", "sector": "technology"},
            "AAPL": {"name": "Apple Inc.", "type": "stock", "sector": "technology"},
            "MSFT": {"name": "Microsoft Corporation", "type": "stock", "sector": "technology"},
            "AMZN": {"name": "Amazon.com, Inc.", "type": "stock", "sector": "consumer_cyclical"},
            "GOOGL": {"name": "Alphabet Inc.", "type": "stock", "sector": "communication_services"},
            "META": {"name": "Meta Platforms, Inc.", "type": "stock", "sector": "communication_services"},
            "TSLA": {"name": "Tesla, Inc.", "type": "stock", "sector": "consumer_cyclical"},
            "NVDA": {"name": "NVIDIA Corporation", "type": "stock", "sector": "technology"},
            "JPM": {"name": "JPMorgan Chase & Co.", "type": "stock", "sector": "financials"},
            "V": {"name": "Visa Inc.", "type": "stock", "sector": "financials"},
            "UVXY": {"name": "ProShares Ultra VIX Short-Term Futures ETF", "type": "etp", "sector": "volatility"},
            "VXX": {"name": "iPath Series B S&P 500 VIX Short-Term Futures ETN", "type": "etp", "sector": "volatility"}
        }
        
        # Seed the random number generator for reproducibility
        self.seed = 42
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Cache for generated data
        self._ohlcv_cache = {}

    def get_equities(self, universe_filter: Dict[str, Any]) -> List[str]:
        """Get filtered equity symbols from the universe."""
        filtered_tickers = []
        
        for ticker, info in self.universe.items():
            include = True
            
            # Filter by type (stock, etf, etp)
            if universe_filter.get("type") and info["type"] != universe_filter["type"]:
                include = False
                
            # Filter by sector
            if universe_filter.get("sector") and info["sector"] != universe_filter["sector"]:
                include = False
                
            # Include in result if it passed all filters
            if include:
                filtered_tickers.append(ticker)
                
        return filtered_tickers

    def get_quotes(self, tickers: List[str]) -> Dict[str, Any]:
        """Get current quotes for the specified tickers."""
        quotes = {}
        
        for ticker in tickers:
            if ticker in self.universe:
                # Generate a realistic quote based on ticker characteristics
                base_price = self._get_base_price(ticker)
                spread_bps = random.randint(1, 40) / 10000  # 0.01% to 0.4% spread
                spread = base_price * spread_bps
                
                quotes[ticker] = {
                    "ticker": ticker,
                    "timestamp": datetime.now().isoformat(),
                    "bid": round(base_price - spread/2, 2),
                    "ask": round(base_price + spread/2, 2),
                    "last": round(base_price, 2),
                    "volume": random.randint(10000, 10000000),
                    "avg_volume_10d": random.randint(100000, 20000000),
                    "bid_size": random.randint(1, 100) * 100,
                    "ask_size": random.randint(1, 100) * 100,
                    "spread_bps": round(spread_bps * 10000, 1),  # Convert back to basis points
                }
            
        return quotes

    def get_ohlcv(
        self, 
        ticker: str, 
        start: Union[date, datetime, str], 
        end: Union[date, datetime, str],
        timeframe: str = "1d"
    ) -> pd.DataFrame:
        """Get OHLCV data for the specified ticker and date range."""
        if isinstance(start, str):
            start = datetime.fromisoformat(start.replace('Z', '+00:00'))
        if isinstance(end, str):
            end = datetime.fromisoformat(end.replace('Z', '+00:00'))
        
        if isinstance(start, date) and not isinstance(start, datetime):
            start = datetime.combine(start, datetime.min.time())
        if isinstance(end, date) and not isinstance(end, datetime):
            end = datetime.combine(end, datetime.min.time())
            
        cache_key = f"{ticker}_{start.isoformat()}_{end.isoformat()}_{timeframe}"
        
        # Check if we have this data already cached
        if cache_key in self._ohlcv_cache:
            return self._ohlcv_cache[cache_key]
        
        # Generate OHLCV data
        data = self._generate_ohlcv(ticker, start, end, timeframe)
        
        # Cache the result
        self._ohlcv_cache[cache_key] = data
        
        return data

    def get_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """Get fundamental data for the specified ticker."""
        if ticker not in self.universe:
            return {}
            
        info = self.universe[ticker]
        
        # For ETFs/ETPs, provide fund-specific metrics
        if info["type"] in ["etf", "etp"]:
            aum = random.uniform(1e9, 5e10)
            expense_ratio = random.uniform(0.03, 0.95)
            
            return {
                "ticker": ticker,
                "name": info["name"],
                "type": info["type"],
                "sector": info["sector"],
                "aum": round(aum, 2),
                "expense_ratio": round(expense_ratio, 4),
                "inception_date": "2010-01-01",
                "avg_volume": random.randint(1000000, 50000000),
                "description": f"Mock description for {info['name']} ({ticker})"
            }
        
        # For stocks, provide company-specific metrics
        market_cap = random.uniform(1e9, 2e12)
        pe_ratio = random.uniform(10, 30)
        
        return {
            "ticker": ticker,
            "name": info["name"],
            "type": info["type"],
            "sector": info["sector"],
            "market_cap": round(market_cap, 2),
            "pe_ratio": round(pe_ratio, 2),
            "dividend_yield": round(random.uniform(0, 0.04), 4),
            "beta": round(random.uniform(0.5, 2), 2),
            "avg_volume": random.randint(1000000, 50000000),
            "description": f"Mock description for {info['name']} ({ticker})"
        }

    def _get_base_price(self, ticker: str) -> float:
        """Generate a realistic base price for the ticker."""
        if ticker == "SPY":
            return random.uniform(400, 500)
        elif ticker == "QQQ":
            return random.uniform(350, 450)
        elif ticker == "IWM":
            return random.uniform(180, 220)
        elif ticker == "DIA":
            return random.uniform(300, 400)
        elif ticker in ["AAPL", "MSFT", "GOOGL", "AMZN"]:
            return random.uniform(100, 200)
        elif ticker == "TSLA":
            return random.uniform(150, 300)
        elif ticker == "NVDA":
            return random.uniform(400, 600)
        elif ticker in ["VXX", "UVXY"]:
            return random.uniform(10, 40)
        else:
            return random.uniform(50, 150)
            
    def _generate_ohlcv(
        self, 
        ticker: str, 
        start: datetime, 
        end: datetime, 
        timeframe: str
    ) -> pd.DataFrame:
        """Generate synthetic OHLCV data for the ticker."""
        if timeframe == "1d":
            freq = "D"
        elif timeframe == "1h":
            freq = "H"
        else:
            freq = "D"  # Default to daily
            
        # Create date range
        dates = pd.date_range(start=start, end=end, freq=freq)
        
        # Set random seed based on ticker for reproducibility but different per ticker
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        np.random.seed(ticker_seed)
        
        # Get a realistic starting price
        base_price = self._get_base_price(ticker)
        
        # Generate price movements using geometric Brownian motion
        n_steps = len(dates)
        if n_steps <= 1:
            return pd.DataFrame()
            
        # Parameters for the ticker
        # More volatile for growth/tech stocks and volatility products
        if ticker in ["TSLA", "NVDA", "UVXY", "VXX"]:
            volatility = 0.03  # Higher volatility
            drift = 0.0002  # Small positive drift
        elif ticker in ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]:
            volatility = 0.02  # Medium-high volatility
            drift = 0.0002  # Small positive drift
        else:
            volatility = 0.015  # Lower volatility
            drift = 0.0001  # Very small positive drift
        
        # Special case for volatility products
        if ticker in ["UVXY", "VXX"]:
            drift = -0.0003  # Negative drift due to contango
            
        # Generate returns
        daily_returns = np.exp(
            drift + volatility * np.random.standard_normal(n_steps)
        ) - 1
        
        # Calculate price series
        prices = base_price * (1 + np.cumprod(1 + daily_returns))
        
        # Generate OHLC from the base price series
        high = prices * np.random.uniform(1.001, 1.02, n_steps)
        low = prices * np.random.uniform(0.98, 0.999, n_steps)
        open_prices = prices * np.random.uniform(0.995, 1.005, n_steps)
        close_prices = prices
        
        # Generate volume
        if ticker in ["SPY", "QQQ", "IWM"]:
            volume_base = np.random.randint(20000000, 100000000, n_steps)
        elif ticker in ["AAPL", "MSFT", "TSLA"]:
            volume_base = np.random.randint(10000000, 50000000, n_steps)
        else:
            volume_base = np.random.randint(1000000, 20000000, n_steps)
        
        # Create DataFrame
        df = pd.DataFrame({
            'date': dates,
            'open': open_prices,
            'high': high,
            'low': low,
            'close': close_prices,
            'volume': volume_base
        })
        
        # Round prices to 2 decimal places
        for col in ['open', 'high', 'low', 'close']:
            df[col] = df[col].round(2)
        
        # Set index to date
        df.set_index('date', inplace=True)
        
        return df
