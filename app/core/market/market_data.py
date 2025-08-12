"""
MarketData core implementation.
"""
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from app.adapters.base import MarketDataAdapter


class MarketData:
    """
    Core market data functionality that interfaces with adapters.
    
    This class implements the market data interface required by the application,
    delegating actual data retrieval to the configured adapter.
    """
    
    def __init__(self, adapter: MarketDataAdapter):
        """
        Initialize the market data service with an adapter.
        
        Args:
            adapter: Implementation of MarketDataAdapter to use for data retrieval
        """
        self.adapter = adapter
        
    def get_equities(self, universe_filter: Dict[str, Any]) -> List[str]:
        """
        Get filtered equity symbols from the universe.
        
        Args:
            universe_filter: Dictionary of filters to apply
            
        Returns:
            List of equity symbols matching the filter criteria
        """
        return self.adapter.get_equities(universe_filter)
    
    def get_quotes(self, tickers: List[str]) -> Dict[str, Any]:
        """
        Get current quotes for the specified tickers.
        
        Args:
            tickers: List of ticker symbols
            
        Returns:
            Dictionary mapping tickers to quote data
        """
        return self.adapter.get_quotes(tickers)
    
    def get_ohlcv(
        self, 
        ticker: str, 
        start: Union[date, datetime, str], 
        end: Union[date, datetime, str], 
        timeframe: str = "1d"
    ) -> pd.DataFrame:
        """
        Get OHLCV data for the specified ticker and date range.
        
        Args:
            ticker: Symbol of the security
            start: Start date for the data
            end: End date for the data
            timeframe: Time resolution of the data (e.g. "1d", "1h")
            
        Returns:
            DataFrame with OHLCV data
        """
        return self.adapter.get_ohlcv(ticker, start, end, timeframe)
    
    def get_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """
        Get fundamental data for the specified ticker.
        
        Args:
            ticker: Symbol of the security
            
        Returns:
            Dictionary of fundamental data
        """
        return self.adapter.get_fundamentals(ticker)
