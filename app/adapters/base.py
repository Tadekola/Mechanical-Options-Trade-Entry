"""
Base adapter interfaces for US Options Recommender.
"""
from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Union

import pandas as pd


class MarketDataAdapter(ABC):
    """Base interface for market data adapters."""
    
    @abstractmethod
    def get_equities(self, universe_filter: Dict[str, Any]) -> List[str]:
        """Get filtered equity symbols from the universe."""
        pass
    
    @abstractmethod
    def get_quotes(self, tickers: List[str]) -> Dict[str, Any]:
        """Get current quotes for the specified tickers."""
        pass
    
    @abstractmethod
    def get_ohlcv(
        self, 
        ticker: str, 
        start: Union[date, datetime, str], 
        end: Union[date, datetime, str],
        timeframe: str = "1d"
    ) -> pd.DataFrame:
        """Get OHLCV data for the specified ticker and date range."""
        pass
    
    @abstractmethod
    def get_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """Get fundamental data for the specified ticker."""
        pass


class OptionsDataAdapter(ABC):
    """Base interface for options data adapters."""
    
    @abstractmethod
    def get_chain(self, ticker: str, asof: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
        """Get options chain for the specified ticker."""
        pass
    
    @abstractmethod
    def get_surface(self, ticker: str, asof: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
        """Get volatility surface for the specified ticker."""
        pass
    
    @abstractmethod
    def nbbo_quality(self, option: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate the NBBO quality metrics for an option."""
        pass


class NewsDataAdapter(ABC):
    """Base interface for news data adapters."""
    
    @abstractmethod
    def get_signals(self, ticker: str, lookback_days: int = 7) -> Dict[str, Any]:
        """Get sentiment signals for the specified ticker."""
        pass
    
    @abstractmethod
    def get_company_news(self, ticker: str, lookback_days: int = 3) -> List[Dict[str, Any]]:
        """Get company news for the specified ticker."""
        pass


class EventsDataAdapter(ABC):
    """Base interface for events data adapters."""
    
    @abstractmethod
    def get_calendar(self, ticker: str) -> Dict[str, Any]:
        """Get earnings calendar, dividend dates, and corporate events."""
        pass
    
    @abstractmethod
    def get_macro(self, lookahead_days: int = 14) -> List[Dict[str, Any]]:
        """Get macro economic events calendar."""
        pass
