"""
Contract tests for market data adapters.

These tests verify that any implementation of the MarketDataAdapter interface
conforms to the expected behavior and returns data in the expected format.
"""
import unittest
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union, Type

import pandas as pd
import pytest

from app.adapters.base import MarketDataAdapter
from app.adapters.mock.market_data import MockMarketDataAdapter


class MarketDataAdapterContractTest(ABC):
    """
    Abstract base class for market data adapter contract tests.
    
    Concrete subclasses must implement the create_adapter method to provide
    the specific adapter implementation to test.
    """
    
    @abstractmethod
    def create_adapter(self) -> MarketDataAdapter:
        """Create and return the adapter implementation to test."""
        pass
    
    def setUp(self):
        """Set up the test fixture."""
        self.adapter = self.create_adapter()
        self.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        self.start_date = date.today() - timedelta(days=30)
        self.end_date = date.today()
        
    def test_get_equities_universe(self):
        """Test that get_equities_universe returns data in the expected format."""
        # Get equities universe with default parameters
        universe = self.adapter.get_equities_universe()
        
        # Check that result is a list
        self.assertIsInstance(universe, list)
        
        # Check that list is not empty
        self.assertGreater(len(universe), 0)
        
        # Check that each item is a string (ticker)
        for ticker in universe:
            self.assertIsInstance(ticker, str)
            
        # Test with filter parameters
        filtered_universe = self.adapter.get_equities_universe(
            min_market_cap=1e9,  # $1B minimum
            sectors=["Technology", "Healthcare"],
            include_etfs=False
        )
        
        # Check that result is a list
        self.assertIsInstance(filtered_universe, list)
    
    def test_get_quotes(self):
        """Test that get_quotes returns data in the expected format."""
        # Get quotes for a single ticker
        ticker = self.tickers[0]
        quotes = self.adapter.get_quotes(ticker)
        
        # Check that result is a dictionary
        self.assertIsInstance(quotes, dict)
        
        # Check that dictionary has required fields
        required_fields = ["ticker", "price", "bid", "ask", "volume", "timestamp"]
        for field in required_fields:
            self.assertIn(field, quotes)
            
        # Check field types
        self.assertEqual(quotes["ticker"], ticker)
        self.assertIsInstance(quotes["price"], (int, float))
        self.assertIsInstance(quotes["bid"], (int, float))
        self.assertIsInstance(quotes["ask"], (int, float))
        self.assertIsInstance(quotes["volume"], (int, float))
        self.assertIsInstance(quotes["timestamp"], (datetime, pd.Timestamp))
        
        # Check that bid <= price <= ask
        self.assertLessEqual(quotes["bid"], quotes["price"])
        self.assertLessEqual(quotes["price"], quotes["ask"])
        
        # Test with multiple tickers
        multi_quotes = self.adapter.get_quotes(self.tickers)
        
        # Check that result is a dictionary mapping tickers to quote dictionaries
        self.assertIsInstance(multi_quotes, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_quotes)
            ticker_quotes = multi_quotes[ticker]
            self.assertIsInstance(ticker_quotes, dict)
            self.assertEqual(ticker_quotes["ticker"], ticker)
    
    def test_get_ohlcv(self):
        """Test that get_ohlcv returns data in the expected format."""
        # Get OHLCV data for a single ticker
        ticker = self.tickers[0]
        ohlcv = self.adapter.get_ohlcv(ticker, self.start_date, self.end_date)
        
        # Check that result is a pandas DataFrame
        self.assertIsInstance(ohlcv, pd.DataFrame)
        
        # Check that DataFrame has required columns
        required_columns = ["date", "open", "high", "low", "close", "volume"]
        for column in required_columns:
            self.assertIn(column, ohlcv.columns)
            
        # Check that DataFrame has data
        self.assertGreater(len(ohlcv), 0)
        
        # Check that dates are within range
        self.assertTrue((ohlcv["date"] >= pd.Timestamp(self.start_date)).all())
        self.assertTrue((ohlcv["date"] <= pd.Timestamp(self.end_date)).all())
        
        # Check that OHLC values make sense
        self.assertTrue((ohlcv["low"] <= ohlcv["open"]).all())
        self.assertTrue((ohlcv["low"] <= ohlcv["close"]).all())
        self.assertTrue((ohlcv["high"] >= ohlcv["open"]).all())
        self.assertTrue((ohlcv["high"] >= ohlcv["close"]).all())
        
        # Test with multiple tickers
        multi_ohlcv = self.adapter.get_ohlcv(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to DataFrames
        self.assertIsInstance(multi_ohlcv, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_ohlcv)
            ticker_ohlcv = multi_ohlcv[ticker]
            self.assertIsInstance(ticker_ohlcv, pd.DataFrame)
            
        # Test with different timeframe
        daily_ohlcv = self.adapter.get_ohlcv(ticker, self.start_date, self.end_date, "1d")
        self.assertIsInstance(daily_ohlcv, pd.DataFrame)
        
        # Weekly should have fewer rows than daily
        weekly_ohlcv = self.adapter.get_ohlcv(ticker, self.start_date, self.end_date, "1w")
        self.assertIsInstance(weekly_ohlcv, pd.DataFrame)
        self.assertLessEqual(len(weekly_ohlcv), len(daily_ohlcv))
    
    def test_get_fundamentals(self):
        """Test that get_fundamentals returns data in the expected format."""
        # Get fundamentals for a single ticker
        ticker = self.tickers[0]
        fundamentals = self.adapter.get_fundamentals(ticker)
        
        # Check that result is a dictionary
        self.assertIsInstance(fundamentals, dict)
        
        # Check that dictionary has expected sections
        expected_sections = ["general", "financial", "valuation"]
        for section in expected_sections:
            self.assertIn(section, fundamentals)
            
        # Check general section
        general = fundamentals["general"]
        self.assertIn("ticker", general)
        self.assertIn("name", general)
        self.assertIn("sector", general)
        self.assertIn("industry", general)
        
        # Check financial section
        financial = fundamentals["financial"]
        self.assertIn("market_cap", financial)
        self.assertIn("revenue_ttm", financial)
        self.assertIn("net_income_ttm", financial)
        
        # Check valuation section
        valuation = fundamentals["valuation"]
        self.assertIn("pe_ratio", valuation)
        self.assertIn("ps_ratio", valuation)
        self.assertIn("pb_ratio", valuation)
        
        # Test with multiple tickers
        multi_fundamentals = self.adapter.get_fundamentals(self.tickers)
        
        # Check that result is a dictionary mapping tickers to fundamentals dictionaries
        self.assertIsInstance(multi_fundamentals, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_fundamentals)
            ticker_fundamentals = multi_fundamentals[ticker]
            self.assertIsInstance(ticker_fundamentals, dict)
            self.assertEqual(ticker_fundamentals["general"]["ticker"], ticker)
    
    def test_get_historical_iv(self):
        """Test that get_historical_iv returns data in the expected format."""
        # Get historical IV for a single ticker
        ticker = self.tickers[0]
        iv_data = self.adapter.get_historical_iv(ticker, self.start_date, self.end_date)
        
        # Check that result is a pandas DataFrame
        self.assertIsInstance(iv_data, pd.DataFrame)
        
        # Check that DataFrame has required columns
        required_columns = ["date", "iv_30d"]
        for column in required_columns:
            self.assertIn(column, iv_data.columns)
            
        # Check that DataFrame has data
        self.assertGreater(len(iv_data), 0)
        
        # Check that dates are within range
        self.assertTrue((iv_data["date"] >= pd.Timestamp(self.start_date)).all())
        self.assertTrue((iv_data["date"] <= pd.Timestamp(self.end_date)).all())
        
        # Check that IV values are in reasonable range (0-3 or 0-300%)
        self.assertTrue((iv_data["iv_30d"] >= 0).all())
        
        # Test with multiple tenors
        iv_data_multi_tenor = self.adapter.get_historical_iv(
            ticker, 
            self.start_date, 
            self.end_date,
            tenors=["30d", "60d", "90d"]
        )
        
        # Check for additional tenor columns
        self.assertIn("iv_30d", iv_data_multi_tenor.columns)
        self.assertIn("iv_60d", iv_data_multi_tenor.columns)
        self.assertIn("iv_90d", iv_data_multi_tenor.columns)
    
    def test_get_historical_volatility(self):
        """Test that get_historical_volatility returns data in the expected format."""
        # Get historical volatility for a single ticker
        ticker = self.tickers[0]
        vol_data = self.adapter.get_historical_volatility(ticker, self.start_date, self.end_date)
        
        # Check that result is a pandas DataFrame
        self.assertIsInstance(vol_data, pd.DataFrame)
        
        # Check that DataFrame has required columns
        required_columns = ["date", "realized_vol_20d"]
        for column in required_columns:
            self.assertIn(column, vol_data.columns)
            
        # Check that DataFrame has data
        self.assertGreater(len(vol_data), 0)
        
        # Check that dates are within range
        self.assertTrue((vol_data["date"] >= pd.Timestamp(self.start_date)).all())
        self.assertTrue((vol_data["date"] <= pd.Timestamp(self.end_date)).all())
        
        # Check that volatility values are in reasonable range (0-3 or 0-300%)
        self.assertTrue((vol_data["realized_vol_20d"] >= 0).all())
        
        # Test with multiple windows
        vol_data_multi_window = self.adapter.get_historical_volatility(
            ticker, 
            self.start_date, 
            self.end_date,
            windows=[10, 20, 30]
        )
        
        # Check for additional window columns
        self.assertIn("realized_vol_10d", vol_data_multi_window.columns)
        self.assertIn("realized_vol_20d", vol_data_multi_window.columns)
        self.assertIn("realized_vol_30d", vol_data_multi_window.columns)


class TestMockMarketDataAdapter(MarketDataAdapterContractTest, unittest.TestCase):
    """Contract tests for the mock market data adapter."""
    
    def create_adapter(self) -> MarketDataAdapter:
        """Create and return a MockMarketDataAdapter instance."""
        return MockMarketDataAdapter()


if __name__ == "__main__":
    unittest.main()
