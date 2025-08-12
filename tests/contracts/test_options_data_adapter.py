"""
Contract tests for options data adapters.

These tests verify that any implementation of the OptionsDataAdapter interface
conforms to the expected behavior and returns data in the expected format.
"""
import unittest
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union, Type

import pandas as pd
import numpy as np
import pytest

from app.adapters.base import OptionsDataAdapter
from app.adapters.mock.options_data import MockOptionsDataAdapter


class OptionsDataAdapterContractTest(ABC):
    """
    Abstract base class for options data adapter contract tests.
    
    Concrete subclasses must implement the create_adapter method to provide
    the specific adapter implementation to test.
    """
    
    @abstractmethod
    def create_adapter(self) -> OptionsDataAdapter:
        """Create and return the adapter implementation to test."""
        pass
    
    def setUp(self):
        """Set up the test fixture."""
        self.adapter = self.create_adapter()
        self.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        self.ticker = self.tickers[0]  # Use first ticker for single-ticker tests
        self.current_date = date.today()
        
        # Generate a list of expiry dates starting from 30 days from now
        self.expiry_dates = [
            self.current_date + timedelta(days=30),
            self.current_date + timedelta(days=60),
            self.current_date + timedelta(days=90),
            self.current_date + timedelta(days=120),
            self.current_date + timedelta(days=150)
        ]
        
    def test_get_expiry_dates(self):
        """Test that get_expiry_dates returns data in the expected format."""
        # Get expiry dates for a ticker
        expiry_dates = self.adapter.get_expiry_dates(self.ticker)
        
        # Check that result is a list
        self.assertIsInstance(expiry_dates, list)
        
        # Check that list is not empty
        self.assertGreater(len(expiry_dates), 0)
        
        # Check that each item is a date
        for expiry_date in expiry_dates:
            self.assertIsInstance(expiry_date, date)
            
        # Check that dates are in the future
        for expiry_date in expiry_dates:
            self.assertGreaterEqual(expiry_date, self.current_date)
            
        # Check that dates are sorted
        self.assertEqual(expiry_dates, sorted(expiry_dates))
    
    def test_get_options_chain(self):
        """Test that get_options_chain returns data in the expected format."""
        # Get options chain for a ticker and expiry date
        expiry_dates = self.adapter.get_expiry_dates(self.ticker)
        self.assertGreater(len(expiry_dates), 0)
        
        expiry_date = expiry_dates[0]
        chain = self.adapter.get_options_chain(self.ticker, expiry_date)
        
        # Check that result is a dictionary
        self.assertIsInstance(chain, dict)
        
        # Check that dictionary has required keys
        self.assertIn("calls", chain)
        self.assertIn("puts", chain)
        self.assertIn("underlying_price", chain)
        self.assertIn("expiry_date", chain)
        self.assertIn("timestamp", chain)
        
        # Check that calls and puts are lists
        self.assertIsInstance(chain["calls"], list)
        self.assertIsInstance(chain["puts"], list)
        
        # Check that there are options in the chain
        self.assertGreater(len(chain["calls"]), 0)
        self.assertGreater(len(chain["puts"]), 0)
        
        # Check structure of option data
        call = chain["calls"][0]
        required_fields = ["strike", "last", "bid", "ask", "volume", "open_interest", "implied_volatility"]
        for field in required_fields:
            self.assertIn(field, call)
            
        # Check that option data has valid values
        self.assertIsInstance(call["strike"], (int, float))
        self.assertIsInstance(call["implied_volatility"], (int, float))
        self.assertGreaterEqual(call["implied_volatility"], 0)
        
        # Check that puts have similar structure
        put = chain["puts"][0]
        for field in required_fields:
            self.assertIn(field, put)
    
    def test_get_iv_surface(self):
        """Test that get_iv_surface returns data in the expected format."""
        # Get IV surface for a ticker
        surface = self.adapter.get_iv_surface(self.ticker)
        
        # Check that result is a dictionary
        self.assertIsInstance(surface, dict)
        
        # Check that dictionary has required keys
        self.assertIn("expirations", surface)
        self.assertIn("strikes", surface)
        self.assertIn("call_iv", surface)
        self.assertIn("put_iv", surface)
        self.assertIn("underlying_price", surface)
        self.assertIn("timestamp", surface)
        
        # Check that expirations is a list of dates
        self.assertIsInstance(surface["expirations"], list)
        self.assertGreater(len(surface["expirations"]), 0)
        self.assertIsInstance(surface["expirations"][0], date)
        
        # Check that strikes is a list of floats
        self.assertIsInstance(surface["strikes"], list)
        self.assertGreater(len(surface["strikes"]), 0)
        self.assertIsInstance(surface["strikes"][0], (int, float))
        
        # Check that call_iv is a 2D array
        self.assertIsInstance(surface["call_iv"], (list, np.ndarray))
        self.assertGreater(len(surface["call_iv"]), 0)
        
        # Check that put_iv is a 2D array
        self.assertIsInstance(surface["put_iv"], (list, np.ndarray))
        self.assertGreater(len(surface["put_iv"]), 0)
        
        # Check that IV values are in reasonable range
        if isinstance(surface["call_iv"], np.ndarray):
            self.assertTrue((surface["call_iv"] >= 0).all())
            self.assertTrue((surface["put_iv"] >= 0).all())
        else:
            for row in surface["call_iv"]:
                for iv in row:
                    if iv is not None:  # Some might be None for missing data points
                        self.assertGreaterEqual(iv, 0)
            
            for row in surface["put_iv"]:
                for iv in row:
                    if iv is not None:
                        self.assertGreaterEqual(iv, 0)
    
    def test_get_historical_options_data(self):
        """Test that get_historical_options_data returns data in the expected format."""
        # Get historical options data for a ticker, strike, and expiry date
        expiry_dates = self.adapter.get_expiry_dates(self.ticker)
        self.assertGreater(len(expiry_dates), 0)
        
        expiry_date = expiry_dates[0]
        
        # Get current underlying price
        chain = self.adapter.get_options_chain(self.ticker, expiry_date)
        underlying_price = chain["underlying_price"]
        
        # Find an ATM strike
        calls = chain["calls"]
        strikes = [call["strike"] for call in calls]
        atm_strike = min(strikes, key=lambda x: abs(x - underlying_price))
        
        # Get historical data
        start_date = self.current_date - timedelta(days=30)
        end_date = self.current_date
        
        historical_data = self.adapter.get_historical_options_data(
            self.ticker,
            atm_strike,
            expiry_date,
            start_date,
            end_date
        )
        
        # Check that result is a pandas DataFrame
        self.assertIsInstance(historical_data, pd.DataFrame)
        
        # Check that DataFrame has required columns
        required_columns = ["date", "call_price", "put_price", "call_iv", "put_iv"]
        for column in required_columns:
            self.assertIn(column, historical_data.columns)
            
        # Check that DataFrame has data
        self.assertGreater(len(historical_data), 0)
        
        # Check that dates are within range
        self.assertTrue((historical_data["date"] >= pd.Timestamp(start_date)).all())
        self.assertTrue((historical_data["date"] <= pd.Timestamp(end_date)).all())
        
        # Check that prices and IVs are reasonable
        self.assertTrue((historical_data["call_price"] >= 0).all())
        self.assertTrue((historical_data["put_price"] >= 0).all())
        self.assertTrue((historical_data["call_iv"] >= 0).all())
        self.assertTrue((historical_data["put_iv"] >= 0).all())
    
    def test_get_options_volume_and_oi(self):
        """Test that get_options_volume_and_oi returns data in the expected format."""
        # Get options volume and OI for a ticker
        volume_oi = self.adapter.get_options_volume_and_oi(self.ticker)
        
        # Check that result is a dictionary
        self.assertIsInstance(volume_oi, dict)
        
        # Check that dictionary has required keys
        self.assertIn("total_volume", volume_oi)
        self.assertIn("total_open_interest", volume_oi)
        self.assertIn("call_volume", volume_oi)
        self.assertIn("put_volume", volume_oi)
        self.assertIn("call_open_interest", volume_oi)
        self.assertIn("put_open_interest", volume_oi)
        self.assertIn("put_call_volume_ratio", volume_oi)
        self.assertIn("put_call_oi_ratio", volume_oi)
        
        # Check that values are non-negative
        self.assertGreaterEqual(volume_oi["total_volume"], 0)
        self.assertGreaterEqual(volume_oi["total_open_interest"], 0)
        self.assertGreaterEqual(volume_oi["call_volume"], 0)
        self.assertGreaterEqual(volume_oi["put_volume"], 0)
        self.assertGreaterEqual(volume_oi["call_open_interest"], 0)
        self.assertGreaterEqual(volume_oi["put_open_interest"], 0)
        
        # Check that ratio calculations are correct
        if volume_oi["call_volume"] > 0:
            expected_pc_ratio = volume_oi["put_volume"] / volume_oi["call_volume"]
            self.assertAlmostEqual(volume_oi["put_call_volume_ratio"], expected_pc_ratio, places=5)
            
        if volume_oi["call_open_interest"] > 0:
            expected_pc_oi_ratio = volume_oi["put_open_interest"] / volume_oi["call_open_interest"]
            self.assertAlmostEqual(volume_oi["put_call_oi_ratio"], expected_pc_oi_ratio, places=5)
    
    def test_get_options_market_summary(self):
        """Test that get_options_market_summary returns data in the expected format."""
        # Get options market summary for a ticker
        summary = self.adapter.get_options_market_summary(self.ticker)
        
        # Check that result is a dictionary
        self.assertIsInstance(summary, dict)
        
        # Check that dictionary has required keys
        self.assertIn("implied_volatility_summary", summary)
        self.assertIn("volume_summary", summary)
        self.assertIn("open_interest_summary", summary)
        self.assertIn("unusual_activity", summary)
        
        # Check IV summary
        iv_summary = summary["implied_volatility_summary"]
        self.assertIn("current_iv", iv_summary)
        self.assertIn("iv_rank", iv_summary)
        self.assertIn("iv_percentile", iv_summary)
        
        # Check volume summary
        volume_summary = summary["volume_summary"]
        self.assertIn("total_volume", volume_summary)
        self.assertIn("avg_volume_30d", volume_summary)
        self.assertIn("volume_ratio", volume_summary)
        
        # Check OI summary
        oi_summary = summary["open_interest_summary"]
        self.assertIn("total_open_interest", oi_summary)
        self.assertIn("call_open_interest", oi_summary)
        self.assertIn("put_open_interest", oi_summary)
        
        # Check unusual activity
        unusual_activity = summary["unusual_activity"]
        self.assertIsInstance(unusual_activity, list)
        
        # If there are unusual activities, check their structure
        if unusual_activity:
            activity = unusual_activity[0]
            self.assertIn("expiry_date", activity)
            self.assertIn("strike", activity)
            self.assertIn("option_type", activity)
            self.assertIn("volume", activity)
            self.assertIn("open_interest", activity)
            self.assertIn("volume_oi_ratio", activity)


class TestMockOptionsDataAdapter(OptionsDataAdapterContractTest, unittest.TestCase):
    """Contract tests for the mock options data adapter."""
    
    def create_adapter(self) -> OptionsDataAdapter:
        """Create and return a MockOptionsDataAdapter instance."""
        return MockOptionsDataAdapter()


if __name__ == "__main__":
    unittest.main()
