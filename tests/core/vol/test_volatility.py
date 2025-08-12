"""
Unit tests for the volatility analysis module.
"""
import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch, Mock

import numpy as np
import pandas as pd

from app.core.vol.volatility import VolatilityAnalyzer


class TestVolatilityAnalyzer(unittest.TestCase):
    """Test the volatility analyzer implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Mock for options data
        self.mock_options_data = MagicMock()
        
        # Mock for market data
        self.mock_market_data = MagicMock()
        
        # Sample ticker
        self.ticker = "AAPL"
        
        # Create analyzer with mocks
        self.volatility_analyzer = VolatilityAnalyzer(
            options_data=self.mock_options_data,
            market_data=self.mock_market_data
        )
        
        # Sample dates for testing
        self.current_date = datetime.now().date()
        self.expiry_dates = [
            self.current_date + timedelta(days=30),
            self.current_date + timedelta(days=60),
            self.current_date + timedelta(days=90),
            self.current_date + timedelta(days=120),
            self.current_date + timedelta(days=150)
        ]
        
        # Sample IV data by expiration
        self.iv_by_expiry = {
            str(self.expiry_dates[0]): 0.25,  # 25% IV for 30-day
            str(self.expiry_dates[1]): 0.27,  # 27% IV for 60-day
            str(self.expiry_dates[2]): 0.28,  # 28% IV for 90-day
            str(self.expiry_dates[3]): 0.29,  # 29% IV for 120-day
            str(self.expiry_dates[4]): 0.30   # 30% IV for 150-day
        }
        
        # Historical IV data for IV rank/percentile tests
        self.historical_iv_data = pd.DataFrame({
            'date': pd.date_range(start='2022-01-01', periods=100),
            'iv_30d': np.concatenate([
                np.linspace(0.20, 0.40, 50),
                np.linspace(0.40, 0.20, 50)
            ])
        })
        
        # Set up mock IV surface
        self.mock_iv_surface = MagicMock()
        self.mock_iv_surface.get_atm_iv.return_value = 0.25
        self.mock_iv_surface.get_iv_by_expiry.return_value = self.iv_by_expiry
        self.mock_iv_surface.get_iv_by_strike.return_value = {
            "90.0": 0.30,
            "95.0": 0.28,
            "100.0": 0.25,
            "105.0": 0.26,
            "110.0": 0.28
        }
        
        # Configure options_data mock to return our mock IV surface
        self.mock_options_data.get_iv_surface.return_value = self.mock_iv_surface
        
        # Configure market_data mock to return historical IV data
        self.mock_market_data.get_historical_iv.return_value = self.historical_iv_data
    
    def test_calculate_iv_rank(self):
        """Test IV rank calculation."""
        # Set current IV to 25% (middle of historical range)
        current_iv = 0.25
        
        # Calculate IV rank
        iv_rank = self.volatility_analyzer.calculate_iv_rank(
            self.ticker,
            lookback_days=100,
            current_iv=current_iv
        )
        
        # Expected: IV rank should be near 25% since current IV is 25% and historical range is 20-40%
        expected_iv_rank = 25.0  # (0.25 - 0.20) / (0.40 - 0.20) * 100
        self.assertAlmostEqual(iv_rank, expected_iv_rank, delta=2.0)
    
    def test_calculate_iv_percentile(self):
        """Test IV percentile calculation."""
        # Set current IV to 25% (middle of historical range)
        current_iv = 0.25
        
        # Calculate IV percentile
        iv_percentile = self.volatility_analyzer.calculate_iv_percentile(
            self.ticker,
            lookback_days=100,
            current_iv=current_iv
        )
        
        # Expected: IV percentile should be near 50% since half of historical values are below 0.25
        expected_iv_percentile = 25.0  # Since half of our mock data is below 0.30
        self.assertAlmostEqual(iv_percentile, expected_iv_percentile, delta=2.0)
    
    def test_analyze_iv_term_structure(self):
        """Test IV term structure analysis."""
        # Analyze term structure
        term_structure = self.volatility_analyzer.analyze_iv_term_structure(self.ticker)
        
        # Check that result has expected structure
        self.assertIn("term_structure", term_structure)
        self.assertIn("slope", term_structure)
        self.assertIn("30_60_spread", term_structure)
        self.assertIn("60_90_spread", term_structure)
        self.assertIn("is_contango", term_structure)
        self.assertIn("is_backwardation", term_structure)
        self.assertIn("calendar_opportunities", term_structure)
        
        # Check that term structure is extracted correctly
        self.assertEqual(term_structure["term_structure"], self.iv_by_expiry)
        
        # Slope should be positive (upward sloping)
        self.assertGreater(term_structure["slope"], 0)
        
        # Should be in contango (upward sloping)
        self.assertTrue(term_structure["is_contango"])
        self.assertFalse(term_structure["is_backwardation"])
        
        # Spreads should match our mock data
        self.assertAlmostEqual(term_structure["30_60_spread"], 0.02, delta=0.001)
        self.assertAlmostEqual(term_structure["60_90_spread"], 0.01, delta=0.001)
    
    def test_analyze_iv_skew(self):
        """Test IV skew analysis."""
        # Mock the get_iv_by_delta function
        self.mock_iv_surface.get_iv_by_delta.return_value = {
            "-30": 0.30,  # 30 delta put
            "-20": 0.28,  # 20 delta put
            "-10": 0.26,  # 10 delta put
            "10": 0.24,   # 10 delta call
            "20": 0.25,   # 20 delta call
            "30": 0.26    # 30 delta call
        }
        
        # Mock the expiry to use
        expiry = self.expiry_dates[1]  # 60-day expiry
        
        # Analyze skew
        skew_data = self.volatility_analyzer.analyze_iv_skew(self.ticker, expiry)
        
        # Check that result has expected structure
        self.assertIn("put_call_skew", skew_data)
        self.assertIn("wing_skew", skew_data)
        self.assertIn("put_skew", skew_data)
        self.assertIn("call_skew", skew_data)
        self.assertIn("skew_pattern", skew_data)
        
        # Put-call skew should be positive (puts more expensive than calls)
        self.assertGreater(skew_data["put_call_skew"], 0)
        
        # Wing skew should be positive (OTM options more expensive than ATM)
        self.assertGreater(skew_data["wing_skew"], 0)
    
    def test_identify_calendar_spread_opportunities(self):
        """Test identification of calendar spread opportunities."""
        # Analyze calendar spread opportunities
        opportunities = self.volatility_analyzer.identify_calendar_spread_opportunities(self.ticker)
        
        # Check that result has expected structure
        self.assertIn("calendar_opportunities", opportunities)
        self.assertIsInstance(opportunities["calendar_opportunities"], list)
        
        # Check that opportunities are ranked
        self.assertIn("ranked_opportunities", opportunities)
        self.assertIsInstance(opportunities["ranked_opportunities"], list)
        
        # Check for top opportunity data
        if opportunities["ranked_opportunities"]:
            top = opportunities["ranked_opportunities"][0]
            self.assertIn("score", top)
            self.assertIn("near_expiry", top)
            self.assertIn("far_expiry", top)
            self.assertIn("strike", top)
            self.assertIn("iv_spread", top)
    
    def test_analyze_volatility_regime(self):
        """Test volatility regime analysis."""
        # Mock historical volatility data
        historical_vol = pd.DataFrame({
            'date': pd.date_range(start='2022-01-01', periods=60),
            'realized_vol_20d': np.concatenate([
                np.linspace(0.15, 0.25, 30),
                np.linspace(0.25, 0.20, 30)
            ]),
            'iv_30d': np.concatenate([
                np.linspace(0.20, 0.30, 30),
                np.linspace(0.30, 0.25, 30)
            ])
        })
        
        # Configure market_data mock
        self.mock_market_data.get_historical_volatility.return_value = historical_vol
        
        # Analyze volatility regime
        regime = self.volatility_analyzer.analyze_volatility_regime(self.ticker)
        
        # Check that result has expected structure
        self.assertIn("current_regime", regime)
        self.assertIn("iv_realized_spread", regime)
        self.assertIn("iv_trend", regime)
        self.assertIn("realized_vol_trend", regime)
        self.assertIn("regime_duration", regime)
        self.assertIn("suggested_strategies", regime)
        
        # Check that suggested strategies are provided
        self.assertGreater(len(regime["suggested_strategies"]), 0)
        
        # Check if double calendar is suggested in some regime
        suggested_strategies = [strategy["name"] for strategy in regime["suggested_strategies"]]
        self.assertIn("double_calendar", suggested_strategies)


if __name__ == "__main__":
    unittest.main()
