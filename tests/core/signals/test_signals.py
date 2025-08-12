"""
Unit tests for the signals module.
"""
import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch, Mock

import numpy as np
import pandas as pd

from app.core.signals.signals import SignalGenerator


class TestSignalGenerator(unittest.TestCase):
    """Test the signal generator implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Mock for market data
        self.mock_market_data = MagicMock()
        
        # Mock for news data
        self.mock_news_data = MagicMock()
        
        # Mock for events data
        self.mock_events_data = MagicMock()
        
        # Sample ticker
        self.ticker = "AAPL"
        
        # Create signal generator with mocks
        self.signal_generator = SignalGenerator(
            market_data=self.mock_market_data,
            news_data=self.mock_news_data,
            events_data=self.mock_events_data
        )
        
        # Set up mock OHLCV data
        dates = pd.date_range(start='2022-01-01', periods=100)
        self.ohlcv_data = pd.DataFrame({
            'date': dates,
            'open': np.linspace(150, 170, 100) + np.random.normal(0, 1, 100),
            'high': np.linspace(152, 172, 100) + np.random.normal(0, 1, 100),
            'low': np.linspace(148, 168, 100) + np.random.normal(0, 1, 100),
            'close': np.linspace(150, 170, 100) + np.random.normal(0, 1, 100),
            'volume': np.random.uniform(1000000, 2000000, 100)
        })
        
        # Set up mock sentiment data
        self.sentiment_data = pd.DataFrame({
            'date': dates[-30:],
            'sentiment_score': np.linspace(-0.5, 0.8, 30) + np.random.normal(0, 0.1, 30),
            'volume': np.random.uniform(100, 500, 30)
        })
        
        # Set up mock events data
        self.current_date = datetime.now().date()
        self.events_data = {
            'earnings': {
                'next_date': self.current_date + timedelta(days=15),
                'estimated_eps': 1.25,
                'previous_eps': 1.20
            },
            'dividends': {
                'next_ex_date': self.current_date + timedelta(days=30),
                'next_amount': 0.22
            },
            'corporate_events': [
                {
                    'date': self.current_date + timedelta(days=20),
                    'event_type': 'product_launch',
                    'description': 'New product launch event'
                }
            ]
        }
        
        # Configure market_data mock
        self.mock_market_data.get_ohlcv.return_value = self.ohlcv_data
        
        # Configure news_data mock
        self.mock_news_data.get_sentiment_data.return_value = self.sentiment_data
        
        # Configure events_data mock
        self.mock_events_data.get_company_events_calendar.return_value = self.events_data
    
    def test_generate_trend_signals(self):
        """Test generation of trend signals from price data."""
        # Generate trend signals
        signals = self.signal_generator.generate_trend_signals(self.ticker)
        
        # Check that result has expected structure
        self.assertIn("ma_signals", signals)
        self.assertIn("rsi_signal", signals)
        self.assertIn("momentum_signal", signals)
        self.assertIn("price_slope", signals)
        self.assertIn("composite_trend", signals)
        
        # Check MA signals
        self.assertIn("ma_20_50_signal", signals["ma_signals"])
        self.assertIn("ma_50_200_signal", signals["ma_signals"])
        
        # RSI signal should be between -1 and 1
        self.assertGreaterEqual(signals["rsi_signal"], -1)
        self.assertLessEqual(signals["rsi_signal"], 1)
        
        # Momentum signal should be between -1 and 1
        self.assertGreaterEqual(signals["momentum_signal"], -1)
        self.assertLessEqual(signals["momentum_signal"], 1)
        
        # Composite trend should be between -1 and 1
        self.assertGreaterEqual(signals["composite_trend"], -1)
        self.assertLessEqual(signals["composite_trend"], 1)
    
    def test_generate_sentiment_signals(self):
        """Test generation of sentiment signals from news data."""
        # Generate sentiment signals
        signals = self.signal_generator.generate_sentiment_signals(self.ticker)
        
        # Check that result has expected structure
        self.assertIn("current_sentiment", signals)
        self.assertIn("sentiment_trend", signals)
        self.assertIn("news_volume_trend", signals)
        self.assertIn("key_topics", signals)
        self.assertIn("composite_sentiment", signals)
        
        # Current sentiment should be between -1 and 1
        self.assertGreaterEqual(signals["current_sentiment"], -1)
        self.assertLessEqual(signals["current_sentiment"], 1)
        
        # Sentiment trend should be one of the expected values
        self.assertIn(signals["sentiment_trend"], ["improving", "declining", "stable", "mixed"])
        
        # News volume trend should be one of the expected values
        self.assertIn(signals["news_volume_trend"], ["increasing", "decreasing", "stable"])
        
        # Key topics should be a list
        self.assertIsInstance(signals["key_topics"], list)
        
        # Composite sentiment should be between -1 and 1
        self.assertGreaterEqual(signals["composite_sentiment"], -1)
        self.assertLessEqual(signals["composite_sentiment"], 1)
    
    def test_generate_event_signals(self):
        """Test generation of event signals from events data."""
        # Generate event signals
        signals = self.signal_generator.generate_event_signals(self.ticker)
        
        # Check that result has expected structure
        self.assertIn("earnings_proximity", signals)
        self.assertIn("dividend_proximity", signals)
        self.assertIn("upcoming_events", signals)
        self.assertIn("earnings_impact_estimate", signals)
        self.assertIn("earnings_date", signals)
        self.assertIn("dividend_date", signals)
        
        # Earnings proximity should be positive (days until event)
        self.assertGreaterEqual(signals["earnings_proximity"], 0)
        
        # Dividend proximity should be positive (days until event)
        self.assertGreaterEqual(signals["dividend_proximity"], 0)
        
        # Upcoming events should be a list
        self.assertIsInstance(signals["upcoming_events"], list)
        
        # Earnings impact estimate should be between -1 and 1
        self.assertGreaterEqual(signals["earnings_impact_estimate"], -1)
        self.assertLessEqual(signals["earnings_impact_estimate"], 1)
    
    def test_generate_composite_signals(self):
        """Test generation of composite signals."""
        # Mock the individual signal generators
        with patch.object(self.signal_generator, 'generate_trend_signals') as mock_trend, \
             patch.object(self.signal_generator, 'generate_sentiment_signals') as mock_sentiment, \
             patch.object(self.signal_generator, 'generate_event_signals') as mock_event:
            
            # Configure mocks with sample return values
            mock_trend.return_value = {
                "composite_trend": 0.5,
                "ma_signals": {"ma_20_50_signal": "bullish"},
                "rsi_signal": 0.6,
                "momentum_signal": 0.4,
                "price_slope": 0.3
            }
            
            mock_sentiment.return_value = {
                "composite_sentiment": 0.3,
                "current_sentiment": 0.4,
                "sentiment_trend": "improving",
                "news_volume_trend": "increasing",
                "key_topics": ["earnings", "growth"]
            }
            
            mock_event.return_value = {
                "earnings_proximity": 15,
                "dividend_proximity": 30,
                "upcoming_events": [{"event_type": "product_launch"}],
                "earnings_impact_estimate": 0.2,
                "earnings_date": self.current_date + timedelta(days=15),
                "dividend_date": self.current_date + timedelta(days=30)
            }
            
            # Generate composite signals
            signals = self.signal_generator.generate_composite_signals(self.ticker)
            
            # Check that result has expected structure
            self.assertIn("trend_signals", signals)
            self.assertIn("sentiment_signals", signals)
            self.assertIn("event_signals", signals)
            self.assertIn("directional_bias", signals)
            self.assertIn("volatility_expectation", signals)
            self.assertIn("trade_bias", signals)
            self.assertIn("confidence", signals)
            
            # Directional bias should be between -1 and 1
            self.assertGreaterEqual(signals["directional_bias"], -1)
            self.assertLessEqual(signals["directional_bias"], 1)
            
            # Volatility expectation should have an expected value
            self.assertIn(signals["volatility_expectation"]["expectation"], 
                         ["increasing", "decreasing", "stable", "uncertain"])
            
            # Trade bias should have direction and conviction
            self.assertIn("direction", signals["trade_bias"])
            self.assertIn("conviction", signals["trade_bias"])
            
            # Confidence should be between 0 and 1
            self.assertGreaterEqual(signals["confidence"], 0)
            self.assertLessEqual(signals["confidence"], 1)
    
    def test_calculate_rsi(self):
        """Test RSI calculation."""
        # Sample price data (rising trend)
        prices = np.array([100, 102, 104, 103, 105, 107, 109])
        
        # Calculate RSI
        rsi = self.signal_generator._calculate_rsi(prices, 5)
        
        # Rising trend should have high RSI
        self.assertGreaterEqual(rsi, 60)
    
    def test_calculate_moving_averages(self):
        """Test moving average calculation and signal generation."""
        # Set up sample price data with clear crossover
        close_prices = np.array([100] * 25 + [101, 102, 103, 104, 105] * 5)
        
        # Calculate MA signals
        ma_signals = self.signal_generator._calculate_ma_signals(close_prices, 10, 20)
        
        # Should detect golden cross (short-term MA above long-term MA)
        self.assertEqual(ma_signals, "bullish")
    
    def test_normalize_signal(self):
        """Test signal normalization."""
        # Test normalization to [-1, 1] range
        self.assertEqual(self.signal_generator._normalize_signal(100, 0, 200), 0.0)
        self.assertEqual(self.signal_generator._normalize_signal(200, 0, 200), 1.0)
        self.assertEqual(self.signal_generator._normalize_signal(0, 0, 200), -1.0)
        self.assertEqual(self.signal_generator._normalize_signal(150, 0, 200), 0.5)
        self.assertEqual(self.signal_generator._normalize_signal(50, 0, 200), -0.5)
    
    def test_calculate_event_impact(self):
        """Test calculation of event impact estimates."""
        # Set up sample earnings data
        earnings_data = {
            'next_date': self.current_date + timedelta(days=10),
            'estimated_eps': 1.25,
            'previous_eps': 1.0  # 25% growth
        }
        
        # Calculate impact
        impact = self.signal_generator._calculate_earnings_impact(earnings_data, self.ticker)
        
        # Growth should lead to positive impact
        self.assertGreater(impact, 0)
        
        # Test with negative growth
        earnings_data['estimated_eps'] = 0.9  # -10% growth
        impact = self.signal_generator._calculate_earnings_impact(earnings_data, self.ticker)
        
        # Negative growth should lead to negative impact
        self.assertLess(impact, 0)
    
    def test_combine_signals(self):
        """Test signal combination logic."""
        # Test with all positive signals
        combined = self.signal_generator._combine_signals([0.5, 0.3, 0.2], [0.5, 0.3, 0.2])
        self.assertGreater(combined, 0)
        
        # Test with all negative signals
        combined = self.signal_generator._combine_signals([-0.5, -0.3, -0.2], [0.5, 0.3, 0.2])
        self.assertLess(combined, 0)
        
        # Test with mixed signals
        combined = self.signal_generator._combine_signals([0.5, -0.3, 0.2], [0.5, 0.3, 0.2])
        # Result depends on weightings but should be close to zero
        self.assertAlmostEqual(combined, 0.2, delta=0.3)


if __name__ == "__main__":
    unittest.main()
