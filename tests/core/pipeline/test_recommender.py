"""
Tests for the recommender pipeline module.
"""
import unittest
from unittest import mock
from datetime import date, datetime, timedelta
from typing import Dict, List, Any

from app.pipeline.recommender import OptionsRecommender
from app.pipeline.recommender_helpers import (
    build_calendar_spread,
    build_double_calendar_spread,
    score_strategy,
    filter_strategies
)


class TestRecommenderHelpers(unittest.TestCase):
    """Test cases for the recommender helper functions."""
    
    def test_build_calendar_spread(self):
        """Test building a calendar spread strategy."""
        today = date.today()
        near_expiry = today + timedelta(days=30)
        far_expiry = today + timedelta(days=60)
        
        # Test with minimal parameters
        spread = build_calendar_spread(
            ticker="AAPL",
            strike=150.0,
            near_expiry=near_expiry,
            far_expiry=far_expiry,
            option_type="call"
        )
        
        self.assertEqual(spread["strategy_type"], "calendar_spread")
        self.assertEqual(spread["ticker"], "AAPL")
        self.assertEqual(spread["strike"], 150.0)
        self.assertEqual(spread["option_type"], "call")
        self.assertEqual(len(spread["legs"]), 2)
        self.assertEqual(spread["days_between_expiries"], 30)  # 60 - 30
        
        # Test with all parameters
        spread = build_calendar_spread(
            ticker="AAPL",
            strike=150.0,
            near_expiry=near_expiry,
            far_expiry=far_expiry,
            option_type="put",
            near_price=2.5,
            far_price=5.0,
            iv_data={
                "near_iv": 0.3,
                "far_iv": 0.35,
                "iv_diff": 0.05
            }
        )
        
        self.assertEqual(spread["option_type"], "put")
        self.assertEqual(spread["legs"][0]["price"], 2.5)
        self.assertEqual(spread["legs"][1]["price"], 5.0)
        self.assertEqual(spread["near_iv"], 0.3)
        self.assertEqual(spread["far_iv"], 0.35)
        self.assertEqual(spread["iv_diff"], 0.05)
    
    def test_build_double_calendar_spread(self):
        """Test building a double calendar spread strategy."""
        today = date.today()
        near_expiry = today + timedelta(days=30)
        far_expiry = today + timedelta(days=60)
        
        # Test with minimal parameters
        spread = build_double_calendar_spread(
            ticker="AAPL",
            lower_strike=140.0,
            center_strike=150.0,
            upper_strike=160.0,
            near_expiry=near_expiry,
            far_expiry=far_expiry
        )
        
        self.assertEqual(spread["strategy_type"], "double_calendar_spread")
        self.assertEqual(spread["ticker"], "AAPL")
        self.assertEqual(spread["put_strike"], 140.0)
        self.assertEqual(spread["call_strike"], 160.0)
        self.assertEqual(spread["center_strike"], 150.0)
        self.assertEqual(len(spread["legs"]), 4)
        self.assertEqual(spread["days_between_expiries"], 30)
        self.assertEqual(spread["strike_width_pct"], 13.33)  # (160-140)/150 * 100
        
        # Test with all parameters
        spread = build_double_calendar_spread(
            ticker="AAPL",
            lower_strike=140.0,
            center_strike=150.0,
            upper_strike=160.0,
            near_expiry=near_expiry,
            far_expiry=far_expiry,
            near_prices={"put": 2.0, "call": 2.5},
            far_prices={"put": 4.0, "call": 4.5},
            iv_data={
                "near_iv": 0.3,
                "far_iv": 0.35,
                "iv_diff": 0.05
            }
        )
        
        self.assertEqual(spread["legs"][0]["price"], 2.0)  # near put
        self.assertEqual(spread["legs"][1]["price"], 4.0)  # far put
        self.assertEqual(spread["legs"][2]["price"], 2.5)  # near call
        self.assertEqual(spread["legs"][3]["price"], 4.5)  # far call
        self.assertEqual(spread["near_iv"], 0.3)
        self.assertEqual(spread["far_iv"], 0.35)
        self.assertEqual(spread["iv_diff"], 0.05)
    
    def test_score_strategy(self):
        """Test scoring a strategy based on various factors."""
        # Test calendar spread in favorable conditions
        strategy = {
            "strategy_type": "calendar_spread",
            "iv_diff": 0.04  # Good contango
        }
        signals = {
            "directional_bias": 0.1  # Near neutral
        }
        vol_analysis = {
            "current_regime": "low",
            "iv_trend": "decreasing"
        }
        risk_metrics = {
            "probability_of_profit": 0.7,
            "risk_reward_ratio": 1.5
        }
        
        score = score_strategy(strategy, signals, vol_analysis, risk_metrics)
        self.assertGreater(score, 70.0)  # Should be a high score in favorable conditions
        
        # Test calendar spread in unfavorable conditions
        strategy = {
            "strategy_type": "calendar_spread",
            "iv_diff": -0.01  # Backwardation, not good for calendars
        }
        signals = {
            "directional_bias": 0.8  # Strong directional bias, not good for calendars
        }
        vol_analysis = {
            "current_regime": "high",
            "iv_trend": "increasing"
        }
        risk_metrics = {
            "probability_of_profit": 0.4,
            "risk_reward_ratio": 0.7
        }
        
        score = score_strategy(strategy, signals, vol_analysis, risk_metrics)
        self.assertLess(score, 50.0)  # Should be a low score in unfavorable conditions
    
    def test_filter_strategies(self):
        """Test filtering strategies based on risk parameters."""
        strategies = [
            {
                "strategy_id": "1",
                "risk_analysis": {
                    "max_loss": -1000,
                    "probability_of_profit": 0.6,
                    "risk_reward_ratio": 1.2
                }
            },
            {
                "strategy_id": "2",
                "risk_analysis": {
                    "max_loss": -500,
                    "probability_of_profit": 0.7,
                    "risk_reward_ratio": 0.9
                }
            },
            {
                "strategy_id": "3",
                "risk_analysis": {
                    "max_loss": -200,
                    "probability_of_profit": 0.4,
                    "risk_reward_ratio": 2.0
                }
            }
        ]
        
        # Test filtering by max_risk
        filtered = filter_strategies(strategies, max_risk=600)
        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[0]["strategy_id"], "2")
        self.assertEqual(filtered[1]["strategy_id"], "3")
        
        # Test filtering by min_pop
        filtered = filter_strategies(strategies, min_pop=0.65)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["strategy_id"], "2")
        
        # Test filtering by min_rr_ratio
        filtered = filter_strategies(strategies, min_rr_ratio=1.0)
        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[0]["strategy_id"], "1")
        self.assertEqual(filtered[1]["strategy_id"], "3")
        
        # Test combined filters
        filtered = filter_strategies(strategies, max_risk=600, min_pop=0.5, min_rr_ratio=1.0)
        self.assertEqual(len(filtered), 0)  # No strategy meets all criteria


class TestOptionsRecommender(unittest.TestCase):
    """Test cases for the OptionsRecommender class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock adapters
        self.market_data = mock.MagicMock()
        self.options_data = mock.MagicMock()
        self.news_data = mock.MagicMock()
        self.events_data = mock.MagicMock()
        
        # Create mock components
        self.strategy_pricer = mock.MagicMock()
        self.risk_analyzer = mock.MagicMock()
        self.lifecycle_manager = mock.MagicMock()
        self.volatility_analyzer = mock.MagicMock()
        self.signal_generator = mock.MagicMock()
        
        # Create the recommender
        self.recommender = OptionsRecommender(
            market_data=self.market_data,
            options_data=self.options_data,
            news_data=self.news_data,
            events_data=self.events_data,
            strategy_pricer=self.strategy_pricer,
            risk_analyzer=self.risk_analyzer,
            lifecycle_manager=self.lifecycle_manager,
            volatility_analyzer=self.volatility_analyzer,
            signal_generator=self.signal_generator
        )
    
    def test_init(self):
        """Test initialization of the options recommender."""
        self.assertIsInstance(self.recommender, OptionsRecommender)
        self.assertEqual(self.recommender.market_data, self.market_data)
        self.assertEqual(self.recommender.options_data, self.options_data)
        self.assertEqual(self.recommender.news_data, self.news_data)
        self.assertEqual(self.recommender.events_data, self.events_data)
        self.assertEqual(self.recommender.strategy_pricer, self.strategy_pricer)
        self.assertEqual(self.recommender.risk_analyzer, self.risk_analyzer)
        self.assertEqual(self.recommender.lifecycle_manager, self.lifecycle_manager)
        self.assertEqual(self.recommender.volatility_analyzer, self.volatility_analyzer)
        self.assertEqual(self.recommender.signal_generator, self.signal_generator)
        self.assertIsInstance(self.recommender.default_params, dict)
    
    @mock.patch('app.pipeline.recommender.OptionsRecommender._generate_ticker_recommendations')
    def test_get_recommendations_single_ticker(self, mock_generate):
        """Test getting recommendations for a single ticker."""
        # Set up the mock to return a sample recommendation
        mock_generate.return_value = {"ticker": "AAPL", "strategies": []}
        
        # Call the method with a single ticker
        result = self.recommender.get_recommendations("AAPL")
        
        # Verify the mock was called with the right parameters
        mock_generate.assert_called_once()
        args, kwargs = mock_generate.call_args
        self.assertEqual(args[0], "AAPL")
        self.assertEqual(result, {"ticker": "AAPL", "strategies": []})
    
    @mock.patch('app.pipeline.recommender.OptionsRecommender._generate_ticker_recommendations')
    def test_get_recommendations_multiple_tickers(self, mock_generate):
        """Test getting recommendations for multiple tickers."""
        # Set up the mock to return sample recommendations
        mock_generate.side_effect = [
            {"ticker": "AAPL", "strategies": []},
            {"ticker": "MSFT", "strategies": []}
        ]
        
        # Call the method with multiple tickers
        result = self.recommender.get_recommendations(["AAPL", "MSFT"])
        
        # Verify the mock was called for each ticker
        self.assertEqual(mock_generate.call_count, 2)
        self.assertEqual(result, {
            "AAPL": {"ticker": "AAPL", "strategies": []},
            "MSFT": {"ticker": "MSFT", "strategies": []}
        })
    
    @mock.patch('app.pipeline.recommender.OptionsRecommender._generate_ticker_recommendations')
    def test_get_recommendations_with_params(self, mock_generate):
        """Test getting recommendations with custom parameters."""
        # Set up the mock
        mock_generate.return_value = {"ticker": "AAPL", "strategies": []}
        
        # Call the method with custom parameters
        self.recommender.get_recommendations(
            ticker="AAPL",
            top_n=10,
            max_risk=1000,
            min_pop=0.6,
            min_rr_ratio=1.0,
            strategy_types=["double_calendar_spread"]
        )
        
        # Verify the mock was called with the right parameters
        args, kwargs = mock_generate.call_args
        self.assertEqual(kwargs["params"]["top_n"], 10)
        self.assertEqual(kwargs["params"]["max_risk"], 1000)
        self.assertEqual(kwargs["params"]["min_pop"], 0.6)
        self.assertEqual(kwargs["params"]["min_rr_ratio"], 1.0)
        self.assertEqual(kwargs["params"]["strategy_types"], ["double_calendar_spread"])


if __name__ == "__main__":
    unittest.main()
