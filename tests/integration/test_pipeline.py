"""
Integration tests for the options recommender pipeline.

These tests verify that the various components of the options recommender system
work together correctly in an end-to-end pipeline.
"""
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from app.adapters.mock.market_data import MockMarketDataAdapter
from app.adapters.mock.options_data import MockOptionsDataAdapter
from app.adapters.mock.news_data import MockNewsDataAdapter
from app.adapters.mock.events_data import MockEventsDataAdapter
from app.core.pricer.option_pricer import BlackScholesOptionPricer, OptionStrategyPricer
from app.core.risk.risk_analyzer import RiskAnalyzer, LifecycleManager
from app.core.vol.volatility import VolatilityAnalyzer
from app.core.signals.signals import SignalGenerator
from app.pipeline.recommender import OptionsRecommender


class TestOptionsRecommenderPipeline(unittest.TestCase):
    """Integration tests for the options recommender pipeline."""
    
    def setUp(self):
        """Set up the test fixtures."""
        # Create mock adapters
        self.market_data = MockMarketDataAdapter()
        self.options_data = MockOptionsDataAdapter()
        self.news_data = MockNewsDataAdapter()
        self.events_data = MockEventsDataAdapter()
        
        # Create core components
        self.option_pricer = BlackScholesOptionPricer()
        self.strategy_pricer = OptionStrategyPricer(self.option_pricer)
        self.risk_analyzer = RiskAnalyzer(self.strategy_pricer)
        self.lifecycle_manager = LifecycleManager()
        self.volatility_analyzer = VolatilityAnalyzer(
            options_data=self.options_data,
            market_data=self.market_data
        )
        self.signal_generator = SignalGenerator(
            market_data=self.market_data,
            news_data=self.news_data,
            events_data=self.events_data
        )
        
        # Create the recommender with all components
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
        
        # Sample tickers for testing
        self.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        self.ticker = self.tickers[0]  # Use first ticker for single-ticker tests
    
    def test_end_to_end_recommender(self):
        """Test the full end-to-end recommender pipeline."""
        # Get recommendations for a single ticker
        recommendations = self.recommender.get_recommendations(self.ticker)
        
        # Check that result has the expected structure
        self.assertIsInstance(recommendations, dict)
        self.assertIn("timestamp", recommendations)
        self.assertIn("ticker", recommendations)
        self.assertIn("price", recommendations)
        self.assertIn("strategies", recommendations)
        
        # Check ticker and strategies
        self.assertEqual(recommendations["ticker"], self.ticker)
        self.assertIsInstance(recommendations["strategies"], list)
        self.assertGreater(len(recommendations["strategies"]), 0)
        
        # Check the structure of the first recommended strategy
        strategy = recommendations["strategies"][0]
        self.assertIn("strategy_type", strategy)
        self.assertIn("rank", strategy)
        self.assertIn("score", strategy)
        self.assertIn("legs", strategy)
        self.assertIn("risk_analysis", strategy)
        self.assertIn("lifecycle_rules", strategy)
        self.assertIn("rationale", strategy)
        self.assertIn("payoff_chart", strategy)
        
        # Check that strategy_type contains "calendar" for at least one recommendation
        # (since our focus is on calendar and double calendar spreads)
        strategy_types = [s["strategy_type"] for s in recommendations["strategies"]]
        calendar_strategies = [s for s in strategy_types if "calendar" in s.lower()]
        self.assertGreater(len(calendar_strategies), 0)
        
        # Check legs structure
        legs = strategy["legs"]
        self.assertIsInstance(legs, list)
        self.assertGreater(len(legs), 0)
        
        # Check first leg structure
        leg = legs[0]
        self.assertIn("option_type", leg)
        self.assertIn("strike", leg)
        self.assertIn("expiry", leg)
        self.assertIn("action", leg)
        self.assertIn("price", leg)
        
        # Check risk analysis structure
        risk = strategy["risk_analysis"]
        self.assertIn("max_profit", risk)
        self.assertIn("max_loss", risk)
        self.assertIn("risk_reward_ratio", risk)
        self.assertIn("breakeven_points", risk)
        self.assertIn("probability_of_profit", risk)
        
        # Check lifecycle rules structure
        lifecycle = strategy["lifecycle_rules"]
        self.assertIn("entry_criteria", lifecycle)
        self.assertIn("exit_criteria", lifecycle)
        self.assertIn("adjustment_criteria", lifecycle)
        self.assertIn("monitoring_frequency", lifecycle)
    
    def test_multi_ticker_recommendations(self):
        """Test recommendations across multiple tickers."""
        # Get recommendations for multiple tickers
        multi_recommendations = self.recommender.get_recommendations(self.tickers)
        
        # Check that result is a dictionary of ticker-specific recommendations
        self.assertIsInstance(multi_recommendations, dict)
        
        # Check that each ticker has recommendations
        for ticker in self.tickers:
            self.assertIn(ticker, multi_recommendations)
            ticker_recommendations = multi_recommendations[ticker]
            self.assertIsInstance(ticker_recommendations, dict)
            self.assertEqual(ticker_recommendations["ticker"], ticker)
            
            # Check that each ticker has strategies
            self.assertIn("strategies", ticker_recommendations)
            self.assertGreater(len(ticker_recommendations["strategies"]), 0)
    
    def test_filter_by_strategy_type(self):
        """Test filtering recommendations by strategy type."""
        # Get recommendations filtered to just calendar spreads
        recommendations = self.recommender.get_recommendations(
            self.ticker,
            strategy_types=["calendar_spread"]
        )
        
        # Check that all returned strategies are calendar spreads
        for strategy in recommendations["strategies"]:
            self.assertEqual(strategy["strategy_type"], "calendar_spread")
            
        # Get recommendations filtered to just double calendar spreads
        recommendations = self.recommender.get_recommendations(
            self.ticker,
            strategy_types=["double_calendar_spread"]
        )
        
        # Check that all returned strategies are double calendar spreads
        for strategy in recommendations["strategies"]:
            self.assertEqual(strategy["strategy_type"], "double_calendar_spread")
    
    def test_filter_by_max_risk(self):
        """Test filtering recommendations by maximum risk."""
        # Get recommendations with risk limit
        max_risk = 500.0  # $500 maximum risk
        recommendations = self.recommender.get_recommendations(
            self.ticker,
            max_risk=max_risk
        )
        
        # Check that all returned strategies have max loss less than or equal to max risk
        for strategy in recommendations["strategies"]:
            risk_analysis = strategy["risk_analysis"]
            self.assertLessEqual(abs(risk_analysis["max_loss"]), max_risk)
    
    def test_filter_by_min_pop(self):
        """Test filtering recommendations by minimum probability of profit."""
        # Get recommendations with minimum probability of profit
        min_pop = 0.6  # 60% minimum probability of profit
        recommendations = self.recommender.get_recommendations(
            self.ticker,
            min_pop=min_pop
        )
        
        # Check that all returned strategies have probability of profit greater than or equal to min_pop
        for strategy in recommendations["strategies"]:
            risk_analysis = strategy["risk_analysis"]
            self.assertGreaterEqual(risk_analysis["probability_of_profit"], min_pop)
    
    def test_recommendation_consistency(self):
        """Test that recommendations are consistent across multiple calls."""
        # Get recommendations twice with same parameters
        recommendations1 = self.recommender.get_recommendations(self.ticker)
        recommendations2 = self.recommender.get_recommendations(self.ticker)
        
        # Check that the top strategy is the same
        self.assertEqual(
            recommendations1["strategies"][0]["strategy_type"],
            recommendations2["strategies"][0]["strategy_type"]
        )
        
        # Check that the scores are the same
        self.assertEqual(
            recommendations1["strategies"][0]["score"],
            recommendations2["strategies"][0]["score"]
        )
    
    def test_payload_for_api(self):
        """Test that the recommendations payload is suitable for API responses."""
        # Get recommendations
        recommendations = self.recommender.get_recommendations(self.ticker)
        
        # Verify all values in the payload are serializable (no complex objects)
        import json
        try:
            json_str = json.dumps(recommendations)
            # Successfully serialized to JSON
            self.assertIsInstance(json_str, str)
        except TypeError:
            self.fail("Recommendations payload contains non-serializable objects")


if __name__ == "__main__":
    unittest.main()
