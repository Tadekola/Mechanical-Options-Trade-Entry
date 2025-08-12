"""
Unit tests for the risk analyzer module.
"""
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.core.pricer.option_pricer import BlackScholesOptionPricer, OptionStrategyPricer
from app.core.risk.risk_analyzer import RiskAnalyzer, LifecycleManager


class TestRiskAnalyzer(unittest.TestCase):
    """Test the risk analyzer implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.bs_pricer = BlackScholesOptionPricer()
        self.strategy_pricer = OptionStrategyPricer(self.bs_pricer)
        self.risk_analyzer = RiskAnalyzer(self.strategy_pricer)
        
        # Create a calendar spread for testing
        self.spot_price = 100.0
        self.strike_price = 100.0
        self.near_expiry = 0.0833  # 1 month
        self.far_expiry = 0.25  # 3 months
        self.near_vol = 0.18  # 18%
        self.far_vol = 0.20  # 20%
        self.risk_free_rate = 0.05  # 5%
        
        # Sample calendar spread
        self.calendar_spread = self.strategy_pricer.price_calendar_spread(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "call"
        )
        
        # Sample double calendar spread
        self.double_calendar = self.strategy_pricer.price_double_calendar_spread(
            self.spot_price,
            105.0,  # Call strike
            95.0,   # Put strike
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            1.0  # Equal weight
        )
    
    def test_analyze_calendar_strategy_risk(self):
        """Test risk analysis for calendar spread."""
        # Analyze risk
        risk_report = self.risk_analyzer.analyze_strategy_risk(
            self.calendar_spread,
            price_range=(90.0, 110.0, 1.0)
        )
        
        # Check that report has expected structure
        self.assertEqual(risk_report["strategy_type"], "calendar_spread")
        self.assertEqual(risk_report["initial_investment"], self.calendar_spread["price"])
        
        # Check that max profit and loss are calculated
        self.assertIn("max_profit", risk_report)
        self.assertIn("max_loss", risk_report)
        self.assertIn("risk_reward_ratio", risk_report)
        
        # Check that profit zone is calculated
        self.assertIn("profit_zone", risk_report)
        self.assertIn("min", risk_report["profit_zone"])
        self.assertIn("max", risk_report["profit_zone"])
        
        # Check that breakeven points are calculated
        self.assertIn("breakeven_points", risk_report)
        
        # Check that probability of profit is calculated
        self.assertIn("probability_of_profit_30d", risk_report)
        self.assertGreaterEqual(risk_report["probability_of_profit_30d"], 0)
        self.assertLessEqual(risk_report["probability_of_profit_30d"], 100)
        
        # Check scenario analysis
        self.assertIn("scenario_analysis", risk_report)
        self.assertIn("base", risk_report["scenario_analysis"])
        self.assertIn("time_decay_7d", risk_report["scenario_analysis"])
        self.assertIn("time_decay_14d", risk_report["scenario_analysis"])
        self.assertIn("vol_increase", risk_report["scenario_analysis"])
        self.assertIn("vol_decrease", risk_report["scenario_analysis"])
        self.assertIn("combined", risk_report["scenario_analysis"])
        
        # Check strategy-specific metrics
        self.assertIn("strategy_specific", risk_report)
        specific = risk_report["strategy_specific"]
        self.assertIn("strike_price", specific)
        self.assertIn("option_type", specific)
        self.assertIn("near_expiry_days", specific)
        self.assertIn("far_expiry_days", specific)
        self.assertIn("days_between_expirations", specific)
        self.assertIn("management_guidelines", specific)
    
    def test_analyze_double_calendar_strategy_risk(self):
        """Test risk analysis for double calendar spread."""
        # Analyze risk
        risk_report = self.risk_analyzer.analyze_strategy_risk(
            self.double_calendar,
            price_range=(90.0, 110.0, 1.0)
        )
        
        # Check that report has expected structure
        self.assertEqual(risk_report["strategy_type"], "double_calendar_spread")
        self.assertEqual(risk_report["initial_investment"], self.double_calendar["price"])
        
        # Check that max profit and loss are calculated
        self.assertIn("max_profit", risk_report)
        self.assertIn("max_loss", risk_report)
        self.assertIn("risk_reward_ratio", risk_report)
        
        # Check that profit zone is calculated
        self.assertIn("profit_zone", risk_report)
        
        # Check that breakeven points are calculated
        self.assertIn("breakeven_points", risk_report)
        
        # Check scenario analysis
        self.assertIn("scenario_analysis", risk_report)
        
        # Check strategy-specific metrics
        self.assertIn("strategy_specific", risk_report)
        specific = risk_report["strategy_specific"]
        self.assertIn("call_strike_price", specific)
        self.assertIn("put_strike_price", specific)
        self.assertIn("strike_width", specific)
        self.assertIn("near_expiry_days", specific)
        self.assertIn("far_expiry_days", specific)
        self.assertIn("days_between_expirations", specific)
        self.assertIn("central_price", specific)
        self.assertIn("theoretical_profit_zone_width", specific)
        self.assertIn("management_guidelines", specific)
    
    def test_find_breakeven_points(self):
        """Test finding breakeven points from P&L data."""
        # Create sample P&L data with a clear zero crossing
        pnl_data = [
            {"spot": 95.0, "pnl": -2.0},
            {"spot": 96.0, "pnl": -1.5},
            {"spot": 97.0, "pnl": -1.0},
            {"spot": 98.0, "pnl": -0.5},
            {"spot": 99.0, "pnl": 0.0},  # Breakeven point
            {"spot": 100.0, "pnl": 0.5},
            {"spot": 101.0, "pnl": 1.0},
            {"spot": 102.0, "pnl": 0.5},
            {"spot": 103.0, "pnl": 0.0},  # Another breakeven point
            {"spot": 104.0, "pnl": -0.5},
            {"spot": 105.0, "pnl": -1.0}
        ]
        
        # Find breakeven points
        breakeven_points = self.risk_analyzer._find_breakeven_points(pnl_data)
        
        # Should find two breakeven points
        self.assertEqual(len(breakeven_points), 2)
        
        # Check accuracy of breakeven points
        self.assertAlmostEqual(breakeven_points[0], 99.0, delta=0.1)
        self.assertAlmostEqual(breakeven_points[1], 103.0, delta=0.1)
        
    def test_analyze_calendar_risk(self):
        """Test analyzing calendar-specific risk metrics."""
        # Create sample calendar spread data
        calendar_data = {
            "option_type": "call",
            "near_leg": {
                "strike": 100.0,
                "time_to_expiry": 0.0833
            },
            "far_leg": {
                "time_to_expiry": 0.25
            }
        }
        
        # Analyze calendar-specific risk
        metrics = self.risk_analyzer._analyze_calendar_risk(calendar_data)
        
        # Check that metrics have expected structure
        self.assertEqual(metrics["strike_price"], 100.0)
        self.assertEqual(metrics["option_type"], "call")
        self.assertAlmostEqual(metrics["near_expiry_days"], 30.4, delta=0.5)  # ~1 month in days
        self.assertAlmostEqual(metrics["far_expiry_days"], 91.25, delta=0.5)  # ~3 months in days
        self.assertAlmostEqual(metrics["days_between_expirations"], 60.8, delta=0.5)
        
        # Check management guidelines
        self.assertIn("management_guidelines", metrics)
        self.assertIn("exit_criteria", metrics["management_guidelines"])
        self.assertIn("adjustment_strategy", metrics["management_guidelines"])
    
    def test_analyze_double_calendar_risk(self):
        """Test analyzing double calendar-specific risk metrics."""
        # Create sample double calendar data
        double_calendar_data = {
            "call_calendar": {
                "near_leg": {
                    "strike": 105.0,
                    "time_to_expiry": 0.0833
                },
                "far_leg": {
                    "time_to_expiry": 0.25
                }
            },
            "put_calendar": {
                "near_leg": {
                    "strike": 95.0
                }
            },
            "weight_ratio": 1.0
        }
        
        # Analyze double calendar-specific risk
        metrics = self.risk_analyzer._analyze_double_calendar_risk(double_calendar_data)
        
        # Check that metrics have expected structure
        self.assertEqual(metrics["call_strike_price"], 105.0)
        self.assertEqual(metrics["put_strike_price"], 95.0)
        self.assertEqual(metrics["strike_width"], 10.0)
        self.assertAlmostEqual(metrics["near_expiry_days"], 30.4, delta=0.5)
        self.assertAlmostEqual(metrics["far_expiry_days"], 91.25, delta=0.5)
        self.assertAlmostEqual(metrics["days_between_expirations"], 60.8, delta=0.5)
        self.assertEqual(metrics["weight_ratio"], 1.0)
        self.assertEqual(metrics["central_price"], 100.0)
        self.assertIn("theoretical_profit_zone_width", metrics)
        
        # Check management guidelines
        self.assertIn("management_guidelines", metrics)
        self.assertIn("exit_criteria", metrics["management_guidelines"])
        self.assertIn("adjustment_strategy", metrics["management_guidelines"])


class TestLifecycleManager(unittest.TestCase):
    """Test the lifecycle manager implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.lifecycle_manager = LifecycleManager()
        
        # Sample risk data
        self.calendar_risk_data = {
            "strategy_type": "calendar_spread",
            "max_profit": 5.0,
            "initial_investment": 10.0,
            "strategy_specific": {
                "strike_price": 100.0,
                "option_type": "call",
                "near_expiry_days": 30,
                "far_expiry_days": 90,
                "days_between_expirations": 60
            }
        }
        
        self.double_calendar_risk_data = {
            "strategy_type": "double_calendar_spread",
            "max_profit": 6.0,
            "initial_investment": 12.0,
            "strategy_specific": {
                "call_strike_price": 105.0,
                "put_strike_price": 95.0,
                "near_expiry_days": 30,
                "far_expiry_days": 90,
                "days_between_expirations": 60
            }
        }
        
        self.generic_risk_data = {
            "max_profit": 4.0,
            "initial_investment": 8.0
        }
    
    def test_generate_calendar_lifecycle(self):
        """Test generating lifecycle rules for calendar spread."""
        rules = self.lifecycle_manager.generate_lifecycle_rules(
            "calendar_spread",
            self.calendar_risk_data
        )
        
        # Check that rules have expected structure
        self.assertIn("entry_criteria", rules)
        self.assertIn("exit_criteria", rules)
        self.assertIn("adjustment_criteria", rules)
        self.assertIn("monitoring_frequency", rules)
        
        # Check exit criteria
        exit_criteria = rules["exit_criteria"]
        self.assertIn("profit_target", exit_criteria)
        self.assertIn("stop_loss", exit_criteria)
        self.assertIn("time_based", exit_criteria)
        
        # Check profit target calculation
        self.assertEqual(exit_criteria["profit_target"]["percentage"], 30)
        self.assertAlmostEqual(exit_criteria["profit_target"]["value"], 1.5, delta=0.01)
        
        # Check stop loss calculation
        self.assertEqual(exit_criteria["stop_loss"]["percentage"], 50)
        self.assertAlmostEqual(exit_criteria["stop_loss"]["value"], -5.0, delta=0.01)
    
    def test_generate_double_calendar_lifecycle(self):
        """Test generating lifecycle rules for double calendar spread."""
        rules = self.lifecycle_manager.generate_lifecycle_rules(
            "double_calendar_spread",
            self.double_calendar_risk_data
        )
        
        # Check that rules have expected structure
        self.assertIn("entry_criteria", rules)
        self.assertIn("exit_criteria", rules)
        self.assertIn("adjustment_criteria", rules)
        self.assertIn("monitoring_frequency", rules)
        
        # Check exit criteria
        exit_criteria = rules["exit_criteria"]
        self.assertIn("profit_target", exit_criteria)
        self.assertIn("stop_loss", exit_criteria)
        self.assertIn("time_based", exit_criteria)
        self.assertIn("underlying_move", exit_criteria)
        
        # Check profit target calculation
        self.assertEqual(exit_criteria["profit_target"]["percentage"], 25)
        self.assertAlmostEqual(exit_criteria["profit_target"]["value"], 1.5, delta=0.01)
        
        # Check stop loss calculation
        self.assertEqual(exit_criteria["stop_loss"]["percentage"], 40)
        self.assertAlmostEqual(exit_criteria["stop_loss"]["value"], -4.8, delta=0.01)
    
    def test_generate_generic_lifecycle(self):
        """Test generating lifecycle rules for generic strategy."""
        rules = self.lifecycle_manager.generate_lifecycle_rules(
            "some_other_strategy",
            self.generic_risk_data
        )
        
        # Check that rules have expected structure
        self.assertIn("entry_criteria", rules)
        self.assertIn("exit_criteria", rules)
        self.assertIn("adjustment_criteria", rules)
        self.assertIn("monitoring_frequency", rules)
        
        # Check exit criteria
        exit_criteria = rules["exit_criteria"]
        self.assertIn("profit_target", exit_criteria)
        self.assertIn("stop_loss", exit_criteria)
        
        # Check profit target calculation
        self.assertEqual(exit_criteria["profit_target"]["percentage"], 30)
        self.assertAlmostEqual(exit_criteria["profit_target"]["value"], 1.2, delta=0.01)
        
        # Check stop loss calculation
        self.assertEqual(exit_criteria["stop_loss"]["percentage"], 50)
        self.assertAlmostEqual(exit_criteria["stop_loss"]["value"], -4.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
