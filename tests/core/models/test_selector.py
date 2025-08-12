"""
Tests for the model selector module.
"""
import unittest
from unittest import mock

from app.core.models.selector import ModelSelector


class TestModelSelector(unittest.TestCase):
    """Test cases for the ModelSelector class."""

    def setUp(self):
        """Set up test fixtures."""
        self.selector = ModelSelector()

    def test_init(self):
        """Test initialization of the model selector."""
        self.assertIsInstance(self.selector, ModelSelector)
        self.assertIsInstance(self.selector.volatility_regime_models, dict)
        self.assertIsInstance(self.selector.iv_trend_models, dict)
        self.assertIsInstance(self.selector.iv_rank_models, dict)
        self.assertIsInstance(self.selector.directional_bias_models, dict)
        self.assertIsInstance(self.selector.double_calendar_conditions, dict)

    def test_classify_iv_rank(self):
        """Test IV rank classification."""
        self.assertEqual(self.selector._classify_iv_rank(10), "low")
        self.assertEqual(self.selector._classify_iv_rank(50), "medium")
        self.assertEqual(self.selector._classify_iv_rank(80), "high")
        self.assertEqual(self.selector._classify_iv_rank(0), "low")
        self.assertEqual(self.selector._classify_iv_rank(30), "medium")
        self.assertEqual(self.selector._classify_iv_rank(70), "high")

    def test_classify_directional_bias(self):
        """Test directional bias classification."""
        self.assertEqual(self.selector._classify_directional_bias(0.6), "bullish")
        self.assertEqual(self.selector._classify_directional_bias(-0.6), "bearish")
        self.assertEqual(self.selector._classify_directional_bias(0.3), "moderate_bullish")
        self.assertEqual(self.selector._classify_directional_bias(-0.3), "moderate_bearish")
        self.assertEqual(self.selector._classify_directional_bias(0.0), "neutral")
        self.assertEqual(self.selector._classify_directional_bias(0.1), "neutral")
        self.assertEqual(self.selector._classify_directional_bias(-0.1), "neutral")

    def test_score_double_calendar_fit(self):
        """Test scoring of double calendar fit."""
        # Test optimal conditions (score should be 10)
        score = self.selector._score_double_calendar_fit(
            vol_regime="low",
            iv_trend="decreasing",
            iv_rank="low",
            term_structure="contango",
            directional_bias="neutral"
        )
        self.assertEqual(score, 10)

        # Test mixed conditions (some optimal, some acceptable)
        score = self.selector._score_double_calendar_fit(
            vol_regime="high",  # acceptable
            iv_trend="decreasing",  # optimal
            iv_rank="low",  # optimal
            term_structure="contango",  # optimal
            directional_bias="moderate_bullish"  # acceptable
        )
        self.assertEqual(score, 7)  # 3 optimal (2 points each) + 2 acceptable (1 point each)

        # Test poor conditions (none optimal, some acceptable)
        score = self.selector._score_double_calendar_fit(
            vol_regime="high",  # acceptable
            iv_trend="increasing",  # acceptable
            iv_rank="high",  # acceptable
            term_structure="backwardation",  # acceptable
            directional_bias="bullish"  # not in any list
        )
        self.assertEqual(score, 4)  # 4 acceptable (1 point each)

        # Test worst conditions (none optimal, none acceptable)
        score = self.selector._score_double_calendar_fit(
            vol_regime="unknown",
            iv_trend="unknown",
            iv_rank="unknown",
            term_structure="unknown",
            directional_bias="unknown"
        )
        self.assertEqual(score, 0)

    def test_select_models(self):
        """Test model selection based on market conditions."""
        # Test case for low volatility, decreasing IV trend, neutral bias
        # Should strongly favor calendar and double calendar spreads
        vol_analysis = {
            "current_regime": "low",
            "iv_trend": "decreasing",
            "iv_rank": 20
        }
        term_structure = {
            "is_contango": True,
            "is_backwardation": False
        }
        signals = {
            "directional_bias": 0.1
        }

        models = self.selector.select_models(vol_analysis, term_structure, signals, max_models=3)
        self.assertIn("double_calendar_spread", models)
        self.assertIn("calendar_spread", models)
        
        # Double calendar should be first choice in these conditions
        self.assertEqual(models[0], "double_calendar_spread")

        # Test case for high volatility, increasing IV trend, bullish bias
        # Should favor straddles, strangles, and bullish strategies
        vol_analysis = {
            "current_regime": "high",
            "iv_trend": "increasing",
            "iv_rank": 85
        }
        term_structure = {
            "is_contango": False,
            "is_backwardation": True
        }
        signals = {
            "directional_bias": 0.8
        }

        models = self.selector.select_models(vol_analysis, term_structure, signals, max_models=3)
        self.assertIn("straddle", models)
        self.assertIn("strangle", models)
        
        # Test with missing data (should use defaults)
        vol_analysis = {}
        term_structure = {}
        signals = {}
        
        models = self.selector.select_models(vol_analysis, term_structure, signals, max_models=3)
        self.assertGreaterEqual(len(models), 1)  # Should return at least one model
        
        # Test max_models parameter
        models = self.selector.select_models(vol_analysis, term_structure, signals, max_models=1)
        self.assertEqual(len(models), 1)


if __name__ == "__main__":
    unittest.main()
