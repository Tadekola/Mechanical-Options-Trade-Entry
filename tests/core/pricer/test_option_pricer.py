"""
Unit tests for the option pricer module.
"""
import math
import unittest
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from app.core.pricer.option_pricer import BlackScholesOptionPricer, OptionStrategyPricer


class TestBlackScholesOptionPricer(unittest.TestCase):
    """Test the Black-Scholes option pricer implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.pricer = BlackScholesOptionPricer()
        
        # Common test parameters
        self.spot_price = 100.0
        self.strike_price = 100.0
        self.time_to_expiry = 0.25  # 3 months
        self.risk_free_rate = 0.05  # 5%
        self.volatility = 0.2  # 20%
        
    def test_call_option_pricing(self):
        """Test call option pricing."""
        result = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        # Expected value using Black-Scholes formula
        # Using a known reference value for these parameters
        expected_price = 6.04
        
        # Check that price is within 1% of expected
        self.assertAlmostEqual(result["price"], expected_price, delta=expected_price * 0.01)
        
        # Check that Greeks have expected values
        self.assertGreater(result["delta"], 0.5)  # ATM call delta > 0.5
        self.assertGreater(result["gamma"], 0)
        self.assertLess(result["theta"], 0)  # Theta is negative for long options
        self.assertGreater(result["vega"], 0)
        self.assertGreater(result["rho"], 0)
        
    def test_put_option_pricing(self):
        """Test put option pricing."""
        result = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "put"
        )
        
        # Expected value using Black-Scholes formula
        # Using a known reference value for these parameters
        expected_price = 3.77
        
        # Check that price is within 1% of expected
        self.assertAlmostEqual(result["price"], expected_price, delta=expected_price * 0.01)
        
        # Check that Greeks have expected values
        self.assertLess(result["delta"], 0)  # Put delta is negative
        self.assertGreater(result["gamma"], 0)
        self.assertLess(result["theta"], 0)  # Theta is negative for long options
        self.assertGreater(result["vega"], 0)
        self.assertLess(result["rho"], 0)  # Rho is negative for puts
    
    def test_otm_call_option(self):
        """Test out-of-the-money call option."""
        strike = 110.0  # OTM strike (10% above spot)
        
        result = self.pricer.price_option(
            self.spot_price,
            strike,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        # Check that OTM call is cheaper than ATM call
        atm_result = self.pricer.price_option(
            self.spot_price,
            self.spot_price,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        self.assertLess(result["price"], atm_result["price"])
        self.assertLess(result["delta"], atm_result["delta"])
        
    def test_itm_put_option(self):
        """Test in-the-money put option."""
        strike = 110.0  # ITM strike for put (10% above spot)
        
        result = self.pricer.price_option(
            self.spot_price,
            strike,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "put"
        )
        
        # Check intrinsic value
        intrinsic = max(0, strike - self.spot_price)
        self.assertGreater(result["price"], intrinsic)
        
        # Check that ITM put is more expensive than ATM put
        atm_result = self.pricer.price_option(
            self.spot_price,
            self.spot_price,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "put"
        )
        
        self.assertGreater(result["price"], atm_result["price"])
        self.assertLess(result["delta"], atm_result["delta"])  # More negative delta
    
    def test_expired_option(self):
        """Test pricing of expired options."""
        # Call option
        call_result = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            0,  # Expired
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        # Should be intrinsic value
        expected_call = max(0, self.spot_price - self.strike_price)
        self.assertEqual(call_result["price"], expected_call)
        
        # Greeks should be zero
        self.assertEqual(call_result["delta"], 0)
        self.assertEqual(call_result["gamma"], 0)
        self.assertEqual(call_result["theta"], 0)
        self.assertEqual(call_result["vega"], 0)
        
        # Put option
        put_result = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            0,  # Expired
            self.risk_free_rate,
            self.volatility,
            "put"
        )
        
        # Should be intrinsic value
        expected_put = max(0, self.strike_price - self.spot_price)
        self.assertEqual(put_result["price"], expected_put)
    
    def test_time_decay(self):
        """Test that time decay works correctly."""
        # Price option with different time to expiries
        result_3m = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            0.25,  # 3 months
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        result_2m = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            0.167,  # ~2 months
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        result_1m = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            0.0833,  # ~1 month
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        # Check that time decay reduces option value
        self.assertGreater(result_3m["price"], result_2m["price"])
        self.assertGreater(result_2m["price"], result_1m["price"])
    
    def test_volatility_effect(self):
        """Test that higher volatility increases option price."""
        # Price option with different volatilities
        result_low_vol = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            0.15,  # 15% vol
            "call"
        )
        
        result_med_vol = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            0.20,  # 20% vol
            "call"
        )
        
        result_high_vol = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            0.25,  # 25% vol
            "call"
        )
        
        # Check that higher volatility increases option price
        self.assertLess(result_low_vol["price"], result_med_vol["price"])
        self.assertLess(result_med_vol["price"], result_high_vol["price"])
    
    def test_implied_volatility_calculation(self):
        """Test implied volatility calculation."""
        # Generate a known option price
        known_vol = 0.25  # 25% volatility
        option_data = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            known_vol,
            "call"
        )
        
        option_price = option_data["price"]
        
        # Calculate implied volatility
        calculated_iv = self.pricer.calculate_implied_volatility(
            option_price,
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            "call"
        )
        
        # Should recover our original volatility within a small margin
        self.assertAlmostEqual(calculated_iv, known_vol, delta=0.001)
        
        # Test with put option
        put_data = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            known_vol,
            "put"
        )
        
        put_price = put_data["price"]
        
        put_iv = self.pricer.calculate_implied_volatility(
            put_price,
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            "put"
        )
        
        # Should recover our original volatility within a small margin
        self.assertAlmostEqual(put_iv, known_vol, delta=0.001)
        
    def test_put_call_parity(self):
        """Test that put-call parity holds."""
        # Price call and put with same parameters
        call_result = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "call"
        )
        
        put_result = self.pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility,
            "put"
        )
        
        # Put-call parity: C - P = S - K*e^(-rt)
        parity_lhs = call_result["price"] - put_result["price"]
        parity_rhs = self.spot_price - self.strike_price * math.exp(-self.risk_free_rate * self.time_to_expiry)
        
        # Check that parity holds within a small margin
        self.assertAlmostEqual(parity_lhs, parity_rhs, delta=0.01)


class TestOptionStrategyPricer(unittest.TestCase):
    """Test the option strategy pricer implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.bs_pricer = BlackScholesOptionPricer()
        self.pricer = OptionStrategyPricer(self.bs_pricer)
        
        # Common test parameters
        self.spot_price = 100.0
        self.strike_price = 100.0
        self.near_expiry = 0.0833  # 1 month
        self.far_expiry = 0.25  # 3 months
        self.near_vol = 0.18  # 18%
        self.far_vol = 0.20  # 20%
        self.risk_free_rate = 0.05  # 5%
        
    def test_calendar_spread_call(self):
        """Test call calendar spread pricing."""
        result = self.pricer.price_calendar_spread(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "call"
        )
        
        # Check that result has expected keys
        expected_keys = ["strategy", "option_type", "price", "delta", "gamma", 
                         "theta", "vega", "rho", "near_leg", "far_leg"]
        
        for key in expected_keys:
            self.assertIn(key, result)
        
        # Check that individual legs are priced correctly
        near_call = self.bs_pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.risk_free_rate,
            self.near_vol,
            "call"
        )
        
        far_call = self.bs_pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.far_expiry,
            self.risk_free_rate,
            self.far_vol,
            "call"
        )
        
        # Calendar spread price = far_call - near_call
        expected_price = far_call["price"] - near_call["price"]
        self.assertAlmostEqual(result["price"], expected_price, delta=0.01)
        
        # Check that delta is calculated correctly
        expected_delta = far_call["delta"] - near_call["delta"]
        self.assertAlmostEqual(result["delta"], expected_delta, delta=0.01)
        
        # Calendar spreads should have positive theta when far_expiry > near_expiry
        self.assertGreater(result["theta"], 0)
    
    def test_calendar_spread_put(self):
        """Test put calendar spread pricing."""
        result = self.pricer.price_calendar_spread(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "put"
        )
        
        # Check that result has expected keys
        expected_keys = ["strategy", "option_type", "price", "delta", "gamma", 
                         "theta", "vega", "rho", "near_leg", "far_leg"]
        
        for key in expected_keys:
            self.assertIn(key, result)
        
        # Check that individual legs are priced correctly
        near_put = self.bs_pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.risk_free_rate,
            self.near_vol,
            "put"
        )
        
        far_put = self.bs_pricer.price_option(
            self.spot_price,
            self.strike_price,
            self.far_expiry,
            self.risk_free_rate,
            self.far_vol,
            "put"
        )
        
        # Calendar spread price = far_put - near_put
        expected_price = far_put["price"] - near_put["price"]
        self.assertAlmostEqual(result["price"], expected_price, delta=0.01)
        
        # Check that delta is calculated correctly
        expected_delta = far_put["delta"] - near_put["delta"]
        self.assertAlmostEqual(result["delta"], expected_delta, delta=0.01)
        
        # Calendar spreads should have positive theta when far_expiry > near_expiry
        self.assertGreater(result["theta"], 0)
    
    def test_double_calendar_spread(self):
        """Test double calendar spread pricing."""
        call_strike = 105.0  # Slightly OTM call
        put_strike = 95.0  # Slightly OTM put
        
        result = self.pricer.price_double_calendar_spread(
            self.spot_price,
            call_strike,
            put_strike,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            1.0  # Equal weight
        )
        
        # Check that result has expected keys
        expected_keys = ["strategy", "price", "delta", "gamma", "theta", "vega", 
                         "rho", "call_calendar", "put_calendar", "weight_ratio"]
        
        for key in expected_keys:
            self.assertIn(key, result)
        
        # Check individual legs
        call_calendar = self.pricer.price_calendar_spread(
            self.spot_price,
            call_strike,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "call"
        )
        
        put_calendar = self.pricer.price_calendar_spread(
            self.spot_price,
            put_strike,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "put"
        )
        
        # Double calendar price = call_calendar + put_calendar
        expected_price = call_calendar["price"] + put_calendar["price"]
        self.assertAlmostEqual(result["price"], expected_price, delta=0.01)
        
        # Double calendar delta = call_calendar_delta + put_calendar_delta
        expected_delta = call_calendar["delta"] + put_calendar["delta"]
        self.assertAlmostEqual(result["delta"], expected_delta, delta=0.01)
    
    def test_profit_loss_calculation(self):
        """Test P&L calculation for a calendar spread."""
        # Create a calendar spread
        calendar_spread = self.pricer.price_calendar_spread(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "call"
        )
        
        # Calculate P&L across a price range
        price_range = (90.0, 110.0, 1.0)  # Min, max, step
        days_passed = 7
        
        pnl_result = self.pricer.calculate_profit_loss(
            calendar_spread,
            price_range,
            days_passed,
            None  # No vol change
        )
        
        # Check that result has expected structure
        self.assertEqual(pnl_result["strategy"], "calendar_spread")
        self.assertEqual(pnl_result["initial_price"], calendar_spread["price"])
        self.assertIn("pnl_data", pnl_result)
        
        # Check that P&L data has expected length
        expected_points = int((price_range[1] - price_range[0]) / price_range[2]) + 1
        self.assertEqual(len(pnl_result["pnl_data"]), expected_points)
        
        # Check that P&L data has expected structure
        for point in pnl_result["pnl_data"]:
            self.assertIn("spot", point)
            self.assertIn("pnl", point)
    
    def test_pop_calculation(self):
        """Test probability of profit calculation."""
        # Create a calendar spread
        calendar_spread = self.pricer.price_calendar_spread(
            self.spot_price,
            self.strike_price,
            self.near_expiry,
            self.far_expiry,
            self.near_vol,
            self.far_vol,
            self.risk_free_rate,
            "call"
        )
        
        # Calculate PoP
        price_range = (90.0, 110.0, 1.0)  # Min, max, step
        days = 14
        simulations = 100  # Use small number for test speed
        
        pop = self.pricer.calculate_pop(
            calendar_spread,
            price_range,
            days,
            simulations,
            0.0  # Profit threshold
        )
        
        # Check that PoP is a reasonable percentage
        self.assertGreaterEqual(pop, 0)
        self.assertLessEqual(pop, 100)
        
        # With a negative profit threshold, PoP should be higher
        pop_easy = self.pricer.calculate_pop(
            calendar_spread,
            price_range,
            days,
            simulations,
            -1.0  # Negative profit threshold
        )
        
        self.assertGreaterEqual(pop_easy, pop)
        
        # With a very high profit threshold, PoP should be lower
        pop_hard = self.pricer.calculate_pop(
            calendar_spread,
            price_range,
            days,
            simulations,
            5.0  # High profit threshold
        )
        
        self.assertLessEqual(pop_hard, pop)


if __name__ == "__main__":
    unittest.main()
