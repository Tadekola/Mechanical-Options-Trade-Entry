"""
Risk analyzer implementation.
"""
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from app.core.pricer.option_pricer import OptionStrategyPricer


class RiskAnalyzer:
    """
    Risk analyzer for option strategies.
    """
    
    def __init__(self, pricer: Optional[OptionStrategyPricer] = None):
        """
        Initialize with an option strategy pricer.
        
        Args:
            pricer: Option strategy pricing model
        """
        self.pricer = pricer if pricer else OptionStrategyPricer()
    
    def analyze_strategy_risk(
        self, 
        strategy_data: Dict[str, Any],
        price_range: Optional[Tuple[float, float, float]] = None
    ) -> Dict[str, Any]:
        """
        Analyze risk metrics for a strategy.
        
        Args:
            strategy_data: Strategy data from pricing method
            price_range: Optional price range tuple (min, max, step)
            
        Returns:
            Dictionary with risk metrics
        """
        # Extract spot price to set default price range if not provided
        if strategy_data["strategy"] == "calendar_spread":
            spot_price = strategy_data.get("spot_price", 100)  # Default if not available
        else:  # double_calendar
            spot_price = strategy_data["call_calendar"].get("spot_price", 100)
            
        # Set default price range if not provided
        if price_range is None:
            # Default to ±20% of spot price with 1% steps
            min_price = spot_price * 0.8
            max_price = spot_price * 1.2
            step = spot_price * 0.01
            price_range = (min_price, max_price, step)
        
        # Calculate P&L profiles for different scenarios
        base_pnl = self.pricer.calculate_profit_loss(
            strategy_data, 
            price_range,
            days_passed=None,
            vol_change=None
        )
        
        # Time decay scenarios - 7 and 14 days
        time_decay_7d = self.pricer.calculate_profit_loss(
            strategy_data, 
            price_range,
            days_passed=7,
            vol_change=None
        )
        
        time_decay_14d = self.pricer.calculate_profit_loss(
            strategy_data, 
            price_range,
            days_passed=14,
            vol_change=None
        )
        
        # Volatility change scenarios
        vol_up = self.pricer.calculate_profit_loss(
            strategy_data, 
            price_range,
            days_passed=None,
            vol_change=0.05  # +5 percentage points
        )
        
        vol_down = self.pricer.calculate_profit_loss(
            strategy_data, 
            price_range,
            days_passed=None,
            vol_change=-0.05  # -5 percentage points
        )
        
        # Combined scenario - time decay and vol change
        combined = self.pricer.calculate_profit_loss(
            strategy_data, 
            price_range,
            days_passed=7,
            vol_change=0.03  # +3 percentage points
        )
        
        # Calculate key risk metrics
        max_profit = max(p["pnl"] for p in base_pnl["pnl_data"])
        max_loss = min(p["pnl"] for p in base_pnl["pnl_data"])
        
        # Risk-reward ratio
        if max_loss < 0:  # Ensure we're not dividing by zero or positive number
            risk_reward_ratio = abs(max_profit / max_loss)
        else:
            risk_reward_ratio = float('inf')  # No downside risk
            
        # Find profit peaks
        profit_spots = [p["spot"] for p in base_pnl["pnl_data"] if p["pnl"] > 0]
        if profit_spots:
            profit_zone_min = min(profit_spots)
            profit_zone_max = max(profit_spots)
        else:
            profit_zone_min = None
            profit_zone_max = None
            
        # Calculate breakeven points
        breakeven_points = self._find_breakeven_points(base_pnl["pnl_data"])
        
        # Get probability of profit using Monte Carlo simulation
        pop_30d = self.pricer.calculate_pop(
            strategy_data,
            price_range,
            days=30,
            simulations=1000
        )
        
        # Calculate risk metrics specific to the strategy type
        if strategy_data["strategy"] == "calendar_spread":
            specific_metrics = self._analyze_calendar_risk(strategy_data)
        else:  # double_calendar
            specific_metrics = self._analyze_double_calendar_risk(strategy_data)
            
        # Prepare risk report
        risk_report = {
            "strategy_type": strategy_data["strategy"],
            "initial_investment": strategy_data["price"],
            "max_profit": max_profit,
            "max_loss": max_loss,
            "risk_reward_ratio": risk_reward_ratio,
            "profit_zone": {
                "min": profit_zone_min,
                "max": profit_zone_max
            },
            "breakeven_points": breakeven_points,
            "probability_of_profit_30d": pop_30d,
            "scenario_analysis": {
                "base": base_pnl,
                "time_decay_7d": time_decay_7d,
                "time_decay_14d": time_decay_14d,
                "vol_increase": vol_up,
                "vol_decrease": vol_down,
                "combined": combined
            },
            "strategy_specific": specific_metrics
        }
        
        return risk_report
    
    def _find_breakeven_points(self, pnl_data: List[Dict[str, float]]) -> List[float]:
        """
        Find approximate breakeven points from P&L data.
        
        Args:
            pnl_data: List of P&L data points
            
        Returns:
            List of breakeven price points
        """
        breakevens = []
        
        # Loop through data points looking for sign changes in P&L
        for i in range(1, len(pnl_data)):
            prev_pnl = pnl_data[i-1]["pnl"]
            curr_pnl = pnl_data[i]["pnl"]
            
            # Check for sign change (crossing zero)
            if (prev_pnl < 0 and curr_pnl >= 0) or (prev_pnl >= 0 and curr_pnl < 0):
                # Simple linear interpolation
                prev_spot = pnl_data[i-1]["spot"]
                curr_spot = pnl_data[i]["spot"]
                
                # Avoid division by zero
                if prev_pnl == curr_pnl:
                    breakeven = (prev_spot + curr_spot) / 2
                else:
                    # Linear interpolation
                    t = -prev_pnl / (curr_pnl - prev_pnl)
                    breakeven = prev_spot + t * (curr_spot - prev_spot)
                
                breakevens.append(breakeven)
                
        return breakevens
    
    def _analyze_calendar_risk(self, strategy_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate risk metrics specific to calendar spreads.
        
        Args:
            strategy_data: Calendar spread data
            
        Returns:
            Dictionary with calendar-specific risk metrics
        """
        # Extract key data
        option_type = strategy_data["option_type"]
        strike = strategy_data["near_leg"].get("strike", 0)
        near_expiry = strategy_data["near_leg"].get("time_to_expiry", 0)
        far_expiry = strategy_data["far_leg"].get("time_to_expiry", 0)
        
        # Calculate days between expirations
        days_between = (far_expiry - near_expiry) * 365
        
        # Calendar risk metrics
        metrics = {
            "strike_price": strike,
            "option_type": option_type,
            "near_expiry_days": near_expiry * 365,
            "far_expiry_days": far_expiry * 365,
            "days_between_expirations": days_between,
            "time_decay_exposure": "high" if days_between < 14 else "moderate",
            "volatility_risk": "decreasing_vol_negative" 
        }
        
        # Management guidelines
        metrics["management_guidelines"] = {
            "exit_criteria": {
                "profit_target": f"{max(25, min(50, days_between * 2))}% of max potential",
                "stop_loss": "50% of initial investment",
                "dte_exit": f"{int(near_expiry * 365 * 0.3)} days before near expiration"
            },
            "adjustment_strategy": "If underlying moves significantly, consider rolling to new strikes"
        }
        
        return metrics
    
    def _analyze_double_calendar_risk(self, strategy_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate risk metrics specific to double calendar spreads.
        
        Args:
            strategy_data: Double calendar spread data
            
        Returns:
            Dictionary with double calendar-specific risk metrics
        """
        # Extract key data from call leg
        call_strike = strategy_data["call_calendar"]["near_leg"].get("strike", 0)
        near_expiry = strategy_data["call_calendar"]["near_leg"].get("time_to_expiry", 0)
        far_expiry = strategy_data["call_calendar"]["far_leg"].get("time_to_expiry", 0)
        
        # Extract key data from put leg
        put_strike = strategy_data["put_calendar"]["near_leg"].get("strike", 0)
        
        # Calculate strike width
        strike_width = abs(call_strike - put_strike)
        
        # Days between expirations
        days_between = (far_expiry - near_expiry) * 365
        
        # Double calendar risk metrics
        metrics = {
            "call_strike_price": call_strike,
            "put_strike_price": put_strike,
            "strike_width": strike_width,
            "near_expiry_days": near_expiry * 365,
            "far_expiry_days": far_expiry * 365,
            "days_between_expirations": days_between,
            "weight_ratio": strategy_data.get("weight_ratio", 1.0),
            "time_decay_exposure": "high" if days_between < 14 else "moderate",
            "volatility_risk": "balanced_with_positive_vega"
        }
        
        # Risk characteristics
        central_price = (call_strike + put_strike) / 2
        metrics["central_price"] = central_price
        
        # Calculate theoretical profit zone width
        profit_zone_width = strike_width + (days_between / 10)  # Rough approximation
        metrics["theoretical_profit_zone_width"] = profit_zone_width
        
        # Management guidelines
        metrics["management_guidelines"] = {
            "exit_criteria": {
                "profit_target": f"{max(20, min(40, days_between * 1.5))}% of max potential",
                "stop_loss": "40% of initial investment",
                "dte_exit": f"{int(near_expiry * 365 * 0.3)} days before near expiration"
            },
            "adjustment_strategy": "If underlying moves toward one strike, consider rolling the other side closer"
        }
        
        return metrics


class LifecycleManager:
    """
    Manage the lifecycle of options strategies.
    """
    
    def generate_lifecycle_rules(
        self, 
        strategy_type: str,
        risk_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate lifecycle management rules for a strategy.
        
        Args:
            strategy_type: Type of strategy
            risk_data: Risk analysis data
            
        Returns:
            Dictionary with lifecycle rules
        """
        if strategy_type == "calendar_spread":
            return self._generate_calendar_lifecycle(risk_data)
        elif strategy_type == "double_calendar_spread":
            return self._generate_double_calendar_lifecycle(risk_data)
        else:
            return self._generate_generic_lifecycle(risk_data)
    
    def _generate_calendar_lifecycle(self, risk_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate lifecycle rules for calendar spread.
        
        Args:
            risk_data: Risk analysis data
            
        Returns:
            Dictionary with lifecycle rules
        """
        # Extract key metrics
        max_profit = risk_data.get("max_profit", 0)
        initial_investment = risk_data.get("initial_investment", 0)
        near_expiry_days = risk_data.get("strategy_specific", {}).get("near_expiry_days", 30)
        
        # Set profit target as percentage of max profit
        profit_target_pct = min(50, max(30, int(near_expiry_days / 2)))
        profit_target = max_profit * (profit_target_pct / 100)
        
        # Set stop loss as percentage of initial investment
        stop_loss_pct = 50
        stop_loss = -initial_investment * (stop_loss_pct / 100)
        
        # Days to exit before near-term expiration
        dte_exit = max(1, int(near_expiry_days * 0.3))
        
        # Generate rules
        rules = {
            "entry_criteria": {
                "ideal_conditions": [
                    "IV percentile below 30% for contracting volatility expectation",
                    "Underlying price within 3% of strike",
                    "No major events before near-term expiration",
                    "At least 30 days to near-term expiration"
                ]
            },
            "exit_criteria": {
                "profit_target": {
                    "value": profit_target,
                    "percentage": profit_target_pct
                },
                "stop_loss": {
                    "value": stop_loss,
                    "percentage": stop_loss_pct
                },
                "time_based": f"Exit {dte_exit} days before near-term expiration",
                "underlying_move": "Exit if underlying moves more than 10% from entry price"
            },
            "adjustment_criteria": {
                "adverse_move": "If underlying moves >5% from strike, consider rolling to new strike",
                "volatility_change": "If IV increases significantly, consider taking partial profit",
                "near_expiration": f"When {dte_exit * 2} days from near-term expiration, evaluate rolling the near-term option"
            },
            "monitoring_frequency": "Daily, with heightened monitoring in final week before near-term expiration"
        }
        
        return rules
    
    def _generate_double_calendar_lifecycle(self, risk_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate lifecycle rules for double calendar spread.
        
        Args:
            risk_data: Risk analysis data
            
        Returns:
            Dictionary with lifecycle rules
        """
        # Extract key metrics
        max_profit = risk_data.get("max_profit", 0)
        initial_investment = risk_data.get("initial_investment", 0)
        near_expiry_days = risk_data.get("strategy_specific", {}).get("near_expiry_days", 30)
        call_strike = risk_data.get("strategy_specific", {}).get("call_strike_price", 0)
        put_strike = risk_data.get("strategy_specific", {}).get("put_strike_price", 0)
        
        # Set profit target as percentage of max profit
        profit_target_pct = min(40, max(25, int(near_expiry_days / 3)))
        profit_target = max_profit * (profit_target_pct / 100)
        
        # Set stop loss as percentage of initial investment
        stop_loss_pct = 40
        stop_loss = -initial_investment * (stop_loss_pct / 100)
        
        # Days to exit before near-term expiration
        dte_exit = max(1, int(near_expiry_days * 0.3))
        
        # Central price
        central_price = (call_strike + put_strike) / 2
        
        # Generate rules
        rules = {
            "entry_criteria": {
                "ideal_conditions": [
                    "IV percentile below 35% for contracting volatility expectation",
                    "Underlying price between put and call strikes or near midpoint",
                    "No major events before near-term expiration",
                    "At least 30 days to near-term expiration",
                    "Strike width 5-10% of underlying price"
                ]
            },
            "exit_criteria": {
                "profit_target": {
                    "value": profit_target,
                    "percentage": profit_target_pct
                },
                "stop_loss": {
                    "value": stop_loss,
                    "percentage": stop_loss_pct
                },
                "time_based": f"Exit {dte_exit} days before near-term expiration",
                "underlying_move": f"Evaluate position if underlying moves outside range {put_strike} to {call_strike}"
            },
            "adjustment_criteria": {
                "adverse_move": "If underlying moves toward one strike, consider rolling the other side closer",
                "volatility_change": "If IV increases significantly, consider taking partial profit",
                "near_expiration": f"When {dte_exit * 2} days from near-term expiration, evaluate rolling the near-term options"
            },
            "monitoring_frequency": "Daily, with heightened monitoring when price approaches either strike"
        }
        
        return rules
    
    def _generate_generic_lifecycle(self, risk_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate generic lifecycle rules for any strategy.
        
        Args:
            risk_data: Risk analysis data
            
        Returns:
            Dictionary with lifecycle rules
        """
        # Extract key metrics
        max_profit = risk_data.get("max_profit", 0)
        initial_investment = risk_data.get("initial_investment", 0)
        
        # Set profit target as percentage of max profit
        profit_target_pct = 30
        profit_target = max_profit * (profit_target_pct / 100)
        
        # Set stop loss as percentage of initial investment
        stop_loss_pct = 50
        stop_loss = -initial_investment * (stop_loss_pct / 100)
        
        # Generate rules
        rules = {
            "entry_criteria": {
                "ideal_conditions": [
                    "Favorable risk-reward ratio (>1.5)",
                    "Underlying price in stable trend",
                    "Implied volatility favorable for strategy",
                    "No major events during strategy timeframe"
                ]
            },
            "exit_criteria": {
                "profit_target": {
                    "value": profit_target,
                    "percentage": profit_target_pct
                },
                "stop_loss": {
                    "value": stop_loss,
                    "percentage": stop_loss_pct
                },
                "time_based": "Exit within final 20% of strategy duration",
                "underlying_move": "Exit if underlying moves more than 10% from entry price"
            },
            "adjustment_criteria": {
                "adverse_move": "If position loses 25% of initial value, consider adjustment",
                "volatility_change": "Monitor for significant changes in implied volatility",
                "approaching_expiration": "Evaluate position when reaching 50% of strategy duration"
            },
            "monitoring_frequency": "Daily, with heightened monitoring in final third of strategy duration"
        }
        
        return rules
