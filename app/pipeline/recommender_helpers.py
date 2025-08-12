"""
Helper methods for the options recommender pipeline.
"""
from datetime import date, datetime, timedelta
from typing import Dict, List, Union, Optional, Any, Tuple

import numpy as np
import pandas as pd


def build_calendar_spread(
    ticker: str,
    strike: float,
    near_expiry: date,
    far_expiry: date,
    option_type: str,
    near_price: Optional[float] = None,
    far_price: Optional[float] = None,
    iv_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Build a calendar spread strategy definition.
    
    Args:
        ticker: Stock symbol
        strike: Strike price for both legs
        near_expiry: Expiry date for near-term leg
        far_expiry: Expiry date for far-term leg
        option_type: 'call' or 'put'
        near_price: Option price for near leg (if known)
        far_price: Option price for far leg (if known)
        iv_data: Implied volatility data (if available)
        
    Returns:
        Dictionary with calendar spread definition
    """
    # Build the leg definitions
    legs = [
        {
            "option_type": option_type,
            "strike": strike,
            "expiry": near_expiry.isoformat(),
            "action": "sell",
            "price": near_price
        },
        {
            "option_type": option_type,
            "strike": strike,
            "expiry": far_expiry.isoformat(),
            "action": "buy",
            "price": far_price
        }
    ]
    
    # Create the strategy object
    strategy = {
        "strategy_type": "calendar_spread",
        "ticker": ticker,
        "strike": strike,
        "option_type": option_type,
        "legs": legs,
        "days_between_expiries": (far_expiry - near_expiry).days
    }
    
    # Add IV data if provided
    if iv_data:
        strategy["near_iv"] = iv_data.get("near_iv")
        strategy["far_iv"] = iv_data.get("far_iv")
        strategy["iv_diff"] = iv_data.get("iv_diff")
    
    return strategy


def build_double_calendar_spread(
    ticker: str,
    lower_strike: float,
    center_strike: float,
    upper_strike: float,
    near_expiry: date,
    far_expiry: date,
    near_prices: Optional[Dict[str, float]] = None,
    far_prices: Optional[Dict[str, float]] = None,
    iv_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Build a double calendar spread strategy definition.
    
    Args:
        ticker: Stock symbol
        lower_strike: Lower strike price
        center_strike: Center (ATM) strike price for reference
        upper_strike: Upper strike price
        near_expiry: Expiry date for near-term legs
        far_expiry: Expiry date for far-term legs
        near_prices: Option prices for near legs (if known)
        far_prices: Option prices for far legs (if known)
        iv_data: Implied volatility data (if available)
        
    Returns:
        Dictionary with double calendar spread definition
    """
    # Set defaults for prices
    if near_prices is None:
        near_prices = {"put": None, "call": None}
    if far_prices is None:
        far_prices = {"put": None, "call": None}
    
    # Build the leg definitions
    legs = [
        {
            "option_type": "put",
            "strike": lower_strike,
            "expiry": near_expiry.isoformat(),
            "action": "sell",
            "price": near_prices["put"]
        },
        {
            "option_type": "put",
            "strike": lower_strike,
            "expiry": far_expiry.isoformat(),
            "action": "buy",
            "price": far_prices["put"]
        },
        {
            "option_type": "call",
            "strike": upper_strike,
            "expiry": near_expiry.isoformat(),
            "action": "sell",
            "price": near_prices["call"]
        },
        {
            "option_type": "call",
            "strike": upper_strike,
            "expiry": far_expiry.isoformat(),
            "action": "buy",
            "price": far_prices["call"]
        }
    ]
    
    # Create the strategy object
    strategy = {
        "strategy_type": "double_calendar_spread",
        "ticker": ticker,
        "put_strike": lower_strike,
        "call_strike": upper_strike,
        "center_strike": center_strike,
        "legs": legs,
        "days_between_expiries": (far_expiry - near_expiry).days,
        "strike_width_pct": round(100 * (upper_strike - lower_strike) / center_strike, 2)
    }
    
    # Add IV data if provided
    if iv_data:
        strategy["near_iv"] = iv_data.get("near_iv")
        strategy["far_iv"] = iv_data.get("far_iv")
        strategy["iv_diff"] = iv_data.get("iv_diff")
    
    return strategy


def score_strategy(
    strategy: Dict[str, Any],
    signals: Dict[str, Any],
    vol_analysis: Dict[str, Any],
    risk_metrics: Dict[str, Any]
) -> float:
    """
    Score a strategy based on various factors.
    
    Args:
        strategy: Strategy definition
        signals: Market signals data
        vol_analysis: Volatility analysis data
        risk_metrics: Risk metrics for the strategy
        
    Returns:
        Composite score for the strategy (0-100)
    """
    score = 0.0
    weights = {
        "vol_regime_alignment": 25,
        "term_structure_alignment": 20,
        "signal_alignment": 15,
        "pop": 20,
        "rr_ratio": 20
    }
    
    # Score based on volatility regime alignment
    if strategy["strategy_type"] in ["calendar_spread", "double_calendar_spread"]:
        # Calendar spreads perform well in low/decreasing volatility
        if vol_analysis["current_regime"] == "low" or vol_analysis["iv_trend"] == "decreasing":
            score += weights["vol_regime_alignment"]
        elif vol_analysis["current_regime"] == "normal":
            score += 0.5 * weights["vol_regime_alignment"]
    
    # Score based on term structure (contango is good for calendar spreads)
    if "iv_diff" in strategy and strategy["iv_diff"] > 0:
        # Higher IV difference between far and near legs is better for calendar spreads
        # Normalize iv_diff to a 0-1 scale (typical range 0-0.05 or 0-5%)
        normalized_diff = min(1.0, strategy["iv_diff"] / 0.05)
        score += normalized_diff * weights["term_structure_alignment"]
    
    # Score based on probability of profit
    if "probability_of_profit" in risk_metrics:
        # Scale PoP to a score (e.g., 0.6 PoP -> 12 points if weight is 20)
        pop_score = risk_metrics["probability_of_profit"] * weights["pop"]
        score += pop_score
    
    # Score based on risk-reward ratio
    if "risk_reward_ratio" in risk_metrics:
        # Higher RR ratio is better, cap at 2.0 for scoring
        rr_ratio = min(2.0, risk_metrics["risk_reward_ratio"]) / 2.0
        score += rr_ratio * weights["rr_ratio"]
    
    # Score based on signal alignment
    # For now, neutral signals are best for calendar spreads
    # Adjust this logic for different strategy types
    if abs(signals["directional_bias"]) < 0.3:  # Near neutral
        score += weights["signal_alignment"]
    elif abs(signals["directional_bias"]) < 0.6:  # Moderate bias
        score += 0.5 * weights["signal_alignment"]
    
    return score


def filter_strategies(
    strategies: List[Dict[str, Any]],
    max_risk: Optional[float] = None,
    min_pop: Optional[float] = None,
    min_rr_ratio: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Filter strategies based on risk parameters.
    
    Args:
        strategies: List of strategy definitions with risk metrics
        max_risk: Maximum risk allowed (in dollars)
        min_pop: Minimum probability of profit required
        min_rr_ratio: Minimum reward/risk ratio required
        
    Returns:
        Filtered list of strategies
    """
    filtered = strategies.copy()
    
    # Apply max risk filter
    if max_risk is not None:
        filtered = [
            s for s in filtered 
            if "risk_analysis" in s and abs(s["risk_analysis"]["max_loss"]) <= max_risk
        ]
    
    # Apply min probability of profit filter
    if min_pop is not None:
        filtered = [
            s for s in filtered 
            if "risk_analysis" in s and s["risk_analysis"]["probability_of_profit"] >= min_pop
        ]
    
    # Apply min reward/risk ratio filter
    if min_rr_ratio is not None:
        filtered = [
            s for s in filtered 
            if "risk_analysis" in s and s["risk_analysis"]["risk_reward_ratio"] >= min_rr_ratio
        ]
    
    return filtered
