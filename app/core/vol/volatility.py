"""
Volatility analysis implementation.
"""
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from app.core.options.options_data import IVSurface, OptionsChain


class VolatilityAnalyzer:
    """
    Analyzer for implied volatility metrics and patterns.
    """
    
    def __init__(self):
        """Initialize the volatility analyzer."""
        pass
    
    def calculate_iv_rank(
        self, 
        current_iv: float, 
        iv_history: List[float], 
        lookback_days: int = 252
    ) -> float:
        """
        Calculate IV rank (percentile of current IV within historical range).
        
        Args:
            current_iv: Current implied volatility value
            iv_history: Historical IV values (most recent last)
            lookback_days: Number of days to include in calculation
            
        Returns:
            IV rank as percentage (0-100)
        """
        if not iv_history or len(iv_history) < 2:
            return 50.0  # Default to middle value if insufficient data
        
        # Use only the lookback period
        history = iv_history[-min(lookback_days, len(iv_history)):]
        
        min_iv = min(history)
        max_iv = max(history)
        
        # Avoid division by zero
        if min_iv == max_iv:
            return 50.0
            
        iv_rank = (current_iv - min_iv) / (max_iv - min_iv) * 100
        
        # Cap between 0-100
        return max(0, min(100, iv_rank))
    
    def calculate_iv_percentile(
        self, 
        current_iv: float, 
        iv_history: List[float], 
        lookback_days: int = 252
    ) -> float:
        """
        Calculate IV percentile (percentage of days IV was below current level).
        
        Args:
            current_iv: Current implied volatility value
            iv_history: Historical IV values (most recent last)
            lookback_days: Number of days to include in calculation
            
        Returns:
            IV percentile as percentage (0-100)
        """
        if not iv_history:
            return 50.0  # Default to middle value if no data
            
        # Use only the lookback period
        history = iv_history[-min(lookback_days, len(iv_history)):]
        
        # Count days below current IV
        days_below = sum(1 for iv in history if iv < current_iv)
        
        # Calculate percentile
        percentile = (days_below / len(history)) * 100
        
        return percentile
    
    def calculate_term_structure(
        self, 
        surface: IVSurface,
        moneyness: float = 0.0
    ) -> Dict[str, Any]:
        """
        Calculate IV term structure across expirations at specified moneyness.
        
        Args:
            surface: Volatility surface object
            moneyness: Strike/Spot - 1 (0 = ATM)
            
        Returns:
            Dictionary with term structure data
        """
        # Group points by expiration
        expirations = {}
        
        # Find all available expirations
        for point in surface.surface:
            exp = point.get("expiration")
            if exp and exp not in expirations:
                expirations[exp] = []
                
        # Find closest IV for each expiration at the target moneyness
        term_structure = []
        
        for exp, _ in sorted(expirations.items()):
            # Find all points at this expiration
            exp_points = [p for p in surface.surface if p.get("expiration") == exp]
            
            if exp_points:
                # Find point closest to target moneyness
                closest_point = min(exp_points, key=lambda p: abs(p.get("moneyness", 0) - moneyness))
                
                # Extract DTE
                dte = closest_point.get("dte", 0)
                
                # Add to term structure
                term_structure.append({
                    "expiration": exp,
                    "dte": dte,
                    "iv": closest_point.get("iv", 0)
                })
        
        # Sort by DTE
        term_structure.sort(key=lambda x: x["dte"])
        
        # Calculate term structure metrics
        if len(term_structure) >= 2:
            # Front-month IV
            front_month = term_structure[0]["iv"]
            
            # Back-month IV
            back_month = term_structure[1]["iv"]
            
            # Term structure slope (30-day normalized)
            dte_diff = term_structure[1]["dte"] - term_structure[0]["dte"]
            if dte_diff > 0:
                slope = ((back_month - front_month) / front_month) / (dte_diff / 30)
            else:
                slope = 0
                
            # Get max IV and its position
            max_iv_point = max(term_structure, key=lambda x: x["iv"])
            max_iv = max_iv_point["iv"]
            max_iv_dte = max_iv_point["dte"]
            
            # Determine curve shape
            if len(term_structure) >= 3:
                # Check if curve is monotonically increasing, decreasing, or humped
                ivs = [point["iv"] for point in term_structure]
                
                is_increasing = all(ivs[i] <= ivs[i+1] for i in range(len(ivs)-1))
                is_decreasing = all(ivs[i] >= ivs[i+1] for i in range(len(ivs)-1))
                
                if is_increasing:
                    shape = "contango"
                elif is_decreasing:
                    shape = "backwardation"
                else:
                    # Check if humped
                    max_idx = ivs.index(max(ivs))
                    
                    if 0 < max_idx < len(ivs) - 1:
                        shape = "humped"
                    else:
                        shape = "mixed"
            else:
                # With only 2 points, it's either contango or backwardation
                shape = "contango" if back_month > front_month else "backwardation"
        else:
            # Not enough data for term structure
            front_month = None
            back_month = None
            slope = None
            max_iv = None
            max_iv_dte = None
            shape = "insufficient_data"
        
        return {
            "term_structure": term_structure,
            "front_month_iv": front_month,
            "back_month_iv": back_month,
            "slope": slope,
            "max_iv": max_iv,
            "max_iv_dte": max_iv_dte,
            "shape": shape
        }
    
    def calculate_skew(
        self, 
        surface: IVSurface,
        dte_target: int = 30
    ) -> Dict[str, Any]:
        """
        Calculate volatility skew at specified days to expiration.
        
        Args:
            surface: Volatility surface object
            dte_target: Target days to expiration
            
        Returns:
            Dictionary with skew metrics
        """
        # Find closest expiration to target DTE
        closest_exp = None
        min_dte_diff = float('inf')
        
        expirations = set(p.get("expiration") for p in surface.surface if "expiration" in p)
        
        for exp in expirations:
            exp_points = [p for p in surface.surface if p.get("expiration") == exp]
            if not exp_points:
                continue
                
            dte = exp_points[0].get("dte", 0)
            dte_diff = abs(dte - dte_target)
            
            if dte_diff < min_dte_diff:
                min_dte_diff = dte_diff
                closest_exp = exp
        
        if not closest_exp:
            return {
                "expiration": None,
                "dte": None,
                "skew_curve": [],
                "put_call_skew": None,
                "wings_skew": None,
                "atm_iv": None
            }
            
        # Get all points for this expiration
        exp_points = [p for p in surface.surface if p.get("expiration") == closest_exp]
        
        # Sort by moneyness
        skew_points = sorted(exp_points, key=lambda p: p.get("moneyness", 0))
        
        # Create skew curve
        skew_curve = [
            {
                "moneyness": p.get("moneyness", 0),
                "strike": p.get("strike", 0),
                "iv": p.get("iv", 0)
            }
            for p in skew_points
        ]
        
        # Find ATM point (closest to 0 moneyness)
        atm_point = min(skew_points, key=lambda p: abs(p.get("moneyness", 0)))
        atm_iv = atm_point.get("iv", 0)
        atm_moneyness = atm_point.get("moneyness", 0)
        
        # Calculate put-call skew (25-delta put vs 25-delta call)
        # Approximate 25-delta put with -0.1 moneyness and 25-delta call with +0.1 moneyness
        target_put_moneyness = -0.1
        target_call_moneyness = 0.1
        
        put_point = min(skew_points, key=lambda p: abs(p.get("moneyness", 0) - target_put_moneyness))
        call_point = min(skew_points, key=lambda p: abs(p.get("moneyness", 0) - target_call_moneyness))
        
        put_iv = put_point.get("iv", 0)
        call_iv = call_point.get("iv", 0)
        
        put_call_skew = put_iv - call_iv
        
        # Calculate wings skew (average of OTM put and OTM call vs ATM)
        wings_iv = (put_iv + call_iv) / 2
        wings_skew = wings_iv - atm_iv
        
        # Get expiration and DTE
        dte = skew_points[0].get("dte", 0) if skew_points else None
        
        return {
            "expiration": closest_exp,
            "dte": dte,
            "skew_curve": skew_curve,
            "put_call_skew": put_call_skew,
            "wings_skew": wings_skew,
            "atm_iv": atm_iv
        }
    
    def analyze_iv_surface(self, surface: IVSurface) -> Dict[str, Any]:
        """
        Perform comprehensive analysis of IV surface.
        
        Args:
            surface: Volatility surface object
            
        Returns:
            Dictionary with volatility metrics and patterns
        """
        # Get term structure
        term_structure = self.calculate_term_structure(surface)
        
        # Get skew
        skew_30d = self.calculate_skew(surface, dte_target=30)
        skew_60d = self.calculate_skew(surface, dte_target=60)
        
        # Look for calendar spread opportunities
        calendar_opportunities = self._identify_calendar_opportunities(term_structure)
        
        # Determine vol regime
        vol_regime = self._determine_vol_regime(surface, term_structure, skew_30d)
        
        return {
            "ticker": surface.ticker,
            "underlying_price": surface.underlying_price,
            "asof": surface.asof,
            "term_structure": term_structure,
            "skew_30d": skew_30d,
            "skew_60d": skew_60d,
            "calendar_opportunities": calendar_opportunities,
            "vol_regime": vol_regime
        }
    
    def _identify_calendar_opportunities(
        self, 
        term_structure: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Identify potential calendar spread opportunities from term structure.
        
        Args:
            term_structure: Term structure analysis results
            
        Returns:
            List of calendar spread opportunities
        """
        opportunities = []
        
        # Need at least 2 expirations for calendar spread
        if not term_structure or "term_structure" not in term_structure:
            return opportunities
            
        ts_points = term_structure.get("term_structure", [])
        if len(ts_points) < 2:
            return opportunities
            
        # Check each pair of adjacent expirations
        for i in range(len(ts_points) - 1):
            near_exp = ts_points[i]
            far_exp = ts_points[i + 1]
            
            near_iv = near_exp.get("iv", 0)
            far_iv = far_exp.get("iv", 0)
            near_dte = near_exp.get("dte", 0)
            far_dte = far_exp.get("dte", 0)
            
            # Calculate metrics
            iv_diff = far_iv - near_iv
            dte_diff = far_dte - near_dte
            
            # Calendar spread is buying far month, selling near month
            # Ideal when far month IV is lower than near month (backwardation)
            # Or when the IV differential doesn't compensate for the time differential
            
            # Simple heuristic: if far month IV is lower, that's a strong signal
            if far_iv < near_iv:
                signal_strength = "strong"
                direction = "buy_calendar"
            # If far month IV is higher but not proportionally higher given the added time
            elif far_iv > near_iv and (far_iv - near_iv) / near_iv < 0.2 * (far_dte - near_dte) / 30:
                signal_strength = "moderate"
                direction = "buy_calendar"
            else:
                signal_strength = "weak"
                direction = "neutral"
                
            opportunities.append({
                "near_expiration": near_exp.get("expiration"),
                "far_expiration": far_exp.get("expiration"),
                "near_dte": near_dte,
                "far_dte": far_dte,
                "near_iv": near_iv,
                "far_iv": far_iv,
                "iv_diff": iv_diff,
                "dte_diff": dte_diff,
                "signal_strength": signal_strength,
                "direction": direction
            })
        
        return opportunities
    
    def _determine_vol_regime(
        self,
        surface: IVSurface,
        term_structure: Dict[str, Any],
        skew: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Determine volatility regime from surface characteristics.
        
        Args:
            surface: Volatility surface
            term_structure: Term structure analysis results
            skew: Skew analysis results
            
        Returns:
            Dictionary with volatility regime information
        """
        # Get key metrics
        ts_shape = term_structure.get("shape", "mixed")
        put_call_skew = skew.get("put_call_skew", 0)
        
        # Determine overall level (would be more accurate with IV rank)
        # This is placeholder logic; in a real system we'd use IV rank from history
        atm_iv = skew.get("atm_iv", 0)
        if atm_iv < 0.15:
            level = "low"
        elif atm_iv < 0.25:
            level = "medium"
        else:
            level = "high"
            
        # Classify the regime
        if ts_shape == "contango" and put_call_skew > 0.03:
            regime = "normal"
        elif ts_shape == "backwardation" and put_call_skew > 0.05:
            regime = "fear"
        elif ts_shape == "contango" and abs(put_call_skew) < 0.02:
            regime = "complacent"
        elif ts_shape == "humped":
            regime = "event_driven"
        else:
            regime = "mixed"
            
        # Determine appropriate strategies for this regime
        strategies = []
        
        if regime == "normal":
            strategies = ["double_calendar", "iron_condor", "vertical_spread"]
        elif regime == "fear":
            strategies = ["put_ratio_spread", "put_calendar", "volatility_reversion"]
        elif regime == "complacent":
            strategies = ["straddle", "strangle", "volatility_expansion"]
        elif regime == "event_driven":
            strategies = ["double_calendar", "butterfly", "condor"]
        else:
            strategies = ["double_calendar", "iron_condor"]
            
        return {
            "regime": regime,
            "level": level,
            "term_structure_shape": ts_shape,
            "skew_steepness": "high" if abs(put_call_skew) > 0.04 else "normal",
            "appropriate_strategies": strategies
        }
