"""
Model selector for choosing appropriate option strategies based on market conditions.

This module contains the ModelSelector class, which analyzes market conditions,
volatility regimes, and trends to determine which option strategies are most
suitable for the current environment.
"""
from datetime import date, datetime, timedelta
from typing import Dict, List, Union, Optional, Any, Tuple

import numpy as np


class ModelSelector:
    """
    Selects appropriate option strategy models based on market conditions.
    
    This class encapsulates the logic for mapping market conditions, volatility
    regimes, and other factors to appropriate option strategies. It provides
    recommendations for which strategies are likely to perform well in the
    current market environment.
    """
    
    def __init__(self):
        """Initialize the model selector."""
        # Strategy model mappings
        self.volatility_regime_models = {
            "low": ["calendar_spread", "double_calendar_spread", "iron_condor"],
            "normal": ["double_calendar_spread", "vertical_spread", "iron_condor"],
            "high": ["iron_butterfly", "straddle", "strangle"]
        }
        
        self.iv_trend_models = {
            "increasing": ["straddle", "strangle", "backspread"],
            "stable": ["double_calendar_spread", "iron_condor", "iron_butterfly"],
            "decreasing": ["calendar_spread", "double_calendar_spread", "credit_spread"]
        }
        
        self.iv_rank_models = {
            "low": ["calendar_spread", "double_calendar_spread", "debit_spread"],
            "medium": ["iron_condor", "double_calendar_spread", "vertical_spread"],
            "high": ["iron_butterfly", "credit_spread", "ratio_spread"]
        }
        
        self.directional_bias_models = {
            "bullish": ["call_debit_spread", "put_credit_spread", "call_backspread"],
            "neutral": ["iron_condor", "calendar_spread", "double_calendar_spread"],
            "bearish": ["put_debit_spread", "call_credit_spread", "put_backspread"]
        }
        
        # For double calendars specifically (our focus)
        self.double_calendar_conditions = {
            "optimal": {
                "volatility_regime": ["low", "normal"],
                "iv_trend": ["stable", "decreasing"],
                "iv_rank": ["low", "medium"],
                "term_structure": ["contango"],
                "directional_bias": ["neutral"]
            },
            "acceptable": {
                "volatility_regime": ["high"],
                "iv_trend": ["increasing"],
                "iv_rank": ["high"],
                "term_structure": ["backwardation"],
                "directional_bias": ["moderate_bullish", "moderate_bearish"]
            }
        }
    
    def select_models(
        self, 
        vol_analysis: Dict[str, Any],
        term_structure: Dict[str, Any],
        signals: Dict[str, Any],
        max_models: int = 3
    ) -> List[str]:
        """
        Select appropriate strategy models based on current market conditions.
        
        Args:
            vol_analysis: Volatility regime analysis results
            term_structure: IV term structure analysis results
            signals: Market signals analysis results
            max_models: Maximum number of models to recommend
            
        Returns:
            List of recommended strategy model types
        """
        # Extract key factors from analyses
        vol_regime = vol_analysis.get("current_regime", "normal")
        iv_trend = vol_analysis.get("iv_trend", "stable")
        iv_rank = self._classify_iv_rank(vol_analysis.get("iv_rank", 50))
        
        # Determine term structure shape
        term_structure_shape = "contango"
        if term_structure.get("is_backwardation", False):
            term_structure_shape = "backwardation"
        elif term_structure.get("is_contango", False):
            term_structure_shape = "contango"
        else:
            term_structure_shape = "flat"
        
        # Determine directional bias
        directional_bias = self._classify_directional_bias(signals.get("directional_bias", 0))
        
        # Score all strategy types based on current conditions
        strategy_scores = {}
        
        # 1. Score based on volatility regime
        if vol_regime in self.volatility_regime_models:
            for model in self.volatility_regime_models[vol_regime]:
                strategy_scores[model] = strategy_scores.get(model, 0) + 3
        
        # 2. Score based on IV trend
        if iv_trend in self.iv_trend_models:
            for model in self.iv_trend_models[iv_trend]:
                strategy_scores[model] = strategy_scores.get(model, 0) + 2
        
        # 3. Score based on IV rank
        if iv_rank in self.iv_rank_models:
            for model in self.iv_rank_models[iv_rank]:
                strategy_scores[model] = strategy_scores.get(model, 0) + 2
        
        # 4. Score based on directional bias
        if directional_bias in self.directional_bias_models:
            for model in self.directional_bias_models[directional_bias]:
                strategy_scores[model] = strategy_scores.get(model, 0) + 2
        
        # 5. Special check for double calendar conditions
        dc_score = self._score_double_calendar_fit(
            vol_regime, iv_trend, iv_rank, term_structure_shape, directional_bias
        )
        if "double_calendar_spread" in strategy_scores:
            strategy_scores["double_calendar_spread"] += dc_score
        else:
            strategy_scores["double_calendar_spread"] = dc_score
        
        # Sort strategies by score and return top N
        sorted_strategies = sorted(
            strategy_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return [s[0] for s in sorted_strategies[:max_models]]
    
    def _classify_iv_rank(self, iv_rank: float) -> str:
        """Classify IV rank into categories."""
        if iv_rank < 30:
            return "low"
        elif iv_rank < 70:
            return "medium"
        else:
            return "high"
    
    def _classify_directional_bias(self, bias: float) -> str:
        """Classify directional bias into categories."""
        if bias > 0.5:
            return "bullish"
        elif bias < -0.5:
            return "bearish"
        elif bias > 0.2:
            return "moderate_bullish"
        elif bias < -0.2:
            return "moderate_bearish"
        else:
            return "neutral"
    
    def _score_double_calendar_fit(
        self, 
        vol_regime: str, 
        iv_trend: str, 
        iv_rank: str, 
        term_structure: str, 
        directional_bias: str
    ) -> int:
        """
        Calculate how well current conditions fit a double calendar spread.
        
        Returns a score from 0-10, where 10 is perfect fit.
        """
        score = 0
        dc_conditions = self.double_calendar_conditions
        
        # Check optimal conditions
        if vol_regime in dc_conditions["optimal"]["volatility_regime"]:
            score += 2
        elif vol_regime in dc_conditions["acceptable"]["volatility_regime"]:
            score += 1
            
        if iv_trend in dc_conditions["optimal"]["iv_trend"]:
            score += 2
        elif iv_trend in dc_conditions["acceptable"]["iv_trend"]:
            score += 1
            
        if iv_rank in dc_conditions["optimal"]["iv_rank"]:
            score += 2
        elif iv_rank in dc_conditions["acceptable"]["iv_rank"]:
            score += 1
            
        if term_structure in dc_conditions["optimal"]["term_structure"]:
            score += 2
        elif term_structure in dc_conditions["acceptable"]["term_structure"]:
            score += 1
            
        if directional_bias in dc_conditions["optimal"]["directional_bias"]:
            score += 2
        elif directional_bias in dc_conditions["acceptable"]["directional_bias"]:
            score += 1
            
        return score
