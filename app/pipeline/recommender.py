"""
Options recommender pipeline implementation.

This module provides the main OptionsRecommender class, which integrates all components
of the system to generate option strategy recommendations.
"""
from datetime import date, datetime, timedelta
from typing import Dict, List, Union, Optional, Any, Tuple

import numpy as np
import pandas as pd

from app.adapters.base.market_data import MarketDataAdapter
from app.adapters.base.options_data import OptionsDataAdapter
from app.adapters.base.news_data import NewsDataAdapter
from app.adapters.base.events_data import EventsDataAdapter
from app.core.pricer.option_pricer import OptionStrategyPricer
from app.core.risk.risk_analyzer import RiskAnalyzer, LifecycleManager
from app.core.vol.volatility import VolatilityAnalyzer
from app.core.signals.signals import SignalGenerator


class OptionsRecommender:
    """
    Main pipeline class for generating options strategy recommendations.
    
    This class integrates all components of the system, including data adapters,
    analytics modules, and pricing/risk models to generate ranked lists of option
    strategies optimized for the current market conditions.
    """
    
    def __init__(
        self,
        market_data: MarketDataAdapter,
        options_data: OptionsDataAdapter,
        news_data: NewsDataAdapter,
        events_data: EventsDataAdapter,
        strategy_pricer: OptionStrategyPricer,
        risk_analyzer: RiskAnalyzer,
        lifecycle_manager: LifecycleManager,
        volatility_analyzer: VolatilityAnalyzer,
        signal_generator: SignalGenerator
    ):
        """
        Initialize the options recommender with all required components.
        
        Args:
            market_data: Market data adapter for price history and quotes
            options_data: Options data adapter for chains and volatility surfaces
            news_data: News data adapter for sentiment and event analysis
            events_data: Events data adapter for earnings, dividends, etc.
            strategy_pricer: Pricing engine for option strategies
            risk_analyzer: Risk assessment module
            lifecycle_manager: Lifecycle rule generator
            volatility_analyzer: Volatility regime and term structure analyzer
            signal_generator: Market signal and trend analyzer
        """
        self.market_data = market_data
        self.options_data = options_data
        self.news_data = news_data
        self.events_data = events_data
        self.strategy_pricer = strategy_pricer
        self.risk_analyzer = risk_analyzer
        self.lifecycle_manager = lifecycle_manager
        self.volatility_analyzer = volatility_analyzer
        self.signal_generator = signal_generator
        
        # Default parameters for recommendation generation
        self.default_params = {
            "top_n": 5,  # Number of recommendations to return
            "max_risk": None,  # Maximum risk in dollars (None = unlimited)
            "min_pop": 0.5,  # Minimum probability of profit
            "min_rr_ratio": 0.5,  # Minimum reward/risk ratio
            "strategy_types": ["calendar_spread", "double_calendar_spread"],  # Strategies to consider
        }
    
    def get_recommendations(
        self,
        ticker: Union[str, List[str]],
        top_n: Optional[int] = None,
        max_risk: Optional[float] = None,
        min_pop: Optional[float] = None,
        min_rr_ratio: Optional[float] = None,
        strategy_types: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Generate option strategy recommendations for the given ticker(s).
        
        Args:
            ticker: Stock symbol or list of symbols to analyze
            top_n: Number of top recommendations to return
            max_risk: Maximum risk allowed (in dollars)
            min_pop: Minimum probability of profit required
            min_rr_ratio: Minimum reward/risk ratio required
            strategy_types: List of strategy types to consider
            
        Returns:
            Dictionary containing recommendations, either for a single ticker
            or a dictionary of recommendations for multiple tickers
        """
        # Handle default parameters
        params = self.default_params.copy()
        if top_n is not None:
            params["top_n"] = top_n
        if max_risk is not None:
            params["max_risk"] = max_risk
        if min_pop is not None:
            params["min_pop"] = min_pop
        if min_rr_ratio is not None:
            params["min_rr_ratio"] = min_rr_ratio
        if strategy_types is not None:
            params["strategy_types"] = strategy_types
        
        # Handle single ticker vs. list of tickers
        if isinstance(ticker, list):
            return {t: self._generate_ticker_recommendations(t, params) for t in ticker}
        else:
            return self._generate_ticker_recommendations(ticker, params)
    
    def _generate_ticker_recommendations(
        self,
        ticker: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate recommendations for a single ticker.
        
        Args:
            ticker: Stock symbol to analyze
            params: Parameters for recommendation generation
            
        Returns:
            Dictionary containing recommendations for the ticker
        """
        # Get current market data
        quote = self.market_data.get_quotes(ticker)
        current_price = quote["price"]
        
        # Get volatility analysis
        vol_analysis = self.volatility_analyzer.analyze_volatility_regime(ticker)
        term_structure = self.volatility_analyzer.analyze_iv_term_structure(ticker)
        
        # Get market signals
        signals = self.signal_generator.generate_composite_signals(ticker)
        
        # Generate strategy candidates based on volatility regime and term structure
        strategy_candidates = self._generate_strategy_candidates(
            ticker, current_price, vol_analysis, term_structure, params["strategy_types"]
        )
        
        # Score and rank the candidates
        ranked_strategies = self._score_and_rank_candidates(
            strategy_candidates, signals, vol_analysis
        )
        
        # Apply filters (max risk, min PoP, min reward/risk)
        filtered_strategies = self._apply_strategy_filters(
            ranked_strategies,
            max_risk=params["max_risk"],
            min_pop=params["min_pop"],
            min_rr_ratio=params["min_rr_ratio"]
        )
        
        # Take top N strategies
        top_strategies = filtered_strategies[:params["top_n"]]
        
        # Format the recommendations response
        recommendations = {
            "timestamp": datetime.now().isoformat(),
            "ticker": ticker,
            "price": current_price,
            "volatility_regime": vol_analysis["current_regime"],
            "signals": {
                "directional_bias": signals["directional_bias"],
                "volatility_expectation": signals["volatility_expectation"]["expectation"],
                "confidence": signals["confidence"]
            },
            "strategies": top_strategies
        }
        
        return recommendations
