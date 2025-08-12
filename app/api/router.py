"""
FastAPI router for the options recommender API.
"""
from datetime import date, datetime
from typing import Dict, List, Optional, Any, Union

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.pipeline.recommender import OptionsRecommender
from app.adapters.factory import get_adapter_factory
from app.core.pricer.option_pricer import OptionStrategyPricer
from app.core.risk.risk_analyzer import RiskAnalyzer, LifecycleManager
from app.core.vol.volatility import VolatilityAnalyzer
from app.core.signals.signals import SignalGenerator
from app.core.models.selector import ModelSelector


# Model definitions for request and response schemas
class RecommendationRequest(BaseModel):
    """Request model for recommendation API."""
    tickers: Union[str, List[str]] = Field(
        ..., description="Stock symbol or list of symbols to analyze"
    )
    top_n: Optional[int] = Field(
        5, description="Number of top recommendations to return"
    )
    max_risk: Optional[float] = Field(
        None, description="Maximum risk allowed (in dollars)"
    )
    min_pop: Optional[float] = Field(
        0.5, description="Minimum probability of profit required"
    )
    min_rr_ratio: Optional[float] = Field(
        0.5, description="Minimum reward/risk ratio required"
    )
    strategy_types: Optional[List[str]] = Field(
        ["calendar_spread", "double_calendar_spread"],
        description="List of strategy types to consider"
    )


class StrategyLeg(BaseModel):
    """Model for an option strategy leg."""
    option_type: str
    strike: float
    expiry: str
    action: str
    price: Optional[float] = None


class Strategy(BaseModel):
    """Model for an option strategy."""
    strategy_type: str
    ticker: str
    strategy_id: str
    legs: List[StrategyLeg]
    risk_analysis: Dict[str, Any]
    score: float
    days_between_expiries: Optional[int] = None
    strike_width_pct: Optional[float] = None


class TickerRecommendation(BaseModel):
    """Model for recommendations for a single ticker."""
    timestamp: str
    ticker: str
    price: float
    volatility_regime: str
    signals: Dict[str, Any]
    strategies: List[Strategy]


class RecommendationResponse(BaseModel):
    """Response model for recommendation API."""
    recommendations: Dict[str, TickerRecommendation]
    request_params: Dict[str, Any]


# Create a router instance
router = APIRouter(
    prefix="/api/v1",
    tags=["options"],
    responses={404: {"description": "Not found"}},
)


def get_recommender() -> OptionsRecommender:
    """
    Dependency to get an instance of the options recommender.
    
    Returns:
        Configured OptionsRecommender instance
    """
    # Set up adapters using factory
    adapter_factory = get_adapter_factory()
    market_data = adapter_factory.get_market_data_adapter()
    options_data = adapter_factory.get_options_data_adapter()
    news_data = adapter_factory.get_news_data_adapter()
    events_data = adapter_factory.get_events_data_adapter()
    
    # Set up core components
    pricer = OptionStrategyPricer()
    risk_analyzer = RiskAnalyzer()
    lifecycle_manager = LifecycleManager()
    vol_analyzer = VolatilityAnalyzer(market_data, options_data)
    signal_generator = SignalGenerator(market_data, news_data, events_data)
    model_selector = ModelSelector()
    
    # Create and return recommender
    return OptionsRecommender(
        market_data=market_data,
        options_data=options_data,
        news_data=news_data,
        events_data=events_data,
        strategy_pricer=pricer,
        risk_analyzer=risk_analyzer,
        lifecycle_manager=lifecycle_manager,
        volatility_analyzer=vol_analyzer,
        signal_generator=signal_generator,
        model_selector=model_selector
    )


@router.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(
    request: RecommendationRequest,
    recommender: OptionsRecommender = Depends(get_recommender)
) -> Dict[str, Any]:
    """
    Get option strategy recommendations.
    
    Args:
        request: Recommendation request parameters
        recommender: OptionsRecommender instance (injected)
        
    Returns:
        Dictionary with recommendations for requested tickers
    """
    try:
        # Get ticker or tickers
        tickers = request.tickers
        if isinstance(tickers, str):
            tickers = [tickers]
            
        # Get recommendations from the recommender
        recommendations = recommender.get_recommendations(
            ticker=tickers,
            top_n=request.top_n,
            max_risk=request.max_risk,
            min_pop=request.min_pop,
            min_rr_ratio=request.min_rr_ratio,
            strategy_types=request.strategy_types
        )
        
        # Format response
        response = {
            "recommendations": recommendations,
            "request_params": request.dict()
        }
        
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/strategies", response_model=List[str])
def get_available_strategies() -> List[str]:
    """
    Get list of available strategy types.
    
    Returns:
        List of strategy types supported by the system
    """
    return [
        "calendar_spread",
        "double_calendar_spread",
        "iron_condor",
        "iron_butterfly",
        "vertical_spread",
        "straddle",
        "strangle"
    ]
