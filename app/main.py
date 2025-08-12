"""
Main entry point for the US Options Recommender application.

This module sets up the FastAPI application, initializes components,
and provides the main API routes.
"""
import os
import json
from typing import Dict, List, Any, Optional

import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.router import router as api_router
from app.pipeline.recommender import OptionsRecommender
from app.adapters.factory import get_adapter_factory
from app.core.pricer.option_pricer import OptionStrategyPricer
from app.core.risk.risk_analyzer import RiskAnalyzer, LifecycleManager
from app.core.vol.volatility import VolatilityAnalyzer
from app.core.signals.signals import SignalGenerator
from app.core.models.selector import ModelSelector


# Create FastAPI app
app = FastAPI(
    title="US Options Recommender",
    description="A recommendation engine for US equity options strategies, focusing on calendar and double calendar spreads",
    version="0.1.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For production, specify the frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(api_router)


@app.get("/")
async def root():
    """Root endpoint that returns basic API info."""
    return {
        "app": "US Options Recommender",
        "version": "0.1.0",
        "status": "running",
        "docs_url": "/docs"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/demo")
async def demo_recommendations(tickers: str = "SPY,QQQ,AAPL"):
    """
    Generate demo recommendations for specified tickers.
    
    Args:
        tickers: Comma-separated list of tickers
        
    Returns:
        Recommendations for the specified tickers
    """
    # Parse tickers
    ticker_list = [t.strip() for t in tickers.split(",")]
    if not ticker_list:
        ticker_list = ["SPY", "QQQ", "AAPL"]
    
    try:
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
        
        # Create recommender
        recommender = OptionsRecommender(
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
        
        # Generate recommendations
        recommendations = recommender.get_recommendations(
            ticker=ticker_list,
            top_n=3,
            min_pop=0.5
        )
        
        # Generate charts data
        charts_data = _generate_charts_data(recommendations)
        
        # Add citations
        recommendations_with_citations = _add_citations(recommendations)
        
        # Combine all data
        response = {
            "recommendations": recommendations_with_citations,
            "charts": charts_data,
            "tickers": ticker_list
        }
        
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _generate_charts_data(recommendations: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate chart data for visualizations.
    
    Args:
        recommendations: Recommendations data
        
    Returns:
        Dictionary with chart data for each recommendation
    """
    chart_data = {}
    
    for ticker, data in recommendations.items():
        if isinstance(data, dict) and "strategies" in data:
            chart_data[ticker] = {}
            
            # Add chart data for each strategy
            for i, strategy in enumerate(data["strategies"]):
                strategy_id = strategy.get("strategy_id", f"strategy_{i}")
                
                # Generate payoff chart data
                chart_data[ticker][strategy_id] = {
                    "payoff_chart": _generate_payoff_chart_data(strategy),
                    "risk_profile": _generate_risk_profile_data(strategy)
                }
    
    return chart_data


def _generate_payoff_chart_data(strategy: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate payoff chart data for a strategy.
    
    Args:
        strategy: Strategy data
        
    Returns:
        Dictionary with payoff chart data
    """
    # For demo purposes, generate synthetic payoff chart data
    # In a real implementation, this would use the pricer to calculate actual values
    
    if "ticker" not in strategy or "legs" not in strategy:
        return {"points": []}
    
    # Extract basic information
    ticker = strategy["ticker"]
    strategy_type = strategy.get("strategy_type", "unknown")
    
    # Get risk analysis data if available
    risk_data = strategy.get("risk_analysis", {})
    max_loss = risk_data.get("max_loss", -500)
    max_profit = risk_data.get("max_profit", 300)
    breakeven = risk_data.get("breakeven_points", [100])
    
    # Generate points for payoff chart based on strategy type
    points = []
    
    # Simple synthetic data generation based on strategy type
    if strategy_type in ["calendar_spread", "double_calendar_spread"]:
        # For calendar spreads, we typically have a bell-shaped payoff curve
        # Generate points for visualization
        
        # Find average strike as center point
        strikes = [leg.get("strike", 100) for leg in strategy["legs"]]
        center = sum(strikes) / len(strikes) if strikes else 100
        
        # Generate points at different price levels
        price_range = 0.2  # 20% price range
        step = price_range / 20
        
        for i in range(-10, 11):
            price_pct = 1 + (i * step)
            price = center * price_pct
            
            # Calculate payout (bell curve shape)
            # For a calendar spread, max profit at center, losses at wings
            # -10 to 10 range converted to -1 to 1 for bell curve calculation
            normalized_i = i / 10
            
            if strategy_type == "calendar_spread":
                # Bell-shaped curve for calendar spread
                profit = max_profit * (1 - (normalized_i ** 2))
            else:  # double_calendar_spread
                # Double peaked curve for double calendar
                profit = max_profit * (1 - (4 * (normalized_i ** 2) * (1 - normalized_i ** 2)))
            
            # Ensure profit doesn't go below max loss
            profit = max(max_loss, profit)
            
            points.append({
                "price": round(price, 2),
                "profit": round(profit, 2)
            })
    
    return {
        "points": points,
        "max_loss": max_loss,
        "max_profit": max_profit,
        "breakeven_points": breakeven
    }


def _generate_risk_profile_data(strategy: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate risk profile data for a strategy.
    
    Args:
        strategy: Strategy data
        
    Returns:
        Dictionary with risk profile data
    """
    # Extract risk metrics if available
    risk_data = strategy.get("risk_analysis", {})
    
    return {
        "probability_of_profit": risk_data.get("probability_of_profit", 0.6),
        "risk_reward_ratio": risk_data.get("risk_reward_ratio", 1.2),
        "max_loss": risk_data.get("max_loss", -500),
        "max_profit": risk_data.get("max_profit", 300),
        "expected_value": risk_data.get("expected_value", 150)
    }


def _add_citations(recommendations: Dict[str, Any]) -> Dict[str, Any]:
    """
    Add citations to recommendations.
    
    Args:
        recommendations: Recommendations data
        
    Returns:
        Recommendations with added citations
    """
    result = {}
    
    for ticker, data in recommendations.items():
        if isinstance(data, dict):
            # Deep copy to avoid modifying original
            ticker_data = json.loads(json.dumps(data))
            
            # Add citations
            ticker_data["citations"] = [
                {
                    "source": "Volatility Analysis",
                    "content": f"IV Rank: {ticker_data.get('volatility_regime', 'Normal')} volatility regime detected based on historical IV analysis.",
                    "timestamp": ticker_data.get("timestamp")
                },
                {
                    "source": "Market Signals",
                    "content": f"Directional Bias: {ticker_data.get('signals', {}).get('directional_bias', 0)} based on technical indicators and sentiment analysis.",
                    "timestamp": ticker_data.get("timestamp")
                },
                {
                    "source": "Risk Assessment",
                    "content": "Strategy risk profiles calculated using Monte Carlo simulation with 1000 iterations over a 30-day holding period.",
                    "timestamp": ticker_data.get("timestamp")
                }
            ]
            
            # Add lifecycle rules for each strategy
            if "strategies" in ticker_data:
                for i, strategy in enumerate(ticker_data["strategies"]):
                    strategy["lifecycle_rules"] = [
                        {
                            "type": "profit_target",
                            "value": "50% of max profit",
                            "action": "Close position"
                        },
                        {
                            "type": "time_decay",
                            "value": "7 days before expiration",
                            "action": "Close short legs"
                        },
                        {
                            "type": "stop_loss",
                            "value": "2x initial debit paid",
                            "action": "Close position"
                        }
                    ]
            
            result[ticker] = ticker_data
    
    return result


def run_app():
    """Run the FastAPI application with uvicorn."""
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        reload=True
    )


if __name__ == "__main__":
    run_app()
