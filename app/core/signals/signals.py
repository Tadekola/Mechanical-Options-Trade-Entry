"""
Signals analysis implementation.
"""
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from app.core.news.news_data import NewsData
from app.core.events.events_data import EventsData, EventsCalendar


class SignalGenerator:
    """
    Generator for market, technical, and fundamental signals.
    """
    
    def __init__(self, news_data: Optional[NewsData] = None, events_data: Optional[EventsData] = None):
        """
        Initialize the signal generator.
        
        Args:
            news_data: NewsData instance for sentiment signals
            events_data: EventsData instance for events signals
        """
        self.news_data = news_data
        self.events_data = events_data
    
    def generate_trend_signals(
        self, 
        ohlcv_df: pd.DataFrame,
        lookback_periods: Dict[str, int] = None
    ) -> Dict[str, Any]:
        """
        Generate trend signals from price data.
        
        Args:
            ohlcv_df: DataFrame with OHLCV price data
            lookback_periods: Dictionary with lookback periods for each metric
            
        Returns:
            Dictionary with trend signals
        """
        if lookback_periods is None:
            lookback_periods = {
                "short": 20,
                "medium": 50,
                "long": 200
            }
            
        # Ensure we have enough data
        min_periods = max(lookback_periods.values())
        if len(ohlcv_df) < min_periods:
            return {
                "trend": "insufficient_data",
                "strength": 0,
                "momentum": 0,
                "metrics": {}
            }
            
        # Create copy to avoid modifying original
        df = ohlcv_df.copy()
        
        # Ensure we have 'close' column
        if 'close' not in df.columns:
            return {
                "trend": "invalid_data",
                "strength": 0,
                "momentum": 0,
                "metrics": {}
            }
            
        # Calculate moving averages
        for period_name, period in lookback_periods.items():
            df[f'ma_{period_name}'] = df['close'].rolling(window=period).mean()
            
        # Calculate RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        
        # Avoid division by zero
        rs = gain / loss.replace(0, np.finfo(float).eps)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Get last row with all data
        last_row = df.iloc[-1]
        
        # Calculate trend metrics
        metrics = {}
        
        # Price relative to moving averages
        for period_name in lookback_periods.keys():
            metrics[f"price_vs_ma_{period_name}"] = (
                last_row['close'] / last_row[f'ma_{period_name}'] - 1
            )
            
        # Moving average relationships
        ma_names = list(lookback_periods.keys())
        for i in range(len(ma_names)):
            for j in range(i+1, len(ma_names)):
                shorter = ma_names[i]
                longer = ma_names[j]
                metrics[f"ma_{shorter}_vs_{longer}"] = (
                    last_row[f'ma_{shorter}'] / last_row[f'ma_{longer}'] - 1
                )
                
        # Calculate momentum metrics
        momentum_periods = [5, 10, 20]
        for period in momentum_periods:
            if len(df) > period:
                metrics[f"momentum_{period}d"] = (
                    last_row['close'] / df['close'].iloc[-period-1] - 1
                )
                
        # RSI
        metrics["rsi"] = last_row['rsi']
        
        # Calculate slope of medium-term MA
        medium_period = lookback_periods.get('medium', 50)
        if len(df) >= medium_period + 20:
            ma_values = df[f'ma_medium'].dropna().iloc[-20:].values
            slope, _, _, _, _ = stats.linregress(np.arange(len(ma_values)), ma_values)
            metrics["ma_medium_slope"] = slope / ma_values.mean()  # Normalized slope
        else:
            metrics["ma_medium_slope"] = 0
            
        # Determine trend direction
        if (metrics.get("price_vs_ma_short", 0) > 0 and 
            metrics.get("price_vs_ma_medium", 0) > 0 and
            metrics.get("ma_short_vs_medium", 0) > 0):
            trend = "bullish"
        elif (metrics.get("price_vs_ma_short", 0) < 0 and 
              metrics.get("price_vs_ma_medium", 0) < 0 and
              metrics.get("ma_short_vs_medium", 0) < 0):
            trend = "bearish"
        else:
            trend = "neutral"
            
        # Calculate trend strength
        strength_factors = [
            abs(metrics.get("price_vs_ma_short", 0)) * 2,
            abs(metrics.get("price_vs_ma_medium", 0)) * 1.5,
            abs(metrics.get("price_vs_ma_long", 0)),
            abs(metrics.get("ma_medium_slope", 0)) * 3
        ]
        
        strength = min(100, sum(strength_factors) * 100)
        
        # Calculate momentum
        momentum_factors = [
            metrics.get("momentum_5d", 0) * 3,
            metrics.get("momentum_10d", 0) * 2,
            metrics.get("momentum_20d", 0)
        ]
        
        momentum = sum(momentum_factors) * 100
        
        return {
            "trend": trend,
            "strength": strength,
            "momentum": momentum,
            "metrics": metrics
        }
    
    def generate_sentiment_signals(
        self,
        ticker: str,
        days: int = 30
    ) -> Dict[str, Any]:
        """
        Generate sentiment signals from news data.
        
        Args:
            ticker: Symbol of the company
            days: Number of days to look back for news
            
        Returns:
            Dictionary with sentiment signals
        """
        if self.news_data is None:
            return {
                "sentiment": "neutral",
                "confidence": 0,
                "volume_trend": "stable",
                "key_topics": []
            }
            
        # Calculate date range
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days)
        
        # Get news data
        news_items = self.news_data.get_company_news(
            ticker, 
            start=start_date, 
            end=end_date,
            limit=50
        )
        
        if not news_items:
            return {
                "sentiment": "neutral",
                "confidence": 0,
                "volume_trend": "stable",
                "key_topics": []
            }
            
        # Use SentimentAnalyzer from NewsData to analyze
        from app.core.news.news_data import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        
        analysis = analyzer.analyze_sentiment_trend(news_items)
        
        # Map to signal format
        sentiment = analysis.get("sentiment_trend", "neutral")
        
        # Calculate confidence based on sample size and sentiment strength
        sample_confidence = min(1.0, len(news_items) / 20)  # Max out at 20 articles
        sentiment_strength = abs(analysis.get("avg_sentiment", 0))
        
        confidence = sample_confidence * sentiment_strength * 100
        
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "volume_trend": analysis.get("volume_trend", "stable"),
            "key_topics": analysis.get("key_topics", [])
        }
    
    def generate_events_signals(self, ticker: str) -> Dict[str, Any]:
        """
        Generate event signals from upcoming calendar events.
        
        Args:
            ticker: Symbol of the company
            
        Returns:
            Dictionary with events signals
        """
        if self.events_data is None:
            return {
                "has_upcoming_earnings": False,
                "has_upcoming_dividend": False,
                "events_score": 0,
                "events": []
            }
            
        # Get calendar data
        calendar_data = self.events_data.get_calendar(ticker)
        
        if not calendar_data:
            return {
                "has_upcoming_earnings": False,
                "has_upcoming_dividend": False,
                "events_score": 0,
                "events": []
            }
            
        # Create calendar helper
        calendar = EventsCalendar(calendar_data)
        
        # Get upcoming events
        upcoming_events = calendar.get_upcoming_events(days=30)
        
        # Check for specific events
        next_earnings = calendar.get_next_earnings()
        next_dividend = calendar.get_next_dividend()
        
        has_upcoming_earnings = next_earnings is not None
        has_upcoming_dividend = next_dividend is not None
        
        # Calculate events impact score (0-100)
        events_score = 0
        
        if has_upcoming_earnings:
            # Higher score for closer earnings
            days_to_earnings = (self._parse_date(next_earnings.get("date")) - datetime.now().date()).days
            if days_to_earnings <= 7:
                events_score += 50  # Very close earnings
            elif days_to_earnings <= 14:
                events_score += 30  # Earnings within two weeks
            else:
                events_score += 15  # Earnings farther out
                
        if has_upcoming_dividend:
            # Higher score for closer ex-div
            days_to_exdiv = (self._parse_date(next_dividend.get("ex_dividend_date")) - datetime.now().date()).days
            if days_to_exdiv <= 7:
                events_score += 30  # Very close ex-div
            elif days_to_exdiv <= 14:
                events_score += 20  # Ex-div within two weeks
            else:
                events_score += 10  # Ex-div farther out
                
        # Add points for any other upcoming events
        for event in upcoming_events:
            if event["type"] not in ["earnings", "dividend_ex", "dividend_payment"]:
                events_score += 10
                
        # Cap at 100
        events_score = min(100, events_score)
        
        return {
            "has_upcoming_earnings": has_upcoming_earnings,
            "has_upcoming_dividend": has_upcoming_dividend,
            "events_score": events_score,
            "events": upcoming_events
        }
    
    def generate_combined_signals(
        self,
        ticker: str,
        ohlcv_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Generate combined signals from price, sentiment, and events data.
        
        Args:
            ticker: Symbol of the company
            ohlcv_df: DataFrame with OHLCV price data
            
        Returns:
            Dictionary with combined signals
        """
        # Generate individual signals
        trend_signals = self.generate_trend_signals(ohlcv_df)
        sentiment_signals = self.generate_sentiment_signals(ticker)
        events_signals = self.generate_events_signals(ticker)
        
        # Define signal weights
        weights = {
            "trend": 0.5,
            "sentiment": 0.3,
            "events": 0.2
        }
        
        # Calculate directional scores (-100 to +100)
        trend_score = 0
        if trend_signals["trend"] == "bullish":
            trend_score = trend_signals["strength"]
        elif trend_signals["trend"] == "bearish":
            trend_score = -trend_signals["strength"]
            
        sentiment_score = 0
        if sentiment_signals["sentiment"] == "bullish":
            sentiment_score = sentiment_signals["confidence"]
        elif sentiment_signals["sentiment"] == "bearish":
            sentiment_score = -sentiment_signals["confidence"]
            
        # Events score is more about volatility than direction
        events_score = events_signals["events_score"]
        
        # Calculate composite score for direction (-100 to +100)
        direction_score = (
            trend_score * weights["trend"] +
            sentiment_score * weights["sentiment"]
        ) / (weights["trend"] + weights["sentiment"])
        
        # Determine overall signal
        if direction_score > 25:
            signal = "bullish"
        elif direction_score < -25:
            signal = "bearish"
        else:
            signal = "neutral"
            
        # Calculate volatility expectation (0-100)
        volatility_expectation = events_score * weights["events"]
        
        # Add momentum component to volatility
        if abs(trend_signals["momentum"]) > 20:
            volatility_expectation += 20
            
        volatility_expectation = min(100, volatility_expectation)
        
        return {
            "ticker": ticker,
            "signal": signal,
            "direction_score": direction_score,
            "volatility_expectation": volatility_expectation,
            "trend": trend_signals,
            "sentiment": sentiment_signals,
            "events": events_signals,
            "asof": datetime.now().isoformat()
        }
    
    def _parse_date(self, date_str: Optional[str]) -> Optional[date]:
        """Parse ISO format date string to date object."""
        if not date_str:
            return None
            
        try:
            if isinstance(date_str, str):
                return datetime.fromisoformat(date_str).date()
            elif isinstance(date_str, (date, datetime)):
                if isinstance(date_str, datetime):
                    return date_str.date()
                return date_str
        except ValueError:
            return None
            
        return None
