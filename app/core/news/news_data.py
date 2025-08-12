"""
NewsData core implementation.
"""
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Union

from app.adapters.base import NewsDataAdapter


class NewsData:
    """
    Core news data functionality that interfaces with adapters.
    
    This class implements the news data interface required by the application,
    delegating actual data retrieval to the configured adapter.
    """
    
    def __init__(self, adapter: NewsDataAdapter):
        """
        Initialize the news data service with an adapter.
        
        Args:
            adapter: Implementation of NewsDataAdapter to use for data retrieval
        """
        self.adapter = adapter
    
    def get_signals(
        self, 
        tickers: List[str], 
        start: Optional[Union[date, datetime, str]] = None, 
        end: Optional[Union[date, datetime, str]] = None
    ) -> Dict[str, Any]:
        """
        Get sentiment signals for the specified tickers.
        
        Args:
            tickers: List of ticker symbols
            start: Start date for the signals (optional)
            end: End date for the signals (optional)
            
        Returns:
            Dictionary mapping tickers to sentiment data
        """
        return self.adapter.get_signals(tickers, start, end)
    
    def get_company_news(
        self, 
        ticker: str, 
        start: Optional[Union[date, datetime, str]] = None,
        end: Optional[Union[date, datetime, str]] = None, 
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get news articles for the specified company.
        
        Args:
            ticker: Symbol of the company
            start: Start date for the news (optional)
            end: End date for the news (optional)
            limit: Maximum number of news items to retrieve
            
        Returns:
            List of news articles
        """
        return self.adapter.get_company_news(ticker, start, end, limit)


class SentimentAnalyzer:
    """
    Analyzer for news sentiment with aggregation and trend detection.
    """
    
    def analyze_sentiment_trend(
        self, 
        news_data: List[Dict[str, Any]], 
        window: int = 7
    ) -> Dict[str, Any]:
        """
        Analyze sentiment trend from news data.
        
        Args:
            news_data: List of news articles with sentiment scores
            window: Rolling window size in days for trend analysis
            
        Returns:
            Dictionary with sentiment metrics and trends
        """
        if not news_data:
            return {
                "avg_sentiment": None,
                "sentiment_trend": "neutral",
                "volume_trend": "stable",
                "key_topics": []
            }
            
        # Extract sentiment scores
        scores = [item.get("sentiment_score", 0) for item in news_data if "sentiment_score" in item]
        
        if not scores:
            return {
                "avg_sentiment": None,
                "sentiment_trend": "neutral",
                "volume_trend": "stable",
                "key_topics": []
            }
            
        # Calculate average sentiment
        avg_sentiment = sum(scores) / len(scores)
        
        # Determine sentiment trend
        if avg_sentiment > 0.2:
            sentiment_trend = "bullish"
        elif avg_sentiment < -0.2:
            sentiment_trend = "bearish"
        else:
            sentiment_trend = "neutral"
            
        # Analyze volume trend
        # Group by date and count articles per day
        daily_counts = {}
        for item in news_data:
            if "published_date" in item:
                pub_date = item["published_date"]
                if isinstance(pub_date, (date, datetime)):
                    pub_date = pub_date.isoformat()[:10]  # Get just the date part
                elif isinstance(pub_date, str):
                    pub_date = pub_date[:10]  # Assume ISO format
                
                if pub_date in daily_counts:
                    daily_counts[pub_date] += 1
                else:
                    daily_counts[pub_date] = 1
        
        # Determine if volume is increasing, decreasing or stable
        if len(daily_counts) >= 2:
            dates = sorted(daily_counts.keys())
            recent_avg = sum(daily_counts[d] for d in dates[-min(window, len(dates)):]) / min(window, len(dates))
            older_avg = sum(daily_counts[d] for d in dates[:min(window, len(dates))]) / min(window, len(dates))
            
            if recent_avg > older_avg * 1.2:
                volume_trend = "increasing"
            elif recent_avg < older_avg * 0.8:
                volume_trend = "decreasing"
            else:
                volume_trend = "stable"
        else:
            volume_trend = "stable"
            
        # Extract key topics
        topics = {}
        for item in news_data:
            if "topics" in item and isinstance(item["topics"], list):
                for topic in item["topics"]:
                    if topic in topics:
                        topics[topic] += 1
                    else:
                        topics[topic] = 1
                        
        # Get top topics
        key_topics = sorted(topics.items(), key=lambda x: x[1], reverse=True)[:5]
        key_topics = [topic for topic, count in key_topics]
        
        return {
            "avg_sentiment": round(avg_sentiment, 2),
            "sentiment_trend": sentiment_trend,
            "volume_trend": volume_trend,
            "key_topics": key_topics
        }
