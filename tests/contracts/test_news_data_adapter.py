"""
Contract tests for news data adapters.

These tests verify that any implementation of the NewsDataAdapter interface
conforms to the expected behavior and returns data in the expected format.
"""
import unittest
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import pytest

from app.adapters.base import NewsDataAdapter
from app.adapters.mock.news_data import MockNewsDataAdapter


class NewsDataAdapterContractTest(ABC):
    """
    Abstract base class for news data adapter contract tests.
    
    Concrete subclasses must implement the create_adapter method to provide
    the specific adapter implementation to test.
    """
    
    @abstractmethod
    def create_adapter(self) -> NewsDataAdapter:
        """Create and return the adapter implementation to test."""
        pass
    
    def setUp(self):
        """Set up the test fixture."""
        self.adapter = self.create_adapter()
        self.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        self.ticker = self.tickers[0]  # Use first ticker for single-ticker tests
        self.start_date = date.today() - timedelta(days=30)
        self.end_date = date.today()
        
    def test_get_news_articles(self):
        """Test that get_news_articles returns data in the expected format."""
        # Get news articles for a single ticker
        articles = self.adapter.get_news_articles(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a list
        self.assertIsInstance(articles, list)
        
        # Check that list is not empty
        self.assertTrue(len(articles) > 0, "Expected news articles to be returned")
        
        # Check article structure
        article = articles[0]
        required_fields = ["id", "title", "summary", "url", "published_date", "source", "sentiment"]
        for field in required_fields:
            self.assertIn(field, article)
            
        # Check field types
        self.assertIsInstance(article["id"], str)
        self.assertIsInstance(article["title"], str)
        self.assertIsInstance(article["summary"], str)
        self.assertIsInstance(article["url"], str)
        self.assertIsInstance(article["published_date"], (datetime, pd.Timestamp, str))
        self.assertIsInstance(article["source"], str)
        
        # Check sentiment structure if present
        if article["sentiment"] is not None:
            self.assertIsInstance(article["sentiment"], dict)
            self.assertIn("score", article["sentiment"])
            self.assertIn("magnitude", article["sentiment"])
            self.assertIsInstance(article["sentiment"]["score"], (int, float))
            self.assertIsInstance(article["sentiment"]["magnitude"], (int, float))
            # Check sentiment score is in range [-1, 1]
            self.assertGreaterEqual(article["sentiment"]["score"], -1)
            self.assertLessEqual(article["sentiment"]["score"], 1)
            
        # Test with multiple tickers
        multi_articles = self.adapter.get_news_articles(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to article lists
        self.assertIsInstance(multi_articles, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_articles)
            ticker_articles = multi_articles[ticker]
            self.assertIsInstance(ticker_articles, list)
            
        # Test with different filters
        filtered_articles = self.adapter.get_news_articles(
            self.ticker,
            self.start_date, 
            self.end_date,
            sources=["Bloomberg", "Reuters"],
            categories=["Earnings", "Markets"],
            min_sentiment=0.2
        )
        
        # Check that result is a list
        self.assertIsInstance(filtered_articles, list)
    
    def test_get_sentiment_data(self):
        """Test that get_sentiment_data returns data in the expected format."""
        # Get sentiment data for a single ticker
        sentiment_data = self.adapter.get_sentiment_data(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a pandas DataFrame
        self.assertIsInstance(sentiment_data, pd.DataFrame)
        
        # Check that DataFrame has required columns
        required_columns = ["date", "sentiment_score", "volume"]
        for column in required_columns:
            self.assertIn(column, sentiment_data.columns)
            
        # Check that DataFrame has data
        self.assertGreater(len(sentiment_data), 0)
        
        # Check that dates are within range
        self.assertTrue((sentiment_data["date"] >= pd.Timestamp(self.start_date)).all())
        self.assertTrue((sentiment_data["date"] <= pd.Timestamp(self.end_date)).all())
        
        # Check that sentiment scores are in range [-1, 1]
        self.assertTrue((sentiment_data["sentiment_score"] >= -1).all())
        self.assertTrue((sentiment_data["sentiment_score"] <= 1).all())
        
        # Check that volume is non-negative
        self.assertTrue((sentiment_data["volume"] >= 0).all())
        
        # Test with multiple tickers
        multi_sentiment = self.adapter.get_sentiment_data(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to DataFrames
        self.assertIsInstance(multi_sentiment, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_sentiment)
            ticker_sentiment = multi_sentiment[ticker]
            self.assertIsInstance(ticker_sentiment, pd.DataFrame)
    
    def test_get_news_summary(self):
        """Test that get_news_summary returns data in the expected format."""
        # Get news summary for a single ticker
        summary = self.adapter.get_news_summary(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a dictionary
        self.assertIsInstance(summary, dict)
        
        # Check that dictionary has required fields
        required_fields = ["ticker", "period_start", "period_end", "overall_sentiment", 
                          "sentiment_trend", "key_topics", "article_count", "summary_text"]
        for field in required_fields:
            self.assertIn(field, summary)
            
        # Check field types
        self.assertEqual(summary["ticker"], self.ticker)
        self.assertIsInstance(summary["period_start"], (date, datetime, pd.Timestamp))
        self.assertIsInstance(summary["period_end"], (date, datetime, pd.Timestamp))
        self.assertIsInstance(summary["overall_sentiment"], dict)
        self.assertIsInstance(summary["sentiment_trend"], str)
        self.assertIsInstance(summary["key_topics"], list)
        self.assertIsInstance(summary["article_count"], int)
        self.assertIsInstance(summary["summary_text"], str)
        
        # Check overall sentiment structure
        self.assertIn("score", summary["overall_sentiment"])
        self.assertIn("magnitude", summary["overall_sentiment"])
        self.assertIsInstance(summary["overall_sentiment"]["score"], (int, float))
        self.assertIsInstance(summary["overall_sentiment"]["magnitude"], (int, float))
        
        # Check sentiment score is in range [-1, 1]
        self.assertGreaterEqual(summary["overall_sentiment"]["score"], -1)
        self.assertLessEqual(summary["overall_sentiment"]["score"], 1)
        
        # Check sentiment trend is valid
        valid_trends = ["improving", "declining", "stable", "mixed"]
        self.assertIn(summary["sentiment_trend"], valid_trends)
        
        # Test with multiple tickers
        multi_summary = self.adapter.get_news_summary(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to summary dictionaries
        self.assertIsInstance(multi_summary, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_summary)
            ticker_summary = multi_summary[ticker]
            self.assertIsInstance(ticker_summary, dict)
    
    def test_get_related_tickers(self):
        """Test that get_related_tickers returns data in the expected format."""
        # Get related tickers for a single ticker
        related = self.adapter.get_related_tickers(self.ticker)
        
        # Check that result is a list
        self.assertIsInstance(related, list)
        
        # Check that each item is a dictionary with required fields
        for ticker_data in related:
            self.assertIsInstance(ticker_data, dict)
            self.assertIn("ticker", ticker_data)
            self.assertIn("name", ticker_data)
            self.assertIn("relationship", ticker_data)
            self.assertIn("relationship_strength", ticker_data)
            
            # Check relationship strength is in range [0, 1]
            self.assertGreaterEqual(ticker_data["relationship_strength"], 0)
            self.assertLessEqual(ticker_data["relationship_strength"], 1)


class TestMockNewsDataAdapter(NewsDataAdapterContractTest, unittest.TestCase):
    """Contract tests for the mock news data adapter."""
    
    def create_adapter(self) -> NewsDataAdapter:
        """Create and return a MockNewsDataAdapter instance."""
        return MockNewsDataAdapter()


if __name__ == "__main__":
    unittest.main()
