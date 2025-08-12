"""
Contract tests for events data adapters.

These tests verify that any implementation of the EventsDataAdapter interface
conforms to the expected behavior and returns data in the expected format.
"""
import unittest
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import pytest

from app.adapters.base import EventsDataAdapter
from app.adapters.mock.events_data import MockEventsDataAdapter


class EventsDataAdapterContractTest(ABC):
    """
    Abstract base class for events data adapter contract tests.
    
    Concrete subclasses must implement the create_adapter method to provide
    the specific adapter implementation to test.
    """
    
    @abstractmethod
    def create_adapter(self) -> EventsDataAdapter:
        """Create and return the adapter implementation to test."""
        pass
    
    def setUp(self):
        """Set up the test fixture."""
        self.adapter = self.create_adapter()
        self.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
        self.ticker = self.tickers[0]  # Use first ticker for single-ticker tests
        self.start_date = date.today()
        self.end_date = date.today() + timedelta(days=90)  # Look ahead 90 days
        
    def test_get_earnings_calendar(self):
        """Test that get_earnings_calendar returns data in the expected format."""
        # Get earnings calendar for a single ticker
        earnings = self.adapter.get_earnings_calendar(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a list
        self.assertIsInstance(earnings, list)
        
        # If there are earnings events, check their structure
        if earnings:
            event = earnings[0]
            required_fields = ["ticker", "company_name", "report_date", "fiscal_quarter", 
                              "fiscal_year", "estimated_eps", "previous_eps", "time_of_day"]
            for field in required_fields:
                self.assertIn(field, event)
                
            # Check field types
            self.assertEqual(event["ticker"], self.ticker)
            self.assertIsInstance(event["company_name"], str)
            self.assertIsInstance(event["report_date"], (date, datetime, pd.Timestamp))
            self.assertIsInstance(event["fiscal_quarter"], (int, str))
            self.assertIsInstance(event["fiscal_year"], (int, str))
            if event["estimated_eps"] is not None:
                self.assertIsInstance(event["estimated_eps"], (int, float))
            if event["previous_eps"] is not None:
                self.assertIsInstance(event["previous_eps"], (int, float))
            if event["time_of_day"] is not None:
                self.assertIn(event["time_of_day"], ["before_market", "after_market", "during_market", "not_specified"])
                
            # Check that report date is within requested range
            self.assertGreaterEqual(event["report_date"], self.start_date)
            self.assertLessEqual(event["report_date"], self.end_date)
            
        # Test with multiple tickers
        multi_earnings = self.adapter.get_earnings_calendar(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to earnings lists
        self.assertIsInstance(multi_earnings, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_earnings)
            ticker_earnings = multi_earnings[ticker]
            self.assertIsInstance(ticker_earnings, list)
    
    def test_get_dividend_calendar(self):
        """Test that get_dividend_calendar returns data in the expected format."""
        # Get dividend calendar for a single ticker
        dividends = self.adapter.get_dividend_calendar(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a list
        self.assertIsInstance(dividends, list)
        
        # If there are dividend events, check their structure
        if dividends:
            event = dividends[0]
            required_fields = ["ticker", "company_name", "ex_date", "payment_date", 
                              "record_date", "amount", "dividend_type", "frequency"]
            for field in required_fields:
                self.assertIn(field, event)
                
            # Check field types
            self.assertEqual(event["ticker"], self.ticker)
            self.assertIsInstance(event["company_name"], str)
            self.assertIsInstance(event["ex_date"], (date, datetime, pd.Timestamp, type(None)))
            self.assertIsInstance(event["payment_date"], (date, datetime, pd.Timestamp, type(None)))
            self.assertIsInstance(event["record_date"], (date, datetime, pd.Timestamp, type(None)))
            self.assertIsInstance(event["amount"], (int, float))
            self.assertIsInstance(event["dividend_type"], str)
            self.assertIsInstance(event["frequency"], str)
            
            # Check that ex_date is within requested range if present
            if event["ex_date"] is not None:
                self.assertGreaterEqual(event["ex_date"], self.start_date)
                self.assertLessEqual(event["ex_date"], self.end_date)
                
        # Test with multiple tickers
        multi_dividends = self.adapter.get_dividend_calendar(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to dividend lists
        self.assertIsInstance(multi_dividends, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_dividends)
            ticker_dividends = multi_dividends[ticker]
            self.assertIsInstance(ticker_dividends, list)
    
    def test_get_splits_calendar(self):
        """Test that get_splits_calendar returns data in the expected format."""
        # Get splits calendar for a single ticker
        splits = self.adapter.get_splits_calendar(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a list
        self.assertIsInstance(splits, list)
        
        # If there are split events, check their structure
        if splits:
            event = splits[0]
            required_fields = ["ticker", "company_name", "ex_date", "ratio", "description"]
            for field in required_fields:
                self.assertIn(field, event)
                
            # Check field types
            self.assertEqual(event["ticker"], self.ticker)
            self.assertIsInstance(event["company_name"], str)
            self.assertIsInstance(event["ex_date"], (date, datetime, pd.Timestamp))
            self.assertIsInstance(event["ratio"], (int, float, str))
            self.assertIsInstance(event["description"], str)
            
            # Check that ex_date is within requested range
            self.assertGreaterEqual(event["ex_date"], self.start_date)
            self.assertLessEqual(event["ex_date"], self.end_date)
                
        # Test with multiple tickers
        multi_splits = self.adapter.get_splits_calendar(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to split lists
        self.assertIsInstance(multi_splits, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_splits)
            ticker_splits = multi_splits[ticker]
            self.assertIsInstance(ticker_splits, list)
    
    def test_get_corporate_events_calendar(self):
        """Test that get_corporate_events_calendar returns data in the expected format."""
        # Get corporate events calendar for a single ticker
        events = self.adapter.get_corporate_events_calendar(self.ticker, self.start_date, self.end_date)
        
        # Check that result is a list
        self.assertIsInstance(events, list)
        
        # If there are corporate events, check their structure
        if events:
            event = events[0]
            required_fields = ["ticker", "company_name", "event_date", "event_type", "description"]
            for field in required_fields:
                self.assertIn(field, event)
                
            # Check field types
            self.assertEqual(event["ticker"], self.ticker)
            self.assertIsInstance(event["company_name"], str)
            self.assertIsInstance(event["event_date"], (date, datetime, pd.Timestamp))
            self.assertIsInstance(event["event_type"], str)
            self.assertIsInstance(event["description"], str)
            
            # Check that event_date is within requested range
            self.assertGreaterEqual(event["event_date"], self.start_date)
            self.assertLessEqual(event["event_date"], self.end_date)
                
        # Test with multiple tickers
        multi_events = self.adapter.get_corporate_events_calendar(self.tickers, self.start_date, self.end_date)
        
        # Check that result is a dictionary mapping tickers to event lists
        self.assertIsInstance(multi_events, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_events)
            ticker_events = multi_events[ticker]
            self.assertIsInstance(ticker_events, list)
    
    def test_get_company_events_calendar(self):
        """Test that get_company_events_calendar returns data in the expected format."""
        # Get company events calendar for a single ticker
        calendar = self.adapter.get_company_events_calendar(self.ticker)
        
        # Check that result is a dictionary
        self.assertIsInstance(calendar, dict)
        
        # Check that dictionary has required keys
        self.assertIn("earnings", calendar)
        self.assertIn("dividends", calendar)
        self.assertIn("splits", calendar)
        self.assertIn("corporate_events", calendar)
        
        # Check earnings section
        earnings = calendar["earnings"]
        if earnings:
            self.assertIn("next_date", earnings)
            self.assertIn("estimated_eps", earnings)
            self.assertIn("previous_eps", earnings)
            
        # Check dividends section
        dividends = calendar["dividends"]
        if dividends:
            self.assertIn("next_ex_date", dividends)
            self.assertIn("next_amount", dividends)
            
        # Check splits section
        splits = calendar["splits"]
        self.assertIsInstance(splits, list)
        
        # Check corporate events section
        corporate_events = calendar["corporate_events"]
        self.assertIsInstance(corporate_events, list)
        
        # Test with multiple tickers
        multi_calendar = self.adapter.get_company_events_calendar(self.tickers)
        
        # Check that result is a dictionary mapping tickers to calendar dictionaries
        self.assertIsInstance(multi_calendar, dict)
        for ticker in self.tickers:
            self.assertIn(ticker, multi_calendar)
            ticker_calendar = multi_calendar[ticker]
            self.assertIsInstance(ticker_calendar, dict)
    
    def test_get_economic_calendar(self):
        """Test that get_economic_calendar returns data in the expected format."""
        # Get economic calendar
        events = self.adapter.get_economic_calendar(self.start_date, self.end_date)
        
        # Check that result is a list
        self.assertIsInstance(events, list)
        
        # If there are economic events, check their structure
        if events:
            event = events[0]
            required_fields = ["date", "time", "event_name", "country", "importance", 
                              "actual", "forecast", "previous"]
            for field in required_fields:
                self.assertIn(field, event)
                
            # Check field types
            self.assertIsInstance(event["date"], (date, datetime, pd.Timestamp))
            self.assertIsInstance(event["event_name"], str)
            self.assertIsInstance(event["country"], str)
            self.assertIsInstance(event["importance"], str)
            
            # Check that date is within requested range
            event_date = event["date"]
            if isinstance(event_date, datetime):
                event_date = event_date.date()
            self.assertGreaterEqual(event_date, self.start_date)
            self.assertLessEqual(event_date, self.end_date)
                
        # Test with filters
        filtered_events = self.adapter.get_economic_calendar(
            self.start_date, 
            self.end_date,
            countries=["US", "EU"],
            importance=["high"]
        )
        
        # Check that result is a list
        self.assertIsInstance(filtered_events, list)
        
        # If there are filtered events, check they match the filters
        for event in filtered_events:
            if "importance" in event and event["importance"] is not None:
                self.assertEqual(event["importance"].lower(), "high")
            if "country" in event and event["country"] is not None:
                self.assertIn(event["country"], ["US", "EU"])
    
    def test_get_market_holidays(self):
        """Test that get_market_holidays returns data in the expected format."""
        # Get market holidays
        year = date.today().year
        holidays = self.adapter.get_market_holidays(year)
        
        # Check that result is a list
        self.assertIsInstance(holidays, list)
        
        # If there are holidays, check their structure
        if holidays:
            holiday = holidays[0]
            required_fields = ["date", "name", "status"]
            for field in required_fields:
                self.assertIn(field, event)
                
            # Check field types
            self.assertIsInstance(holiday["date"], (date, datetime, pd.Timestamp))
            self.assertIsInstance(holiday["name"], str)
            self.assertIsInstance(holiday["status"], str)
            
            # Check that holiday date is in the specified year
            holiday_date = holiday["date"]
            if isinstance(holiday_date, datetime):
                holiday_date = holiday_date.date()
            self.assertEqual(holiday_date.year, year)
                
        # Test with a different year
        next_year = year + 1
        next_year_holidays = self.adapter.get_market_holidays(next_year)
        
        # Check that result is a list
        self.assertIsInstance(next_year_holidays, list)


class TestMockEventsDataAdapter(EventsDataAdapterContractTest, unittest.TestCase):
    """Contract tests for the mock events data adapter."""
    
    def create_adapter(self) -> EventsDataAdapter:
        """Create and return a MockEventsDataAdapter instance."""
        return MockEventsDataAdapter()


if __name__ == "__main__":
    unittest.main()
