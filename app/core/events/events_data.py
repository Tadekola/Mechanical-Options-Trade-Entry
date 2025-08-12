"""
EventsData core implementation.
"""
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from app.adapters.base import EventsDataAdapter


class EventsData:
    """
    Core events data functionality that interfaces with adapters.
    
    This class implements the events data interface required by the application,
    delegating actual data retrieval to the configured adapter.
    """
    
    def __init__(self, adapter: EventsDataAdapter):
        """
        Initialize the events data service with an adapter.
        
        Args:
            adapter: Implementation of EventsDataAdapter to use for data retrieval
        """
        self.adapter = adapter
    
    def get_calendar(self, ticker: str) -> Dict[str, Any]:
        """
        Get earnings calendar, dividend dates, and corporate events.
        
        Args:
            ticker: Symbol of the company
            
        Returns:
            Dictionary with calendar data
        """
        return self.adapter.get_calendar(ticker)
    
    def get_macro(self, lookahead_days: int = 14) -> List[Dict[str, Any]]:
        """
        Get macro economic events calendar.
        
        Args:
            lookahead_days: Number of days to look ahead for events
            
        Returns:
            List of macro economic events
        """
        return self.adapter.get_macro(lookahead_days)


class EventsCalendar:
    """
    Container for company events calendar with helper methods.
    """
    
    def __init__(self, calendar_data: Dict[str, Any]):
        """
        Initialize an events calendar from raw data.
        
        Args:
            calendar_data: Raw calendar data from an adapter
        """
        self.ticker = calendar_data.get("ticker", "")
        self.company_name = calendar_data.get("company_name", "")
        self.earnings = calendar_data.get("earnings", [])
        self.dividends = calendar_data.get("dividends", [])
        self.corporate_events = calendar_data.get("corporate_events", [])
    
    def get_next_earnings(self) -> Optional[Dict[str, Any]]:
        """
        Get the next upcoming earnings event.
        
        Returns:
            Next earnings event or None if not found
        """
        if not self.earnings:
            return None
            
        today = datetime.now().date()
        upcoming_earnings = [
            event for event in self.earnings
            if "date" in event and self._parse_date(event["date"]) >= today
        ]
        
        if not upcoming_earnings:
            return None
            
        return min(upcoming_earnings, key=lambda e: self._parse_date(e["date"]))
    
    def get_next_dividend(self) -> Optional[Dict[str, Any]]:
        """
        Get the next upcoming dividend event.
        
        Returns:
            Next dividend event or None if not found
        """
        if not self.dividends:
            return None
            
        today = datetime.now().date()
        upcoming_dividends = [
            event for event in self.dividends
            if "ex_dividend_date" in event and self._parse_date(event["ex_dividend_date"]) >= today
        ]
        
        if not upcoming_dividends:
            return None
            
        return min(upcoming_dividends, key=lambda e: self._parse_date(e["ex_dividend_date"]))
    
    def get_upcoming_events(self, days: int = 30) -> List[Dict[str, Any]]:
        """
        Get all upcoming events within the specified number of days.
        
        Args:
            days: Number of days to look ahead
            
        Returns:
            List of upcoming events with type information
        """
        today = datetime.now().date()
        cutoff = today + timedelta(days=days)
        
        events = []
        
        # Process earnings
        for event in self.earnings:
            event_date = self._parse_date(event.get("date"))
            if event_date and today <= event_date <= cutoff:
                events.append({
                    "type": "earnings",
                    "date": event.get("date"),
                    "event": f"Earnings {event.get('quarter', '')}",
                    "details": event
                })
                
        # Process dividends
        for event in self.dividends:
            ex_date = self._parse_date(event.get("ex_dividend_date"))
            payment_date = self._parse_date(event.get("payment_date"))
            
            if ex_date and today <= ex_date <= cutoff:
                events.append({
                    "type": "dividend_ex",
                    "date": event.get("ex_dividend_date"),
                    "event": f"Ex-Dividend ${event.get('amount', 0):.2f}",
                    "details": event
                })
                
            if payment_date and today <= payment_date <= cutoff:
                events.append({
                    "type": "dividend_payment",
                    "date": event.get("payment_date"),
                    "event": f"Dividend Payment ${event.get('amount', 0):.2f}",
                    "details": event
                })
                
        # Process corporate events
        for event in self.corporate_events:
            event_date = self._parse_date(event.get("date"))
            if event_date and today <= event_date <= cutoff:
                events.append({
                    "type": event.get("event_type", "corporate"),
                    "date": event.get("date"),
                    "event": event.get("title", "Corporate Event"),
                    "details": event
                })
                
        # Sort by date
        events.sort(key=lambda e: self._parse_date(e["date"]))
        
        return events
    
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


class MacroEvents:
    """
    Container for macro economic events calendar with helper methods.
    """
    
    def __init__(self, events_data: List[Dict[str, Any]]):
        """
        Initialize a macro events calendar from raw data.
        
        Args:
            events_data: Raw macro events data from an adapter
        """
        self.events = events_data
        
    def get_high_impact_events(self) -> List[Dict[str, Any]]:
        """
        Get high-impact macro economic events.
        
        Returns:
            List of high-impact events
        """
        return [
            event for event in self.events 
            if event.get("importance") == "high"
        ]
    
    def get_events_by_category(self, category: str) -> List[Dict[str, Any]]:
        """
        Get macro economic events by category.
        
        Args:
            category: Event category (e.g., 'central_bank', 'inflation', etc.)
            
        Returns:
            List of events in the specified category
        """
        return [
            event for event in self.events 
            if event.get("category") == category
        ]
    
    def get_events_by_date(self, target_date: Union[date, datetime, str]) -> List[Dict[str, Any]]:
        """
        Get macro economic events for a specific date.
        
        Args:
            target_date: Date to filter events by
            
        Returns:
            List of events on the specified date
        """
        # Normalize target date to string for comparison
        if isinstance(target_date, (date, datetime)):
            target_str = target_date.isoformat()[:10]  # Just get the date part
        else:
            target_str = target_date[:10]  # Assume ISO format
            
        return [
            event for event in self.events 
            if event.get("date", "")[:10] == target_str
        ]
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert the events calendar to a DataFrame.
        
        Returns:
            DataFrame representation of the events calendar
        """
        return pd.DataFrame(self.events)
