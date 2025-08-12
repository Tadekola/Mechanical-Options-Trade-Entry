"""
Mock events data adapter implementation.
"""
from datetime import date, datetime, timedelta
import random
from typing import Any, Dict, List, Optional, Union

import numpy as np

from app.adapters.base import EventsDataAdapter


class MockEventsDataAdapter(EventsDataAdapter):
    """Mock implementation of EventsDataAdapter for development and testing."""
    
    def __init__(self):
        """Initialize the mock events data adapter."""
        self.seed = 42
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Cache for generated data
        self._calendar_cache = {}
        self._macro_cache = {}
        
        # Company details for realistic event generation
        self._company_details = {
            "SPY": {"name": "SPDR S&P 500 ETF", "type": "etf", "sector": "broad_market"},
            "QQQ": {"name": "Invesco QQQ Trust", "type": "etf", "sector": "technology"},
            "IWM": {"name": "iShares Russell 2000 ETF", "type": "etf", "sector": "small_cap"},
            "DIA": {"name": "SPDR Dow Jones Industrial Average ETF", "type": "etf", "sector": "large_cap"},
            "XLF": {"name": "Financial Select Sector SPDR Fund", "type": "etf", "sector": "financials"},
            "XLE": {"name": "Energy Select Sector SPDR Fund", "type": "etf", "sector": "energy"},
            "XLK": {"name": "Technology Select Sector SPDR Fund", "type": "etf", "sector": "technology"},
            "AAPL": {"name": "Apple Inc.", "type": "stock", "sector": "technology"},
            "MSFT": {"name": "Microsoft Corporation", "type": "stock", "sector": "technology"},
            "AMZN": {"name": "Amazon.com, Inc.", "type": "stock", "sector": "consumer_cyclical"},
            "GOOGL": {"name": "Alphabet Inc.", "type": "stock", "sector": "communication_services"},
            "META": {"name": "Meta Platforms, Inc.", "type": "stock", "sector": "communication_services"},
            "TSLA": {"name": "Tesla, Inc.", "type": "stock", "sector": "consumer_cyclical"},
            "NVDA": {"name": "NVIDIA Corporation", "type": "stock", "sector": "technology"},
            "JPM": {"name": "JPMorgan Chase & Co.", "type": "stock", "sector": "financials"},
            "V": {"name": "Visa Inc.", "type": "stock", "sector": "financials"},
            "UVXY": {"name": "ProShares Ultra VIX Short-Term Futures ETF", "type": "etp", "sector": "volatility"},
            "VXX": {"name": "iPath Series B S&P 500 VIX Short-Term Futures ETN", "type": "etp", "sector": "volatility"}
        }

    def get_calendar(self, ticker: str) -> Dict[str, Any]:
        """Get earnings calendar, dividend dates, and corporate events."""
        if ticker not in self._company_details:
            return {
                "ticker": ticker,
                "earnings": [],
                "dividends": [],
                "corporate_events": []
            }
            
        # Use cache if available
        if ticker in self._calendar_cache:
            return self._calendar_cache[ticker]
            
        # Get ticker details
        company = self._company_details.get(ticker, {"type": "stock", "sector": "unknown"})
        
        # Generate calendar data
        today = datetime.now().date()
        
        result = {
            "ticker": ticker,
            "company_name": company["name"],
            "earnings": self._generate_earnings_dates(ticker, company, today),
            "dividends": self._generate_dividend_dates(ticker, company, today),
            "corporate_events": self._generate_corporate_events(ticker, company, today)
        }
        
        # Cache the result
        self._calendar_cache[ticker] = result
        
        return result

    def get_macro(self, lookahead_days: int = 14) -> List[Dict[str, Any]]:
        """Get macro economic events calendar."""
        # Use cache if available
        cache_key = f"macro_{lookahead_days}"
        if cache_key in self._macro_cache:
            return self._macro_cache[cache_key]
            
        # Generate macro event data
        today = datetime.now().date()
        end_date = today + timedelta(days=lookahead_days)
        
        # Generate calendar of events
        events = []
        
        # Fixed schedule events (like FOMC)
        fomc_dates = self._generate_fomc_dates(today, end_date)
        for event_date in fomc_dates:
            events.append({
                "event": "FOMC Meeting",
                "category": "central_bank",
                "date": event_date.isoformat(),
                "time": "14:00:00",  # 2pm Eastern time
                "importance": "high",
                "description": "Federal Reserve Federal Open Market Committee Meeting"
            })
        
        # Monthly economic data releases
        events.extend(self._generate_economic_releases(today, end_date))
        
        # Weekly reports
        events.extend(self._generate_weekly_reports(today, end_date))
        
        # Sort by date
        events.sort(key=lambda x: x["date"])
        
        # Cache the result
        self._macro_cache[cache_key] = events
        
        return events

    def _generate_earnings_dates(
        self, 
        ticker: str, 
        company: Dict[str, str], 
        today: date
    ) -> List[Dict[str, Any]]:
        """Generate realistic earnings dates for a company."""
        # ETFs and ETPs don't have earnings reports
        if company["type"] in ["etf", "etp"]:
            return []
            
        # Set ticker-specific seed for consistent but varied results
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        random.seed(ticker_seed)
        
        # Generate next earnings date (typically 30-90 days in the future)
        days_to_next_earnings = random.randint(30, 90)
        next_earnings_date = today + timedelta(days=days_to_next_earnings)
        
        # Make it a weekday (Mon-Thu, avoid Fridays for earnings)
        while next_earnings_date.weekday() >= 4:  # 4 is Friday
            next_earnings_date += timedelta(days=1)
            
        # Generate last earnings date (typically 90 days before next)
        last_earnings_date = next_earnings_date - timedelta(days=random.randint(85, 95))
        
        # Determine if before or after market
        time_options = ["before_market", "after_market"]
        release_time = random.choice(time_options)
        
        # Reset random seed
        random.seed(self.seed)
        
        return [
            {
                "date": next_earnings_date.isoformat(),
                "confirmed": False,
                "time": release_time,
                "eps_estimate": round(random.uniform(0.5, 3.0), 2),
                "quarter": f"Q{(next_earnings_date.month - 1) // 3 + 1} {next_earnings_date.year}"
            },
            {
                "date": last_earnings_date.isoformat(),
                "confirmed": True,
                "time": release_time,
                "eps_estimate": round(random.uniform(0.5, 3.0), 2),
                "eps_actual": round(random.uniform(0.5, 3.0), 2),
                "surprise_percent": round(random.uniform(-10, 15), 1),
                "quarter": f"Q{(last_earnings_date.month - 1) // 3 + 1} {last_earnings_date.year}"
            }
        ]

    def _generate_dividend_dates(
        self, 
        ticker: str, 
        company: Dict[str, str], 
        today: date
    ) -> List[Dict[str, Any]]:
        """Generate realistic dividend dates for a company or fund."""
        # Some types of securities don't pay dividends
        if company["type"] == "etp" or ticker == "TSLA":  # Tesla doesn't pay dividends
            return []
            
        # Set ticker-specific seed for consistent but varied results
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        random.seed(ticker_seed)
        
        # Determine if this security pays dividends
        if random.random() > 0.8 and company["type"] == "stock":
            # 20% of stocks don't pay dividends in our mock universe
            return []
            
        # Determine dividend frequency (quarterly for most US stocks/ETFs)
        frequency = "quarterly"
        
        # Generate dividend amount
        if company["type"] == "etf":
            div_yield = random.uniform(0.01, 0.03)  # 1-3% yield
            div_amount = round(100 * div_yield / 4, 3)  # Assuming $100 price, quarterly
        else:  # stock
            div_yield = random.uniform(0.005, 0.04)  # 0.5-4% yield
            div_amount = round(100 * div_yield / 4, 2)  # Assuming $100 price, quarterly
            
        # Generate next ex-dividend date (15-60 days in the future)
        days_to_next_ex_div = random.randint(15, 60)
        next_ex_div_date = today + timedelta(days=days_to_next_ex_div)
        
        # Make it a weekday
        while next_ex_div_date.weekday() >= 5:  # 5 is Saturday
            next_ex_div_date += timedelta(days=1)
            
        # Generate payment date (2 weeks after ex-div)
        next_payment_date = next_ex_div_date + timedelta(days=14)
        
        # Last ex-div date (about 3 months ago)
        last_ex_div_date = next_ex_div_date - timedelta(days=random.randint(85, 95))
        last_payment_date = last_ex_div_date + timedelta(days=14)
        
        # Reset random seed
        random.seed(self.seed)
        
        return [
            {
                "amount": div_amount,
                "ex_dividend_date": next_ex_div_date.isoformat(),
                "payment_date": next_payment_date.isoformat(),
                "record_date": (next_ex_div_date + timedelta(days=1)).isoformat(),
                "frequency": frequency
            },
            {
                "amount": div_amount,
                "ex_dividend_date": last_ex_div_date.isoformat(),
                "payment_date": last_payment_date.isoformat(),
                "record_date": (last_ex_div_date + timedelta(days=1)).isoformat(),
                "frequency": frequency
            }
        ]

    def _generate_corporate_events(
        self, 
        ticker: str, 
        company: Dict[str, str], 
        today: date
    ) -> List[Dict[str, Any]]:
        """Generate realistic corporate events for a company."""
        # ETFs and ETPs typically don't have corporate events
        if company["type"] in ["etf", "etp"]:
            return []
            
        # Set ticker-specific seed for consistent but varied results
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        random.seed(ticker_seed)
        
        events = []
        
        # Randomly decide if we have a corporate event
        if random.random() < 0.3:  # 30% chance of having an event
            # Types of events
            event_types = ["conference", "investor_day", "product_launch"]
            event_type = random.choice(event_types)
            
            # Generate event date (10-120 days in the future)
            days_to_event = random.randint(10, 120)
            event_date = today + timedelta(days=days_to_event)
            
            # Make it a weekday
            while event_date.weekday() >= 5:  # 5 is Saturday
                event_date += timedelta(days=1)
                
            # Create event details
            if event_type == "conference":
                events.append({
                    "event_type": "conference",
                    "title": f"{company['name']} at Industry Conference",
                    "date": event_date.isoformat(),
                    "description": f"Management presentation at financial conference"
                })
            elif event_type == "investor_day":
                events.append({
                    "event_type": "investor_day",
                    "title": f"{company['name']} Investor Day",
                    "date": event_date.isoformat(),
                    "description": "Annual investor day with management presentations and financial outlook"
                })
            else:  # product_launch
                events.append({
                    "event_type": "product_launch",
                    "title": f"{company['name']} Product Announcement",
                    "date": event_date.isoformat(),
                    "description": "Launch of new products and services"
                })
        
        # Stock splits (rare)
        if random.random() < 0.05:  # 5% chance
            days_to_split = random.randint(30, 180)
            split_date = today + timedelta(days=days_to_split)
            
            # Make it a weekday
            while split_date.weekday() >= 5:
                split_date += timedelta(days=1)
                
            split_ratios = ["2:1", "3:1", "4:1", "5:1", "3:2"]
            
            events.append({
                "event_type": "stock_split",
                "title": f"{company['name']} Stock Split",
                "date": split_date.isoformat(),
                "ratio": random.choice(split_ratios),
                "description": f"Stock split announcement"
            })
        
        # Reset random seed
        random.seed(self.seed)
        
        return events

    def _generate_fomc_dates(self, start_date: date, end_date: date) -> List[date]:
        """Generate FOMC meeting dates within a date range."""
        # Simplified FOMC schedule (typically 8 meetings per year)
        # In reality, these are scheduled well in advance
        
        # For simulation, we'll use the approximate schedule
        fomc_months = [1, 3, 5, 6, 7, 9, 11, 12]  # Approximate months when FOMC meetings occur
        
        fomc_dates = []
        
        # Check each month in the range
        current_month = start_date.month
        current_year = start_date.year
        
        while current_year < end_date.year or (current_year == end_date.year and current_month <= end_date.month):
            if current_month in fomc_months:
                # FOMC meetings typically occur mid-month
                meeting_day = 15
                
                # Make sure it's a weekday
                meeting_date = date(current_year, current_month, meeting_day)
                while meeting_date.weekday() >= 5:  # 5 is Saturday
                    meeting_day += 1
                    meeting_date = date(current_year, current_month, meeting_day)
                    
                # Only include if it's within our date range
                if start_date <= meeting_date <= end_date:
                    fomc_dates.append(meeting_date)
            
            # Move to next month
            current_month += 1
            if current_month > 12:
                current_month = 1
                current_year += 1
                
        return fomc_dates

    def _generate_economic_releases(self, start_date: date, end_date: date) -> List[Dict[str, Any]]:
        """Generate economic data release dates within a range."""
        events = []
        
        # Typical monthly economic indicators
        indicators = [
            {
                "name": "CPI (Consumer Price Index)",
                "category": "inflation",
                "importance": "high",
                "day_of_month": 13,
                "time": "08:30:00",
                "description": "Key inflation indicator measuring changes in prices paid by consumers for goods and services"
            },
            {
                "name": "PPI (Producer Price Index)",
                "category": "inflation",
                "importance": "medium",
                "day_of_month": 11,
                "time": "08:30:00",
                "description": "Measures average change in selling prices received by domestic producers for their output"
            },
            {
                "name": "Nonfarm Payrolls",
                "category": "employment",
                "importance": "high",
                "day_of_month": 1,  # First Friday of the month
                "time": "08:30:00",
                "description": "Measures the number of jobs added or lost in the U.S. economy"
            },
            {
                "name": "Retail Sales",
                "category": "consumer",
                "importance": "medium",
                "day_of_month": 15,
                "time": "08:30:00",
                "description": "Measures the total receipts at stores that sell merchandise and related services to final consumers"
            },
            {
                "name": "GDP",
                "category": "economic_growth",
                "importance": "high",
                "day_of_month": 28,
                "time": "08:30:00",
                "description": "Comprehensive measure of U.S. economic activity"
            }
        ]
        
        # Generate dates for each indicator
        current_month = start_date.month
        current_year = start_date.year
        
        while current_year < end_date.year or (current_year == end_date.year and current_month <= end_date.month):
            for indicator in indicators:
                # Special case for Nonfarm Payrolls (first Friday)
                if indicator["name"] == "Nonfarm Payrolls":
                    # Get first day of month
                    first_day = date(current_year, current_month, 1)
                    # Find first Friday
                    days_to_add = (4 - first_day.weekday()) % 7
                    release_date = first_day + timedelta(days=days_to_add)
                else:
                    # Use the specified day of month
                    try:
                        release_date = date(current_year, current_month, indicator["day_of_month"])
                    except ValueError:
                        # Handle months with fewer days
                        if current_month == 2:  # February
                            release_date = date(current_year, current_month, 28)
                        else:
                            release_date = date(current_year, current_month, 30)
                
                # Make sure it's a weekday
                while release_date.weekday() >= 5:  # 5 is Saturday
                    release_date += timedelta(days=1)
                
                # Only include if it's within our date range
                if start_date <= release_date <= end_date:
                    events.append({
                        "event": indicator["name"],
                        "category": indicator["category"],
                        "date": release_date.isoformat(),
                        "time": indicator["time"],
                        "importance": indicator["importance"],
                        "description": indicator["description"]
                    })
            
            # Move to next month
            current_month += 1
            if current_month > 12:
                current_month = 1
                current_year += 1
                
        return events

    def _generate_weekly_reports(self, start_date: date, end_date: date) -> List[Dict[str, Any]]:
        """Generate weekly economic report dates within a range."""
        events = []
        
        # Weekly reports
        reports = [
            {
                "name": "Initial Jobless Claims",
                "category": "employment",
                "importance": "medium",
                "weekday": 3,  # Thursday
                "time": "08:30:00",
                "description": "Number of new unemployment insurance claims filed by individuals seeking to receive benefits"
            },
            {
                "name": "EIA Petroleum Status Report",
                "category": "energy",
                "importance": "low",
                "weekday": 2,  # Wednesday
                "time": "10:30:00",
                "description": "Weekly report on petroleum inventories in the U.S."
            }
        ]
        
        # Start from the first day in the range
        current_date = start_date
        
        # For each week in the range
        while current_date <= end_date:
            for report in reports:
                # Calculate the day of the week for this report
                days_to_add = (report["weekday"] - current_date.weekday()) % 7
                report_date = current_date + timedelta(days=days_to_add)
                
                # Only include if it's within our date range
                if start_date <= report_date <= end_date:
                    events.append({
                        "event": report["name"],
                        "category": report["category"],
                        "date": report_date.isoformat(),
                        "time": report["time"],
                        "importance": report["importance"],
                        "description": report["description"]
                    })
            
            # Move to next week
            current_date += timedelta(days=7)
                
        return events
