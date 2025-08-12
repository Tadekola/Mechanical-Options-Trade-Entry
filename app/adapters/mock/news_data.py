"""
Mock news data adapter implementation.
"""
from datetime import date, datetime, timedelta
import random
from typing import Any, Dict, List, Optional, Union

import numpy as np

from app.adapters.base import NewsDataAdapter


class MockNewsDataAdapter(NewsDataAdapter):
    """Mock implementation of NewsDataAdapter for development and testing."""
    
    def __init__(self):
        """Initialize the mock news data adapter."""
        self.seed = 42
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Cache for generated data
        self._signals_cache = {}
        self._news_cache = {}
        
        # News templates for different sectors
        self._news_templates = self._get_news_templates()
        
        # Company details for realistic news generation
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

    def get_signals(self, ticker: str, lookback_days: int = 7) -> Dict[str, Any]:
        """Get sentiment signals for the specified ticker."""
        if ticker not in self._company_details:
            return {
                "ticker": ticker,
                "sentiment": {
                    "score": 0,
                    "magnitude": 0,
                    "trend": "neutral"
                },
                "volume": {
                    "score": 0,
                    "trend": "unchanged"
                },
                "buzz": {
                    "articles_count": 0,
                    "weekly_average": 0
                }
            }
            
        # Use cache if available
        cache_key = f"{ticker}_{lookback_days}"
        if cache_key in self._signals_cache:
            return self._signals_cache[cache_key]
            
        # Get ticker details
        company = self._company_details.get(ticker, {"type": "stock", "sector": "unknown"})
        
        # Generate sentiment based on ticker type/sector
        sentiment_base = self._get_base_sentiment(ticker, company)
        
        # Add some randomness to sentiment
        sentiment_score = sentiment_base + random.uniform(-0.3, 0.3)
        sentiment_score = max(-1.0, min(1.0, sentiment_score))  # Clamp to [-1, 1]
        
        # Sentiment magnitude (how strong the sentiment is)
        magnitude = random.uniform(0.5, 1.0) * abs(sentiment_score) + 0.3
        magnitude = min(1.0, magnitude)
        
        # Determine sentiment trend
        if sentiment_score > 0.3:
            trend = "positive"
        elif sentiment_score < -0.3:
            trend = "negative"
        else:
            trend = "neutral"
            
        # News volume
        base_volume = self._get_base_volume(ticker, company)
        volume_score = base_volume + random.uniform(-0.2, 0.2)
        volume_score = max(0.1, min(1.0, volume_score))
        
        # Volume trend
        if volume_score > 0.7:
            volume_trend = "high"
        elif volume_score > 0.4:
            volume_trend = "moderate"
        else:
            volume_trend = "low"
            
        # Article counts
        if company["type"] in ["etf", "etp"]:
            base_count = int(5 * volume_score)
        else:
            base_count = int(20 * volume_score)
            
        articles_count = max(1, base_count + random.randint(-3, 3))
        weekly_average = max(1, articles_count - random.randint(-2, 2))
        
        result = {
            "ticker": ticker,
            "sentiment": {
                "score": round(sentiment_score, 2),
                "magnitude": round(magnitude, 2),
                "trend": trend
            },
            "volume": {
                "score": round(volume_score, 2),
                "trend": volume_trend
            },
            "buzz": {
                "articles_count": articles_count,
                "weekly_average": weekly_average
            },
            "topics": self._generate_topics(ticker, company)
        }
        
        # Cache the result
        self._signals_cache[cache_key] = result
        
        return result

    def get_company_news(self, ticker: str, lookback_days: int = 3) -> List[Dict[str, Any]]:
        """Get company news for the specified ticker."""
        if ticker not in self._company_details:
            return []
            
        # Use cache if available
        cache_key = f"{ticker}_{lookback_days}"
        if cache_key in self._news_cache:
            return self._news_cache[cache_key]
            
        # Get ticker details
        company = self._company_details.get(ticker, {"type": "stock", "sector": "unknown"})
        
        # Get sentiment signals for buzz/volume info
        signals = self.get_signals(ticker, lookback_days)
        
        # Number of news items to generate
        news_count = min(signals["buzz"]["articles_count"], 15)  # Cap at 15 articles
        
        # Generate news items
        news_items = []
        for i in range(news_count):
            # Generate a date within lookback period
            days_ago = random.randint(0, lookback_days - 1)
            news_date = (datetime.now() - timedelta(days=days_ago))
            
            # Add hours and minutes
            news_date = news_date.replace(
                hour=random.randint(8, 20),
                minute=random.randint(0, 59),
                second=random.randint(0, 59)
            )
            
            # Generate news content
            news_item = self._generate_news_item(ticker, company, news_date)
            news_items.append(news_item)
        
        # Sort by date, most recent first
        news_items.sort(key=lambda x: x["datetime"], reverse=True)
        
        # Cache the result
        self._news_cache[cache_key] = news_items
        
        return news_items

    def _get_base_sentiment(self, ticker: str, company: Dict[str, str]) -> float:
        """Get base sentiment score for a ticker based on its characteristics."""
        # Set ticker-specific seed for consistent but varied results
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        random.seed(ticker_seed)
        
        # Base sentiment varies by sector
        sector = company["sector"]
        
        # These are baseline sentiments that can be adjusted
        sector_sentiment = {
            "technology": 0.4,
            "communication_services": 0.3,
            "consumer_cyclical": 0.2,
            "financials": 0.1,
            "energy": 0.0,
            "broad_market": 0.2,
            "small_cap": 0.1,
            "large_cap": 0.2,
            "volatility": -0.2,
            "unknown": 0.0
        }
        
        # Get base sentiment from sector
        base = sector_sentiment.get(sector, 0.0)
        
        # Specific ticker adjustments
        if ticker == "AAPL":
            base += 0.2  # Apple tends to have positive coverage
        elif ticker == "TSLA":
            base += random.uniform(-0.4, 0.4)  # Tesla has volatile sentiment
        elif ticker in ["VXX", "UVXY"]:
            base -= 0.2  # Volatility products often have negative sentiment
            
        # Reset seed
        random.seed(self.seed)
        
        return base

    def _get_base_volume(self, ticker: str, company: Dict[str, str]) -> float:
        """Get base news volume score for a ticker based on its characteristics."""
        # Set ticker-specific seed for consistent but varied results
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        random.seed(ticker_seed)
        
        # Base volume by company type
        if company["type"] == "etf":
            base = 0.4
        elif company["type"] == "etp":
            base = 0.3
        else:  # stock
            base = 0.6
            
        # Adjust for specific tickers
        if ticker in ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]:
            base += 0.3  # Major tech companies get more coverage
        elif ticker in ["SPY", "QQQ", "IWM"]:
            base += 0.2  # Major ETFs get more coverage
            
        # Reset seed
        random.seed(self.seed)
        
        return min(1.0, base)

    def _generate_topics(self, ticker: str, company: Dict[str, str]) -> List[Dict[str, float]]:
        """Generate topic tags and their importance scores for the news."""
        sector = company["sector"]
        topics = []
        
        # Sector-specific topics
        sector_topics = {
            "technology": ["innovation", "earnings", "product launch", "competition", "regulation"],
            "communication_services": ["user growth", "content", "regulation", "advertising", "privacy"],
            "consumer_cyclical": ["consumer spending", "e-commerce", "supply chain", "retail sales"],
            "financials": ["interest rates", "banking", "regulations", "loans", "inflation"],
            "energy": ["oil prices", "renewable energy", "regulations", "demand", "supply"],
            "broad_market": ["economy", "federal reserve", "inflation", "market outlook"],
            "volatility": ["market fear", "risk sentiment", "hedging", "market selloff"]
        }
        
        # Get topics for this sector
        selected_topics = sector_topics.get(sector, ["general", "market", "trading"])
        
        # Add 2-4 topics
        num_topics = random.randint(2, min(4, len(selected_topics)))
        for i in range(num_topics):
            topic = random.choice(selected_topics)
            selected_topics.remove(topic)  # Don't pick the same topic twice
            
            # Score between 0.5 and 1.0
            score = round(random.uniform(0.5, 1.0), 2)
            
            topics.append({"topic": topic, "score": score})
            
            if not selected_topics:
                break
                
        return topics

    def _generate_news_item(self, ticker: str, company: Dict[str, str], news_date: datetime) -> Dict[str, Any]:
        """Generate a realistic news item for the ticker."""
        # Get news templates for this sector
        sector = company["sector"]
        templates = self._news_templates.get(sector, self._news_templates["general"])
        
        # Pick a template
        template = random.choice(templates)
        
        # Fill in the template
        title = template["title"].replace("{COMPANY}", company["name"]).replace("{TICKER}", ticker)
        
        # Source selection
        sources = ["Bloomberg", "Reuters", "CNBC", "MarketWatch", "Investor's Business Daily", 
                  "The Wall Street Journal", "Barron's", "Financial Times", "Seeking Alpha"]
        source = random.choice(sources)
        
        # Generate a sentiment score for this specific news item
        news_sentiment = random.uniform(-0.8, 0.8)
        
        # Classify sentiment
        if news_sentiment > 0.3:
            sentiment = "positive"
        elif news_sentiment < -0.3:
            sentiment = "negative"
        else:
            sentiment = "neutral"
            
        return {
            "id": f"mock-news-{ticker}-{news_date.strftime('%Y%m%d%H%M%S')}",
            "ticker": ticker,
            "title": title,
            "summary": template["summary"].replace("{COMPANY}", company["name"]).replace("{TICKER}", ticker),
            "source": source,
            "url": f"https://mock-financial-news.example.com/{ticker.lower()}/{news_date.strftime('%Y/%m/%d')}/article",
            "datetime": news_date.isoformat(),
            "sentiment": sentiment,
            "sentiment_score": round(news_sentiment, 2)
        }

    def _get_news_templates(self) -> Dict[str, List[Dict[str, str]]]:
        """Get news headline and summary templates by sector."""
        templates = {
            "technology": [
                {
                    "title": "{COMPANY} Unveils New Product Line, Impressing Analysts",
                    "summary": "{COMPANY} announced a new line of products today that impressed industry analysts. The stock saw increased trading volume following the announcement."
                },
                {
                    "title": "{COMPANY} Reports Strong Quarterly Earnings, Beats Expectations",
                    "summary": "{COMPANY} reported quarterly earnings that exceeded Wall Street expectations, driven by strong product sales and margin improvements."
                },
                {
                    "title": "{COMPANY} Faces Regulatory Scrutiny Over Data Practices",
                    "summary": "Regulators are examining {COMPANY}'s data handling practices, raising concerns about potential fines and operational changes."
                },
                {
                    "title": "Analyst Upgrades {TICKER} Citing Strong Growth Prospects",
                    "summary": "Wall Street analysts have upgraded {COMPANY} stock, citing strong growth prospects in emerging markets and new product categories."
                }
            ],
            "financials": [
                {
                    "title": "{COMPANY} Increases Dividend, Announces Share Buyback",
                    "summary": "{COMPANY} announced a dividend increase and a new share repurchase program, signaling confidence in future cash flows."
                },
                {
                    "title": "{COMPANY} Expands Financial Services with New Digital Platform",
                    "summary": "{COMPANY} is launching a new digital platform aimed at expanding its financial services offerings to compete with fintech startups."
                },
                {
                    "title": "Rising Interest Rates Could Benefit {TICKER}, Analysts Say",
                    "summary": "Analysts suggest that {COMPANY} could benefit from the rising interest rate environment, potentially increasing net interest margins."
                }
            ],
            "consumer_cyclical": [
                {
                    "title": "{COMPANY} Sales Surge During Holiday Season",
                    "summary": "{COMPANY} reported strong sales during the holiday season, exceeding market expectations and pointing to robust consumer spending."
                },
                {
                    "title": "{COMPANY} Expands into International Markets with New Partnership",
                    "summary": "{COMPANY} announced a strategic partnership to expand its operations into new international markets, potentially opening up significant growth opportunities."
                },
                {
                    "title": "Supply Chain Issues Continue to Impact {TICKER} Production",
                    "summary": "{COMPANY} is still experiencing disruptions in its supply chain, which may affect product availability and margins in the coming quarter."
                }
            ],
            "energy": [
                {
                    "title": "{COMPANY} Invests in Renewable Energy Projects",
                    "summary": "{COMPANY} announced significant investments in renewable energy projects as part of its long-term sustainability strategy."
                },
                {
                    "title": "Oil Price Volatility Affects {TICKER} Quarterly Results",
                    "summary": "Recent oil price fluctuations have impacted {COMPANY}'s quarterly performance, with mixed effects on different business segments."
                },
                {
                    "title": "{COMPANY} Signs Long-term Supply Agreement with Major Utility",
                    "summary": "{COMPANY} has secured a long-term supply agreement with a major utility company, providing stable revenue streams for the next decade."
                }
            ],
            "broad_market": [
                {
                    "title": "Market Rotation Boosts {TICKER} Performance",
                    "summary": "The recent market rotation into value stocks has benefited {COMPANY}, as investors seek exposure to companies with strong fundamentals."
                },
                {
                    "title": "Fed Policy Changes Could Impact {TICKER} Holdings",
                    "summary": "The Federal Reserve's recent policy announcements may have significant implications for {COMPANY}'s portfolio composition and performance."
                },
                {
                    "title": "{COMPANY} Sees Record Inflows as Investors Seek Diversification",
                    "summary": "{COMPANY} reported record fund inflows as investors look to diversify their portfolios amid market uncertainty."
                }
            ],
            "volatility": [
                {
                    "title": "Market Turbulence Drives Investors to {TICKER}",
                    "summary": "Recent market volatility has increased interest in {COMPANY}'s products as investors seek hedging instruments."
                },
                {
                    "title": "Contango Effect Weighs on {TICKER} Long-term Performance",
                    "summary": "The persistent contango in VIX futures continues to impact {COMPANY}'s long-term returns, highlighting the challenges of holding volatility products."
                },
                {
                    "title": "Options Market Signals Rising Demand for Downside Protection",
                    "summary": "Activity in the options market indicates growing demand for downside protection, potentially benefiting {COMPANY}'s products."
                }
            ],
            "general": [
                {
                    "title": "{COMPANY} Announces Leadership Changes",
                    "summary": "{COMPANY} has announced key changes to its executive leadership team, which could signal shifts in corporate strategy."
                },
                {
                    "title": "Analysts Divided on {TICKER} Outlook Following Recent Events",
                    "summary": "Wall Street analysts have mixed opinions on {COMPANY}'s prospects following recent developments in the company and broader market."
                },
                {
                    "title": "{COMPANY} to Present at Upcoming Investor Conference",
                    "summary": "Executives from {COMPANY} will present at an upcoming investor conference, potentially providing insights into future strategic direction."
                }
            ]
        }
        
        return templates
