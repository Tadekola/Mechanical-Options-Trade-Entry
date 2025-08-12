"""
Mock options data adapter implementation.
"""
from datetime import date, datetime, timedelta
import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from app.adapters.base import OptionsDataAdapter
from app.adapters.mock.market_data import MockMarketDataAdapter


class MockOptionsDataAdapter(OptionsDataAdapter):
    """Mock implementation of OptionsDataAdapter for development and testing."""
    
    def __init__(self):
        """Initialize the mock options data adapter."""
        self.seed = 42
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Create market data adapter for underlying prices
        self.market_data = MockMarketDataAdapter()
        
        # Cache for generated data
        self._chain_cache = {}
        self._surface_cache = {}

    def get_chain(self, ticker: str, asof: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
        """Get options chain for the specified ticker."""
        # Normalize asof date
        if asof is None:
            asof = datetime.now()
        elif isinstance(asof, str):
            asof = datetime.fromisoformat(asof.replace('Z', '+00:00'))
        elif isinstance(asof, date) and not isinstance(asof, datetime):
            asof = datetime.combine(asof, datetime.min.time())
            
        cache_key = f"{ticker}_{asof.isoformat()}"
        
        # Check if we have this data already cached
        if cache_key in self._chain_cache:
            return self._chain_cache[cache_key]
        
        # Get the current price of the underlying
        quotes = self.market_data.get_quotes([ticker])
        if ticker not in quotes:
            return {"options": [], "underlying_price": None, "asof": asof.isoformat()}
            
        underlying_price = quotes[ticker]["last"]
        
        # Generate option chain
        options_chain = self._generate_options_chain(ticker, underlying_price, asof)
        
        result = {
            "ticker": ticker,
            "underlying_price": underlying_price,
            "asof": asof.isoformat(),
            "expirations": sorted(list(set(opt["expiration_date"] for opt in options_chain))),
            "options": options_chain
        }
        
        # Cache the result
        self._chain_cache[cache_key] = result
        
        return result

    def get_surface(self, ticker: str, asof: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
        """Get volatility surface for the specified ticker."""
        # Normalize asof date
        if asof is None:
            asof = datetime.now()
        elif isinstance(asof, str):
            asof = datetime.fromisoformat(asof.replace('Z', '+00:00'))
        elif isinstance(asof, date) and not isinstance(asof, datetime):
            asof = datetime.combine(asof, datetime.min.time())
            
        cache_key = f"{ticker}_{asof.isoformat()}"
        
        # Check if we have this data already cached
        if cache_key in self._surface_cache:
            return self._surface_cache[cache_key]
            
        # Get options chain
        chain = self.get_chain(ticker, asof)
        if not chain["options"]:
            return {"surface": [], "asof": asof.isoformat()}
            
        # Generate IV surface
        surface = self._generate_iv_surface(ticker, chain, asof)
        
        result = {
            "ticker": ticker,
            "underlying_price": chain["underlying_price"],
            "asof": asof.isoformat(),
            "surface": surface
        }
        
        # Cache the result
        self._surface_cache[cache_key] = result
        
        return result

    def nbbo_quality(self, option: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate the NBBO quality metrics for an option."""
        bid = option.get("bid", 0)
        ask = option.get("ask", 0)
        
        # If bid or ask is 0, quality is poor
        if bid == 0 or ask == 0:
            return {
                "spread_bps": 10000,  # 100% spread
                "size": 0,
                "freshness": 999,  # Very stale
                "quality": "poor"
            }
        
        mid = (bid + ask) / 2
        spread_bps = ((ask - bid) / mid) * 10000  # In basis points
        
        # Generate size and freshness metrics
        bid_size = option.get("bid_size", random.randint(1, 50) * 10)
        ask_size = option.get("ask_size", random.randint(1, 50) * 10)
        size = min(bid_size, ask_size)
        
        # Freshness in seconds
        freshness = random.randint(1, 300)
        
        # Quality assessment
        if spread_bps <= 300 and size >= 20 and freshness <= 60:
            quality = "excellent"
        elif spread_bps <= 500 and size >= 10 and freshness <= 180:
            quality = "good"
        elif spread_bps <= 800 and size >= 5 and freshness <= 240:
            quality = "fair"
        else:
            quality = "poor"
            
        return {
            "spread_bps": round(spread_bps, 1),
            "size": size,
            "freshness": freshness,
            "quality": quality
        }

    def _generate_options_chain(self, ticker: str, underlying_price: float, asof: datetime) -> List[Dict[str, Any]]:
        """Generate a synthetic options chain for the ticker."""
        # Set random seed based on ticker for reproducibility but different per ticker
        ticker_seed = self.seed + sum(ord(c) for c in ticker)
        np.random.seed(ticker_seed)
        
        options = []
        
        # Generate expiration dates (weekly and monthly)
        expirations = self._generate_expiration_dates(asof)
        
        # Get volatility profile for the ticker
        base_iv, skew_params, term_structure = self._get_volatility_profile(ticker)
        
        # Generate strikes around current price
        for expiration in expirations:
            # Calculate days to expiration
            dte = (expiration - asof).days
            
            # Calculate term-adjusted IV
            term_factor = term_structure(dte)
            expiration_iv = base_iv * term_factor
            
            # Get strikes for this expiration
            strikes = self._generate_strikes(underlying_price, dte)
            
            for strike in strikes:
                # Calculate moneyness
                moneyness = strike / underlying_price - 1
                
                # Apply IV skew
                strike_iv = expiration_iv * skew_params(moneyness)
                
                # Create options for both call and put
                for option_type in ["call", "put"]:
                    option = self._create_option(
                        ticker=ticker,
                        strike=strike,
                        expiration=expiration,
                        underlying_price=underlying_price,
                        option_type=option_type,
                        iv=strike_iv,
                        dte=dte
                    )
                    options.append(option)
        
        return options

    def _generate_expiration_dates(self, asof: datetime) -> List[date]:
        """Generate a realistic set of option expiration dates."""
        expirations = []
        current_date = asof.date()
        
        # Weekly expirations (next 4-8 weeks)
        weeks = 8
        for i in range(1, weeks + 1):
            # Friday of each week
            friday = current_date + timedelta(days=(4 - current_date.weekday()) % 7 + 7 * (i - 1))
            expirations.append(friday)
        
        # Monthly expirations (3rd Friday of each month for next 6 months)
        for i in range(1, 7):
            # Calculate the 3rd Friday of the month
            next_month = current_date.replace(day=1) + timedelta(days=32 * i)
            next_month = next_month.replace(day=1)
            third_friday = next_month + timedelta(days=(4 - next_month.weekday()) % 7 + 14)
            
            # Only add if not already in list
            if third_friday not in expirations:
                expirations.append(third_friday)
        
        # Quarterly expirations (March, June, September, December)
        quarterly_months = [3, 6, 9, 12]
        current_year = current_date.year
        next_year = current_year + 1
        
        for year in [current_year, next_year]:
            for month in quarterly_months:
                # Only add future months
                if year > current_year or (year == current_year and month > current_date.month):
                    # Calculate the 3rd Friday of the month
                    first_day = date(year, month, 1)
                    third_friday = first_day + timedelta(days=(4 - first_day.weekday()) % 7 + 14)
                    
                    # Only add if not already in list
                    if third_friday not in expirations:
                        expirations.append(third_friday)
        
        # LEAPS (longer-term expirations, Jan of next year and the year after)
        for year in [current_year + 1, current_year + 2]:
            jan_first = date(year, 1, 1)
            third_friday = jan_first + timedelta(days=(4 - jan_first.weekday()) % 7 + 14)
            
            # Only add if not already in list
            if third_friday not in expirations:
                expirations.append(third_friday)
        
        return sorted(expirations)

    def _generate_strikes(self, underlying_price: float, dte: int) -> List[float]:
        """Generate strikes around the underlying price."""
        strikes = []
        
        # Determine strike spacing based on price
        if underlying_price < 20:
            strike_spacing = 0.5
        elif underlying_price < 50:
            strike_spacing = 1.0
        elif underlying_price < 100:
            strike_spacing = 2.5
        elif underlying_price < 250:
            strike_spacing = 5.0
        elif underlying_price < 500:
            strike_spacing = 10.0
        else:
            strike_spacing = 25.0
        
        # Calculate range of strikes based on DTE
        # Further dated options have more strikes
        if dte <= 7:
            num_strikes = 9  # -4 to +4 strikes
        elif dte <= 30:
            num_strikes = 15  # -7 to +7 strikes
        elif dte <= 90:
            num_strikes = 21  # -10 to +10 strikes
        else:
            num_strikes = 25  # -12 to +12 strikes
        
        # Create strikes centered around ATM
        atm_strike = round(underlying_price / strike_spacing) * strike_spacing
        
        half_range = num_strikes // 2
        for i in range(-half_range, half_range + 1):
            strike = atm_strike + (i * strike_spacing)
            if strike > 0:  # Ensure no negative strikes
                strikes.append(round(strike, 2))
        
        return strikes

    def _get_volatility_profile(self, ticker: str) -> Tuple[float, callable, callable]:
        """Get the volatility profile for a ticker."""
        # Base implied volatility varies by ticker
        if ticker == "SPY":
            base_iv = 0.18
        elif ticker == "QQQ":
            base_iv = 0.20
        elif ticker == "IWM":
            base_iv = 0.24
        elif ticker in ["AAPL", "MSFT", "GOOGL"]:
            base_iv = 0.30
        elif ticker == "TSLA":
            base_iv = 0.60
        elif ticker == "NVDA":
            base_iv = 0.45
        elif ticker in ["VXX", "UVXY"]:
            base_iv = 0.70
        else:
            base_iv = 0.35
        
        # Add some randomness to IV
        base_iv = base_iv * (1 + 0.1 * (random.random() - 0.5))
        
        # Skew parameters - lambda function to apply skew based on moneyness
        # More pronounced skew for indices, less for high IV names
        if ticker in ["SPY", "QQQ", "IWM", "DIA"]:
            # Index skew (more pronounced put skew)
            skew_params = lambda moneyness: (
                1 + 0.2 * max(0, -moneyness) - 0.05 * max(0, moneyness)
            )
        elif ticker in ["VXX", "UVXY"]:
            # Volatility products (flatter skew)
            skew_params = lambda moneyness: (
                1 + 0.05 * max(0, -moneyness) - 0.02 * max(0, moneyness)
            )
        elif ticker in ["TSLA", "NVDA"]:
            # High IV stocks (more balanced skew)
            skew_params = lambda moneyness: (
                1 + 0.12 * max(0, -moneyness) - 0.08 * max(0, moneyness)
            )
        else:
            # Standard equity skew
            skew_params = lambda moneyness: (
                1 + 0.15 * max(0, -moneyness) - 0.05 * max(0, moneyness)
            )
        
        # Term structure - lambda function to apply term structure based on DTE
        # Most underlyings have upward sloping term structure
        if ticker in ["VXX", "UVXY"]:
            # Volatility products often have downward sloping term structure
            term_structure = lambda dte: 1 - 0.0008 * min(dte, 180)
        else:
            # Standard upward sloping term structure
            term_structure = lambda dte: 1 + 0.001 * min(dte, 360)
        
        return base_iv, skew_params, term_structure
        
    def _create_option(
        self,
        ticker: str,
        strike: float,
        expiration: date,
        underlying_price: float,
        option_type: str,
        iv: float,
        dte: int
    ) -> Dict[str, Any]:
        """Create a realistic option contract."""
        # Calculate theoretical price using Black-Scholes approximation
        price = self._calculate_option_price(
            underlying_price=underlying_price,
            strike=strike,
            dte=dte,
            iv=iv,
            option_type=option_type
        )
        
        # Generate realistic spread
        spread_pct = max(0.05, min(0.4, 0.05 + (0.3 * math.exp(-price / 2))))
        spread = max(0.01, price * spread_pct)
        
        bid = max(0.01, price - spread / 2)
        ask = price + spread / 2
        
        # For very cheap options, ensure minimum prices
        if price < 0.10:
            bid = max(0.01, bid)
            ask = max(0.01, ask)
        
        # Round prices
        bid = round(bid, 2)
        ask = round(ask, 2)
        
        # Generate reasonable OI and volume
        volume_factor = 1.0
        if dte < 7:
            volume_factor = 3.0  # Higher volume in front week
        elif dte < 30:
            volume_factor = 1.5  # Higher volume in front month
            
        # ATM options have higher volume/OI
        moneyness = abs(strike / underlying_price - 1)
        moneyness_factor = math.exp(-10 * moneyness)
        
        base_volume = random.randint(10, 100)
        volume = int(base_volume * volume_factor * moneyness_factor)
        
        base_oi = random.randint(50, 500)
        oi = int(base_oi * volume_factor * moneyness_factor)
        
        # Calculate greeks
        delta = self._calculate_delta(
            underlying_price=underlying_price,
            strike=strike,
            dte=dte,
            iv=iv,
            option_type=option_type
        )
        
        gamma = self._calculate_gamma(
            underlying_price=underlying_price,
            strike=strike,
            dte=dte,
            iv=iv
        )
        
        theta = self._calculate_theta(
            underlying_price=underlying_price,
            strike=strike,
            dte=dte,
            iv=iv,
            option_type=option_type
        )
        
        vega = self._calculate_vega(
            underlying_price=underlying_price,
            strike=strike,
            dte=dte,
            iv=iv
        )
        
        # Create option contract
        contract = {
            "ticker": ticker,
            "option_type": option_type,
            "strike": round(strike, 2),
            "expiration_date": expiration.isoformat(),
            "dte": dte,
            "bid": bid,
            "ask": ask,
            "last": round((bid + ask) / 2, 2),
            "volume": volume,
            "open_interest": oi,
            "implied_volatility": round(iv, 4),
            "delta": round(delta, 4),
            "gamma": round(gamma, 4),
            "theta": round(theta, 4),
            "vega": round(vega, 4),
            "bid_size": random.randint(1, 50) * 10,
            "ask_size": random.randint(1, 50) * 10
        }
        
        return contract

    def _calculate_option_price(
        self,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str
    ) -> float:
        """Calculate option price using a simplified Black-Scholes approximation."""
        # Constants
        risk_free_rate = 0.04  # 4% risk-free rate
        t = dte / 365.0  # Time to expiration in years
        
        # Avoid very small t values
        if t < 0.003:  # About 1 day
            t = 0.003
            
        # Calculate d1 and d2
        try:
            d1 = (math.log(underlying_price / strike) + 
                (risk_free_rate + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
            d2 = d1 - iv * math.sqrt(t)
            
            # Simplified normal CDF approximation
            def norm_cdf(x):
                # Using the approximation from Abramowitz and Stegun
                a1 = 0.31938153
                a2 = -0.356563782
                a3 = 1.781477937
                a4 = -1.821255978
                a5 = 1.330274429
                
                k = 1.0 / (1.0 + 0.2316419 * abs(x))
                cdf = 1.0 - 1.0 / math.sqrt(2 * math.pi) * math.exp(-0.5 * x * x) * (
                    a1 * k + a2 * k * k + a3 * k * k * k + a4 * k * k * k * k + a5 * k * k * k * k * k
                )
                
                if x < 0:
                    return 1.0 - cdf
                return cdf
                
            # Calculate call price
            if option_type == "call":
                price = underlying_price * norm_cdf(d1) - strike * math.exp(-risk_free_rate * t) * norm_cdf(d2)
            else:  # put
                price = strike * math.exp(-risk_free_rate * t) * norm_cdf(-d2) - underlying_price * norm_cdf(-d1)
                
            return max(0.01, price)
        except (ValueError, OverflowError):
            # Fallback for numerical issues
            if option_type == "call":
                return max(0.01, underlying_price - strike) if underlying_price > strike else 0.01
            else:
                return max(0.01, strike - underlying_price) if strike > underlying_price else 0.01

    def _calculate_delta(
        self,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str
    ) -> float:
        """Calculate option delta (simplified)."""
        t = dte / 365.0  # Time to expiration in years
        
        # Avoid very small t values
        if t < 0.003:
            t = 0.003
            
        try:
            d1 = (math.log(underlying_price / strike) + 
                (0.04 + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
                
            # Simplified normal CDF approximation
            def norm_cdf(x):
                a1 = 0.31938153
                a2 = -0.356563782
                a3 = 1.781477937
                a4 = -1.821255978
                a5 = 1.330274429
                
                k = 1.0 / (1.0 + 0.2316419 * abs(x))
                cdf = 1.0 - 1.0 / math.sqrt(2 * math.pi) * math.exp(-0.5 * x * x) * (
                    a1 * k + a2 * k * k + a3 * k * k * k + a4 * k * k * k * k + a5 * k * k * k * k * k
                )
                
                if x < 0:
                    return 1.0 - cdf
                return cdf
                
            if option_type == "call":
                return norm_cdf(d1)
            else:  # put
                return norm_cdf(d1) - 1.0
        except (ValueError, OverflowError):
            # Fallback for numerical issues
            moneyness = underlying_price / strike
            if option_type == "call":
                return 0.95 if moneyness > 1.1 else (0.5 if abs(moneyness - 1) < 0.05 else 0.05)
            else:
                return -0.95 if moneyness < 0.9 else (-0.5 if abs(moneyness - 1) < 0.05 else -0.05)

    def _calculate_gamma(
        self,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float
    ) -> float:
        """Calculate option gamma (simplified)."""
        t = dte / 365.0  # Time to expiration in years
        
        # Avoid very small t values
        if t < 0.003:
            t = 0.003
            
        try:
            d1 = (math.log(underlying_price / strike) + 
                (0.04 + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
                
            # Standard normal PDF
            pdf = (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * d1 * d1)
            
            # Gamma formula
            gamma = pdf / (underlying_price * iv * math.sqrt(t))
            
            return gamma
        except (ValueError, OverflowError):
            # Fallback for numerical issues
            moneyness = underlying_price / strike
            base_gamma = 0.01 + 0.04 * math.exp(-10 * (moneyness - 1) ** 2)  # Peak at ATM
            time_factor = math.exp(-0.01 * dte)  # Higher for shorter DTE
            return base_gamma * time_factor

    def _calculate_theta(
        self,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str
    ) -> float:
        """Calculate option theta (simplified)."""
        t = dte / 365.0  # Time to expiration in years
        
        # Avoid very small t values
        if t < 0.003:
            t = 0.003
            
        try:
            d1 = (math.log(underlying_price / strike) + 
                (0.04 + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
            d2 = d1 - iv * math.sqrt(t)
            
            # Standard normal PDF
            pdf = (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * d1 * d1)
            
            # Simplified theta calculation (not exact B-S but reasonable approximation)
            theta_component = -(underlying_price * iv * pdf) / (2 * math.sqrt(t))
            
            # Adjust for call/put (simplified)
            if option_type == "call":
                return theta_component / 365  # Daily theta
            else:
                return theta_component / 365  # Daily theta
        except (ValueError, OverflowError):
            # Fallback for numerical issues
            moneyness = underlying_price / strike
            atm_factor = math.exp(-20 * (moneyness - 1) ** 2)  # Peak at ATM
            time_factor = 1.0 / max(1, dte)  # Higher for shorter DTE
            
            # Baseline theta (typically negative)
            base_theta = -0.02 * underlying_price * atm_factor * time_factor
            
            return base_theta

    def _calculate_vega(
        self,
        underlying_price: float,
        strike: float,
        dte: int,
        iv: float
    ) -> float:
        """Calculate option vega (simplified)."""
        t = dte / 365.0  # Time to expiration in years
        
        # Avoid very small t values
        if t < 0.003:
            t = 0.003
            
        try:
            d1 = (math.log(underlying_price / strike) + 
                (0.04 + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
                
            # Standard normal PDF
            pdf = (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * d1 * d1)
            
            # Vega formula
            vega = underlying_price * pdf * math.sqrt(t) / 100  # Divided by 100 for conventional scaling
            
            return vega
        except (ValueError, OverflowError):
            # Fallback for numerical issues
            moneyness = underlying_price / strike
            atm_factor = math.exp(-10 * (moneyness - 1) ** 2)  # Peak at ATM
            time_factor = math.sqrt(dte / 30.0)  # Higher for longer DTE
            
            # Baseline vega
            base_vega = 0.01 * underlying_price * atm_factor * time_factor
            
            return base_vega

    def _generate_iv_surface(self, ticker: str, chain: Dict[str, Any], asof: datetime) -> List[Dict[str, Any]]:
        """Generate implied volatility surface from the options chain."""
        if not chain["options"]:
            return []
            
        surface_points = []
        
        # Group options by expiration
        expirations = sorted(list(set(opt["expiration_date"] for opt in chain["options"])))
        
        for expiration in expirations:
            exp_options = [opt for opt in chain["options"] if opt["expiration_date"] == expiration]
            
            # Group by strike
            strikes = sorted(list(set(opt["strike"] for opt in exp_options)))
            
            for strike in strikes:
                # Find call and put for this strike
                call = next((opt for opt in exp_options if opt["option_type"] == "call" and opt["strike"] == strike), None)
                put = next((opt for opt in exp_options if opt["option_type"] == "put" and opt["strike"] == strike), None)
                
                if call and put:
                    # Average IV between call and put
                    iv = (call["implied_volatility"] + put["implied_volatility"]) / 2
                elif call:
                    iv = call["implied_volatility"]
                elif put:
                    iv = put["implied_volatility"]
                else:
                    continue
                    
                exp_date = datetime.fromisoformat(expiration)
                dte = (exp_date - asof).days
                
                point = {
                    "expiration": expiration,
                    "dte": dte,
                    "strike": strike,
                    "moneyness": round(strike / chain["underlying_price"] - 1, 4),
                    "iv": round(iv, 4)
                }
                
                surface_points.append(point)
        
        return surface_points
