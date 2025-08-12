"""
OptionsData core implementation.
"""
from datetime import date, datetime
from typing import Any, Dict, Optional, Union

from app.adapters.base import OptionsDataAdapter


class OptionsData:
    """
    Core options data functionality that interfaces with adapters.
    
    This class implements the options data interface required by the application,
    delegating actual data retrieval to the configured adapter.
    """
    
    def __init__(self, adapter: OptionsDataAdapter):
        """
        Initialize the options data service with an adapter.
        
        Args:
            adapter: Implementation of OptionsDataAdapter to use for data retrieval
        """
        self.adapter = adapter
    
    def get_chain(self, ticker: str, asof: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
        """
        Get options chain for the specified ticker.
        
        Args:
            ticker: Symbol of the underlying security
            asof: Date for which to retrieve the chain (defaults to current date)
            
        Returns:
            Dictionary containing the options chain
        """
        return self.adapter.get_chain(ticker, asof)
    
    def get_surface(self, ticker: str, asof: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
        """
        Get volatility surface for the specified ticker.
        
        Args:
            ticker: Symbol of the underlying security
            asof: Date for which to retrieve the surface (defaults to current date)
            
        Returns:
            Dictionary containing the volatility surface
        """
        return self.adapter.get_surface(ticker, asof)
    
    def nbbo_quality(self, option: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate the NBBO quality metrics for an option.
        
        Args:
            option: Option contract information
            
        Returns:
            Dictionary with NBBO quality metrics
        """
        return self.adapter.nbbo_quality(option)
        
        
class OptionsChain:
    """
    Container class for an options chain with helper methods.
    """
    
    def __init__(self, chain_data: Dict[str, Any]):
        """
        Initialize an options chain from raw data.
        
        Args:
            chain_data: Raw options chain data from an adapter
        """
        self.ticker = chain_data.get("ticker")
        self.underlying_price = chain_data.get("underlying_price")
        self.asof = chain_data.get("asof")
        self.options = chain_data.get("options", [])
        self.expirations = chain_data.get("expirations", [])
        
    def filter_by_expiration(self, expiration_date: Union[date, datetime, str]) -> "OptionsChain":
        """
        Filter the chain to include only options with the specified expiration.
        
        Args:
            expiration_date: Target expiration date
            
        Returns:
            New OptionsChain object with filtered options
        """
        # Normalize expiration date to string for comparison
        if isinstance(expiration_date, (date, datetime)):
            expiration_str = expiration_date.isoformat()
        else:
            expiration_str = expiration_date
            
        filtered_options = [
            opt for opt in self.options 
            if opt.get("expiration_date") == expiration_str
        ]
        
        filtered_data = {
            "ticker": self.ticker,
            "underlying_price": self.underlying_price,
            "asof": self.asof,
            "options": filtered_options,
            "expirations": [expiration_str] if expiration_str in self.expirations else []
        }
        
        return OptionsChain(filtered_data)
    
    def filter_by_strike_range(self, min_strike: float, max_strike: float) -> "OptionsChain":
        """
        Filter the chain to include only options within the strike price range.
        
        Args:
            min_strike: Minimum strike price (inclusive)
            max_strike: Maximum strike price (inclusive)
            
        Returns:
            New OptionsChain object with filtered options
        """
        filtered_options = [
            opt for opt in self.options 
            if min_strike <= opt.get("strike", 0) <= max_strike
        ]
        
        # Get unique expirations from the filtered options
        expirations = sorted(list(set(
            opt.get("expiration_date") for opt in filtered_options
            if opt.get("expiration_date")
        )))
        
        filtered_data = {
            "ticker": self.ticker,
            "underlying_price": self.underlying_price,
            "asof": self.asof,
            "options": filtered_options,
            "expirations": expirations
        }
        
        return OptionsChain(filtered_data)
    
    def filter_by_option_type(self, option_type: str) -> "OptionsChain":
        """
        Filter the chain to include only options of the specified type.
        
        Args:
            option_type: Option type ('call' or 'put')
            
        Returns:
            New OptionsChain object with filtered options
        """
        filtered_options = [
            opt for opt in self.options 
            if opt.get("option_type") == option_type
        ]
        
        # Get unique expirations from the filtered options
        expirations = sorted(list(set(
            opt.get("expiration_date") for opt in filtered_options
            if opt.get("expiration_date")
        )))
        
        filtered_data = {
            "ticker": self.ticker,
            "underlying_price": self.underlying_price,
            "asof": self.asof,
            "options": filtered_options,
            "expirations": expirations
        }
        
        return OptionsChain(filtered_data)
    
    def get_atm_option(self, option_type: str, expiration: Union[date, datetime, str]) -> Optional[Dict[str, Any]]:
        """
        Get the closest at-the-money option for a specific expiration.
        
        Args:
            option_type: Option type ('call' or 'put')
            expiration: Target expiration date
            
        Returns:
            ATM option or None if not found
        """
        if not self.underlying_price:
            return None
            
        # Filter by expiration and option type first
        filtered_chain = self.filter_by_expiration(expiration).filter_by_option_type(option_type)
        
        if not filtered_chain.options:
            return None
            
        # Find the strike closest to the underlying price
        closest_option = min(
            filtered_chain.options, 
            key=lambda opt: abs(opt.get("strike", 0) - self.underlying_price)
        )
        
        return closest_option
        

class IVSurface:
    """
    Container class for an implied volatility surface with helper methods.
    """
    
    def __init__(self, surface_data: Dict[str, Any]):
        """
        Initialize an IV surface from raw data.
        
        Args:
            surface_data: Raw volatility surface data from an adapter
        """
        self.ticker = surface_data.get("ticker")
        self.underlying_price = surface_data.get("underlying_price")
        self.asof = surface_data.get("asof")
        self.surface = surface_data.get("surface", [])
        
    def get_iv_by_expiry_strike(
        self, 
        expiration: Union[date, datetime, str], 
        strike: float
    ) -> Optional[float]:
        """
        Get the implied volatility for a specific expiration and strike.
        
        Args:
            expiration: Target expiration date
            strike: Strike price
            
        Returns:
            Implied volatility or None if not found
        """
        # Normalize expiration date to string for comparison
        if isinstance(expiration, (date, datetime)):
            expiration_str = expiration.isoformat()
        else:
            expiration_str = expiration
            
        # Find exact match
        for point in self.surface:
            if (point.get("expiration") == expiration_str and 
                point.get("strike") == strike):
                return point.get("iv")
                
        # If no exact match, find closest point
        closest_point = None
        min_distance = float('inf')
        
        for point in self.surface:
            if point.get("expiration") == expiration_str:
                distance = abs(point.get("strike", 0) - strike)
                if distance < min_distance:
                    min_distance = distance
                    closest_point = point
                    
        return closest_point.get("iv") if closest_point else None
    
    def get_iv_by_moneyness_dte(
        self, 
        moneyness: float, 
        dte: int
    ) -> Optional[float]:
        """
        Get the implied volatility for a specific moneyness and days to expiration.
        
        Args:
            moneyness: Strike/Spot - 1 (negative for OTM puts, positive for OTM calls)
            dte: Days to expiration
            
        Returns:
            Implied volatility or None if not found
        """
        # Find closest point based on moneyness and DTE
        closest_point = None
        min_distance = float('inf')
        
        for point in self.surface:
            point_moneyness = point.get("moneyness", 0)
            point_dte = point.get("dte", 0)
            
            # Calculate weighted distance in the (moneyness, dte) space
            distance = ((moneyness - point_moneyness) ** 2) + ((dte - point_dte) / 365) ** 2
            
            if distance < min_distance:
                min_distance = distance
                closest_point = point
                
        return closest_point.get("iv") if closest_point else None
