"""
Option pricing implementation.
"""
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union
import math

import numpy as np
from scipy.stats import norm


class BlackScholesOptionPricer:
    """
    Black-Scholes option pricing model implementation.
    """
    
    @staticmethod
    def price_option(
        spot_price: float,
        strike_price: float,
        time_to_expiry: float,  # in years
        risk_free_rate: float,
        volatility: float,
        option_type: str
    ) -> Dict[str, float]:
        """
        Price an option using the Black-Scholes model.
        
        Args:
            spot_price: Current price of the underlying asset
            strike_price: Strike price of the option
            time_to_expiry: Time to expiry in years (e.g., 0.25 for 3 months)
            risk_free_rate: Risk-free interest rate (annualized, e.g., 0.05 for 5%)
            volatility: Implied volatility of the underlying (annualized, e.g., 0.2 for 20%)
            option_type: Option type ('call' or 'put')
            
        Returns:
            Dictionary with option price and Greeks
        """
        if time_to_expiry <= 0:
            # For expired options, use intrinsic value
            if option_type.lower() == 'call':
                price = max(0, spot_price - strike_price)
            else:
                price = max(0, strike_price - spot_price)
                
            return {
                "price": price,
                "delta": 0.0,
                "gamma": 0.0,
                "theta": 0.0,
                "vega": 0.0,
                "rho": 0.0
            }
            
        # Calculate d1 and d2
        d1 = (math.log(spot_price / strike_price) + 
              (risk_free_rate + 0.5 * volatility ** 2) * time_to_expiry) / (volatility * math.sqrt(time_to_expiry))
        d2 = d1 - volatility * math.sqrt(time_to_expiry)
        
        # Standard normal CDF and PDF for d1 and d2
        n_d1 = norm.cdf(d1)
        n_d2 = norm.cdf(d2)
        n_neg_d1 = norm.cdf(-d1)
        n_neg_d2 = norm.cdf(-d2)
        
        # PDF of d1
        n_d1_pdf = norm.pdf(d1)
        
        # Calculate option price
        if option_type.lower() == 'call':
            price = spot_price * n_d1 - strike_price * math.exp(-risk_free_rate * time_to_expiry) * n_d2
            # Greeks
            delta = n_d1
            rho = strike_price * time_to_expiry * math.exp(-risk_free_rate * time_to_expiry) * n_d2 / 100
        else:  # put
            price = strike_price * math.exp(-risk_free_rate * time_to_expiry) * n_neg_d2 - spot_price * n_neg_d1
            # Greeks
            delta = n_d1 - 1
            rho = -strike_price * time_to_expiry * math.exp(-risk_free_rate * time_to_expiry) * n_neg_d2 / 100
            
        # Common Greeks
        gamma = n_d1_pdf / (spot_price * volatility * math.sqrt(time_to_expiry))
        vega = spot_price * n_d1_pdf * math.sqrt(time_to_expiry) / 100  # Divided by 100 for 1% change
        theta = -(spot_price * n_d1_pdf * volatility) / (2 * math.sqrt(time_to_expiry))
        
        if option_type.lower() == 'call':
            theta = theta - risk_free_rate * strike_price * math.exp(-risk_free_rate * time_to_expiry) * n_d2
        else:
            theta = theta + risk_free_rate * strike_price * math.exp(-risk_free_rate * time_to_expiry) * n_neg_d2
            
        # Theta is per year, convert to per day
        theta = theta / 365
        
        return {
            "price": price,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "rho": rho
        }
    
    @staticmethod
    def calculate_implied_volatility(
        option_price: float,
        spot_price: float,
        strike_price: float,
        time_to_expiry: float,
        risk_free_rate: float,
        option_type: str,
        precision: float = 0.0001,
        max_iterations: int = 100
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Args:
            option_price: Market price of the option
            spot_price: Current price of the underlying asset
            strike_price: Strike price of the option
            time_to_expiry: Time to expiry in years
            risk_free_rate: Risk-free interest rate (annualized)
            option_type: Option type ('call' or 'put')
            precision: Convergence threshold
            max_iterations: Maximum number of iterations
            
        Returns:
            Implied volatility or NaN if no convergence
        """
        # Initial guess
        vol = 0.3  # Start with 30% volatility
        
        for i in range(max_iterations):
            # Price with current vol guess
            option_data = BlackScholesOptionPricer.price_option(
                spot_price, 
                strike_price, 
                time_to_expiry, 
                risk_free_rate, 
                vol, 
                option_type
            )
            
            price = option_data["price"]
            vega = option_data["vega"] * 100  # Convert to per 1.0 change
            
            # Price difference
            price_diff = option_price - price
            
            # Check if we've converged
            if abs(price_diff) < precision:
                return vol
                
            # Avoid division by zero
            if abs(vega) < 1e-10:
                return float('nan')
                
            # Newton-Raphson update
            vol = vol + price_diff / vega
            
            # Ensure volatility is positive
            vol = max(0.001, min(10.0, vol))
            
        # No convergence
        return float('nan')


class OptionStrategyPricer:
    """
    Option strategy pricing and analytics.
    """
    
    def __init__(self, pricer: Optional[BlackScholesOptionPricer] = None):
        """
        Initialize with an option pricer.
        
        Args:
            pricer: Option pricing model
        """
        self.pricer = pricer if pricer else BlackScholesOptionPricer()
    
    def price_calendar_spread(
        self,
        spot_price: float,
        strike_price: float,
        near_expiry: float,  # in years
        far_expiry: float,  # in years
        near_vol: float,
        far_vol: float,
        risk_free_rate: float,
        option_type: str
    ) -> Dict[str, Any]:
        """
        Price a calendar spread (sell near-term, buy far-term).
        
        Args:
            spot_price: Current price of the underlying asset
            strike_price: Strike price for both options
            near_expiry: Time to expiry for near-term option in years
            far_expiry: Time to expiry for far-term option in years
            near_vol: Implied volatility for near-term option
            far_vol: Implied volatility for far-term option
            risk_free_rate: Risk-free interest rate (annualized)
            option_type: Option type ('call' or 'put')
            
        Returns:
            Dictionary with strategy price and Greeks
        """
        # Price individual legs
        near_option = self.pricer.price_option(
            spot_price, 
            strike_price, 
            near_expiry, 
            risk_free_rate, 
            near_vol, 
            option_type
        )
        
        far_option = self.pricer.price_option(
            spot_price, 
            strike_price, 
            far_expiry, 
            risk_free_rate, 
            far_vol, 
            option_type
        )
        
        # Calendar spread is long far-term, short near-term
        price = far_option["price"] - near_option["price"]
        delta = far_option["delta"] - near_option["delta"]
        gamma = far_option["gamma"] - near_option["gamma"]
        theta = far_option["theta"] - near_option["theta"]
        vega = far_option["vega"] - near_option["vega"]
        rho = far_option["rho"] - near_option["rho"]
        
        return {
            "strategy": "calendar_spread",
            "option_type": option_type,
            "price": price,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "rho": rho,
            "near_leg": near_option,
            "far_leg": far_option
        }
    
    def price_double_calendar_spread(
        self,
        spot_price: float,
        call_strike_price: float,
        put_strike_price: float,
        near_expiry: float,  # in years
        far_expiry: float,  # in years
        near_call_vol: float,
        far_call_vol: float,
        near_put_vol: float,
        far_put_vol: float,
        risk_free_rate: float,
        weight_ratio: float = 1.0  # Ratio of puts to calls
    ) -> Dict[str, Any]:
        """
        Price a double calendar spread (call calendar + put calendar).
        
        Args:
            spot_price: Current price of the underlying asset
            call_strike_price: Strike price for call options
            put_strike_price: Strike price for put options
            near_expiry: Time to expiry for near-term options in years
            far_expiry: Time to expiry for far-term options in years
            near_call_vol: Implied volatility for near-term call
            far_call_vol: Implied volatility for far-term call
            near_put_vol: Implied volatility for near-term put
            far_put_vol: Implied volatility for far-term put
            risk_free_rate: Risk-free interest rate (annualized)
            weight_ratio: Ratio of puts to calls (e.g., 1.0 for equal weight)
            
        Returns:
            Dictionary with strategy price and Greeks
        """
        # Price call calendar spread
        call_calendar = self.price_calendar_spread(
            spot_price, 
            call_strike_price, 
            near_expiry, 
            far_expiry, 
            near_call_vol, 
            far_call_vol, 
            risk_free_rate, 
            "call"
        )
        
        # Price put calendar spread
        put_calendar = self.price_calendar_spread(
            spot_price, 
            put_strike_price, 
            near_expiry, 
            far_expiry, 
            near_put_vol, 
            far_put_vol, 
            risk_free_rate, 
            "put"
        )
        
        # Combine with weight ratio
        price = call_calendar["price"] + weight_ratio * put_calendar["price"]
        delta = call_calendar["delta"] + weight_ratio * put_calendar["delta"]
        gamma = call_calendar["gamma"] + weight_ratio * put_calendar["gamma"]
        theta = call_calendar["theta"] + weight_ratio * put_calendar["theta"]
        vega = call_calendar["vega"] + weight_ratio * put_calendar["vega"]
        rho = call_calendar["rho"] + weight_ratio * put_calendar["rho"]
        
        return {
            "strategy": "double_calendar_spread",
            "price": price,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "rho": rho,
            "call_calendar": call_calendar,
            "put_calendar": put_calendar,
            "weight_ratio": weight_ratio
        }
    
    def calculate_profit_loss(
        self,
        strategy_data: Dict[str, Any],
        price_range: Tuple[float, float, float],
        days_passed: Optional[int] = None,
        vol_change: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Calculate P&L profile for a strategy over a price range.
        
        Args:
            strategy_data: Strategy data from pricing method
            price_range: Tuple of (min_price, max_price, step)
            days_passed: Days passed for time decay (None for no decay)
            vol_change: Volatility change in percentage points (None for no change)
            
        Returns:
            Dictionary with P&L data
        """
        min_price, max_price, step = price_range
        spot_prices = np.arange(min_price, max_price + step, step)
        
        strategy_type = strategy_data["strategy"]
        
        if strategy_type == "calendar_spread":
            return self._calculate_calendar_pnl(
                strategy_data, 
                spot_prices,
                days_passed,
                vol_change
            )
        elif strategy_type == "double_calendar_spread":
            return self._calculate_double_calendar_pnl(
                strategy_data, 
                spot_prices,
                days_passed,
                vol_change
            )
        else:
            raise ValueError(f"Unsupported strategy type: {strategy_type}")
    
    def _calculate_calendar_pnl(
        self,
        strategy_data: Dict[str, Any],
        spot_prices: np.ndarray,
        days_passed: Optional[int] = None,
        vol_change: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Calculate P&L profile for a calendar spread.
        
        Args:
            strategy_data: Calendar spread data
            spot_prices: Array of spot prices to evaluate at
            days_passed: Days passed for time decay
            vol_change: Volatility change in percentage points
            
        Returns:
            Dictionary with P&L data
        """
        # Extract strategy parameters
        option_type = strategy_data["option_type"]
        strike = strategy_data["near_leg"].get("strike", 0)
        near_expiry = strategy_data["near_leg"].get("time_to_expiry", 0)
        far_expiry = strategy_data["far_leg"].get("time_to_expiry", 0)
        near_vol = strategy_data["near_leg"].get("volatility", 0)
        far_vol = strategy_data["far_leg"].get("volatility", 0)
        risk_free_rate = strategy_data["near_leg"].get("risk_free_rate", 0)
        
        # Initial price
        initial_price = strategy_data["price"]
        
        # Adjust parameters for time decay
        if days_passed is not None:
            near_expiry_new = max(0, near_expiry - days_passed / 365)
            far_expiry_new = max(0, far_expiry - days_passed / 365)
        else:
            near_expiry_new = near_expiry
            far_expiry_new = far_expiry
            
        # Adjust parameters for vol change
        if vol_change is not None:
            near_vol_new = max(0.001, near_vol + vol_change)
            far_vol_new = max(0.001, far_vol + vol_change)
        else:
            near_vol_new = near_vol
            far_vol_new = far_vol
        
        # Calculate P&L across price range
        pnl_data = []
        
        for spot in spot_prices:
            # Re-price the spread at the new spot price and parameters
            new_spread = self.price_calendar_spread(
                spot, 
                strike, 
                near_expiry_new, 
                far_expiry_new, 
                near_vol_new, 
                far_vol_new, 
                risk_free_rate, 
                option_type
            )
            
            # Calculate P&L
            pnl = new_spread["price"] - initial_price
            
            pnl_data.append({
                "spot": spot,
                "pnl": pnl
            })
            
        return {
            "strategy": "calendar_spread",
            "initial_price": initial_price,
            "strike": strike,
            "option_type": option_type,
            "days_passed": days_passed,
            "vol_change": vol_change,
            "pnl_data": pnl_data
        }
    
    def _calculate_double_calendar_pnl(
        self,
        strategy_data: Dict[str, Any],
        spot_prices: np.ndarray,
        days_passed: Optional[int] = None,
        vol_change: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Calculate P&L profile for a double calendar spread.
        
        Args:
            strategy_data: Double calendar spread data
            spot_prices: Array of spot prices to evaluate at
            days_passed: Days passed for time decay
            vol_change: Volatility change in percentage points
            
        Returns:
            Dictionary with P&L data
        """
        # Calculate P&L for each leg
        call_calendar_pnl = self._calculate_calendar_pnl(
            strategy_data["call_calendar"],
            spot_prices,
            days_passed,
            vol_change
        )
        
        put_calendar_pnl = self._calculate_calendar_pnl(
            strategy_data["put_calendar"],
            spot_prices,
            days_passed,
            vol_change
        )
        
        # Extract weight ratio
        weight_ratio = strategy_data["weight_ratio"]
        
        # Combine P&L data
        pnl_data = []
        
        for i, spot in enumerate(spot_prices):
            call_pnl = call_calendar_pnl["pnl_data"][i]["pnl"]
            put_pnl = put_calendar_pnl["pnl_data"][i]["pnl"]
            
            combined_pnl = call_pnl + weight_ratio * put_pnl
            
            pnl_data.append({
                "spot": spot,
                "pnl": combined_pnl,
                "call_pnl": call_pnl,
                "put_pnl": put_pnl
            })
            
        return {
            "strategy": "double_calendar_spread",
            "initial_price": strategy_data["price"],
            "call_strike": strategy_data["call_calendar"]["near_leg"].get("strike", 0),
            "put_strike": strategy_data["put_calendar"]["near_leg"].get("strike", 0),
            "days_passed": days_passed,
            "vol_change": vol_change,
            "weight_ratio": weight_ratio,
            "pnl_data": pnl_data
        }
        
    def calculate_pop(
        self,
        strategy_data: Dict[str, Any],
        price_range: Tuple[float, float, float],
        days: int,
        simulations: int = 1000,
        profit_threshold: float = 0.0
    ) -> float:
        """
        Calculate probability of profit for a strategy using Monte Carlo simulation.
        
        Args:
            strategy_data: Strategy data from pricing method
            price_range: Tuple of (min_price, max_price, step)
            days: Days to simulate
            simulations: Number of price paths to simulate
            profit_threshold: Threshold for counting as profit
            
        Returns:
            Probability of profit as percentage
        """
        # Extract current spot price
        if strategy_data["strategy"] == "calendar_spread":
            spot_price = strategy_data["near_leg"].get("spot_price", 0)
            volatility = (strategy_data["near_leg"].get("volatility", 0) + 
                          strategy_data["far_leg"].get("volatility", 0)) / 2
        else:  # double_calendar
            spot_price = strategy_data["call_calendar"]["near_leg"].get("spot_price", 0)
            volatility = (strategy_data["call_calendar"]["near_leg"].get("volatility", 0) + 
                          strategy_data["put_calendar"]["near_leg"].get("volatility", 0)) / 2
        
        # Set up simulation parameters
        dt = 1 / 252  # Daily time step
        total_steps = days  # One step per day
        
        # Initial strategy value
        initial_value = strategy_data["price"]
        
        # Run simulations
        profitable_sims = 0
        
        for _ in range(simulations):
            # Simulate price path
            current_spot = spot_price
            
            for step in range(total_steps):
                # Generate random return using GBM
                z = np.random.normal()
                current_spot = current_spot * np.exp((0 - 0.5 * volatility**2) * dt + 
                                                   volatility * np.sqrt(dt) * z)
            
            # Calculate P&L at final spot
            min_price, max_price, step = price_range
            
            # Ensure the final spot is within our calculation range
            if current_spot < min_price:
                current_spot = min_price
            elif current_spot > max_price:
                current_spot = max_price
                
            # Find closest spot in our grid
            idx = int((current_spot - min_price) / step)
            idx = max(0, min(idx, int((max_price - min_price) / step)))
            
            # Get P&L
            pnl_result = self.calculate_profit_loss(
                strategy_data, 
                price_range=(min_price, max_price, step),
                days_passed=days
            )
            
            final_pnl = pnl_result["pnl_data"][idx]["pnl"]
            
            # Check if profitable
            if final_pnl > profit_threshold:
                profitable_sims += 1
                
        # Calculate probability
        pop = profitable_sims / simulations * 100
        
        return pop
