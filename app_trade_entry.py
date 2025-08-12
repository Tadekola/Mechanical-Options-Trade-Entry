# app_trade_entry.py
# Streamlit Mechanical Options Trade Entry Criteria App
# Author: US Options Recommender
# Date: 2025-08-12
#
# CHANGES/IMPROVEMENTS:
# - Grouped UI into logical sections: "Volatility Structure", "Market Volatility",
#   "Event Timing", and "Guardrails".
# - Added live data fetching via yfinance for SPY/QQQ price, options IV (near/far),
#   VIX/VXN, and ATR(5).
# - Auto-updating status lights: indicators recompute instantly on input/data change.
# - Trade Log: Append a row (CSV) each day with inputs, decision, and strategy suggestion.
# - Modularized functions with docstrings and clear naming.
# - Robust error handling and graceful fallbacks.
# - Clean, readable layout and consistent naming.

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, date
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# -----------------------------
# Constants and Configuration
# -----------------------------

SUPPORTED_TICKERS = ["SPY", "QQQ"]
VIX_BY_TICKER = {
    "SPY": "^VIX",  # S&P 500 implied vol index
    "QQQ": "^VXN",  # Nasdaq-100 implied vol index
}
DEFAULT_LOG_PATH = "trade_log.csv"

# Target expiries for term structure comparison
NEAR_DAYS_TARGET = 30
FAR_DAYS_TARGET = 60

# -----------------------------
# Utility Data Structures
# -----------------------------

@dataclass
class VolStructure:
    near_expiry: Optional[pd.Timestamp]
    far_expiry: Optional[pd.Timestamp]
    near_iv: Optional[float]
    far_iv: Optional[float]
    term_structure_gap_pts: Optional[float]  # difference in IV points

@dataclass
class MarketVol:
    vix_symbol: str
    vix_value: Optional[float]
    iv_rank: Optional[float]  # percentile based on 1 year VIX/VXN range
    atr_5: Optional[float]
    last_price: Optional[float]

@dataclass
class GuardrailsInput:
    strike_width: float
    require_no_event_within_2d: bool
    event_date: Optional[date]  # optional user-provided major event date

@dataclass
class DecisionResult:
    pass_all: bool
    reasons: List[str]
    suggested_strategy: Optional[str]

# -----------------------------
# Data Fetching
# -----------------------------

@st.cache_data(ttl=300)
def fetch_price_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch historical daily OHLCV data."""
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df
    return pd.DataFrame()

@st.cache_data(ttl=300)
def fetch_vix_history(vix_symbol: str, period: str = "1y") -> pd.DataFrame:
    """Fetch VIX/VXN daily history to compute IV Rank proxy."""
    df = yf.download(vix_symbol, period=period, interval="1d", auto_adjust=False, progress=False)
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df
    return pd.DataFrame()

@st.cache_data(ttl=120)
def fetch_last_price(ticker: str) -> Optional[float]:
    """Fetch last traded price."""
    t = yf.Ticker(ticker)
    info = t.fast_info if hasattr(t, "fast_info") else {}
    last = None
    try:
        last = float(info["last_price"])
    except Exception:
        # Fallback via recent close
        hist = t.history(period="5d")
        if not hist.empty:
            last = float(hist["Close"].iloc[-1])
    return last

@st.cache_data(ttl=180)
def fetch_option_chain_atm_iv(
    ticker: str,
    target_days: int,
    last_price: Optional[float],
) -> Tuple[Optional[pd.Timestamp], Optional[float]]:
    """
    For a target DTE, choose the expiry closest to that DTE, then compute an ATM IV by
    averaging the call/put IVs near spot.
    Returns: (expiry, iv_float or None)
    """
    t = yf.Ticker(ticker)
    try:
        exps = t.options
    except Exception:
        exps = []

    if not exps or last_price is None:
        return None, None

    # Convert to Timestamps, compute dte, pick closest to target_days
    today = pd.Timestamp(datetime.utcnow().date())
    expiry_dates = [pd.Timestamp(x) for x in exps]
    if not expiry_dates:
        return None, None

    dte = [ (ed - today).days for ed in expiry_dates ]
    idx = int(np.argmin([abs(d - target_days) if d >= 1 else 9999 for d in dte]))
    chosen_expiry = expiry_dates[idx]

    try:
        chain = t.option_chain(chosen_expiry.strftime("%Y-%m-%d"))
        calls = chain.calls
        puts = chain.puts
    except Exception:
        return None, None

    if calls is None or puts is None or calls.empty or puts.empty:
        return chosen_expiry, None

    # Find ATM by minimal distance to last price
    calls["dist"] = (calls["strike"] - last_price).abs()
    puts["dist"] = (puts["strike"] - last_price).abs()

    call_iv = None
    put_iv = None

    try:
        call_iv = float(calls.sort_values("dist").iloc[0]["impliedVolatility"])
    except Exception:
        pass
    try:
        put_iv = float(puts.sort_values("dist").iloc[0]["impliedVolatility"])
    except Exception:
        pass

    if call_iv is not None and put_iv is not None:
        return chosen_expiry, float((call_iv + put_iv) / 2.0)
    if call_iv is not None:
        return chosen_expiry, call_iv
    if put_iv is not None:
        return chosen_expiry, put_iv
    return chosen_expiry, None

# -----------------------------
# Calculations
# -----------------------------

def compute_atr(df: pd.DataFrame, period: int = 5) -> Optional[float]:
    """Compute ATR(period) using classic Wilder method on daily bars."""
    if df is None or df.empty or not all(c in df.columns for c in ["High", "Low", "Close"]):
        return None
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)

    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=period, min_periods=period).mean()
    val = atr.iloc[-1] if not atr.dropna().empty else None
    return float(val) if val is not None and not math.isnan(val) else None


def compute_iv_rank_from_vix(vix_hist: pd.DataFrame, current_vix: Optional[float]) -> Optional[float]:
    """
    IV Rank proxy: place current VIX within the 1-year high/low range.
    Returns a 0-100 percentile (float).
    """
    if current_vix is None or vix_hist is None or vix_hist.empty or "Close" not in vix_hist.columns:
        return None
    low = float(vix_hist["Close"].min())
    high = float(vix_hist["Close"].max())
    if high <= low:
        return None
    ivr = 100.0 * ((current_vix - low) / (high - low))
    ivr_clamped = float(np.clip(ivr, 0, 100))
    return ivr_clamped


def build_vol_structure(
    ticker: str,
    last_price: Optional[float],
) -> VolStructure:
    """Construct near vs far IVs and compute term structure gap (in IV points)."""
    near_exp, near_iv = fetch_option_chain_atm_iv(ticker, NEAR_DAYS_TARGET, last_price)
    far_exp, far_iv = fetch_option_chain_atm_iv(ticker, FAR_DAYS_TARGET, last_price)
    gap_pts = None
    if near_iv is not None and far_iv is not None:
        gap_pts = float((far_iv - near_iv) * 100.0)  # convert from decimals to 'IV points'
    return VolStructure(near_expiry=near_exp, far_expiry=far_exp, near_iv=near_iv, far_iv=far_iv, term_structure_gap_pts=gap_pts)


def build_market_vol(
    ticker: str,
    price_hist: pd.DataFrame,
) -> MarketVol:
    """Compile VIX/VXN, IV Rank, ATR(5), and last price."""
    last_px = None
    if not price_hist.empty:
        last_px = float(price_hist["Close"].iloc[-1])

    atr5 = compute_atr(price_hist, period=5)

    vix_symbol = VIX_BY_TICKER.get(ticker, "^VIX")
    vix_hist = fetch_vix_history(vix_symbol, period="1y")
    vix_value = float(vix_hist["Close"].iloc[-1]) if not vix_hist.empty else None
    iv_rank = compute_iv_rank_from_vix(vix_hist, vix_value)

    if last_px is None:
        last_px = fetch_last_price(ticker)

    return MarketVol(vix_symbol=vix_symbol, vix_value=vix_value, iv_rank=iv_rank, atr_5=atr5, last_price=last_px)


def check_event_within_2_days(require_no_event: bool, event_date: Optional[date]) -> bool:
    """
    Returns True if 'no major event within 2 days' condition holds.
    If require_no_event is True and event_date is within T+2 calendar days, returns False.
    Otherwise True.
    """
    if not require_no_event:
        return True
    if not event_date:
        # If user requires no event but doesn't provide a date, assume safe by default
        return True
    today = datetime.utcnow().date()
    delta = (event_date - today).days
    return delta > 2


def final_decision(
    term_structure_gap_pts: Optional[float],
    iv_rank: Optional[float],
    vix_value: Optional[float],
    atr_5: Optional[float],
    strike_width: float,
    no_event_within_2d: bool,
) -> DecisionResult:
    """
    Apply rules:
      - Term structure gap > 2 IV points
      - IV Rank between 30–60
      - VIX between 15–25
      - ATR(5) < strike width
      - No major event within 2 days
    """
    reasons: List[str] = []
    pass_all = True

    # Term structure gap
    if term_structure_gap_pts is None:
        pass_all = False
        reasons.append("Term structure gap unavailable.")
    else:
        if term_structure_gap_pts > 2.0:
            reasons.append(f"PASS: Term structure gap {term_structure_gap_pts:.2f} > 2.0 IV pts.")
        else:
            pass_all = False
            reasons.append(f"FAIL: Term structure gap {term_structure_gap_pts:.2f} ≤ 2.0 IV pts.")

    # IV Rank
    if iv_rank is None:
        pass_all = False
        reasons.append("IV Rank unavailable.")
    else:
        if 30.0 <= iv_rank <= 60.0:
            reasons.append(f"PASS: IV Rank {iv_rank:.1f} within 30–60.")
        else:
            pass_all = False
            reasons.append(f"FAIL: IV Rank {iv_rank:.1f} not in 30–60.")

    # VIX/VXN
    if vix_value is None:
        pass_all = False
        reasons.append("VIX/VXN unavailable.")
    else:
        if 15.0 <= vix_value <= 25.0:
            reasons.append(f"PASS: VIX {vix_value:.2f} within 15–25.")
        else:
            pass_all = False
            reasons.append(f"FAIL: VIX {vix_value:.2f} not in 15–25.")

    # ATR vs strike width
    if atr_5 is None:
        pass_all = False
        reasons.append("ATR(5) unavailable.")
    else:
        if atr_5 < strike_width:
            reasons.append(f"PASS: ATR(5) {atr_5:.2f} < strike width {strike_width:.2f}.")
        else:
            pass_all = False
            reasons.append(f"FAIL: ATR(5) {atr_5:.2f} ≥ strike width {strike_width:.2f}.")

    # Event timing
    if no_event_within_2d:
        reasons.append("PASS: No major event within 2 days.")
    else:
        pass_all = False
        reasons.append("FAIL: Major event within 2 days.")

    # Suggest strategy
    suggested_strategy = None
    if pass_all:
        # Favor calendars/double calendars given positive term structure and mid IVR
        if term_structure_gap_pts and term_structure_gap_pts > 4.0:
            suggested_strategy = "Double Calendar (wider width due to strong contango)"
        else:
            suggested_strategy = "Calendar Spread (center near spot)"

    return DecisionResult(pass_all=pass_all, reasons=reasons, suggested_strategy=suggested_strategy)

# -----------------------------
# Trade Log
# -----------------------------

def append_trade_log(
    path: str,
    ticker: str,
    dt: datetime,
    vol: VolStructure,
    mkt: MarketVol,
    guard: GuardrailsInput,
    result: DecisionResult,
) -> None:
    """Append a single decision row to CSV with inputs and outputs."""
    row = {
        "timestamp_utc": dt.isoformat(timespec="seconds"),
        "ticker": ticker,
        "near_expiry": vol.near_expiry.strftime("%Y-%m-%d") if vol.near_expiry else None,
        "far_expiry": vol.far_expiry.strftime("%Y-%m-%d") if vol.far_expiry else None,
        "near_iv": vol.near_iv,
        "far_iv": vol.far_iv,
        "term_structure_gap_pts": vol.term_structure_gap_pts,
        "vix_symbol": mkt.vix_symbol,
        "vix_value": mkt.vix_value,
        "iv_rank": mkt.iv_rank,
        "atr_5": mkt.atr_5,
        "last_price": mkt.last_price,
        "strike_width": guard.strike_width,
        "require_no_event_within_2d": guard.require_no_event_within_2d,
        "event_date": guard.event_date.isoformat() if guard.event_date else None,
        "decision_pass": result.pass_all,
        "suggested_strategy": result.suggested_strategy,
        "reasons": " | ".join(result.reasons),
    }
    df_new = pd.DataFrame([row])
    if os.path.exists(path):
        try:
            df_old = pd.read_csv(path)
            df_all = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            df_all = df_new
    else:
        df_all = df_new
    df_all.to_csv(path, index=False)

# -----------------------------
# UI Helpers
# -----------------------------

def status_light(label: str, ok: bool, help_text: Optional[str] = None) -> None:
    """Colored status light using emoji and markdown."""
    icon = "🟢" if ok else "🔴"
    if help_text:
        st.markdown(f"{icon} **{label}** — {help_text}")
    else:
        st.markdown(f"{icon} **{label}**")


def section_header(title: str):
    st.subheader(title, divider="gray")

# -----------------------------
# Streamlit App
# -----------------------------

def main():
    st.set_page_config(page_title="Mechanical Entry Criteria", page_icon="📈", layout="wide")
    st.title("Mechanical Options Trade Entry Criteria")
    st.caption("Calendar/Double-Calendar entry checker with live vol data and guardrails")

    # Sidebar: General Controls
    with st.sidebar:
        st.header("Controls")
        ticker = st.selectbox("Underlying", SUPPORTED_TICKERS, index=0)
        strike_width = st.number_input("Strike Width ($)", min_value=0.5, max_value=50.0, value=5.0, step=0.5)
        require_no_event = st.checkbox("Require no major event within 2 days", value=True)
        event_date = st.date_input("Major event date (optional)", value=None)
        log_path = st.text_input("Trade Log Path", value=DEFAULT_LOG_PATH)
        st.caption("Note: Data auto-refreshes when inputs change.")

    # Fetch core data
    price_hist = fetch_price_history(ticker, period="1y")
    market_vol = build_market_vol(ticker, price_hist)
    vol_struct = build_vol_structure(ticker, market_vol.last_price)

    # Layout with columns for status lights
    colA, colB = st.columns([1, 2])

    # Volatility Structure Section
    with colA:
        section_header("Volatility Structure")
        if vol_struct.near_expiry:
            st.write(f"Near Expiry: {vol_struct.near_expiry.date()}")
        if vol_struct.far_expiry:
            st.write(f"Far Expiry: {vol_struct.far_expiry.date()}")
        st.write(f"Near IV (ATM est): {vol_struct.near_iv:.2%}" if vol_struct.near_iv is not None else "Near IV: unavailable")
        st.write(f"Far IV (ATM est): {vol_struct.far_iv:.2%}" if vol_struct.far_iv is not None else "Far IV: unavailable")
        if vol_struct.term_structure_gap_pts is not None:
            status_light(
                "Term Structure Gap > 2 pts",
                vol_struct.term_structure_gap_pts > 2.0,
                f"{vol_struct.term_structure_gap_pts:.2f} pts"
            )
        else:
            status_light("Term Structure Gap > 2 pts", False, "Gap unavailable")

    # Market Volatility Section
    with colB:
        section_header("Market Volatility")
        st.write(f"Last Price: {market_vol.last_price:.2f}" if market_vol.last_price is not None else "Last Price: unavailable")
        st.write(f"{market_vol.vix_symbol} (VIX/VXN): {market_vol.vix_value:.2f}" if market_vol.vix_value is not None else f"{market_vol.vix_symbol}: unavailable")
        st.write(f"IV Rank (VIX proxy, 1y): {market_vol.iv_rank:.1f}" if market_vol.iv_rank is not None else "IV Rank: unavailable")
        st.write(f"ATR(5): {market_vol.atr_5:.2f}" if market_vol.atr_5 is not None else "ATR(5): unavailable")

        if market_vol.iv_rank is not None:
            status_light("IV Rank 30–60", 30.0 <= market_vol.iv_rank <= 60.0, f"{market_vol.iv_rank:.1f}")
        else:
            status_light("IV Rank 30–60", False, "Unavailable")

        if market_vol.vix_value is not None:
            status_light("VIX 15–25", 15.0 <= market_vol.vix_value <= 25.0, f"{market_vol.vix_value:.2f}")
        else:
            status_light("VIX 15–25", False, "Unavailable")

    # Event Timing
    section_header("Event Timing")
    no_event_within_2d = check_event_within_2_days(require_no_event, event_date)
    if require_no_event:
        if event_date:
            status_light("No major event within 2 days", no_event_within_2d, f"Event: {event_date.isoformat()}")
        else:
            status_light("No major event within 2 days", True, "No event provided")
    else:
        status_light("No major event within 2 days", True, "Check disabled")

    # Guardrails
    section_header("Guardrails")
    st.write(f"Strike width: ${strike_width:.2f}")
    if market_vol.atr_5 is not None:
        status_light("ATR(5) < Strike Width", market_vol.atr_5 < strike_width, f"ATR(5): {market_vol.atr_5:.2f}")
    else:
        status_light("ATR(5) < Strike Width", False, "ATR unavailable")

    # Final Decision
    section_header("Final Decision")
    guard_input = GuardrailsInput(
        strike_width=strike_width,
        require_no_event_within_2d=require_no_event,
        event_date=event_date
    )
    result = final_decision(
        term_structure_gap_pts=vol_struct.term_structure_gap_pts,
        iv_rank=market_vol.iv_rank,
        vix_value=market_vol.vix_value,
        atr_5=market_vol.atr_5,
        strike_width=strike_width,
        no_event_within_2d=no_event_within_2d,
    )

    if result.pass_all:
        st.success("ENTRY CONDITIONS MET ✅")
        if result.suggested_strategy:
            st.markdown(f"**Suggested Strategy:** {result.suggested_strategy}")
    else:
        st.error("ENTRY CONDITIONS NOT MET ❌")

    with st.expander("Decision Details"):
        for reason in result.reasons:
            st.markdown(f"- {reason}")

    # Trade Log
    st.divider()
    st.subheader("Trade Log")
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Save Decision to Log"):
            try:
                append_trade_log(
                    path=log_path,
                    ticker=ticker,
                    dt=datetime.utcnow(),
                    vol=vol_struct,
                    mkt=market_vol,
                    guard=guard_input,
                    result=result,
                )
                st.success(f"Saved to {log_path}")
            except Exception as e:
                st.error(f"Failed to save log: {e}")
    with c2:
        if os.path.exists(log_path):
            try:
                df_log = pd.read_csv(log_path)
                st.dataframe(df_log.tail(50), use_container_width=True, hide_index=True)
            except Exception as e:
                st.warning(f"Could not read log: {e}")
        else:
            st.info("No log file found yet.")

    st.caption("Note: IV Rank uses 1y VIX/VXN percentile as a proxy. Term structure IVs estimated from ATM options near 30d/60d.")

if __name__ == "__main__":
    main()
