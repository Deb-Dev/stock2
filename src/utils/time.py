"""
Time utilities for market hours and timezone handling.

All time operations must respect market hours (09:30-16:00 ET)
and handle timezone conversions correctly.
"""

from datetime import datetime, time
from typing import Optional
import pytz
import pandas as pd


# Timezone constants
ET = pytz.timezone("America/New_York")
UTC = pytz.UTC

# Market hours (ET)
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)


def is_market_hours(timestamp: pd.Timestamp, tz: pytz.BaseTzInfo = ET) -> bool:
    """
    Check if timestamp is within market hours (09:30-16:00 ET).
    
    Args:
        timestamp: Timestamp to check
        tz: Timezone (default: ET)
        
    Returns:
        True if within market hours, False otherwise
    """
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(tz)
    else:
        timestamp = timestamp.tz_convert(tz)
    
    time_only = timestamp.time()
    return MARKET_OPEN <= time_only < MARKET_CLOSE


def filter_market_hours(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """
    Filter DataFrame to only include market hours (09:30-16:00 ET).
    
    Args:
        df: DataFrame with timestamp column
        timestamp_col: Name of timestamp column
        
    Returns:
        Filtered DataFrame with only market hours data
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Column '{timestamp_col}' not found in DataFrame")
    
    mask = df[timestamp_col].apply(is_market_hours)
    filtered = df[mask].copy()
    
    return filtered


def get_trading_day(timestamp: pd.Timestamp, tz: pytz.BaseTzInfo = ET) -> pd.Timestamp:
    """
    Get the trading day (date) for a given timestamp.
    
    Args:
        timestamp: Timestamp
        tz: Timezone (default: ET)
        
    Returns:
        Trading day as date (midnight ET)
    """
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(tz)
    else:
        timestamp = timestamp.tz_convert(tz)
    
    # Return date at midnight ET
    return timestamp.normalize()


def is_same_trading_day(ts1: pd.Timestamp, ts2: pd.Timestamp, tz: pytz.BaseTzInfo = ET) -> bool:
    """
    Check if two timestamps are on the same trading day.
    
    Args:
        ts1: First timestamp
        ts2: Second timestamp
        tz: Timezone (default: ET)
        
    Returns:
        True if same trading day, False otherwise
    """
    day1 = get_trading_day(ts1, tz)
    day2 = get_trading_day(ts2, tz)
    return day1 == day2


def ensure_et_timezone(timestamp: pd.Timestamp) -> pd.Timestamp:
    """
    Ensure timestamp is in ET timezone.
    
    Args:
        timestamp: Timestamp (may be naive or in different timezone)
        
    Returns:
        Timestamp in ET timezone
    """
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(ET)
    else:
        return timestamp.tz_convert(ET)
