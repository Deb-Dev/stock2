"""
Unit tests for data ingestion components.
"""

import pytest
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import pytz

from src.utils.time import (
    is_market_hours,
    filter_market_hours,
    get_trading_day,
    is_same_trading_day,
)
from src.ingestion.fetch_intraday import get_existing_dates


class TestTimeUtils:
    """Tests for time utility functions."""
    
    def test_is_market_hours(self):
        """Test market hours detection."""
        et = pytz.timezone("America/New_York")
        
        # Market open
        open_time = pd.Timestamp("2024-01-15 09:30:00", tz=et)
        assert is_market_hours(open_time) is True
        
        # Market close (exclusive)
        close_time = pd.Timestamp("2024-01-15 16:00:00", tz=et)
        assert is_market_hours(close_time) is False
        
        # Before market open
        before_open = pd.Timestamp("2024-01-15 09:29:00", tz=et)
        assert is_market_hours(before_open) is False
        
        # After market close
        after_close = pd.Timestamp("2024-01-15 16:01:00", tz=et)
        assert is_market_hours(after_close) is False
        
        # Middle of day
        midday = pd.Timestamp("2024-01-15 12:00:00", tz=et)
        assert is_market_hours(midday) is True
    
    def test_filter_market_hours(self):
        """Test filtering DataFrame to market hours only."""
        et = pytz.timezone("America/New_York")
        
        timestamps = [
            pd.Timestamp("2024-01-15 09:29:00", tz=et),  # Before open
            pd.Timestamp("2024-01-15 10:00:00", tz=et),  # Market hours
            pd.Timestamp("2024-01-15 12:00:00", tz=et),  # Market hours
            pd.Timestamp("2024-01-15 16:00:00", tz=et),  # At close (excluded)
            pd.Timestamp("2024-01-15 16:01:00", tz=et),  # After close
        ]
        
        df = pd.DataFrame({
            'timestamp': timestamps,
            'value': range(len(timestamps))
        })
        
        filtered = filter_market_hours(df, timestamp_col='timestamp')
        
        assert len(filtered) == 2
        assert all(is_market_hours(ts) for ts in filtered['timestamp'])
    
    def test_get_trading_day(self):
        """Test trading day extraction."""
        et = pytz.timezone("America/New_York")
        
        ts = pd.Timestamp("2024-01-15 12:30:00", tz=et)
        trading_day = get_trading_day(ts)
        
        assert trading_day.date() == date(2024, 1, 15)
        assert trading_day.hour == 0
        assert trading_day.minute == 0
    
    def test_is_same_trading_day(self):
        """Test same trading day detection."""
        et = pytz.timezone("America/New_York")
        
        ts1 = pd.Timestamp("2024-01-15 10:00:00", tz=et)
        ts2 = pd.Timestamp("2024-01-15 14:00:00", tz=et)
        ts3 = pd.Timestamp("2024-01-16 10:00:00", tz=et)
        
        assert is_same_trading_day(ts1, ts2) is True
        assert is_same_trading_day(ts1, ts3) is False


class TestIngestion:
    """Tests for ingestion functions."""
    
    def test_get_existing_dates(self, tmp_path):
        """Test detection of existing data files."""
        data_dir = tmp_path / "data" / "raw"
        data_dir.mkdir(parents=True)
        
        # Create some test files
        (data_dir / "QBTS_2024-01-15.parquet").touch()
        (data_dir / "QBTS_2024-01-16.parquet").touch()
        (data_dir / "IONQ_2024-01-15.parquet").touch()
        
        existing = get_existing_dates("QBTS", data_dir)
        
        assert date(2024, 1, 15) in existing
        assert date(2024, 1, 16) in existing
        assert date(2024, 1, 17) not in existing
        
        # Different symbol
        existing_ionq = get_existing_dates("IONQ", data_dir)
        assert date(2024, 1, 15) in existing_ionq
        assert len(existing_ionq) == 1
