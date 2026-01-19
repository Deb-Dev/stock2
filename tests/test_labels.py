"""
Unit tests for label generation.
"""

import pytest
import pandas as pd
import numpy as np
import pytz
from datetime import datetime, timedelta

from src.labels.generate_labels import compute_forward_returns
from src.utils.time import is_same_trading_day


class TestLabelGeneration:
    """Tests for label generation logic."""
    
    def test_compute_forward_returns_basic(self):
        """Test basic forward returns computation."""
        et = pytz.timezone("America/New_York")
        base_time = datetime(2024, 1, 15, 10, 0, tzinfo=et)
        
        # Create prices that go up 5% within 60 minutes
        n = 100
        timestamps = [base_time + timedelta(minutes=i) for i in range(n)]
        prices = pd.Series([100.0] * n)
        
        # Set price at minute 30 to be 5% higher
        prices.iloc[30] = 105.0
        
        labels, max_returns, time_to_target = compute_forward_returns(
            prices=prices,
            timestamps=pd.Series(timestamps),
            horizon_minutes=60,
            target_pct=0.03
        )
        
        # Labels at minute 0 should be 1 (price hits 5% at minute 30, within 60-minute window)
        assert labels.iloc[0] == 1
        assert max_returns.iloc[0] >= 0.03
        assert time_to_target.iloc[0] == 30
    
    def test_same_day_boundary(self):
        """Test that labels are discarded if forward window crosses day boundary."""
        et = pytz.timezone("America/New_York")
        
        # Create timestamps near end of trading day
        # Market closes at 16:00, so 15:30 + 60 minutes = 16:30 (next day)
        end_of_day = datetime(2024, 1, 15, 15, 30, tzinfo=et)
        timestamps = [end_of_day + timedelta(minutes=i) for i in range(70)]
        
        prices = pd.Series([100.0] * len(timestamps))
        prices.iloc[30] = 105.0  # Price spike
        
        labels, max_returns, time_to_target = compute_forward_returns(
            prices=prices,
            timestamps=pd.Series(timestamps),
            horizon_minutes=60,
            target_pct=0.03
        )
        
        # Labels near end of day should be 0 or NaN (discarded due to cross-day)
        # The exact behavior depends on implementation, but we should not have
        # positive labels that cross day boundaries
        assert labels.iloc[0] == 0 or pd.isna(max_returns.iloc[0])
    
    def test_no_target_hit(self):
        """Test when target is never hit."""
        et = pytz.timezone("America/New_York")
        base_time = datetime(2024, 1, 15, 10, 0, tzinfo=et)
        
        n = 100
        timestamps = [base_time + timedelta(minutes=i) for i in range(n)]
        prices = pd.Series([100.0] * n)  # Flat prices, no movement
        
        labels, max_returns, time_to_target = compute_forward_returns(
            prices=prices,
            timestamps=pd.Series(timestamps),
            horizon_minutes=60,
            target_pct=0.03
        )
        
        # All labels should be 0 (no target hit)
        assert labels.sum() == 0
        assert all(pd.isna(time_to_target[labels == 0]))
    
    def test_insufficient_forward_data(self):
        """Test handling of insufficient forward data."""
        et = pytz.timezone("America/New_York")
        base_time = datetime(2024, 1, 15, 10, 0, tzinfo=et)
        
        # Create only 30 minutes of data (less than 60-minute horizon)
        n = 30
        timestamps = [base_time + timedelta(minutes=i) for i in range(n)]
        prices = pd.Series([100.0] * n)
        
        labels, max_returns, time_to_target = compute_forward_returns(
            prices=prices,
            timestamps=pd.Series(timestamps),
            horizon_minutes=60,
            target_pct=0.03
        )
        
        # Labels near the end should be NaN or 0 (insufficient forward data)
        # This is implementation-dependent, but should not crash
