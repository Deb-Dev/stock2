"""
Unit tests for feature engineering functions.
"""

import pytest
import pandas as pd
import numpy as np
import pytz
from datetime import datetime, timedelta

from src.features.feature_defs import (
    log_returns,
    candle_geometry,
    rolling_volatility,
    vwap_features,
    momentum_features,
    compute_all_features,
)


class TestLogReturns:
    """Tests for log returns computation."""
    
    def test_log_returns_basic(self):
        """Test basic log returns calculation."""
        prices = pd.Series([100, 101, 102, 103, 104])
        result = log_returns(prices, periods=[1])
        
        assert len(result) == len(prices)
        assert 'log_return_1' in result.columns
        assert pd.isna(result.iloc[0]['log_return_1'])  # First value should be NaN
    
    def test_log_returns_multiple_periods(self):
        """Test log returns for multiple periods."""
        prices = pd.Series([100, 101, 102, 103, 104, 105])
        result = log_returns(prices, periods=[1, 2, 3])
        
        assert 'log_return_1' in result.columns
        assert 'log_return_2' in result.columns
        assert 'log_return_3' in result.columns


class TestCandleGeometry:
    """Tests for candle geometry features."""
    
    def test_candle_geometry(self):
        """Test candle geometry computation."""
        n = 10
        open_prices = pd.Series(np.random.uniform(100, 110, n))
        high_prices = open_prices + np.random.uniform(0, 5, n)
        low_prices = open_prices - np.random.uniform(0, 5, n)
        close_prices = pd.Series(np.random.uniform(low_prices, high_prices))
        
        result = candle_geometry(open_prices, high_prices, low_prices, close_prices)
        
        assert 'body_ratio' in result.columns
        assert 'upper_wick_ratio' in result.columns
        assert 'lower_wick_ratio' in result.columns
        assert len(result) == n


class TestVolatility:
    """Tests for volatility computation."""
    
    def test_rolling_volatility(self):
        """Test rolling volatility calculation."""
        returns = pd.Series([0.01, -0.02, 0.015, -0.01, 0.02, -0.015])
        result = rolling_volatility(returns, window=3)
        
        assert len(result) == len(returns)
        assert not pd.isna(result.iloc[-1])  # Last value should be computed


class TestVWAP:
    """Tests for VWAP features."""
    
    def test_vwap_features(self):
        """Test VWAP position and slope."""
        prices = pd.Series([100, 101, 102, 103, 104, 105])
        volumes = pd.Series([1000, 1100, 1200, 1300, 1400, 1500])
        
        result = vwap_features(prices, volumes, window=3)
        
        assert 'vwap_position' in result.columns
        assert 'vwap_slope' in result.columns
        assert len(result) == len(prices)


class TestMomentum:
    """Tests for momentum features."""
    
    def test_momentum_features(self):
        """Test momentum computation."""
        prices = pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110])
        
        result = momentum_features(prices, short_window=2, medium_window=5)
        
        assert 'momentum_short' in result.columns
        assert 'momentum_medium' in result.columns
        assert 'momentum_ratio' in result.columns


class TestComputeAllFeatures:
    """Tests for complete feature computation."""
    
    def test_compute_all_features(self):
        """Test computing all features and sequences."""
        # Create sample OHLCV data
        n = 100
        et = pytz.timezone("America/New_York")
        base_time = datetime(2024, 1, 15, 9, 30, tzinfo=et)
        
        timestamps = [base_time + timedelta(minutes=i) for i in range(n)]
        
        df = pd.DataFrame({
            'timestamp': timestamps,
            'open': np.random.uniform(100, 110, n),
            'high': np.random.uniform(110, 120, n),
            'low': np.random.uniform(90, 100, n),
            'close': np.random.uniform(100, 110, n),
            'volume': np.random.uniform(1000, 10000, n),
        })
        
        # Ensure high >= close >= low and high >= open >= low
        df['high'] = np.maximum(df['high'], np.maximum(df['open'], df['close']))
        df['low'] = np.minimum(df['low'], np.minimum(df['open'], df['close']))
        
        feature_df, sequences = compute_all_features(df, lookback_minutes=60)
        
        assert not feature_df.empty
        assert len(sequences) > 0
        assert sequences.shape[1] == 14  # 14 feature channels
        assert sequences.shape[2] == 60  # 60 minutes lookback
