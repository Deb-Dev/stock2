"""
Feature definition functions.

Pure, deterministic functions that compute features from OHLCV data.
All features are derived only from past data (causal).

14 feature channels:
1. Log returns (1, 5, 15, 30 minute)
2. Candle geometry (body, wick ratios)
3. Volatility (rolling std dev)
4. Volume anomalies (time-of-day normalized)
5. VWAP position and slope
6. Momentum (short and medium term)
"""

from typing import Tuple
import numpy as np
import pandas as pd
from src.utils.logging import get_logger

logger = get_logger(__name__)


def log_returns(prices: pd.Series, periods: list = [1, 5, 15, 30]) -> pd.DataFrame:
    """
    Compute log returns for multiple periods.
    
    Args:
        prices: Price series (typically close prices)
        periods: List of periods for returns
        
    Returns:
        DataFrame with columns: log_return_1, log_return_5, etc.
    """
    result = pd.DataFrame(index=prices.index)
    
    for period in periods:
        result[f'log_return_{period}'] = np.log(prices / prices.shift(period))
    
    return result


def candle_geometry(
    open_prices: pd.Series,
    high_prices: pd.Series,
    low_prices: pd.Series,
    close_prices: pd.Series
) -> pd.DataFrame:
    """
    Compute candle geometry features.
    
    Features:
    - Body ratio: (close - open) / (high - low)
    - Upper wick ratio: (high - max(open, close)) / (high - low)
    - Lower wick ratio: (min(open, close) - low) / (high - low)
    
    Args:
        open_prices: Open price series
        high_prices: High price series
        low_prices: Low price series
        close_prices: Close price series
        
    Returns:
        DataFrame with candle geometry features
    """
    result = pd.DataFrame(index=open_prices.index)
    
    # Price range
    price_range = high_prices - low_prices
    
    # Body (close - open)
    body = close_prices - open_prices
    
    # Handle zero price range (flat candles)
    zero_range_mask = price_range == 0
    price_range_safe = price_range.copy()
    price_range_safe[zero_range_mask] = 1.0  # Use 1.0 to avoid division by zero, will set ratios to 0
    
    # Body ratio
    result['body_ratio'] = body / price_range_safe
    result.loc[zero_range_mask, 'body_ratio'] = 0.0  # Flat candle = 0 body ratio
    
    # Upper wick
    upper_wick = high_prices - np.maximum(open_prices, close_prices)
    result['upper_wick_ratio'] = upper_wick / price_range_safe
    result.loc[zero_range_mask, 'upper_wick_ratio'] = 0.0
    
    # Lower wick
    lower_wick = np.minimum(open_prices, close_prices) - low_prices
    result['lower_wick_ratio'] = lower_wick / price_range_safe
    result.loc[zero_range_mask, 'lower_wick_ratio'] = 0.0
    
    return result


def rolling_volatility(
    returns: pd.Series,
    window: int = 20
) -> pd.Series:
    """
    Compute rolling standard deviation of returns (volatility).
    
    Args:
        returns: Return series
        window: Rolling window size
        
    Returns:
        Series with rolling volatility
    """
    return returns.rolling(window=window, min_periods=1).std()


def volume_anomaly(
    volume: pd.Series,
    timestamp: pd.Series,
    lookback_days: int = 20
) -> pd.Series:
    """
    Compute time-of-day normalized volume anomalies.
    
    For each minute of the day, compute z-score relative to historical
    volume at that same minute.
    
    Args:
        volume: Volume series
        timestamp: Timestamp series (must have time component)
        lookback_days: Number of days to use for normalization
        
    Returns:
        Series with volume z-scores
    """
    # Extract minute of day (0-389 for 09:30-16:00)
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize('America/New_York')
    else:
        timestamp = timestamp.dt.tz_convert('America/New_York')
    
    # Minute of day: minutes since 09:30
    time_of_day = (
        (timestamp.dt.hour - 9) * 60 + 
        timestamp.dt.minute - 30
    )
    
    result = pd.Series(index=volume.index, dtype=float)
    
    # For each unique minute of day, compute z-score
    for minute in time_of_day.unique():
        mask = time_of_day == minute
        
        # Get historical volumes at this minute
        historical_volumes = []
        current_date = None
        
        for idx in volume[mask].index:
            date = timestamp.loc[idx].date()
            if current_date != date:
                # New day - look back at previous days
                day_mask = (
                    (timestamp.dt.date == date) & 
                    (time_of_day == minute)
                )
                if day_mask.sum() > 0:
                    hist_vol = volume[day_mask].iloc[0]
                    if pd.notna(hist_vol):
                        historical_volumes.append(hist_vol)
                current_date = date
        
        if len(historical_volumes) >= 5:  # Need at least 5 samples
            mean_vol = np.mean(historical_volumes[-lookback_days:])
            std_vol = np.std(historical_volumes[-lookback_days:])
            
            if std_vol > 0:
                result[mask] = (volume[mask] - mean_vol) / std_vol
            else:
                result[mask] = 0.0
        else:
            result[mask] = 0.0
    
    return result


def vwap_features(
    prices: pd.Series,
    volumes: pd.Series,
    window: int = 60
) -> pd.DataFrame:
    """
    Compute VWAP (Volume-Weighted Average Price) position and slope.
    
    Features:
    - VWAP position: (price - VWAP) / VWAP
    - VWAP slope: Rate of change of VWAP
    
    Args:
        prices: Price series (typically close)
        volumes: Volume series
        window: Rolling window for VWAP calculation
        
    Returns:
        DataFrame with VWAP features
    """
    result = pd.DataFrame(index=prices.index)
    
    # VWAP = sum(price * volume) / sum(volume) over window
    price_volume = prices * volumes
    vwap = price_volume.rolling(window=window, min_periods=1).sum() / \
           volumes.rolling(window=window, min_periods=1).sum()
    
    # VWAP position (normalized)
    result['vwap_position'] = (prices - vwap) / vwap
    
    # VWAP slope (rate of change)
    result['vwap_slope'] = vwap.pct_change()
    
    return result


def momentum_features(
    prices: pd.Series,
    short_window: int = 5,
    medium_window: int = 15
) -> pd.DataFrame:
    """
    Compute momentum features.
    
    Features:
    - Short-term momentum: (price - price[short_window]) / price[short_window]
    - Medium-term momentum: (price - price[medium_window]) / price[medium_window]
    - Momentum ratio: short / medium
    
    Args:
        prices: Price series
        short_window: Short-term lookback window
        medium_window: Medium-term lookback window
        
    Returns:
        DataFrame with momentum features
    """
    result = pd.DataFrame(index=prices.index)
    
    # Short-term momentum
    result['momentum_short'] = prices.pct_change(short_window)
    
    # Medium-term momentum
    result['momentum_medium'] = prices.pct_change(medium_window)
    
    # Momentum ratio
    result['momentum_ratio'] = result['momentum_short'] / \
                               result['momentum_medium'].replace(0, np.nan)
    
    return result


def compute_all_features(
    df: pd.DataFrame,
    lookback_minutes: int = 60
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute all 14 feature channels for each timestamp.
    
    Creates sequences of length lookback_minutes for each valid timestamp.
    
    Args:
        df: DataFrame with columns: timestamp, open, high, low, close, volume
        lookback_minutes: Number of minutes to look back (default: 60)
        
    Returns:
        Tuple of (feature_df, sequence_tensor)
        - feature_df: DataFrame with all features
        - sequence_tensor: 3D array (n_samples, n_channels, lookback_minutes)
    """
    logger.info(f"Computing features for {len(df)} rows")
    
    # Ensure sorted by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Compute individual feature groups
    features_list = []
    
    # 1. Log returns (4 channels)
    log_ret = log_returns(df['close'], periods=[1, 5, 15, 30])
    features_list.append(log_ret)
    
    # 2. Candle geometry (3 channels)
    candle = candle_geometry(
        df['open'], df['high'], df['low'], df['close']
    )
    features_list.append(candle)
    
    # 3. Volatility (1 channel)
    returns_1min = log_returns(df['close'], periods=[1])
    volatility = rolling_volatility(returns_1min['log_return_1'], window=20)
    features_list.append(pd.DataFrame({'volatility': volatility}))
    
    # 4. Volume anomaly (1 channel)
    volume_anom = volume_anomaly(df['volume'], df['timestamp'])
    features_list.append(pd.DataFrame({'volume_anomaly': volume_anom}))
    
    # 5. VWAP features (2 channels)
    vwap = vwap_features(df['close'], df['volume'], window=60)
    features_list.append(vwap)
    
    # 6. Momentum features (3 channels)
    momentum = momentum_features(df['close'], short_window=5, medium_window=15)
    features_list.append(momentum)
    
    # Combine all features
    feature_df = pd.concat(features_list, axis=1)
    feature_df['timestamp'] = df['timestamp'].values
    
    # Count valid features
    n_valid = feature_df.dropna().shape[0]
    logger.info(f"Valid feature rows: {n_valid} / {len(feature_df)}")
    
    # Create sequences
    sequences = []
    valid_indices = []
    
    for i in range(lookback_minutes, len(feature_df)):
        # Check if we have enough lookback data
        feature_window = feature_df.iloc[i-lookback_minutes:i]
        
        if feature_window.isna().sum().sum() == 0:  # No NaN values
            # Extract feature values (exclude timestamp)
            feature_values = feature_window.drop('timestamp', axis=1).values.T
            sequences.append(feature_values)
            valid_indices.append(i)
    
    if sequences:
        sequence_tensor = np.array(sequences)  # Shape: (n_samples, n_channels, lookback_minutes)
        logger.info(f"Created {len(sequences)} sequences of shape {sequence_tensor.shape}")
    else:
        sequence_tensor = np.array([]).reshape(0, 14, lookback_minutes)
        logger.warning("No valid sequences created")
    
    # Return feature DataFrame and sequences
    return feature_df, sequence_tensor
