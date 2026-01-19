"""
Walk-forward dataset builder.

Creates time-safe day-based splits for walk-forward validation.
- Day-based splits only (no random sampling)
- Expanding training window
- Normalization stats computed per fold from training data only
- No shared state across folds
"""

from pathlib import Path
from typing import Iterator, Optional, Tuple, Dict
import pandas as pd
import numpy as np
import yaml
from datetime import datetime, date
from dataclasses import dataclass

from src.utils.logging import get_logger
from src.utils.time import get_trading_day, ensure_et_timezone

logger = get_logger(__name__)


@dataclass
class WalkForwardFold:
    """Represents a single walk-forward fold."""
    fold_id: int
    train_start_date: date
    train_end_date: date
    val_start_date: date
    val_end_date: date
    test_start_date: date
    test_end_date: date
    train_sequences: np.ndarray
    train_labels: np.ndarray
    val_sequences: np.ndarray
    val_labels: np.ndarray
    test_sequences: np.ndarray
    test_labels: np.ndarray
    feature_stats: Dict[str, Dict[str, float]]  # Mean and std per feature channel


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_trading_days(timestamps: np.ndarray) -> pd.Series:
    """
    Extract unique trading days from timestamps.
    
    Args:
        timestamps: Array of timestamps
        
    Returns:
        Series of unique trading days (as date objects)
    """
    if isinstance(timestamps[0], (str, pd.Timestamp)):
        ts_series = pd.Series([pd.Timestamp(ts) for ts in timestamps])
    else:
        ts_series = pd.Series(timestamps)
    
    ts_series = ts_series.apply(ensure_et_timezone)
    trading_days = ts_series.apply(get_trading_day).dt.date.unique()
    
    return pd.Series(sorted(trading_days))


def compute_feature_stats(
    sequences: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """
    Compute normalization statistics (mean, std) for each feature channel.
    
    Args:
        sequences: Array of shape (n_samples, n_channels, n_timesteps)
        
    Returns:
        Dictionary mapping channel index to {mean, std}
    """
    n_channels = sequences.shape[1]
    stats = {}
    
    for channel_idx in range(n_channels):
        channel_data = sequences[:, channel_idx, :].flatten()
        stats[str(channel_idx)] = {
            'mean': float(np.mean(channel_data)),
            'std': float(np.std(channel_data))
        }
    
    return stats


def normalize_sequences(
    sequences: np.ndarray,
    feature_stats: Dict[str, Dict[str, float]]
) -> np.ndarray:
    """
    Normalize sequences using pre-computed statistics.
    
    Args:
        sequences: Array of shape (n_samples, n_channels, n_timesteps)
        feature_stats: Statistics dictionary from compute_feature_stats
        
    Returns:
        Normalized sequences
    """
    normalized = sequences.copy().astype(np.float32)
    n_channels = sequences.shape[1]
    
    for channel_idx in range(n_channels):
        stats = feature_stats.get(str(channel_idx), {})
        mean = stats.get('mean', 0.0)
        std = stats.get('std', 1.0)
        
        if std > 0:
            normalized[:, channel_idx, :] = (normalized[:, channel_idx, :] - mean) / std
        else:
            normalized[:, channel_idx, :] = normalized[:, channel_idx, :] - mean
    
    return normalized


def create_walk_forward_folds(
    symbol: str,
    config: dict,
    min_train_days: int = 30,
    val_days: int = 10,
    test_days: int = 10,
    step_days: int = 5
) -> Iterator[WalkForwardFold]:
    """
    Create walk-forward folds for a symbol.
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        min_train_days: Minimum training days
        val_days: Validation window size in days
        test_days: Test window size in days
        step_days: Days to step forward between folds
        
    Yields:
        WalkForwardFold objects
    """
    logger.info(f"Creating walk-forward folds for {symbol}")
    
    # Get paths
    features_dir = Path(config['paths']['features'])
    labels_dir = Path(config['paths']['labels'])
    features_version = config['features']['version']
    
    # Load data
    features_df, labels_df, sequences, labels, timestamps = load_features_and_labels(
        symbol, features_dir, labels_dir, features_version
    )
    
    # Get unique trading days
    trading_days = get_trading_days(timestamps)
    
    if len(trading_days) < min_train_days + val_days + test_days:
        logger.warning(
            f"Insufficient trading days for {symbol}: "
            f"{len(trading_days)} < {min_train_days + val_days + test_days}"
        )
        return
    
    logger.info(f"Total trading days: {len(trading_days)}")
    
    # Create folds
    fold_id = 0
    train_end_idx = min_train_days - 1
    
    while train_end_idx + val_days + test_days < len(trading_days):
        # Define date ranges
        train_start_date = trading_days[0]
        train_end_date = trading_days[train_end_idx]
        val_start_date = trading_days[train_end_idx + 1]
        val_end_date = trading_days[train_end_idx + val_days]
        test_start_date = trading_days[train_end_idx + val_days + 1]
        test_end_date = trading_days[train_end_idx + val_days + test_days]
        
        # Filter sequences and labels by date
        def filter_by_date_range(ts_array, seq_array, label_array, start_date, end_date):
            mask = []
            for ts in ts_array:
                ts_date = get_trading_day(pd.Timestamp(ts)).date()
                mask.append(start_date <= ts_date <= end_date)
            mask = np.array(mask)
            return seq_array[mask], label_array[mask]
        
        train_sequences, train_labels = filter_by_date_range(
            timestamps, sequences, labels, train_start_date, train_end_date
        )
        val_sequences, val_labels = filter_by_date_range(
            timestamps, sequences, labels, val_start_date, val_end_date
        )
        test_sequences, test_labels = filter_by_date_range(
            timestamps, sequences, labels, test_start_date, test_end_date
        )
        
        # Compute normalization stats from training data only
        feature_stats = compute_feature_stats(train_sequences)
        
        # Normalize all splits using training stats
        train_sequences_norm = normalize_sequences(train_sequences, feature_stats)
        val_sequences_norm = normalize_sequences(val_sequences, feature_stats)
        test_sequences_norm = normalize_sequences(test_sequences, feature_stats)
        
        # Log fold statistics
        logger.info(
            f"Fold {fold_id}: "
            f"Train: {train_start_date} to {train_end_date} ({len(train_sequences)} samples, "
            f"{train_labels.sum()} positive), "
            f"Val: {val_start_date} to {val_end_date} ({len(val_sequences)} samples), "
            f"Test: {test_start_date} to {test_end_date} ({len(test_sequences)} samples)"
        )
        
        yield WalkForwardFold(
            fold_id=fold_id,
            train_start_date=train_start_date,
            train_end_date=train_end_date,
            val_start_date=val_start_date,
            val_end_date=val_end_date,
            test_start_date=test_start_date,
            test_end_date=test_end_date,
            train_sequences=train_sequences_norm,
            train_labels=train_labels,
            val_sequences=val_sequences_norm,
            val_labels=val_labels,
            test_sequences=test_sequences_norm,
            test_labels=test_labels,
            feature_stats=feature_stats
        )
        
        # Move to next fold
        fold_id += 1
        train_end_idx += step_days


def load_features_and_labels(
    symbol: str,
    features_dir: Path,
    labels_dir: Path,
    features_version: str
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load features, labels, and sequences for a symbol.
    
    Returns tuple with an extra element for timestamps.
    """
    # Load features
    features_file = features_dir / f"{symbol}_features_{features_version}.parquet"
    if not features_file.exists():
        raise FileNotFoundError(f"Features file not found: {features_file}")
    
    features_df = pd.read_parquet(features_file)
    
    # Load sequences
    sequences_file = features_dir / f"{symbol}_sequences_{features_version}.npz"
    if not sequences_file.exists():
        raise FileNotFoundError(f"Sequences file not found: {sequences_file}")
    
    sequences_data = np.load(sequences_file)
    sequences = sequences_data['sequences']
    sequence_timestamps = sequences_data['timestamps']
    
    # Load labels
    labels_file = labels_dir / f"{symbol}_labels_{features_version}.parquet"
    if not labels_file.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_file}")
    
    labels_df = pd.read_parquet(labels_file)
    
    # Align sequences with labels by timestamp
    aligned_labels = []
    aligned_indices = []
    
    for i, seq_timestamp in enumerate(sequence_timestamps):
        seq_ts = pd.Timestamp(seq_timestamp)
        matching = labels_df[labels_df['timestamp'] == seq_ts]
        if len(matching) > 0:
            aligned_labels.append(matching.iloc[0]['label'])
            aligned_indices.append(i)
    
    if len(aligned_labels) == 0:
        raise ValueError(f"No aligned labels found for {symbol}")
    
    aligned_sequences = sequences[aligned_indices]
    aligned_labels = np.array(aligned_labels, dtype=int)
    aligned_timestamps = sequence_timestamps[aligned_indices]
    
    return features_df, labels_df, aligned_sequences, aligned_labels, aligned_timestamps
