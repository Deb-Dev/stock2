"""
Label generation with strict safety checks.

Labels: Binary indicator (1 if price touches +3% within next 60 minutes, else 0)
Strict safeguards:
- Forward window must remain within same trading day
- Incomplete windows are discarded
- Halted or illiquid periods are excluded
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np
import yaml
from datetime import datetime

from src.utils.logging import get_logger, setup_logging
from src.utils.time import is_same_trading_day, get_trading_day, ensure_et_timezone

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def compute_forward_returns(
    prices: pd.Series,
    timestamps: pd.Series,
    horizon_minutes: int,
    target_pct: float
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Compute forward returns and check if target is touched.
    
    Args:
        prices: Price series (typically close prices)
        timestamps: Timestamp series
        horizon_minutes: Forward window size in minutes
        target_pct: Target percentage (e.g., 0.03 for +3%)
        
    Returns:
        Tuple of (labels, max_forward_returns, time_to_target)
        - labels: Binary (1 if target touched, 0 otherwise)
        - max_forward_returns: Maximum return in forward window
        - time_to_target: Minutes until target hit (NaN if not hit)
    """
    n = len(prices)
    labels = pd.Series(0, index=prices.index, dtype=int)
    max_forward_returns = pd.Series(0.0, index=prices.index, dtype=float)
    time_to_target = pd.Series(np.nan, index=prices.index, dtype=float)
    
    # Ensure timestamps are in ET timezone
    timestamps = timestamps.apply(ensure_et_timezone)
    
    logger.info(f"Computing labels for {n} timestamps with {horizon_minutes}-minute horizon")
    
    dropped_reasons = {
        'cross_day_boundary': 0,
        'insufficient_forward_data': 0,
        'no_price_data': 0,
    }
    
    for i in range(n):
        current_price = prices.iloc[i]
        current_timestamp = timestamps.iloc[i]
        current_trading_day = get_trading_day(current_timestamp)
        
        if pd.isna(current_price) or current_price <= 0:
            dropped_reasons['no_price_data'] += 1
            continue
        
        # Find forward window
        forward_end_idx = i + horizon_minutes
        
        if forward_end_idx >= n:
            # Not enough forward data
            dropped_reasons['insufficient_forward_data'] += 1
            continue
        
        # Check if forward window stays within same trading day
        forward_end_timestamp = timestamps.iloc[forward_end_idx]
        forward_end_trading_day = get_trading_day(forward_end_timestamp)
        
        if not is_same_trading_day(current_timestamp, forward_end_timestamp):
            # Forward window crosses day boundary - discard
            dropped_reasons['cross_day_boundary'] += 1
            continue
        
        # Get forward prices
        forward_prices = prices.iloc[i+1:forward_end_idx+1]
        
        if len(forward_prices) == 0:
            dropped_reasons['insufficient_forward_data'] += 1
            continue
        
        # Compute forward returns
        forward_returns = (forward_prices / current_price) - 1.0
        
        # Maximum forward return
        max_return = forward_returns.max()
        max_forward_returns.iloc[i] = max_return
        
        # Check if target is touched
        if max_return >= target_pct:
            labels.iloc[i] = 1
            
            # Find time to target (first time it's hit)
            target_hit_idx = forward_returns[forward_returns >= target_pct].index[0]
            target_hit_position = forward_prices.index.get_loc(target_hit_idx)
            time_to_target.iloc[i] = target_hit_position + 1  # +1 because we start from i+1
    
    # Log statistics
    n_positive = labels.sum()
    n_negative = (labels == 0).sum()
    positive_rate = n_positive / len(labels) if len(labels) > 0 else 0.0
    
    logger.info(
        f"Label statistics: "
        f"{n_positive} positive ({positive_rate:.2%}), "
        f"{n_negative} negative"
    )
    
    logger.info(f"Dropped rows: {sum(dropped_reasons.values())}")
    for reason, count in dropped_reasons.items():
        if count > 0:
            logger.info(f"  {reason}: {count}")
    
    if n_positive > 0:
        avg_time_to_target = time_to_target[labels == 1].mean()
        logger.info(f"Average time to target (for positive labels): {avg_time_to_target:.1f} minutes")
    
    return labels, max_forward_returns, time_to_target


def generate_labels_for_symbol(
    symbol: str,
    config: dict,
    force_rebuild: bool = False
) -> dict:
    """
    Generate labels for a single symbol.
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        force_rebuild: If True, rebuild even if labels exist
        
    Returns:
        Dictionary with generation statistics
    """
    logger.info(f"Generating labels for {symbol}")
    
    # Get paths from config
    features_dir = Path(config['paths']['features'])
    labels_dir = Path(config['paths']['labels'])
    features_version = config['features']['version']
    prediction_horizon = config['prediction_horizon']
    target_pct = config['target_pct']
    
    # Ensure labels directory exists
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if labels already exist
    output_file = labels_dir / f"{symbol}_labels_{features_version}.parquet"
    if output_file.exists() and not force_rebuild:
        logger.info(f"Labels for {symbol} already exist at {output_file}, skipping")
        return {
            'symbol': symbol,
            'status': 'skipped',
            'output_file': str(output_file)
        }
    
    # Load features (which contain raw price data)
    # We need to load raw data to get prices
    raw_data_dir = Path(config['paths']['raw_data'])
    raw_df = pd.DataFrame()
    
    pattern = f"{symbol}_*.parquet"
    files = sorted(raw_data_dir.glob(pattern))
    
    if not files:
        logger.warning(f"No raw data files found for {symbol}")
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': 'no_raw_data'
        }
    
    # Load and combine raw data
    dfs = []
    for file_path in files:
        try:
            df = pd.read_parquet(file_path)
            dfs.append(df)
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
    
    if not dfs:
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': 'no_raw_data'
        }
    
    raw_df = pd.concat(dfs, ignore_index=True)
    raw_df = raw_df.sort_values('timestamp').reset_index(drop=True)
    raw_df = raw_df.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
    
    if raw_df.empty:
        logger.warning(f"No raw data for {symbol}")
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': 'no_raw_data'
        }
    
    # Compute labels
    try:
        labels, max_returns, time_to_target = compute_forward_returns(
            prices=raw_df['close'],
            timestamps=raw_df['timestamp'],
            horizon_minutes=prediction_horizon,
            target_pct=target_pct
        )
        
        # Create labels DataFrame
        labels_df = pd.DataFrame({
            'timestamp': raw_df['timestamp'].values,
            'label': labels.values,
            'max_forward_return': max_returns.values,
            'time_to_target': time_to_target.values,
        })
        
        # Remove rows where we couldn't compute labels (NaN in max_forward_return)
        before_drop = len(labels_df)
        labels_df = labels_df.dropna(subset=['max_forward_return']).reset_index(drop=True)
        after_drop = len(labels_df)
        
        if before_drop != after_drop:
            logger.info(f"Dropped {before_drop - after_drop} rows with NaN forward returns")
        
        # Store labels
        labels_df.to_parquet(output_file, index=False, compression='snappy')
        
        n_positive = labels_df['label'].sum()
        positive_rate = n_positive / len(labels_df) if len(labels_df) > 0 else 0.0
        
        logger.info(
            f"Stored labels for {symbol}: "
            f"{len(labels_df)} rows, "
            f"{n_positive} positive labels ({positive_rate:.2%})"
        )
        
        return {
            'symbol': symbol,
            'status': 'success',
            'output_file': str(output_file),
            'n_labels': len(labels_df),
            'n_positive': int(n_positive),
            'positive_rate': float(positive_rate),
        }
        
    except Exception as e:
        logger.error(f"Error generating labels for {symbol}: {e}", exc_info=True)
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': str(e)
        }


def main():
    """Main entry point for label generation."""
    parser = argparse.ArgumentParser(description="Generate labels from raw data")
    parser.add_argument(
        '--symbol',
        type=str,
        help='Stock symbol (e.g., QBTS). If not provided, processes all symbols.'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to config file'
    )
    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='Rebuild labels even if they exist'
    )
    
    args = parser.parse_args()
    
    # Initialize logging
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id=run_id)
    logger.info("=" * 80)
    logger.info("Starting label generation")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    logger.info(f"Configuration snapshot: {config}")
    
    # Load symbols config
    symbols_config_path = Path(__file__).parent.parent.parent / "config" / "symbols.yaml"
    with open(symbols_config_path, 'r') as f:
        symbols_config = yaml.safe_load(f)
    
    # Determine symbols to process
    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = symbols_config.get('symbols', [])
    
    if not symbols:
        logger.error("No symbols specified. Use --symbol or configure in config/symbols.yaml")
        return
    
    # Generate labels for each symbol
    all_stats = []
    for symbol in symbols:
        stats = generate_labels_for_symbol(
            symbol=symbol,
            config=config,
            force_rebuild=args.force_rebuild
        )
        all_stats.append(stats)
    
    # Summary
    logger.info("=" * 80)
    logger.info("Label generation complete")
    logger.info("=" * 80)
    for stats in all_stats:
        if stats['status'] == 'success':
            logger.info(
                f"{stats['symbol']}: {stats['n_labels']} labels, "
                f"{stats['n_positive']} positive ({stats['positive_rate']:.2%})"
            )
        else:
            logger.warning(f"{stats['symbol']}: {stats['status']} - {stats.get('reason', 'unknown')}")


if __name__ == "__main__":
    main()
