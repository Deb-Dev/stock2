"""
Feature engineering pipeline orchestrator.

Loads raw data, computes features, and stores as versioned Parquet files.
"""

import argparse
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
import yaml
from datetime import datetime

from src.utils.logging import get_logger, setup_logging
from src.utils.time import filter_market_hours
from src.features.feature_defs import compute_all_features

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def load_raw_data(symbol: str, data_dir: Path) -> pd.DataFrame:
    """
    Load all raw data files for a symbol.
    
    Args:
        symbol: Stock symbol
        data_dir: Directory containing raw Parquet files
        
    Returns:
        Combined DataFrame with all raw data
    """
    logger.info(f"Loading raw data for {symbol}")
    
    pattern = f"{symbol}_*.parquet"
    files = sorted(data_dir.glob(pattern))
    
    if not files:
        logger.warning(f"No raw data files found for {symbol}")
        return pd.DataFrame()
    
    logger.info(f"Found {len(files)} data files for {symbol}")
    
    dfs = []
    for file_path in files:
        try:
            df = pd.read_parquet(file_path)
            dfs.append(df)
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
    
    if not dfs:
        return pd.DataFrame()
    
    # Combine and sort
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values('timestamp').reset_index(drop=True)
    
    # Remove duplicates
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
    after_dedup = len(combined)
    
    if before_dedup != after_dedup:
        logger.info(f"Removed {before_dedup - after_dedup} duplicate timestamps")
    
    logger.info(
        f"Loaded {len(combined)} rows for {symbol}. "
        f"Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}"
    )
    
    return combined


def build_features_for_symbol(
    symbol: str,
    config: dict,
    force_rebuild: bool = False
) -> dict:
    """
    Build features for a single symbol.
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        force_rebuild: If True, rebuild even if features exist
        
    Returns:
        Dictionary with build statistics
    """
    logger.info(f"Building features for {symbol}")
    
    # Get paths from config
    raw_data_dir = Path(config['paths']['raw_data'])
    features_dir = Path(config['paths']['features'])
    features_version = config['features']['version']
    lookback_minutes = config['lookback_minutes']
    
    # Ensure features directory exists
    features_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if features already exist
    output_file = features_dir / f"{symbol}_features_{features_version}.parquet"
    if output_file.exists() and not force_rebuild:
        logger.info(f"Features for {symbol} already exist at {output_file}, skipping")
        return {
            'symbol': symbol,
            'status': 'skipped',
            'output_file': str(output_file)
        }
    
    # Load raw data
    raw_df = load_raw_data(symbol, raw_data_dir)
    
    if raw_df.empty:
        logger.warning(f"No raw data found for {symbol}")
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': 'no_raw_data'
        }
    
    # Ensure market hours only
    raw_df = filter_market_hours(raw_df, timestamp_col='timestamp')
    
    if raw_df.empty:
        logger.warning(f"No market hours data for {symbol}")
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': 'no_market_hours_data'
        }
    
    # Compute features
    try:
        feature_df, sequence_tensor = compute_all_features(
            raw_df,
            lookback_minutes=lookback_minutes
        )
        
        if len(sequence_tensor) == 0:
            logger.warning(f"No valid sequences created for {symbol}")
            return {
                'symbol': symbol,
                'status': 'failed',
                'reason': 'no_valid_sequences'
            }
        
        # Store features
        # For Parquet, we'll store the feature DataFrame
        # Sequences will be stored separately or reconstructed during training
        feature_df.to_parquet(output_file, index=False, compression='snappy')
        
        # Store sequence metadata
        sequence_file = features_dir / f"{symbol}_sequences_{features_version}.npz"
        np.savez_compressed(
            sequence_file,
            sequences=sequence_tensor,
            timestamps=feature_df.iloc[sequence_tensor.shape[0]:]['timestamp'].values
        )
        
        logger.info(
            f"Stored features for {symbol}: "
            f"{len(feature_df)} feature rows, "
            f"{len(sequence_tensor)} sequences"
        )
        
        return {
            'symbol': symbol,
            'status': 'success',
            'output_file': str(output_file),
            'sequence_file': str(sequence_file),
            'n_features': len(feature_df),
            'n_sequences': len(sequence_tensor),
            'feature_shape': sequence_tensor.shape
        }
        
    except Exception as e:
        logger.error(f"Error building features for {symbol}: {e}", exc_info=True)
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': str(e)
        }


def main():
    """Main entry point for feature engineering."""
    parser = argparse.ArgumentParser(description="Build features from raw data")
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
        help='Rebuild features even if they exist'
    )
    
    args = parser.parse_args()
    
    # Initialize logging
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id=run_id)
    logger.info("=" * 80)
    logger.info("Starting feature engineering")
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
    
    # Build features for each symbol
    all_stats = []
    for symbol in symbols:
        stats = build_features_for_symbol(
            symbol=symbol,
            config=config,
            force_rebuild=args.force_rebuild
        )
        all_stats.append(stats)
    
    # Summary
    logger.info("=" * 80)
    logger.info("Feature engineering complete")
    logger.info("=" * 80)
    for stats in all_stats:
        if stats['status'] == 'success':
            logger.info(
                f"{stats['symbol']}: {stats['n_sequences']} sequences, "
                f"shape {stats['feature_shape']}"
            )
        else:
            logger.warning(f"{stats['symbol']}: {stats['status']} - {stats.get('reason', 'unknown')}")


if __name__ == "__main__":
    main()
