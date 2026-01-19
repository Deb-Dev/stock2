"""
Main data ingestion script.

Fetches minute-level OHLCV data from Polygon.io and stores as immutable Parquet files.
This script is idempotent - it will skip dates that already exist.

Usage:
    python -m src.ingestion.fetch_intraday --symbol QBTS --start-date 2024-01-01 --end-date 2024-12-31
"""

import argparse
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, List
import pandas as pd
import yaml

from src.utils.logging import get_logger, setup_logging
from src.utils.time import filter_market_hours
from src.ingestion.polygon_client import PolygonClient

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def get_existing_dates(symbol: str, data_dir: Path) -> set:
    """
    Check which dates already have data files.
    
    Args:
        symbol: Stock symbol
        data_dir: Directory containing raw data files
        
    Returns:
        Set of dates (as date objects) that already have data
    """
    existing = set()
    pattern = f"{symbol}_*.parquet"
    
    for file_path in data_dir.glob(pattern):
        # Extract date from filename: SYMBOL_YYYY-MM-DD.parquet
        try:
            date_str = file_path.stem.split('_', 1)[1]
            existing.add(date.fromisoformat(date_str))
        except (IndexError, ValueError) as e:
            logger.warning(f"Could not parse date from filename {file_path}: {e}")
    
    return existing


def get_missing_dates(
    symbol: str,
    start_date: date,
    end_date: date,
    data_dir: Path
) -> List[date]:
    """
    Get list of missing dates for a symbol in the date range.
    
    Args:
        symbol: Stock symbol
        start_date: Start date
        end_date: End date
        data_dir: Directory containing raw data files
        
    Returns:
        List of missing dates (trading days only)
    """
    existing_dates = get_existing_dates(symbol, data_dir)
    
    missing = []
    current_date = start_date
    while current_date <= end_date:
        # Skip weekends
        if current_date.weekday() < 5:  # Monday-Friday
            if current_date not in existing_dates:
                missing.append(current_date)
        current_date += timedelta(days=1)
    
    return missing


def fetch_and_store(
    symbol: str,
    start_date: date,
    end_date: date,
    data_dir: Path,
    client: PolygonClient,
    config: dict,
    force_refresh: bool = False
) -> dict:
    """
    Fetch data for a symbol and date range, store as Parquet files.
    
    Args:
        symbol: Stock symbol
        start_date: Start date (inclusive)
        end_date: End date (inclusive)
        data_dir: Directory to store raw data
        client: Polygon API client
        config: Configuration dictionary
        force_refresh: If True, overwrite existing files
        
    Returns:
        Dictionary with fetch statistics
    """
    logger.info(f"Starting data fetch for {symbol} from {start_date} to {end_date}")
    
    # Ensure data directory exists
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Get existing dates if not forcing refresh
    existing_dates = set() if force_refresh else get_existing_dates(symbol, data_dir)
    
    stats = {
        'symbol': symbol,
        'start_date': start_date,
        'end_date': end_date,
        'dates_processed': 0,
        'dates_skipped': 0,
        'dates_failed': 0,
        'total_bars': 0,
        'market_hours_bars': 0,
        'missing_minutes': [],
    }
    
    # Process each date
    current_date = start_date
    while current_date <= end_date:
        # Skip weekends
        if current_date.weekday() >= 5:
            logger.debug(f"Skipping weekend date {current_date}")
            current_date += timedelta(days=1)
            continue
        
        # Skip if already exists
        if current_date in existing_dates:
            logger.info(f"Data for {symbol} on {current_date} already exists, skipping")
            stats['dates_skipped'] += 1
            current_date += timedelta(days=1)
            continue
        
        try:
            # Fetch data for this date
            logger.info(f"Fetching data for {symbol} on {current_date}")
            df = client.fetch_minute_bars(
                symbol=symbol,
                start_date=current_date,
                end_date=current_date
            )
            
            if df.empty:
                logger.warning(f"No data returned for {symbol} on {current_date}")
                stats['dates_failed'] += 1
                current_date += timedelta(days=1)
                continue
            
            # Filter to market hours only
            df_market = filter_market_hours(df, timestamp_col='timestamp')
            
            if df_market.empty:
                logger.warning(f"No market hours data for {symbol} on {current_date}")
                stats['dates_failed'] += 1
                current_date += timedelta(days=1)
                continue
            
            # Store as Parquet
            output_file = data_dir / f"{symbol}_{current_date.isoformat()}.parquet"
            df_market.to_parquet(output_file, index=False, compression='snappy')
            
            logger.info(
                f"Stored {len(df_market)} market hours bars for {symbol} on {current_date} "
                f"to {output_file}"
            )
            
            stats['dates_processed'] += 1
            stats['total_bars'] += len(df)
            stats['market_hours_bars'] += len(df_market)
            
            # Check for missing minutes (should have ~390 minutes in a trading day)
            expected_minutes = 390  # 09:30 to 16:00 = 6.5 hours = 390 minutes
            if len(df_market) < expected_minutes * 0.9:  # Allow 10% tolerance
                logger.warning(
                    f"Fewer bars than expected for {symbol} on {current_date}: "
                    f"{len(df_market)} vs expected ~{expected_minutes}"
                )
                stats['missing_minutes'].append({
                    'date': current_date.isoformat(),
                    'expected': expected_minutes,
                    'actual': len(df_market)
                })
            
        except Exception as e:
            logger.error(f"Error processing {symbol} on {current_date}: {e}")
            stats['dates_failed'] += 1
        
        current_date += timedelta(days=1)
    
    logger.info(
        f"Completed fetch for {symbol}. "
        f"Processed: {stats['dates_processed']}, "
        f"Skipped: {stats['dates_skipped']}, "
        f"Failed: {stats['dates_failed']}, "
        f"Total bars: {stats['market_hours_bars']}"
    )
    
    return stats


def main():
    """Main entry point for data ingestion."""
    parser = argparse.ArgumentParser(description="Fetch intraday data from Polygon.io")
    parser.add_argument(
        '--symbol',
        type=str,
        help='Stock symbol (e.g., QBTS)'
    )
    parser.add_argument(
        '--start-date',
        type=str,
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end-date',
        type=str,
        help='End date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to config file'
    )
    parser.add_argument(
        '--force-refresh',
        action='store_true',
        help='Overwrite existing data files'
    )
    
    args = parser.parse_args()
    
    # Initialize logging
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id=run_id)
    logger.info("=" * 80)
    logger.info("Starting data ingestion")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    logger.info(f"Configuration snapshot: {config}")
    
    # Load symbols config
    symbols_config_path = Path(__file__).parent.parent.parent / "config" / "symbols.yaml"
    with open(symbols_config_path, 'r') as f:
        symbols_config = yaml.safe_load(f)
    
    # Determine symbols to fetch
    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = symbols_config.get('symbols', [])
    
    if not symbols:
        logger.error("No symbols specified. Use --symbol or configure in config/symbols.yaml")
        return
    
    # Determine date range
    if args.start_date and args.end_date:
        start_date = date.fromisoformat(args.start_date)
        end_date = date.fromisoformat(args.end_date)
    else:
        # Default to last 30 days if not specified
        end_date = date.today()
        start_date = end_date - timedelta(days=30)
        logger.info(f"No date range specified, using default: {start_date} to {end_date}")
    
    # Get data directory from config
    data_dir = Path(config['paths']['raw_data'])
    
    # Initialize Polygon client
    try:
        client = PolygonClient()
    except ValueError as e:
        logger.error(f"Failed to initialize Polygon client: {e}")
        logger.error("Set POLYGON_API_KEY environment variable or add to config/base.yaml")
        return
    
    # Fetch data for each symbol
    all_stats = []
    for symbol in symbols:
        logger.info(f"Processing symbol: {symbol}")
        stats = fetch_and_store(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            data_dir=data_dir,
            client=client,
            config=config,
            force_refresh=args.force_refresh
        )
        all_stats.append(stats)
    
    # Summary with missing dates report
    logger.info("=" * 80)
    logger.info("Data ingestion complete")
    logger.info("=" * 80)
    for stats in all_stats:
        symbol = stats['symbol']
        logger.info(
            f"{symbol}: "
            f"Processed {stats['dates_processed']} dates, "
            f"{stats['market_hours_bars']} market hours bars, "
            f"Failed {stats['dates_failed']} dates"
        )
        
        # Report missing dates
        missing = get_missing_dates(symbol, start_date, end_date, data_dir)
        if missing:
            logger.warning(
                f"{symbol}: {len(missing)} missing dates. "
                f"Run again to retry fetching missing dates."
            )
            logger.info(f"Missing dates: {[d.isoformat() for d in missing[:10]]}{'...' if len(missing) > 10 else ''}")
    
    # Return summary for API use
    summary = {
        'symbols': [s['symbol'] for s in all_stats],
        'stats': all_stats,
        'missing_dates': {
            stats['symbol']: [d.isoformat() for d in get_missing_dates(stats['symbol'], start_date, end_date, data_dir)]
            for stats in all_stats
        }
    }
    
    return summary


if __name__ == "__main__":
    main()
