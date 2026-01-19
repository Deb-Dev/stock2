"""
Check data collection status for symbols.

Shows what dates have been collected and what's missing.
"""

import argparse
from pathlib import Path
from typing import Dict, List
from datetime import datetime, timedelta, date
import pandas as pd
import yaml

from src.utils.logging import get_logger, setup_logging
from src.ingestion.fetch_intraday import get_existing_dates

logger = get_logger(__name__)


def get_trading_days_in_range(start_date: date, end_date: date) -> List[date]:
    """Get all trading days (Mon-Fri) in date range."""
    trading_days = []
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:  # Monday-Friday
            trading_days.append(current)
        current += timedelta(days=1)
    return trading_days


def get_missing_dates(
    symbol: str,
    start_date: date,
    end_date: date,
    data_dir: Path
) -> List[date]:
    """Get list of missing dates for a symbol."""
    existing_dates = get_existing_dates(symbol, data_dir)
    missing = []
    current_date = start_date
    while current_date <= end_date:
        if current_date.weekday() < 5:  # Monday-Friday
            if current_date not in existing_dates:
                missing.append(current_date)
        current_date += timedelta(days=1)
    return missing


def check_symbol_status(
    symbol: str,
    start_date: date,
    end_date: date,
    data_dir: Path
) -> Dict:
    """
    Check data collection status for a symbol.
    
    Args:
        symbol: Stock symbol
        start_date: Start date
        end_date: End date
        data_dir: Directory containing raw data files
        
    Returns:
        Dictionary with status information
    """
    existing_dates = get_existing_dates(symbol, data_dir)
    missing_dates = get_missing_dates(symbol, start_date, end_date, data_dir)
    expected_dates = get_trading_days_in_range(start_date, end_date)
    
    # Count bars per date
    date_bar_counts = {}
    for existing_date in existing_dates:
        file_path = data_dir / f"{symbol}_{existing_date.isoformat()}.parquet"
        if file_path.exists():
            try:
                df = pd.read_parquet(file_path)
                date_bar_counts[existing_date.isoformat()] = len(df)
            except Exception as e:
                logger.warning(f"Error reading {file_path}: {e}")
    
    total_bars = sum(date_bar_counts.values())
    
    return {
        'symbol': symbol,
        'start_date': start_date.isoformat(),
        'end_date': end_date.isoformat(),
        'expected_trading_days': len(expected_dates),
        'collected_dates': len(existing_dates),
        'missing_dates': len(missing_dates),
        'completion_pct': (len(existing_dates) / len(expected_dates) * 100) if expected_dates else 0,
        'collected_dates_list': sorted([d.isoformat() for d in existing_dates]),
        'missing_dates_list': sorted([d.isoformat() for d in missing_dates]),
        'total_bars': total_bars,
        'date_bar_counts': date_bar_counts,
    }


def main():
    """Main entry point for data status check."""
    parser = argparse.ArgumentParser(description="Check data collection status")
    parser.add_argument(
        '--symbol',
        type=str,
        help='Stock symbol (e.g., IONQ). If not provided, checks all symbols.'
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
    
    args = parser.parse_args()
    
    # Initialize logging
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id=run_id)
    logger.info("=" * 80)
    logger.info("Data Collection Status Check")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load symbols config
    symbols_config_path = Path(__file__).parent.parent.parent / "config" / "symbols.yaml"
    with open(symbols_config_path, 'r') as f:
        symbols_config = yaml.safe_load(f)
    
    # Determine symbols to check
    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = symbols_config.get('symbols', [])
    
    if not symbols:
        logger.error("No symbols specified")
        return
    
    # Determine date range
    if args.start_date and args.end_date:
        start_date = date.fromisoformat(args.start_date)
        end_date = date.fromisoformat(args.end_date)
    else:
        logger.error("Start date and end date required")
        return
    
    data_dir = Path(config['paths']['raw_data'])
    
    # Check status for each symbol
    all_status = []
    for symbol in symbols:
        status = check_symbol_status(symbol, start_date, end_date, data_dir)
        all_status.append(status)
        
        logger.info("=" * 80)
        logger.info(f"Status for {symbol}")
        logger.info("=" * 80)
        logger.info(f"Date Range: {status['start_date']} to {status['end_date']}")
        logger.info(f"Expected Trading Days: {status['expected_trading_days']}")
        logger.info(f"Collected Dates: {status['collected_dates']}")
        logger.info(f"Missing Dates: {status['missing_dates']}")
        logger.info(f"Completion: {status['completion_pct']:.1f}%")
        logger.info(f"Total Bars: {status['total_bars']}")
        
        if status['missing_dates_list']:
            logger.warning(f"\nMissing Dates ({len(status['missing_dates_list'])}):")
            for missing_date in status['missing_dates_list']:
                logger.warning(f"  - {missing_date}")
            logger.info(f"\nTo retry fetching missing dates:")
            logger.info(f"  python -m src.ingestion.fetch_intraday --symbol {symbol} --start-date {status['start_date']} --end-date {status['end_date']}")
        
        logger.info("")
    
    return all_status


if __name__ == "__main__":
    main()
