"""
Core data ingestion functions (API-ready).

Extracted from fetch_intraday.py for use in API and CLI.
"""

from pathlib import Path
from datetime import date, timedelta
from typing import Optional, List, Dict
import pandas as pd

from src.utils.logging import get_logger
from src.utils.time import filter_market_hours
from src.ingestion.polygon_client import PolygonClient

logger = get_logger(__name__)


def fetch_data_for_symbol(
    symbol: str,
    start_date: str,
    end_date: str,
    config: dict,
    force_refresh: bool = False
) -> Dict[str, any]:
    """
    Fetch data for a symbol (API-ready function).
    
    Args:
        symbol: Stock symbol
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        config: Configuration dictionary
        force_refresh: Overwrite existing files
        
    Returns:
        Dictionary with fetch results and statistics
    """
    start_date_obj = date.fromisoformat(start_date)
    end_date_obj = date.fromisoformat(end_date)
    
    data_dir = Path(config['paths']['raw_data'])
    client = PolygonClient()
    
    stats = fetch_and_store(
        symbol=symbol,
        start_date=start_date_obj,
        end_date=end_date_obj,
        data_dir=data_dir,
        client=client,
        config=config,
        force_refresh=force_refresh
    )
    
    # Get missing dates
    from src.ingestion.fetch_intraday import get_missing_dates
    missing = get_missing_dates(symbol, start_date_obj, end_date_obj, data_dir)
    
    return {
        'status': 'success',
        'symbol': symbol,
        'start_date': start_date,
        'end_date': end_date,
        'stats': stats,
        'missing_dates': [d.isoformat() for d in missing],
        'missing_count': len(missing),
    }


# Import fetch_and_store from fetch_intraday
from src.ingestion.fetch_intraday import fetch_and_store
