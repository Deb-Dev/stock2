"""
Polygon.io API client wrapper.

Handles authentication and data fetching for minute-level OHLCV data.
"""

from typing import Optional, List
from datetime import datetime, date
import pandas as pd
from polygon import RESTClient
from pathlib import Path
import yaml

from src.utils.logging import get_logger

logger = get_logger(__name__)


class PolygonClient:
    """
    Wrapper for Polygon.io REST API.
    
    Handles:
    - API authentication
    - Data fetching for minute bars
    - Error handling
    """
    
    def __init__(self, api_key: Optional[str] = None, config_path: Optional[Path] = None):
        """
        Initialize Polygon client.
        
        Args:
            api_key: Polygon API key (if None, will try to load from config)
            config_path: Path to config file with API key
        """
        if api_key is None:
            if config_path is None:
                config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
            
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                api_key = config.get('polygon', {}).get('api_key')
        
        if not api_key:
            raise ValueError(
                "Polygon API key not found. "
                "Set POLYGON_API_KEY environment variable or add to config/base.yaml"
            )
        
        self.client = RESTClient(api_key)
        logger.info("Polygon client initialized")
    
    def fetch_minute_bars(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        multiplier: int = 1,
        timespan: str = "minute"
    ) -> pd.DataFrame:
        """
        Fetch minute-level OHLCV bars for a symbol.
        
        Args:
            symbol: Stock symbol (e.g., "QBTS")
            start_date: Start date (inclusive)
            end_date: End date (inclusive)
            multiplier: Size of timespan (default: 1)
            timespan: "minute", "hour", "day", etc. (default: "minute")
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        logger.info(
            f"Fetching {timespan} bars for {symbol} "
            f"from {start_date} to {end_date}"
        )
        
        try:
            # Fetch aggregates
            aggs = []
            for result in self.client.list_aggs(
                ticker=symbol,
                multiplier=multiplier,
                timespan=timespan,
                from_=start_date,
                to=end_date,
                limit=50000  # Max per request
            ):
                aggs.append({
                    'timestamp': pd.Timestamp(result.timestamp, unit='ms', tz='UTC'),
                    'open': result.open,
                    'high': result.high,
                    'low': result.low,
                    'close': result.close,
                    'volume': result.volume,
                })
            
            if not aggs:
                logger.warning(f"No data returned for {symbol} from {start_date} to {end_date}")
                return pd.DataFrame()
            
            df = pd.DataFrame(aggs)
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            # Convert timestamp to ET
            df['timestamp'] = df['timestamp'].dt.tz_convert('America/New_York')
            
            logger.info(
                f"Fetched {len(df)} bars for {symbol}. "
                f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}"
            )
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol} from {start_date} to {end_date}: {e}")
            raise
    
    def check_data_availability(
        self,
        symbol: str,
        start_date: date,
        end_date: date
    ) -> dict:
        """
        Check if data is available for a symbol and date range.
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            Dictionary with availability information
        """
        logger.info(f"Checking data availability for {symbol}")
        
        try:
            # Try to fetch a small sample
            sample = self.fetch_minute_bars(
                symbol=symbol,
                start_date=start_date,
                end_date=min(start_date, end_date) if start_date != end_date else start_date
            )
            
            return {
                'available': len(sample) > 0,
                'sample_count': len(sample),
                'first_timestamp': sample['timestamp'].min() if len(sample) > 0 else None,
                'last_timestamp': sample['timestamp'].max() if len(sample) > 0 else None,
            }
        except Exception as e:
            logger.warning(f"Data availability check failed for {symbol}: {e}")
            return {
                'available': False,
                'error': str(e)
            }
