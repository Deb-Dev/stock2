"""
Pipeline orchestration service.

Coordinates execution of pipeline phases and returns structured results.
"""

from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime, date
import uuid

from src.utils.logging import get_logger
from src.ingestion.fetch_intraday import fetch_and_store, get_missing_dates, get_existing_dates
from src.ingestion.check_data_status import check_symbol_status, get_trading_days_in_range
from src.ingestion.polygon_client import PolygonClient
from datetime import date
from src.features.build_features import build_features_for_symbol
from src.labels.generate_labels import generate_labels_for_symbol
from src.models.baselines import evaluate_baseline_performance
from src.models.cnn import train_cnn_models
from src.backtest.run_backtest import generate_predictions
from src.backtest.engine import run_backtest, load_price_data
from src.datasets.walk_forward import compute_feature_stats, normalize_sequences
from src.features.feature_defs import compute_all_features
import pandas as pd
import tensorflow as tf
from src.backtest.metrics import compute_metrics, generate_trade_log
from api.services.config_service import ConfigService

logger = get_logger(__name__)


class PipelineService:
    """
    Service for orchestrating pipeline execution.
    
    Manages job state and coordinates between pipeline phases.
    """
    
    # Class variable to store jobs (shared across instances)
    _jobs: Dict[str, Dict[str, Any]] = {}
    
    def __init__(self, config_service: ConfigService):
        self.config_service = config_service
    
    def create_job(self, job_type: str, params: Dict[str, Any]) -> str:
        """Create a new job and return job ID."""
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = {
            'job_id': job_id,
            'job_type': job_type,
            'status': 'pending',
            'params': params,
            'result': None,
            'error': None,
            'progress': None,
            'created_at': datetime.now(),
            'updated_at': datetime.now(),
        }
        logger.info(f"Created job {job_id} of type {job_type}")
        return job_id
    
    def update_job(self, job_id: str, status: str, result: Optional[Dict[str, Any]] = None, error: Optional[str] = None, progress: Optional[float] = None):
        """Update job status."""
        if job_id not in self._jobs:
            logger.warning(f"Job {job_id} not found")
            return
        
        self._jobs[job_id]['status'] = status
        self._jobs[job_id]['updated_at'] = datetime.now()
        
        if result is not None:
            self._jobs[job_id]['result'] = result
        if error is not None:
            self._jobs[job_id]['error'] = error
        if progress is not None:
            self._jobs[job_id]['progress'] = progress
        
        logger.info(f"Updated job {job_id} to status {status}")
    
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get job status."""
        return self._jobs.get(job_id)
    
    def list_jobs(self) -> list:
        """List all jobs."""
        return list(self._jobs.values())
    
    def ingest_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        force_refresh: bool = False
    ) -> Dict[str, Any]:
        """
        Ingest raw data for a symbol.
        
        Args:
            symbol: Stock symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            force_refresh: If True, overwrite existing files
            
        Returns:
            Dictionary with ingestion results
        """
        logger.info(f"Ingesting data for {symbol} from {start_date} to {end_date}")
        
        config = self.config_service.load_config()
        data_dir = Path(config['paths']['raw_data'])
        
        try:
            client = PolygonClient()
        except ValueError as e:
            return {
                'status': 'error',
                'error': f"Failed to initialize Polygon client: {str(e)}"
            }
        
        start_date_obj = date.fromisoformat(start_date)
        end_date_obj = date.fromisoformat(end_date)
        
        stats = fetch_and_store(
            symbol=symbol,
            start_date=start_date_obj,
            end_date=end_date_obj,
            data_dir=data_dir,
            client=client,
            config=config,
            force_refresh=force_refresh
        )
        
        return {
            'status': 'success',
            'symbol': symbol,
            'stats': stats
        }
    
    def check_data_status(
        self,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> Dict[str, Any]:
        """
        Check data collection status for a symbol.
        
        Args:
            symbol: Stock symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            Dictionary with status information
        """
        logger.info(f"Checking data status for {symbol} from {start_date} to {end_date}")
        
        config = self.config_service.load_config()
        data_dir = Path(config['paths']['raw_data'])
        
        start_date_obj = date.fromisoformat(start_date)
        end_date_obj = date.fromisoformat(end_date)
        
        status = check_symbol_status(symbol, start_date_obj, end_date_obj, data_dir)
        
        return status
    
    def build_features(self, symbol: str, force_rebuild: bool = False) -> Dict[str, Any]:
        """
        Build features for a symbol.
        
        Args:
            symbol: Stock symbol
            force_rebuild: If True, rebuild even if features exist
            
        Returns:
            Dictionary with feature building results
        """
        logger.info(f"Building features for {symbol}")
        
        config = self.config_service.load_config()
        result = build_features_for_symbol(symbol, config, force_rebuild)
        
        return {
            'status': 'success',
            'symbol': symbol,
            'result': result
        }
    
    def generate_labels(self, symbol: str, force_rebuild: bool = False) -> Dict[str, Any]:
        """
        Generate labels for a symbol.
        
        Args:
            symbol: Stock symbol
            force_rebuild: If True, rebuild even if labels exist
            
        Returns:
            Dictionary with label generation results
        """
        logger.info(f"Generating labels for {symbol}")
        
        config = self.config_service.load_config()
        result = generate_labels_for_symbol(symbol, config, force_rebuild)
        
        return {
            'status': 'success',
            'symbol': symbol,
            'result': result
        }
    
    def train_baselines(self, symbol: str) -> Dict[str, Any]:
        """
        Train and evaluate baseline models.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with baseline evaluation results
        """
        logger.info(f"Training baselines for {symbol}")
        
        config = self.config_service.load_config()
        result = evaluate_baseline_performance(symbol, config)
        
        return result
    
    def train_cnn(self, symbol: str) -> Dict[str, Any]:
        """
        Train CNN models.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with CNN training results
        """
        logger.info(f"Training CNN for {symbol}")
        
        config = self.config_service.load_config()
        result = train_cnn_models(symbol, config)
        
        return result
    
    def run_backtest(
        self,
        symbol: str,
        test_date: str,
        initial_capital: float = 100000.0,
        prob_threshold: Optional[float] = None,
        auto_download: bool = True
    ) -> Dict[str, Any]:
        """
        Run backtest for a symbol.
        
        Args:
            symbol: Stock symbol
            test_date: Test date (YYYY-MM-DD)
            initial_capital: Starting capital
            prob_threshold: Probability threshold (overrides config)
            auto_download: If True, automatically download missing test data
            
        Returns:
            Backtest results dictionary
        """
        logger.info(f"Running backtest for {symbol} on {test_date}")
        
        config = self.config_service.load_config()
        
        # Override threshold if provided
        if prob_threshold is not None:
            config['portfolio']['global_prob_floor'] = prob_threshold
        
        # Load model
        model_dir = Path(config['paths']['experiments']) / "models" / symbol
        model_path = model_dir / "cnn_fold_0_best.h5"
        
        if not model_path.exists():
            return {
                'status': 'error',
                'error': f"Model not found: {model_path}"
            }
        
        # Generate predictions using the function from run_backtest
        predictions_df = generate_predictions(symbol, test_date, model_path, config, auto_download=auto_download)
        
        # Load price data
        raw_data_dir = Path(config['paths']['raw_data'])
        price_data = load_price_data(symbol, raw_data_dir)
        
        # Filter to test date
        test_date_obj = pd.Timestamp(test_date).date()
        price_data['date'] = pd.to_datetime(price_data['timestamp']).dt.date
        price_data = price_data[price_data['date'] == test_date_obj].drop('date', axis=1)
        
        if len(price_data) == 0:
            return {
                'status': 'error',
                'error': f"No price data found for {test_date}"
            }
        
        # Run backtest
        trades, equity_curve = run_backtest(
            symbol=symbol,
            predictions=predictions_df,
            price_data=price_data,
            config=config,
            initial_capital=initial_capital
        )
        
        # Compute metrics
        if len(trades) > 0:
            metrics = compute_metrics(trades, equity_curve, initial_capital)
            trade_log = generate_trade_log(trades)
            
            return {
                'status': 'success',
                'symbol': symbol,
                'test_date': test_date,
                'trades': len(trades),
                'metrics': metrics,
                'trade_log': trade_log.to_dict('records'),
                'equity_curve': equity_curve.to_dict('records'),
            }
        else:
            return {
                'status': 'success',
                'symbol': symbol,
                'test_date': test_date,
                'trades': 0,
                'message': 'No trades executed (threshold too high or no signals)',
            }
