"""
Run backtest on out-of-sample data.

Loads trained model, generates predictions, and runs backtest engine.
"""

import argparse
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
import yaml
from datetime import datetime, date as date_type
import tensorflow as tf

from src.utils.logging import get_logger, setup_logging
from src.backtest.engine import run_backtest, load_price_data
from src.backtest.metrics import compute_metrics, generate_trade_log
from src.datasets.walk_forward import load_features_and_labels, normalize_sequences, compute_feature_stats
from src.features.build_features import load_raw_data
from src.features.feature_defs import compute_all_features

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def generate_predictions(
    symbol: str,
    test_date: str,
    model_path: Path,
    config: dict,
    auto_download: bool = True
) -> pd.DataFrame:
    """
    Generate predictions for a test date using trained model.
    
    Args:
        symbol: Stock symbol
        test_date: Test date (YYYY-MM-DD)
        model_path: Path to trained model
        config: Configuration dictionary
        auto_download: If True, automatically download missing test data
        
    Returns:
        DataFrame with timestamp and probability columns
    """
    logger.info(f"Generating predictions for {symbol} on {test_date}")
    
    # Load model
    model = tf.keras.models.load_model(str(model_path))
    logger.info(f"Loaded model from {model_path}")
    
    # Load raw data for test date
    raw_data_dir = Path(config['paths']['raw_data'])
    test_file = raw_data_dir / f"{symbol}_{test_date}.parquet"
    
    if not test_file.exists():
        if auto_download:
            logger.info(f"Test data not found: {test_file}. Attempting to download...")
            try:
                from src.ingestion.polygon_client import PolygonClient
                from src.ingestion.fetch_intraday import fetch_and_store
                
                # Initialize Polygon client
                client = PolygonClient()
                
                # Download data for test date
                test_date_obj = date_type.fromisoformat(test_date)
                stats = fetch_and_store(
                    symbol=symbol,
                    start_date=test_date_obj,
                    end_date=test_date_obj,
                    data_dir=raw_data_dir,
                    client=client,
                    config=config,
                    force_refresh=False
                )
                
                if stats['dates_processed'] == 0 and not test_file.exists():
                    raise FileNotFoundError(
                        f"Failed to download test data for {test_date}. "
                        f"Data may not be available for this date or API key may be invalid."
                    )
                
                logger.info(f"Successfully downloaded test data for {test_date}")
            except Exception as e:
                logger.error(f"Failed to auto-download test data: {e}")
                raise FileNotFoundError(
                    f"Test data not found: {test_file}. "
                    f"Auto-download failed: {str(e)}. "
                    f"Please download data manually or check your API key."
                )
        else:
            raise FileNotFoundError(
                f"Test data not found: {test_file}. "
                f"Set auto_download=True to automatically download missing data."
            )
    
    raw_df = pd.read_parquet(test_file)
    raw_df = raw_df.sort_values('timestamp').reset_index(drop=True)
    
    logger.info(f"Loaded {len(raw_df)} bars for test date")
    
    # Compute features
    feature_df, sequences = compute_all_features(
        raw_df,
        lookback_minutes=config['lookback_minutes']
    )
    
    if len(sequences) == 0:
        raise ValueError("No valid sequences created for test date")
    
    logger.info(f"Created {len(sequences)} sequences for prediction")
    
    # Get normalization stats from training data
    # For simplicity, we'll use stats from the training fold
    # In production, you'd load the actual training stats
    features_dir = Path(config['paths']['features'])
    features_version = config['features']['version']
    
    # Load training sequences to get stats
    train_sequences_file = features_dir / f"{symbol}_sequences_{features_version}.npz"
    if train_sequences_file.exists():
        train_data = np.load(train_sequences_file)
        train_sequences = train_data['sequences']
        feature_stats = compute_feature_stats(train_sequences)
        sequences_norm = normalize_sequences(sequences, feature_stats)
    else:
        logger.warning("Training sequences not found, using unnormalized sequences")
        sequences_norm = sequences
    
    # Generate predictions
    predictions = model.predict(sequences_norm, verbose=0).flatten()
    
    # Create predictions DataFrame
    # Align predictions with timestamps (predictions start after lookback window)
    pred_timestamps = feature_df.iloc[config['lookback_minutes']:]['timestamp'].values[:len(predictions)]
    
    # Ensure timestamps are timezone-aware
    if isinstance(pred_timestamps[0], pd.Timestamp):
        if pred_timestamps[0].tz is None:
            pred_timestamps = pd.to_datetime(pred_timestamps).tz_localize('America/New_York')
        else:
            pred_timestamps = pd.to_datetime(pred_timestamps)
    else:
        pred_timestamps = pd.to_datetime(pred_timestamps).tz_localize('America/New_York')
    
    predictions_df = pd.DataFrame({
        'timestamp': pred_timestamps,
        'probability': predictions
    })
    
    logger.info(
        f"Generated {len(predictions_df)} predictions. "
        f"Mean probability: {predictions_df['probability'].mean():.4f}, "
        f"Max: {predictions_df['probability'].max():.4f}"
    )
    
    return predictions_df


def main():
    """Main entry point for backtesting."""
    parser = argparse.ArgumentParser(description="Run backtest on out-of-sample data")
    parser.add_argument(
        '--symbol',
        type=str,
        default='QBTS',
        help='Stock symbol'
    )
    parser.add_argument(
        '--test-date',
        type=str,
        required=True,
        help='Test date (YYYY-MM-DD) - must be different from training dates'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        help='Path to trained model (default: experiments/models/{symbol}/cnn_fold_0_best.h5)'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to config file'
    )
    parser.add_argument(
        '--initial-capital',
        type=float,
        default=100000.0,
        help='Initial capital for backtest'
    )
    parser.add_argument(
        '--prob-threshold',
        type=float,
        help='Probability threshold for entry (overrides config)'
    )
    
    args = parser.parse_args()
    
    # Initialize logging
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id=run_id)
    logger.info("=" * 80)
    logger.info("Starting Backtest (Phase 8)")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    logger.info(f"Configuration snapshot: {config}")
    
    # Determine model path
    if args.model_path:
        model_path = Path(args.model_path)
    else:
        model_path = Path(config['paths']['experiments']) / "models" / args.symbol / "cnn_fold_0_best.h5"
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    logger.info(f"Using model: {model_path}")
    
    # Generate predictions
    predictions_df = generate_predictions(
        symbol=args.symbol,
        test_date=args.test_date,
        model_path=model_path,
        config=config,
        auto_download=True  # Default to True for CLI
    )
    
    # Load price data
    raw_data_dir = Path(config['paths']['raw_data'])
    price_data = load_price_data(args.symbol, raw_data_dir)
    
    # Filter to test date only
    test_date_obj = pd.Timestamp(args.test_date).date()
    price_data['date'] = pd.to_datetime(price_data['timestamp']).dt.date
    price_data = price_data[price_data['date'] == test_date_obj].drop('date', axis=1)
    
    if len(price_data) == 0:
        raise ValueError(f"No price data found for {args.test_date}")
    
    logger.info(f"Price data for test date: {len(price_data)} bars")
    
    # Override probability threshold if provided
    if args.prob_threshold is not None:
        original_threshold = config['portfolio']['global_prob_floor']
        config['portfolio']['global_prob_floor'] = args.prob_threshold
        logger.info(f"Using probability threshold: {args.prob_threshold} (config default: {original_threshold})")
    
    # Run backtest
    logger.info("=" * 80)
    logger.info("Running backtest")
    logger.info("=" * 80)
    
    trades, equity_curve = run_backtest(
        symbol=args.symbol,
        predictions=predictions_df,
        price_data=price_data,
        config=config,
        initial_capital=args.initial_capital
    )
    
    # Compute metrics
    if len(trades) > 0:
        metrics = compute_metrics(trades, equity_curve, args.initial_capital)
        
        logger.info("=" * 80)
        logger.info("Backtest Results")
        logger.info("=" * 80)
        logger.info(f"Total Trades: {metrics['n_trades']}")
        logger.info(f"Win Rate: {metrics['win_rate']:.2%}")
        logger.info(f"Total Return: {metrics['total_return']:.2%}")
        logger.info(f"Total P&L: ${metrics['total_pnl']:.2f}")
        logger.info(f"Expectancy: ${metrics['expectancy']:.2f}")
        logger.info(f"Average Win: ${metrics['avg_win']:.2f}")
        logger.info(f"Average Loss: ${metrics['avg_loss']:.2f}")
        logger.info(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
        logger.info(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        logger.info(f"Final Equity: ${metrics['final_equity']:.2f}")
        logger.info(f"Average Holding Time: {metrics['avg_holding_minutes']:.1f} minutes")
        logger.info("\nExit Reasons:")
        for reason, count in metrics['exit_reasons'].items():
            logger.info(f"  {reason}: {count}")
        logger.info("=" * 80)
        
        # Generate trade log
        trade_log = generate_trade_log(trades)
        output_dir = Path(config['paths']['experiments']) / "backtest"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        trade_log_file = output_dir / f"{args.symbol}_{args.test_date}_trades.csv"
        trade_log.to_csv(trade_log_file, index=False)
        logger.info(f"Trade log saved to {trade_log_file}")
        
        equity_file = output_dir / f"{args.symbol}_{args.test_date}_equity.csv"
        equity_curve.to_csv(equity_file, index=False)
        logger.info(f"Equity curve saved to {equity_file}")
    else:
        logger.warning("No trades executed during backtest")
        logger.info("This could mean:")
        logger.info("  - Probability threshold too high (no signals above threshold)")
        logger.info("  - Insufficient data for the test date")
        logger.info("  - Model predictions too conservative")


if __name__ == "__main__":
    main()
