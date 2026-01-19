"""
Portfolio-level backtest with cross-sectional ranking.

Ranks signals across symbols, selects top-K opportunities,
and enforces exposure limits.
"""

import argparse
from pathlib import Path
from typing import Optional, Dict, List
import pandas as pd
import numpy as np
import yaml
from datetime import datetime
import tensorflow as tf

from src.utils.logging import get_logger, setup_logging
from src.backtest.engine import run_backtest, load_price_data, Trade
from src.backtest.metrics import compute_metrics, generate_trade_log
from src.portfolio.selector import (
    Signal,
    PortfolioState,
    rank_signals,
    select_positions,
    update_portfolio_state,
)
from src.datasets.walk_forward import compute_feature_stats, normalize_sequences
from src.features.feature_defs import compute_all_features

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def generate_predictions_for_symbol(
    symbol: str,
    test_date: str,
    model_path: Path,
    config: dict
) -> pd.DataFrame:
    """
    Generate predictions for a symbol on a test date.
    
    Args:
        symbol: Stock symbol
        test_date: Test date (YYYY-MM-DD)
        model_path: Path to trained model
        config: Configuration dictionary
        
    Returns:
        DataFrame with timestamp and probability columns
    """
    # Load model
    model = tf.keras.models.load_model(str(model_path))
    
    # Load raw data
    raw_data_dir = Path(config['paths']['raw_data'])
    test_file = raw_data_dir / f"{symbol}_{test_date}.parquet"
    
    if not test_file.exists():
        return pd.DataFrame()
    
    raw_df = pd.read_parquet(test_file)
    raw_df = raw_df.sort_values('timestamp').reset_index(drop=True)
    
    # Compute features
    feature_df, sequences = compute_all_features(
        raw_df,
        lookback_minutes=config['lookback_minutes']
    )
    
    if len(sequences) == 0:
        return pd.DataFrame()
    
    # Normalize using training stats
    features_dir = Path(config['paths']['features'])
    features_version = config['features']['version']
    train_sequences_file = features_dir / f"{symbol}_sequences_{features_version}.npz"
    
    if train_sequences_file.exists():
        train_data = np.load(train_sequences_file)
        train_sequences = train_data['sequences']
        feature_stats = compute_feature_stats(train_sequences)
        sequences_norm = normalize_sequences(sequences, feature_stats)
    else:
        sequences_norm = sequences
    
    # Generate predictions
    predictions = model.predict(sequences_norm, verbose=0).flatten()
    
    # Create predictions DataFrame
    pred_timestamps = feature_df.iloc[config['lookback_minutes']:]['timestamp'].values[:len(predictions)]
    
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
    
    return predictions_df


def run_portfolio_backtest_single_day(
    symbols: List[str],
    test_date: str,
    config: dict,
    initial_capital: float = 100000.0,
    prob_threshold: Optional[float] = None
) -> Dict:
    """
    Run portfolio backtest for a single day across multiple symbols.
    
    Args:
        symbols: List of symbols to trade
        test_date: Test date (YYYY-MM-DD)
        config: Configuration dictionary
        initial_capital: Starting capital
        prob_threshold: Probability threshold (overrides config)
        
    Returns:
        Dictionary with backtest results
    """
    logger.info(f"Running portfolio backtest for {len(symbols)} symbols on {test_date}")
    
    # Override threshold if provided
    if prob_threshold is not None:
        original_threshold = config['portfolio']['global_prob_floor']
        config['portfolio']['global_prob_floor'] = prob_threshold
        logger.info(f"Using probability threshold: {prob_threshold} (config default: {original_threshold})")
    
    prob_threshold = config['portfolio']['global_prob_floor']
    max_positions = config['portfolio']['max_positions']
    
    # Load models and generate predictions for all symbols
    all_predictions = {}
    all_price_data = {}
    
    for symbol in symbols:
        # Load model
        model_dir = Path(config['paths']['experiments']) / "models" / symbol
        model_path = model_dir / "cnn_fold_0_best.h5"
        
        if not model_path.exists():
            logger.warning(f"Model not found for {symbol}, skipping")
            continue
        
        # Generate predictions
        predictions_df = generate_predictions_for_symbol(
            symbol=symbol,
            test_date=test_date,
            model_path=model_path,
            config=config
        )
        
        if len(predictions_df) == 0:
            logger.warning(f"No predictions generated for {symbol}, skipping")
            continue
        
        all_predictions[symbol] = predictions_df
        
        # Load price data
        raw_data_dir = Path(config['paths']['raw_data'])
        price_data = load_price_data(symbol, raw_data_dir)
        
        # Filter to test date
        test_date_obj = pd.Timestamp(test_date).date()
        price_data['date'] = pd.to_datetime(price_data['timestamp']).dt.date
        price_data = price_data[price_data['date'] == test_date_obj].drop('date', axis=1)
        
        if len(price_data) > 0:
            all_price_data[symbol] = price_data
    
    if len(all_predictions) == 0:
        logger.error("No predictions available for any symbol")
        return {}
    
    logger.info(f"Generated predictions for {len(all_predictions)} symbols")
    
    # Get all unique timestamps
    all_timestamps = set()
    for pred_df in all_predictions.values():
        all_timestamps.update(pred_df['timestamp'].values)
    all_timestamps = sorted(all_timestamps)
    
    # Initialize portfolio state
    portfolio_state = PortfolioState(
        capital=initial_capital,
        open_positions={},
        total_exposure=0.0,
        symbol_exposures={}
    )
    
    # Track all trades
    all_trades = []
    equity_curve = []
    position_size_pct = 0.02  # 2% per position
    
    # Process each timestamp
    for timestamp in all_timestamps:
        # Collect signals at this timestamp
        signals = []
        current_prices = {}
        
        for symbol, pred_df in all_predictions.items():
            if symbol not in all_price_data:
                continue
            
            # Get prediction at this timestamp
            pred_row = pred_df[pred_df['timestamp'] == timestamp]
            if len(pred_row) == 0:
                continue
            
            prob = pred_row.iloc[0]['probability']
            
            # Get current price
            price_row = all_price_data[symbol][all_price_data[symbol]['timestamp'] == timestamp]
            if len(price_row) == 0:
                continue
            
            price = price_row.iloc[0]['close']
            
            signal = Signal(
                symbol=symbol,
                timestamp=timestamp,
                probability=prob,
                price=price
            )
            signals.append(signal)
            current_prices[symbol] = price
        
        if len(signals) == 0:
            continue
        
        # Rank signals cross-sectionally
        ranked_signals = rank_signals(signals, prob_threshold)
        
        # Select positions
        selected_signals, rejected = select_positions(
            ranked_signals,
            portfolio_state,
            config,
            max_positions,
            position_size_pct
        )
        
        # Log rejected signals
        for reason in rejected[:5]:  # Log first 5 rejections
            logger.debug(f"Rejected signal: {reason}")
        
        # Execute trades for selected signals
        # For now, we'll use a simplified approach - in production this would
        # integrate more closely with the backtest engine
        
        # Update portfolio state (simplified - actual implementation would
        # create Position objects and track exits)
        
        # Record equity
        equity = portfolio_state.capital + portfolio_state.total_exposure
        equity_curve.append({
            'timestamp': timestamp,
            'equity': equity,
            'capital': portfolio_state.capital,
            'exposure': portfolio_state.total_exposure,
            'n_positions': len(portfolio_state.open_positions),
            'n_signals': len(signals),
            'n_selected': len(selected_signals)
        })
    
    equity_df = pd.DataFrame(equity_curve)
    
    # For now, we'll run individual backtests and aggregate
    # In a full implementation, this would be integrated
    logger.info("Running individual symbol backtests for detailed metrics...")
    
    individual_results = {}
    for symbol in all_predictions.keys():
        if symbol not in all_price_data:
            continue
        
        trades, _ = run_backtest(
            symbol=symbol,
            predictions=all_predictions[symbol],
            price_data=all_price_data[symbol],
            config=config,
            initial_capital=initial_capital / len(all_predictions)  # Split capital
        )
        
        if len(trades) > 0:
            individual_results[symbol] = {
                'trades': trades,
                'n_trades': len(trades)
            }
    
    # Aggregate results
    all_aggregated_trades = []
    for symbol, result in individual_results.items():
        all_aggregated_trades.extend(result['trades'])
    
    if len(all_aggregated_trades) > 0:
        # Create equity curve from trades
        equity_from_trades = []
        capital = initial_capital
        
        for trade in all_aggregated_trades:
            capital += trade.pnl
            equity_from_trades.append({
                'timestamp': trade.exit_time,
                'equity': capital,
                'capital': capital,
                'exposure': 0.0,
                'n_positions': 0
            })
        
        if len(equity_from_trades) > 0:
            equity_df = pd.DataFrame(equity_from_trades)
        
        metrics = compute_metrics(all_aggregated_trades, equity_df, initial_capital)
    else:
        metrics = {
            'n_trades': 0,
            'total_return': 0.0,
            'win_rate': 0.0,
        }
    
    return {
        'symbols': symbols,
        'test_date': test_date,
        'n_symbols': len(all_predictions),
        'metrics': metrics,
        'trades': all_aggregated_trades,
        'equity_curve': equity_df
    }


def main():
    """Main entry point for portfolio backtesting."""
    parser = argparse.ArgumentParser(description="Run portfolio-level backtest")
    parser.add_argument(
        '--symbols',
        type=str,
        nargs='+',
        help='Stock symbols (e.g., QBTS IONQ ACHR). If not provided, uses config/symbols.yaml'
    )
    parser.add_argument(
        '--test-date',
        type=str,
        required=True,
        help='Test date (YYYY-MM-DD)'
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
    logger.info("Starting Portfolio Backtest (Phase 9)")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    logger.info(f"Configuration snapshot: {config}")
    
    # Determine symbols
    if args.symbols:
        symbols = args.symbols
    else:
        symbols_config_path = Path(__file__).parent.parent.parent / "config" / "symbols.yaml"
        with open(symbols_config_path, 'r') as f:
            symbols_config = yaml.safe_load(f)
        symbols = symbols_config.get('symbols', [])
    
    if not symbols:
        logger.error("No symbols specified")
        return
    
    logger.info(f"Trading symbols: {symbols}")
    
    # Run portfolio backtest
    results = run_portfolio_backtest_single_day(
        symbols=symbols,
        test_date=args.test_date,
        config=config,
        initial_capital=args.initial_capital,
        prob_threshold=args.prob_threshold
    )
    
    if not results:
        logger.error("Portfolio backtest failed")
        return
    
    # Display results
    logger.info("=" * 80)
    logger.info("Portfolio Backtest Results")
    logger.info("=" * 80)
    logger.info(f"Test Date: {results['test_date']}")
    logger.info(f"Symbols Traded: {results['n_symbols']}")
    logger.info(f"Total Trades: {results['metrics']['n_trades']}")
    logger.info(f"Win Rate: {results['metrics'].get('win_rate', 0):.2%}")
    logger.info(f"Total Return: {results['metrics'].get('total_return', 0):.2%}")
    logger.info(f"Total P&L: ${results['metrics'].get('total_pnl', 0):.2f}")
    logger.info(f"Expectancy: ${results['metrics'].get('expectancy', 0):.2f}")
    logger.info(f"Max Drawdown: {results['metrics'].get('max_drawdown', 0):.2%}")
    logger.info(f"Sharpe Ratio: {results['metrics'].get('sharpe_ratio', 0):.2f}")
    logger.info("=" * 80)
    
    # Save results
    if len(results['trades']) > 0:
        output_dir = Path(config['paths']['experiments']) / "backtest" / "portfolio"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        trade_log = generate_trade_log(results['trades'])
        trade_log_file = output_dir / f"portfolio_{results['test_date']}_trades.csv"
        trade_log.to_csv(trade_log_file, index=False)
        logger.info(f"Portfolio trade log saved to {trade_log_file}")
        
        if len(results['equity_curve']) > 0:
            equity_file = output_dir / f"portfolio_{results['test_date']}_equity.csv"
            results['equity_curve'].to_csv(equity_file, index=False)
            logger.info(f"Portfolio equity curve saved to {equity_file}")


if __name__ == "__main__":
    main()
