"""
Backtesting engine with realistic execution assumptions.

Trading rules:
- Entry at next-minute open
- Slippage applied on entry and exit
- Fixed profit target (+3%)
- Fixed stop loss (-1%)
- If 60 minutes pass without target being met, hold until end of trading day
- One open position per symbol at a time
"""

from pathlib import Path
from typing import Optional, Dict, List, Tuple
import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta
from dataclasses import dataclass, field

from src.utils.logging import get_logger, setup_logging
from src.utils.time import ensure_et_timezone, get_trading_day

logger = get_logger(__name__)


@dataclass
class Trade:
    """Represents a single trade."""
    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    entry_price_with_slippage: float
    exit_price_with_slippage: float
    quantity: int
    pnl: float
    pnl_pct: float
    exit_reason: str  # 'target', 'stop', 'time', 'end_of_day'
    holding_minutes: int


@dataclass
class Position:
    """Represents an open position."""
    symbol: str
    entry_time: pd.Timestamp
    entry_price: float
    entry_price_with_slippage: float
    quantity: int
    stop_price: float
    target_price: float
    max_holding_minutes: int = 60


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def load_predictions(
    symbol: str,
    config: dict
) -> pd.DataFrame:
    """
    Load model predictions for a symbol.
    
    Predictions should have columns: timestamp, probability
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        
    Returns:
        DataFrame with predictions
    """
    # For now, we'll generate predictions from calibrated models
    # In production, this would load pre-computed predictions
    # This is a placeholder - actual implementation would load from saved predictions
    
    logger.warning("load_predictions is a placeholder - implement based on your prediction storage")
    return pd.DataFrame()


def load_price_data(
    symbol: str,
    data_dir: Path
) -> pd.DataFrame:
    """
    Load price data for backtesting.
    
    Args:
        symbol: Stock symbol
        data_dir: Directory containing raw data files
        
    Returns:
        DataFrame with OHLCV data
    """
    pattern = f"{symbol}_*.parquet"
    files = sorted(data_dir.glob(pattern))
    
    if not files:
        raise FileNotFoundError(f"No data files found for {symbol}")
    
    dfs = []
    for file_path in files:
        df = pd.read_parquet(file_path)
        dfs.append(df)
    
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values('timestamp').reset_index(drop=True)
    combined = combined.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
    
    return combined


def apply_slippage(price: float, slippage_pct: float, is_buy: bool) -> float:
    """
    Apply slippage to a price.
    
    Args:
        price: Base price
        slippage_pct: Slippage percentage (e.g., 0.00075 for 0.075%)
        is_buy: True for buy, False for sell
        
    Returns:
        Price with slippage applied
    """
    if is_buy:
        return price * (1 + slippage_pct)
    else:
        return price * (1 - slippage_pct)


def check_exit_conditions(
    position: Position,
    current_bar: pd.Series,
    current_time: pd.Timestamp
) -> Tuple[bool, str, float]:
    """
    Check if position should be exited.
    
    Modified logic: If 60 minutes have passed but target is not met,
    hold until end of trading day instead of exiting immediately.
    
    Exit conditions (in priority order):
    1. Profit target met → exit immediately
    2. Stop loss hit → exit immediately
    3. End of trading day (16:00 ET) → exit regardless of target/stop
    4. 60-minute time stop → REMOVED (now waits until end of day if target not met)
    
    Args:
        position: Open position
        current_bar: Current OHLCV bar
        current_time: Current timestamp
        
    Returns:
        Tuple of (should_exit, exit_reason, exit_price)
    """
    # Check profit target (highest priority - exit immediately if met)
    if current_bar['high'] >= position.target_price:
        return True, 'target', position.target_price
    
    # Check stop loss (second priority - exit immediately if hit)
    if current_bar['low'] <= position.stop_price:
        return True, 'stop', position.stop_price
    
    # Check end of day (market close at 16:00 ET)
    # Exit at end of day regardless of whether target was met
    # This allows positions to continue past 60 minutes if target not met
    if current_time.hour == 16 and current_time.minute == 0:
        return True, 'end_of_day', current_bar['close']
    
    # Note: 60-minute time stop has been removed
    # Positions will now hold until end of day if target is not met
    # This gives trades more time to reach their target
    
    return False, '', 0.0


def run_backtest(
    symbol: str,
    predictions: pd.DataFrame,
    price_data: pd.DataFrame,
    config: dict,
    initial_capital: float = 100000.0,
    position_size_pct: float = 0.02  # 2% of capital per position
) -> Tuple[List[Trade], pd.DataFrame]:
    """
    Run backtest for a symbol.
    
    Args:
        symbol: Stock symbol
        predictions: DataFrame with timestamp and probability columns
        price_data: OHLCV price data
        config: Configuration dictionary
        initial_capital: Starting capital
        position_size_pct: Position size as percentage of capital
        
    Returns:
        Tuple of (trades_list, equity_curve_dataframe)
    """
    logger.info(f"Running backtest for {symbol}")
    
    # Merge predictions with price data
    merged = pd.merge(
        predictions,
        price_data,
        on='timestamp',
        how='inner'
    ).sort_values('timestamp').reset_index(drop=True)
    
    if len(merged) == 0:
        logger.warning(f"No overlapping data for {symbol}")
        return [], pd.DataFrame()
    
    # Get parameters from config
    target_pct = config['target_pct']
    stop_pct = config['stop_pct']
    entry_slippage = config['slippage']['entry']
    exit_slippage = config['slippage']['exit']
    prob_threshold = config['portfolio']['global_prob_floor']
    max_holding_minutes = config['prediction_horizon']
    
    # Initialize state
    capital = initial_capital
    open_position: Optional[Position] = None
    trades: List[Trade] = []
    equity_curve = []
    
    # Process each bar
    for i in range(len(merged)):
        current_bar = merged.iloc[i]
        current_time = current_bar['timestamp']
        current_price = current_bar['close']
        
        # Check exit conditions if position is open
        if open_position is not None:
            should_exit, exit_reason, exit_price = check_exit_conditions(
                open_position,
                current_bar,
                current_time
            )
            
            if should_exit:
                # Exit position
                exit_price_with_slippage = apply_slippage(
                    exit_price,
                    exit_slippage,
                    is_buy=False
                )
                
                pnl = (exit_price_with_slippage - open_position.entry_price_with_slippage) * open_position.quantity
                pnl_pct = (exit_price_with_slippage / open_position.entry_price_with_slippage) - 1.0
                
                capital += exit_price_with_slippage * open_position.quantity
                
                holding_minutes = int((current_time - open_position.entry_time).total_seconds() / 60)
                
                trade = Trade(
                    symbol=symbol,
                    entry_time=open_position.entry_time,
                    exit_time=current_time,
                    entry_price=open_position.entry_price,
                    exit_price=exit_price,
                    entry_price_with_slippage=open_position.entry_price_with_slippage,
                    exit_price_with_slippage=exit_price_with_slippage,
                    quantity=open_position.quantity,
                    pnl=pnl,
                    pnl_pct=pnl_pct,
                    exit_reason=exit_reason,
                    holding_minutes=holding_minutes
                )
                
                trades.append(trade)
                open_position = None
                
                logger.debug(
                    f"Exited {symbol} at {current_time}: {exit_reason}, "
                    f"P&L: ${pnl:.2f} ({pnl_pct:.2%})"
                )
        
        # Check entry conditions if no position is open
        if open_position is None:
            prob = current_bar.get('probability', 0.0)
            
            if prob >= prob_threshold:
                # Enter position at next bar's open
                if i + 1 < len(merged):
                    next_bar = merged.iloc[i + 1]
                    entry_price = next_bar['open']
                    entry_price_with_slippage = apply_slippage(
                        entry_price,
                        entry_slippage,
                        is_buy=True
                    )
                    
                    # Calculate position size
                    position_value = capital * position_size_pct
                    quantity = int(position_value / entry_price_with_slippage)
                    
                    if quantity > 0:
                        # Calculate stop and target prices
                        stop_price = entry_price * (1 - stop_pct)
                        target_price = entry_price * (1 + target_pct)
                        
                        open_position = Position(
                            symbol=symbol,
                            entry_time=next_bar['timestamp'],
                            entry_price=entry_price,
                            entry_price_with_slippage=entry_price_with_slippage,
                            quantity=quantity,
                            stop_price=stop_price,
                            target_price=target_price,
                            max_holding_minutes=max_holding_minutes
                        )
                        
                        capital -= entry_price_with_slippage * quantity
                        
                        logger.debug(
                            f"Entered {symbol} at {next_bar['timestamp']}: "
                            f"Price: ${entry_price:.2f}, Quantity: {quantity}, "
                            f"Prob: {prob:.4f}"
                        )
        
        # Record equity
        equity = capital
        if open_position is not None:
            # Mark to market
            current_value = current_price * open_position.quantity
            equity = capital + current_value
        
        equity_curve.append({
            'timestamp': current_time,
            'equity': equity,
            'capital': capital,
            'open_positions': 1 if open_position is not None else 0
        })
    
    # Close any remaining position at end
    if open_position is not None:
        last_bar = merged.iloc[-1]
        exit_price = last_bar['close']
        exit_price_with_slippage = apply_slippage(exit_price, exit_slippage, is_buy=False)
        
        pnl = (exit_price_with_slippage - open_position.entry_price_with_slippage) * open_position.quantity
        pnl_pct = (exit_price_with_slippage / open_position.entry_price_with_slippage) - 1.0
        
        capital += exit_price_with_slippage * open_position.quantity
        
        holding_minutes = int((last_bar['timestamp'] - open_position.entry_time).total_seconds() / 60)
        
        trade = Trade(
            symbol=symbol,
            entry_time=open_position.entry_time,
            exit_time=last_bar['timestamp'],
            entry_price=open_position.entry_price,
            exit_price=exit_price,
            entry_price_with_slippage=open_position.entry_price_with_slippage,
            exit_price_with_slippage=exit_price_with_slippage,
            quantity=open_position.quantity,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason='end_of_data',
            holding_minutes=holding_minutes
        )
        
        trades.append(trade)
    
    equity_df = pd.DataFrame(equity_curve)
    
    logger.info(
        f"Backtest complete for {symbol}: "
        f"{len(trades)} trades, "
        f"Final equity: ${equity_df['equity'].iloc[-1]:.2f}"
    )
    
    return trades, equity_df
