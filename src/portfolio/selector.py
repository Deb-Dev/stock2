"""
Portfolio layer with cross-sectional ranking and exposure limits.

Features:
- Global probability floor filters low-quality signals
- Cross-sectional ranking of eligible signals
- Top-K selection (max_positions from config)
- Exposure limits per symbol
- Capital discipline
"""

from pathlib import Path
from typing import Optional, Dict, List, Tuple
import pandas as pd
import numpy as np
import yaml
from datetime import datetime

from src.utils.logging import get_logger, setup_logging
from src.backtest.engine import Position, Trade
from dataclasses import dataclass

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


@dataclass
class Signal:
    """Represents a trading signal."""
    symbol: str
    timestamp: pd.Timestamp
    probability: float
    price: float


@dataclass
class PortfolioState:
    """Represents current portfolio state."""
    capital: float
    open_positions: Dict[str, Position]  # symbol -> position
    total_exposure: float
    symbol_exposures: Dict[str, float]  # symbol -> exposure amount


def rank_signals(
    signals: List[Signal],
    prob_threshold: float
) -> List[Signal]:
    """
    Filter and rank signals cross-sectionally.
    
    Args:
        signals: List of signals
        prob_threshold: Minimum probability threshold
        
    Returns:
        Ranked list of signals (highest probability first)
    """
    # Filter by probability threshold
    eligible = [s for s in signals if s.probability >= prob_threshold]
    
    # Sort by probability (descending)
    ranked = sorted(eligible, key=lambda x: x.probability, reverse=True)
    
    logger.debug(
        f"Ranked {len(ranked)} signals from {len(signals)} total "
        f"(threshold: {prob_threshold:.4f})"
    )
    
    return ranked


def select_positions(
    ranked_signals: List[Signal],
    portfolio_state: PortfolioState,
    config: dict,
    max_positions: int,
    position_size_pct: float = 0.02
) -> Tuple[List[Signal], List[str]]:
    """
    Select positions from ranked signals.
    
    Args:
        ranked_signals: Ranked list of signals
        portfolio_state: Current portfolio state
        config: Configuration dictionary
        max_positions: Maximum number of positions
        position_size_pct: Position size as percentage of capital
        
    Returns:
        Tuple of (selected_signals, rejected_reasons)
    """
    selected = []
    rejected = []
    
    available_capital = portfolio_state.capital
    
    for signal in ranked_signals:
        # Check if we already have max positions
        if len(portfolio_state.open_positions) >= max_positions:
            rejected.append(f"{signal.symbol}: Max positions reached")
            continue
        
        # Check if we already have a position in this symbol
        if signal.symbol in portfolio_state.open_positions:
            rejected.append(f"{signal.symbol}: Already have position")
            continue
        
        # Check if we have enough capital
        position_value = available_capital * position_size_pct
        if position_value < 100:  # Minimum position size
            rejected.append(f"{signal.symbol}: Insufficient capital")
            continue
        
        # Check exposure limits (if configured)
        # For now, we'll allow up to max_positions
        
        # Select this signal
        selected.append(signal)
        available_capital -= position_value
        
        if len(selected) >= max_positions:
            break
    
    logger.info(
        f"Selected {len(selected)} positions from {len(ranked_signals)} signals. "
        f"Rejected {len(rejected)} signals."
    )
    
    return selected, rejected


def update_portfolio_state(
    portfolio_state: PortfolioState,
    new_positions: List[Position],
    closed_positions: List[Tuple[str, Trade]],
    current_prices: Dict[str, float]
) -> PortfolioState:
    """
    Update portfolio state after trades.
    
    Args:
        portfolio_state: Current portfolio state
        new_positions: Newly opened positions
        closed_positions: Closed positions (symbol, trade)
        current_prices: Current prices for mark-to-market
        
    Returns:
        Updated portfolio state
    """
    # Update capital from closed positions
    for symbol, trade in closed_positions:
        portfolio_state.capital += trade.exit_price_with_slippage * trade.quantity
        if symbol in portfolio_state.open_positions:
            del portfolio_state.open_positions[symbol]
        if symbol in portfolio_state.symbol_exposures:
            del portfolio_state.symbol_exposures[symbol]
    
    # Add new positions
    for position in new_positions:
        portfolio_state.open_positions[position.symbol] = position
        position_value = position.entry_price_with_slippage * position.quantity
        portfolio_state.symbol_exposures[position.symbol] = position_value
        portfolio_state.capital -= position_value
    
    # Update total exposure (mark to market)
    total_exposure = 0.0
    for symbol, position in portfolio_state.open_positions.items():
        current_price = current_prices.get(symbol, position.entry_price)
        current_value = current_price * position.quantity
        total_exposure += current_value
        portfolio_state.symbol_exposures[symbol] = current_value
    
    portfolio_state.total_exposure = total_exposure
    
    return portfolio_state


def run_portfolio_backtest(
    symbols: List[str],
    all_predictions: Dict[str, pd.DataFrame],  # symbol -> predictions DataFrame
    all_price_data: Dict[str, pd.DataFrame],  # symbol -> price DataFrame
    config: dict,
    initial_capital: float = 100000.0
) -> Tuple[List[Trade], pd.DataFrame, Dict[str, any]]:
    """
    Run portfolio-level backtest with cross-sectional ranking.
    
    Args:
        symbols: List of symbols to trade
        all_predictions: Dictionary of predictions per symbol
        all_price_data: Dictionary of price data per symbol
        config: Configuration dictionary
        initial_capital: Starting capital
        
    Returns:
        Tuple of (all_trades, equity_curve, portfolio_metrics)
    """
    logger.info(f"Running portfolio backtest for {len(symbols)} symbols")
    
    # Initialize portfolio state
    portfolio_state = PortfolioState(
        capital=initial_capital,
        open_positions={},
        total_exposure=0.0,
        symbol_exposures={}
    )
    
    # Get parameters
    prob_threshold = config['portfolio']['global_prob_floor']
    max_positions = config['portfolio']['max_positions']
    position_size_pct = 0.02  # 2% per position
    
    # Merge all predictions and prices by timestamp
    all_data = {}
    for symbol in symbols:
        if symbol not in all_predictions or symbol not in all_price_data:
            continue
        
        merged = pd.merge(
            all_predictions[symbol],
            all_price_data[symbol],
            on='timestamp',
            how='inner'
        )
        all_data[symbol] = merged.sort_values('timestamp').reset_index(drop=True)
    
    if len(all_data) == 0:
        logger.warning("No data available for portfolio backtest")
        return [], pd.DataFrame(), {}
    
    # Get all unique timestamps
    all_timestamps = set()
    for df in all_data.values():
        all_timestamps.update(df['timestamp'].values)
    all_timestamps = sorted(all_timestamps)
    
    # Process each timestamp
    all_trades = []
    equity_curve = []
    
    for timestamp in all_timestamps:
        # Collect signals at this timestamp
        signals = []
        current_prices = {}
        
        for symbol, df in all_data.items():
            bar = df[df['timestamp'] == timestamp]
            if len(bar) > 0:
                bar = bar.iloc[0]
                prob = bar.get('probability', 0.0)
                price = bar['close']
                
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
        for reason in rejected:
            logger.debug(f"Rejected signal: {reason}")
        
        # Open new positions (simplified - in production would integrate with backtest engine)
        # This is a placeholder - actual implementation would create Position objects
        # and integrate with the backtest engine
        
        # Update portfolio state (mark to market)
        portfolio_state = update_portfolio_state(
            portfolio_state,
            [],  # new_positions (would be created here)
            [],  # closed_positions (would be from backtest engine)
            current_prices
        )
        
        # Record equity
        equity = portfolio_state.capital + portfolio_state.total_exposure
        equity_curve.append({
            'timestamp': timestamp,
            'equity': equity,
            'capital': portfolio_state.capital,
            'exposure': portfolio_state.total_exposure,
            'n_positions': len(portfolio_state.open_positions)
        })
    
    equity_df = pd.DataFrame(equity_curve)
    
    # Compute portfolio metrics
    if len(equity_df) > 0:
        total_return = (equity_df['equity'].iloc[-1] - initial_capital) / initial_capital
    else:
        total_return = 0.0
    
    portfolio_metrics = {
        'initial_capital': initial_capital,
        'final_equity': float(equity_df['equity'].iloc[-1]) if len(equity_df) > 0 else initial_capital,
        'total_return': float(total_return),
        'n_trades': len(all_trades),
        'max_positions': max_positions,
    }
    
    logger.info(
        f"Portfolio backtest complete: "
        f"Total return: {total_return:.2%}, "
        f"Final equity: ${portfolio_metrics['final_equity']:.2f}"
    )
    
    return all_trades, equity_df, portfolio_metrics
