"""
Backtest performance metrics computation.
"""

from typing import List
import pandas as pd
import numpy as np

from src.backtest.engine import Trade
from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_metrics(
    trades: List[Trade],
    equity_curve: pd.DataFrame,
    initial_capital: float
) -> dict:
    """
    Compute backtest performance metrics.
    
    Args:
        trades: List of Trade objects
        equity_curve: DataFrame with equity over time
        initial_capital: Starting capital
        
    Returns:
        Dictionary with performance metrics
    """
    if len(trades) == 0:
        return {
            'n_trades': 0,
            'total_return': 0.0,
            'win_rate': 0.0,
            'expectancy': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
        }
    
    # Basic trade statistics
    n_trades = len(trades)
    winning_trades = [t for t in trades if t.pnl > 0]
    losing_trades = [t for t in trades if t.pnl < 0]
    
    win_rate = len(winning_trades) / n_trades if n_trades > 0 else 0.0
    
    # P&L statistics
    total_pnl = sum(t.pnl for t in trades)
    total_return = total_pnl / initial_capital
    
    avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0.0
    avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0.0
    
    # Expectancy = (win_rate * avg_win) - (loss_rate * abs(avg_loss))
    loss_rate = 1 - win_rate
    expectancy = (win_rate * avg_win) - (loss_rate * abs(avg_loss))
    
    # Drawdown calculation
    equity_curve = equity_curve.copy()
    equity_curve['cummax'] = equity_curve['equity'].cummax()
    equity_curve['drawdown'] = (equity_curve['equity'] - equity_curve['cummax']) / equity_curve['cummax']
    max_drawdown = equity_curve['drawdown'].min()
    
    # Sharpe ratio (simplified - using equity returns)
    equity_curve['returns'] = equity_curve['equity'].pct_change()
    returns = equity_curve['returns'].dropna()
    
    if len(returns) > 0 and returns.std() > 0:
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252 * 390)  # Annualized (252 days * 390 minutes/day)
    else:
        sharpe_ratio = 0.0
    
    # Exit reason distribution
    exit_reasons = {}
    for trade in trades:
        reason = trade.exit_reason
        exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
    
    # Average holding time
    avg_holding_minutes = np.mean([t.holding_minutes for t in trades]) if trades else 0.0
    
    metrics = {
        'n_trades': n_trades,
        'win_rate': float(win_rate),
        'total_return': float(total_return),
        'total_pnl': float(total_pnl),
        'expectancy': float(expectancy),
        'avg_win': float(avg_win),
        'avg_loss': float(avg_loss),
        'max_drawdown': float(max_drawdown),
        'sharpe_ratio': float(sharpe_ratio),
        'exit_reasons': exit_reasons,
        'avg_holding_minutes': float(avg_holding_minutes),
        'final_equity': float(equity_curve['equity'].iloc[-1]) if len(equity_curve) > 0 else initial_capital,
    }
    
    logger.info(
        f"Metrics - Trades: {n_trades}, Win Rate: {win_rate:.2%}, "
        f"Total Return: {total_return:.2%}, Expectancy: ${expectancy:.2f}, "
        f"Max DD: {max_drawdown:.2%}, Sharpe: {sharpe_ratio:.2f}"
    )
    
    return metrics


def generate_trade_log(trades: List[Trade]) -> pd.DataFrame:
    """
    Generate trade log DataFrame.
    
    Args:
        trades: List of Trade objects
        
    Returns:
        DataFrame with trade details
    """
    if len(trades) == 0:
        return pd.DataFrame()
    
    data = []
    for trade in trades:
        data.append({
            'symbol': trade.symbol,
            'entry_time': trade.entry_time,
            'exit_time': trade.exit_time,
            'entry_price': trade.entry_price,
            'exit_price': trade.exit_price,
            'entry_price_slippage': trade.entry_price_with_slippage,
            'exit_price_slippage': trade.exit_price_with_slippage,
            'quantity': trade.quantity,
            'pnl': trade.pnl,
            'pnl_pct': trade.pnl_pct,
            'exit_reason': trade.exit_reason,
            'holding_minutes': trade.holding_minutes,
        })
    
    return pd.DataFrame(data)
