"""Backtesting modules."""

from .engine import (
    Trade,
    Position,
    run_backtest,
    load_price_data,
    apply_slippage,
    check_exit_conditions,
)
from .metrics import (
    compute_metrics,
    generate_trade_log,
)

__all__ = [
    "Trade",
    "Position",
    "run_backtest",
    "load_price_data",
    "apply_slippage",
    "check_exit_conditions",
    "compute_metrics",
    "generate_trade_log",
]
