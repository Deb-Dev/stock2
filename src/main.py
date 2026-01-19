"""
Main orchestrator script for the intraday volatility prediction system.

This script coordinates the execution of all phases:
1. Data Ingestion
2. Feature Engineering
3. Label Generation
4. Walk-Forward Dataset Builder
5. Baseline Models
6. CNN Model
7. Probability Calibration
8. Backtesting Engine
9. Portfolio Layer
"""

import argparse
from pathlib import Path
from typing import Optional
import yaml
from datetime import datetime

from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Intraday Volatility Prediction System - Main Orchestrator"
    )
    parser.add_argument(
        '--phase',
        type=str,
        choices=['1', '2', '3', '4', '5', '6', '7', '8', '9', 'all'],
        default='all',
        help='Phase to run (1-9) or "all"'
    )
    parser.add_argument(
        '--symbol',
        type=str,
        help='Stock symbol (e.g., QBTS). If not provided, processes all symbols.'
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
    logger.info("Intraday Volatility Prediction System")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    logger.info(f"Configuration snapshot: {config}")
    
    # Load symbols config
    symbols_config_path = Path(__file__).parent.parent / "config" / "symbols.yaml"
    with open(symbols_config_path, 'r') as f:
        symbols_config = yaml.safe_load(f)
    
    # Determine symbols to process
    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = symbols_config.get('symbols', [])
    
    if not symbols:
        logger.error("No symbols specified. Use --symbol or configure in config/symbols.yaml")
        return
    
    logger.info(f"Processing symbols: {symbols}")
    
    # Phase execution
    phases_to_run = []
    if args.phase == 'all':
        phases_to_run = ['1', '2', '3', '4', '5', '6', '7', '8', '9']
    else:
        phases_to_run = [args.phase]
    
    logger.info(f"Running phases: {phases_to_run}")
    
    for phase in phases_to_run:
        logger.info(f"=" * 80)
        logger.info(f"Phase {phase}")
        logger.info(f"=" * 80)
        
        if phase == '1':
            logger.info("Phase 1: Data Ingestion")
            logger.info("Run: python -m src.ingestion.fetch_intraday --symbol <SYMBOL>")
        elif phase == '2':
            logger.info("Phase 2: Feature Engineering")
            logger.info("Run: python -m src.features.build_features --symbol <SYMBOL>")
        elif phase == '3':
            logger.info("Phase 3: Label Generation")
            logger.info("Run: python -m src.labels.generate_labels --symbol <SYMBOL>")
        elif phase == '4':
            logger.info("Phase 4: Walk-Forward Dataset Builder")
            logger.info("This phase is used by subsequent phases (5-9)")
        elif phase == '5':
            logger.info("Phase 5: Baseline Models (Gatekeeper)")
            logger.info("Run: python -m src.models.baselines --symbol <SYMBOL>")
        elif phase == '6':
            logger.info("Phase 6: CNN Model")
            logger.info("Run: python -m src.models.cnn --symbol <SYMBOL>")
        elif phase == '7':
            logger.info("Phase 7: Probability Calibration")
            logger.info("Run: python -m src.models.calibration --symbol <SYMBOL>")
        elif phase == '8':
            logger.info("Phase 8: Backtesting Engine")
            logger.info("This phase is integrated into the portfolio layer")
        elif phase == '9':
            logger.info("Phase 9: Portfolio Layer")
            logger.info("This phase coordinates multi-symbol backtesting")
    
    logger.info("=" * 80)
    logger.info("Orchestration complete")
    logger.info("=" * 80)
    logger.info("Note: Each phase can be run independently using the commands above.")


if __name__ == "__main__":
    main()
