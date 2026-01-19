"""
Centralized logging infrastructure.

All modules must use this logger, never print() statements.
Logs are written to both console and file (experiments/logs/<run_id>.log).
"""

import logging
import logging.config
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import yaml


def setup_logging(
    config_path: Optional[Path] = None,
    run_id: Optional[str] = None,
    log_dir: Path = Path("experiments/logs")
) -> logging.Logger:
    """
    Initialize logging system from YAML config.
    
    Args:
        config_path: Path to logging.yaml config file
        run_id: Unique identifier for this run (used in log filename)
        log_dir: Directory for log files
        
    Returns:
        Root logger instance
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "logging.yaml"
    
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Ensure log directory exists
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Load logging config
    with open(config_path, 'r') as f:
        log_config = yaml.safe_load(f)
    
    # Update file handler path with run_id
    log_file = log_dir / f"{run_id}.log"
    if 'handlers' in log_config and 'file' in log_config['handlers']:
        log_config['handlers']['file']['filename'] = str(log_file)
    
    # Configure logging
    logging.config.dictConfig(log_config)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Run ID: {run_id}")
    logger.info(f"Log file: {log_file}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a module.
    
    Args:
        name: Module name (typically __name__)
        
    Returns:
        Logger instance for the module
    """
    return logging.getLogger(name)


# Initialize default logger on import
_root_logger = setup_logging()
