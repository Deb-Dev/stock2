"""
Configuration management service.

Handles loading, validating, and updating configuration files.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import copy

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ConfigService:
    """Service for managing configuration."""
    
    def __init__(self, config_dir: Optional[Path] = None):
        """
        Initialize config service.
        
        Args:
            config_dir: Directory containing config files (default: project root/config)
        """
        if config_dir is None:
            config_dir = Path(__file__).parent.parent.parent / "config"
        
        self.config_dir = config_dir
        self.base_config_path = config_dir / "base.yaml"
        self.symbols_config_path = config_dir / "symbols.yaml"
        self.logging_config_path = config_dir / "logging.yaml"
    
    def load_config(self, config_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Load base configuration.
        
        Args:
            config_path: Optional path to config file (default: base.yaml)
            
        Returns:
            Configuration dictionary
        """
        if config_path is None:
            config_path = self.base_config_path
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.debug(f"Loaded configuration from {config_path}")
        return config
    
    def load_symbols_config(self) -> Dict[str, Any]:
        """Load symbols configuration."""
        with open(self.symbols_config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def update_config(self, updates: Dict[str, Any], validate: bool = True) -> Dict[str, Any]:
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates
            validate: If True, validate before saving
            
        Returns:
            Updated configuration dictionary
        """
        # Load current config
        current_config = self.load_config()
        
        # Deep merge updates
        updated_config = self._deep_merge(current_config, updates)
        
        if validate:
            # Basic validation
            self._validate_config(updated_config)
        
        # Save updated config
        with open(self.base_config_path, 'w') as f:
            yaml.dump(updated_config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Configuration updated and saved to {self.base_config_path}")
        return updated_config
    
    def _deep_merge(self, base: Dict, updates: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = copy.deepcopy(base)
        
        for key, value in updates.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """
        Validate configuration structure.
        
        Args:
            config: Configuration dictionary
            
        Raises:
            ValueError: If configuration is invalid
        """
        required_keys = [
            'lookback_minutes',
            'prediction_horizon',
            'target_pct',
            'stop_pct',
            'slippage',
            'portfolio',
            'paths',
        ]
        
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required configuration key: {key}")
        
        # Validate numeric ranges
        if config['target_pct'] <= 0 or config['target_pct'] > 1:
            raise ValueError("target_pct must be between 0 and 1")
        
        if config['stop_pct'] <= 0 or config['stop_pct'] > 1:
            raise ValueError("stop_pct must be between 0 and 1")
        
        if config['portfolio']['global_prob_floor'] < 0 or config['portfolio']['global_prob_floor'] > 1:
            raise ValueError("global_prob_floor must be between 0 and 1")
    
    def get_config_schema(self) -> Dict[str, Any]:
        """
        Get configuration schema for validation.
        
        Returns:
            Schema dictionary describing configuration structure
        """
        return {
            'lookback_minutes': {'type': 'integer', 'min': 1, 'max': 240, 'default': 60},
            'prediction_horizon': {'type': 'integer', 'min': 1, 'max': 240, 'default': 60},
            'target_pct': {'type': 'float', 'min': 0.0, 'max': 1.0, 'default': 0.03},
            'stop_pct': {'type': 'float', 'min': 0.0, 'max': 1.0, 'default': 0.01},
            'slippage': {
                'entry': {'type': 'float', 'min': 0.0, 'max': 0.01, 'default': 0.00075},
                'exit': {'type': 'float', 'min': 0.0, 'max': 0.01, 'default': 0.00075},
            },
            'portfolio': {
                'max_positions': {'type': 'integer', 'min': 1, 'max': 10, 'default': 3},
                'global_prob_floor': {'type': 'float', 'min': 0.0, 'max': 1.0, 'default': 0.7},
            },
            'model': {
                'batch_size': {'type': 'integer', 'min': 1, 'max': 256, 'default': 32},
                'epochs': {'type': 'integer', 'min': 1, 'max': 200, 'default': 50},
                'early_stopping_patience': {'type': 'integer', 'min': 1, 'max': 20, 'default': 5},
            },
        }
