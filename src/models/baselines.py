"""
Baseline models (gatekeeper phase).

Train logistic regression and XGBoost models first to confirm signal exists
before deploying CNN. If baseline performance < random, abort deep learning.
"""

import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np
import pandas as pd
import yaml
from datetime import datetime
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# XGBoost is optional
XGBOOST_AVAILABLE = False
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False

from src.utils.logging import get_logger, setup_logging
from src.datasets.walk_forward import create_walk_forward_folds, WalkForwardFold

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def flatten_sequences(sequences: np.ndarray) -> np.ndarray:
    """
    Flatten sequences for baseline models.
    
    Args:
        sequences: Array of shape (n_samples, n_channels, n_timesteps)
        
    Returns:
        Flattened array of shape (n_samples, n_channels * n_timesteps)
    """
    return sequences.reshape(sequences.shape[0], -1)


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> Tuple[LogisticRegression, Dict[str, float]]:
    """
    Train logistic regression model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    logger.info("Training logistic regression baseline")
    
    # Flatten if needed
    if len(X_train.shape) == 3:
        X_train = flatten_sequences(X_train)
        X_val = flatten_sequences(X_val)
    
    # Train model
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced'  # Handle class imbalance
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    
    # Check if both classes exist in validation set
    unique_classes = np.unique(y_val)
    if len(unique_classes) < 2:
        logger.warning(
            f"Only one class present in validation set: {unique_classes}. "
            f"Cannot compute AUC. Setting to NaN."
        )
        auc_value = np.nan
    else:
        auc_value = roc_auc_score(y_val, y_pred_proba)
    
    metrics = {
        'auc': auc_value,
        'precision': precision_score(y_val, y_pred, zero_division=0),
        'recall': recall_score(y_val, y_pred, zero_division=0),
        'f1': f1_score(y_val, y_pred, zero_division=0),
    }
    
    auc_str = f"{metrics['auc']:.4f}" if not np.isnan(metrics['auc']) else "NaN"
    logger.info(
        f"Logistic Regression - "
        f"AUC: {auc_str}, "
        f"Precision: {metrics['precision']:.4f}, "
        f"Recall: {metrics['recall']:.4f}, "
        f"F1: {metrics['f1']:.4f}"
    )
    
    return model, metrics


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> Tuple[any, Dict[str, float]]:
    """
    Train XGBoost model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost is not available. Install libomp: brew install libomp")
    
    logger.info("Training XGBoost baseline")
    
    # Flatten if needed
    if len(X_train.shape) == 3:
        X_train = flatten_sequences(X_train)
        X_val = flatten_sequences(X_val)
    
    # Train model
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric='auc',
        scale_pos_weight=len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if (y_train == 1).sum() > 0 else 1.0
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Evaluate
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    
    # Check if both classes exist in validation set
    unique_classes = np.unique(y_val)
    if len(unique_classes) < 2:
        logger.warning(
            f"Only one class present in validation set: {unique_classes}. "
            f"Cannot compute AUC. Setting to NaN."
        )
        auc_value = np.nan
    else:
        auc_value = roc_auc_score(y_val, y_pred_proba)
    
    metrics = {
        'auc': auc_value,
        'precision': precision_score(y_val, y_pred, zero_division=0),
        'recall': recall_score(y_val, y_pred, zero_division=0),
        'f1': f1_score(y_val, y_pred, zero_division=0),
    }
    
    auc_str = f"{metrics['auc']:.4f}" if not np.isnan(metrics['auc']) else "NaN"
    logger.info(
        f"XGBoost - "
        f"AUC: {auc_str}, "
        f"Precision: {metrics['precision']:.4f}, "
        f"Recall: {metrics['recall']:.4f}, "
        f"F1: {metrics['f1']:.4f}"
    )
    
    # Feature importance
    feature_importance = model.feature_importances_
    top_features = np.argsort(feature_importance)[-10:][::-1]
    logger.info(f"Top 10 feature importances: {top_features}")
    
    return model, metrics


def evaluate_baseline_performance(
    symbol: str,
    config: dict
) -> Dict[str, any]:
    """
    Evaluate baseline models across all walk-forward folds.
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        
    Returns:
        Dictionary with evaluation results and go/no-go decision
    """
    logger.info(f"Evaluating baseline models for {symbol}")
    
    # Get walk-forward folds
    wf_config = config.get('walk_forward', {})
    folds = list(create_walk_forward_folds(
        symbol=symbol,
        config=config,
        min_train_days=wf_config.get('min_train_days', 30),
        val_days=wf_config.get('val_days', 10),
        test_days=wf_config.get('test_days', 10),
        step_days=wf_config.get('step_days', 5)
    ))
    
    if len(folds) == 0:
        logger.warning(f"No folds created for {symbol}")
        return {
            'symbol': symbol,
            'status': 'failed',
            'reason': 'no_folds'
        }
    
    logger.info(f"Evaluating {len(folds)} folds")
    
    # Aggregate metrics across folds
    lr_metrics_list = []
    xgb_metrics_list = []
    
    for fold in folds:
        # Train and evaluate on validation set
        try:
            lr_model, lr_metrics = train_logistic_regression(
                fold.train_sequences,
                fold.train_labels,
                fold.val_sequences,
                fold.val_labels
            )
            lr_metrics_list.append(lr_metrics)
        except Exception as e:
            logger.error(f"Logistic Regression training failed for fold: {e}")
            logger.exception(e)
            # Add NaN metrics for this fold
            lr_metrics_list.append({
                'auc': np.nan,
                'precision': np.nan,
                'recall': np.nan,
                'f1': np.nan,
            })
        
        if XGBOOST_AVAILABLE:
            try:
                xgb_model, xgb_metrics = train_xgboost(
                    fold.train_sequences,
                    fold.train_labels,
                    fold.val_sequences,
                    fold.val_labels
                )
                xgb_metrics_list.append(xgb_metrics)
            except Exception as e:
                logger.warning(f"XGBoost training failed: {e}, using LR metrics")
                xgb_metrics_list.append(lr_metrics)
        else:
            # Use LR metrics as placeholder
            logger.info("Skipping XGBoost (not available), using LR metrics only")
            xgb_metrics_list.append(lr_metrics)
    
    # Aggregate results - handle NaN AUCs
    def safe_mean(values):
        """Compute mean, ignoring NaN values."""
        values = [v for v in values if not np.isnan(v)]
        return np.mean(values) if len(values) > 0 else np.nan
    
    lr_avg_metrics = {
        'auc': safe_mean([m['auc'] for m in lr_metrics_list]),
        'precision': np.mean([m['precision'] for m in lr_metrics_list]),
        'recall': np.mean([m['recall'] for m in lr_metrics_list]),
        'f1': np.mean([m['f1'] for m in lr_metrics_list]),
    }
    
    xgb_avg_metrics = {
        'auc': safe_mean([m['auc'] for m in xgb_metrics_list]),
        'precision': np.mean([m['precision'] for m in xgb_metrics_list]),
        'recall': np.mean([m['recall'] for m in xgb_metrics_list]),
        'f1': np.mean([m['f1'] for m in xgb_metrics_list]),
    }
    
    logger.info("=" * 80)
    logger.info("Baseline Model Performance Summary")
    logger.info("=" * 80)
    logger.info(f"Logistic Regression (avg across {len(folds)} folds):")
    lr_auc_str = f"{lr_avg_metrics['auc']:.4f}" if not np.isnan(lr_avg_metrics['auc']) else "NaN"
    logger.info(f"  AUC: {lr_auc_str}")
    logger.info(f"  Precision: {lr_avg_metrics['precision']:.4f}")
    logger.info(f"  Recall: {lr_avg_metrics['recall']:.4f}")
    logger.info(f"  F1: {lr_avg_metrics['f1']:.4f}")
    
    logger.info(f"XGBoost (avg across {len(folds)} folds):")
    xgb_auc_str = f"{xgb_avg_metrics['auc']:.4f}" if not np.isnan(xgb_avg_metrics['auc']) else "NaN"
    logger.info(f"  AUC: {xgb_auc_str}")
    logger.info(f"  Precision: {xgb_avg_metrics['precision']:.4f}")
    logger.info(f"  Recall: {xgb_avg_metrics['recall']:.4f}")
    logger.info(f"  F1: {xgb_avg_metrics['f1']:.4f}")
    
    # Go/No-Go decision - handle NaN AUCs
    random_auc = 0.5
    decision_threshold = 0.52
    
    valid_aucs = [a for a in [lr_avg_metrics['auc'], xgb_avg_metrics['auc']] if not np.isnan(a)]
    if len(valid_aucs) == 0:
        logger.warning("No valid AUCs computed across all folds. Cannot make decision.")
        best_auc = np.nan
        proceed = False
    else:
        best_auc = max(valid_aucs)
        proceed = best_auc > decision_threshold
    
    logger.info("=" * 80)
    best_auc_str = f"{best_auc:.4f}" if not np.isnan(best_auc) else "NaN"
    logger.info(f"Best AUC: {best_auc_str} (random: {random_auc:.4f})")
    if proceed:
        logger.info(f"✓ DECISION: PROCEED to CNN (AUC > {decision_threshold})")
    else:
        logger.warning(f"✗ DECISION: ABORT CNN (AUC <= {decision_threshold} or NaN)")
        logger.warning("No signal detected. Model likely has no predictive power.")
    logger.info("=" * 80)
    
    # Convert NaN to None for JSON serialization
    def nan_to_none(value):
        """Convert NaN to None for JSON serialization."""
        if isinstance(value, float) and np.isnan(value):
            return None
        elif isinstance(value, dict):
            return {k: nan_to_none(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [nan_to_none(v) for v in value]
        return value
    
    return {
        'symbol': symbol,
        'status': 'success',
        'n_folds': len(folds),
        'lr_metrics': nan_to_none(lr_avg_metrics),
        'xgb_metrics': nan_to_none(xgb_avg_metrics),
        'best_auc': nan_to_none(best_auc),
        'proceed_to_cnn': proceed,
        'decision': 'proceed' if proceed else 'abort'
    }


def main():
    """Main entry point for baseline model evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate baseline models")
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
    logger.info("Starting baseline model evaluation (Gatekeeper Phase)")
    logger.info("=" * 80)
    
    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    logger.info(f"Configuration snapshot: {config}")
    
    # Load symbols config
    symbols_config_path = Path(__file__).parent.parent.parent / "config" / "symbols.yaml"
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
    
    # Evaluate baselines for each symbol
    all_results = []
    for symbol in symbols:
        try:
            result = evaluate_baseline_performance(symbol=symbol, config=config)
            all_results.append(result)
        except Exception as e:
            logger.error(f"Failed to evaluate baselines for {symbol}: {e}")
            logger.exception(e)
            all_results.append({
                'symbol': symbol,
                'status': 'failed',
                'reason': str(e)
            })
    
    # Summary
    logger.info("=" * 80)
    logger.info("Baseline Evaluation Complete")
    logger.info("=" * 80)
    for result in all_results:
        if result['status'] == 'success':
            best_auc = result.get('best_auc', np.nan)
            best_auc_str = f"{best_auc:.4f}" if not np.isnan(best_auc) else "NaN"
            logger.info(
                f"{result['symbol']}: Best AUC {best_auc_str} - "
                f"{result['decision'].upper()}"
            )
        else:
            logger.warning(f"{result['symbol']}: {result['status']} - {result.get('reason', 'unknown')}")


if __name__ == "__main__":
    main()
