"""
Probability calibration.

Calibration trained only on validation set.
Calibration applied post-model.
Reliability diagnostics provided.
"""

import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np
import yaml
from datetime import datetime
import pickle
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.utils.logging import get_logger, setup_logging
from src.datasets.walk_forward import create_walk_forward_folds, WalkForwardFold
from src.models.cnn import build_cnn_model
import tensorflow as tf

logger = get_logger(__name__)


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "base.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def calibrate_predictions(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    method: str = 'isotonic'
) -> Tuple[object, np.ndarray]:
    """
    Calibrate probability predictions.
    
    Args:
        y_true: True binary labels
        y_pred_proba: Uncalibrated probability predictions
        method: Calibration method ('isotonic' or 'platt')
        
    Returns:
        Tuple of (calibrator, calibrated_probabilities)
    """
    logger.info(f"Calibrating predictions using {method} method")
    
    if method == 'isotonic':
        calibrator = IsotonicRegression(out_of_bounds='clip')
    elif method == 'platt':
        calibrator = LogisticRegression()
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    
    # Fit calibrator on validation predictions
    calibrator.fit(y_pred_proba.reshape(-1, 1), y_true)
    
    # Apply calibration
    y_calibrated = calibrator.predict(y_pred_proba.reshape(-1, 1))
    
    # Clip to [0, 1]
    y_calibrated = np.clip(y_calibrated, 0, 1)
    
    return calibrator, y_calibrated


def evaluate_calibration(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10
) -> Dict[str, float]:
    """
    Evaluate calibration quality using reliability curve.
    
    Args:
        y_true: True binary labels
        y_pred_proba: Probability predictions
        n_bins: Number of bins for calibration curve
        
    Returns:
        Dictionary with calibration metrics
    """
    # Compute calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
    )
    
    # Brier score (lower is better)
    brier_score = np.mean((y_pred_proba - y_true) ** 2)
    
    # Expected calibration error (ECE)
    # ECE = sum(|acc(b) - conf(b)| * |b| / N)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_pred_proba > bin_lower) & (y_pred_proba <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_pred_proba[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    metrics = {
        'brier_score': float(brier_score),
        'ece': float(ece),
        'calibration_curve': {
            'fraction_of_positives': fraction_of_positives.tolist(),
            'mean_predicted_value': mean_predicted_value.tolist(),
        }
    }
    
    logger.info(f"Calibration metrics - Brier: {brier_score:.4f}, ECE: {ece:.4f}")
    
    return metrics


def plot_reliability_curve(
    y_true: np.ndarray,
    y_pred_proba_uncalibrated: np.ndarray,
    y_pred_proba_calibrated: np.ndarray,
    output_path: Path,
    n_bins: int = 10
):
    """
    Plot reliability curve (calibration plot).
    
    Args:
        y_true: True binary labels
        y_pred_proba_uncalibrated: Uncalibrated probabilities
        y_pred_proba_calibrated: Calibrated probabilities
        output_path: Path to save plot
        n_bins: Number of bins
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot uncalibrated
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba_uncalibrated, n_bins=n_bins, strategy='uniform'
    )
    ax.plot(mean_predicted_value, fraction_of_positives, 's-', label='Uncalibrated')
    
    # Plot calibrated
    fraction_of_positives_cal, mean_predicted_value_cal = calibration_curve(
        y_true, y_pred_proba_calibrated, n_bins=n_bins, strategy='uniform'
    )
    ax.plot(mean_predicted_value_cal, fraction_of_positives_cal, 's-', label='Calibrated')
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title('Reliability Curve (Calibration Plot)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    logger.info(f"Saved reliability curve to {output_path}")


def calibrate_cnn_models(
    symbol: str,
    config: dict
) -> Dict[str, any]:
    """
    Calibrate CNN model predictions across all folds.
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        
    Returns:
        Dictionary with calibration results
    """
    logger.info(f"Calibrating CNN models for {symbol}")
    
    # Create output directory
    output_dir = Path(config['paths']['experiments']) / "calibration" / symbol
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
    
    # Load models
    model_dir = Path(config['paths']['experiments']) / "models" / symbol
    
    all_calibration_results = []
    
    for fold in folds:
        # Load model for this fold
        model_path = model_dir / f"cnn_fold_{fold.fold_id}_best.h5"
        if not model_path.exists():
            logger.warning(f"Model not found for fold {fold.fold_id}, skipping")
            continue
        
        model = tf.keras.models.load_model(str(model_path))
        
        # Get predictions on validation set (for calibration)
        val_pred_proba_uncal = model.predict(fold.val_sequences, verbose=0).flatten()
        
        # Get predictions on test set (for evaluation)
        test_pred_proba_uncal = model.predict(fold.test_sequences, verbose=0).flatten()
        
        # Calibrate using validation set only
        calibrator, val_pred_proba_cal = calibrate_predictions(
            fold.val_labels,
            val_pred_proba_uncal,
            method='isotonic'
        )
        
        # Apply calibration to test set
        test_pred_proba_cal = calibrator.predict(test_pred_proba_uncal.reshape(-1, 1))
        test_pred_proba_cal = np.clip(test_pred_proba_cal, 0, 1)
        
        # Evaluate calibration
        uncal_metrics = evaluate_calibration(fold.test_labels, test_pred_proba_uncal)
        cal_metrics = evaluate_calibration(fold.test_labels, test_pred_proba_cal)
        
        # Plot reliability curve
        plot_path = output_dir / f"reliability_curve_fold_{fold.fold_id}.png"
        plot_reliability_curve(
            fold.test_labels,
            test_pred_proba_uncal,
            test_pred_proba_cal,
            plot_path
        )
        
        # Save calibrator
        calibrator_path = output_dir / f"calibrator_fold_{fold.fold_id}.pkl"
        with open(calibrator_path, 'wb') as f:
            pickle.dump(calibrator, f)
        
        result = {
            'fold_id': fold.fold_id,
            'uncalibrated': uncal_metrics,
            'calibrated': cal_metrics,
            'improvement': {
                'brier_score': uncal_metrics['brier_score'] - cal_metrics['brier_score'],
                'ece': uncal_metrics['ece'] - cal_metrics['ece'],
            }
        }
        
        all_calibration_results.append(result)
        
        logger.info(
            f"Fold {fold.fold_id} - "
            f"Brier improvement: {result['improvement']['brier_score']:.4f}, "
            f"ECE improvement: {result['improvement']['ece']:.4f}"
        )
    
    # Aggregate results
    avg_uncal_brier = np.mean([r['uncalibrated']['brier_score'] for r in all_calibration_results])
    avg_cal_brier = np.mean([r['calibrated']['brier_score'] for r in all_calibration_results])
    avg_uncal_ece = np.mean([r['uncalibrated']['ece'] for r in all_calibration_results])
    avg_cal_ece = np.mean([r['calibrated']['ece'] for r in all_calibration_results])
    
    logger.info("=" * 80)
    logger.info("Calibration Summary")
    logger.info("=" * 80)
    logger.info(f"Uncalibrated - Avg Brier: {avg_uncal_brier:.4f}, Avg ECE: {avg_uncal_ece:.4f}")
    logger.info(f"Calibrated - Avg Brier: {avg_cal_brier:.4f}, Avg ECE: {avg_cal_ece:.4f}")
    logger.info(f"Improvement - Brier: {avg_uncal_brier - avg_cal_brier:.4f}, ECE: {avg_uncal_ece - avg_cal_ece:.4f}")
    logger.info("=" * 80)
    
    return {
        'symbol': symbol,
        'status': 'success',
        'n_folds': len(all_calibration_results),
        'avg_uncalibrated': {
            'brier_score': float(avg_uncal_brier),
            'ece': float(avg_uncal_ece),
        },
        'avg_calibrated': {
            'brier_score': float(avg_cal_brier),
            'ece': float(avg_cal_ece),
        },
        'fold_results': all_calibration_results,
        'output_dir': str(output_dir)
    }


def main():
    """Main entry point for probability calibration."""
    parser = argparse.ArgumentParser(description="Calibrate CNN model predictions")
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
    logger.info("Starting probability calibration")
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
    
    # Calibrate models for each symbol
    all_results = []
    for symbol in symbols:
        result = calibrate_cnn_models(symbol=symbol, config=config)
        all_results.append(result)
    
    # Summary
    logger.info("=" * 80)
    logger.info("Calibration Complete")
    logger.info("=" * 80)
    for result in all_results:
        if result['status'] == 'success':
            improvement = result['avg_uncalibrated']['brier_score'] - result['avg_calibrated']['brier_score']
            logger.info(
                f"{result['symbol']}: {result['n_folds']} folds, "
                f"Brier improvement: {improvement:.4f}"
            )
        else:
            logger.warning(f"{result['symbol']}: {result['status']} - {result.get('reason', 'unknown')}")


if __name__ == "__main__":
    main()
