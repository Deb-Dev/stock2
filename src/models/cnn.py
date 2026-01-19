"""
Shallow 1D CNN model for temporal pattern learning.

Input shape: (batch, 14 channels, 60 minutes)
Shallow, regularized design to avoid overfitting
Output: Probability of +3% touch
"""

import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np
import yaml
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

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


def build_cnn_model(
    input_shape: Tuple[int, int, int] = (14, 60),
    dropout_rate: float = 0.3
) -> keras.Model:
    """
    Build shallow 1D CNN model.
    
    Args:
        input_shape: (n_channels, n_timesteps)
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled Keras model
    """
    logger.info(f"Building CNN model with input shape {input_shape}")
    
    # Input layer
    inputs = layers.Input(shape=input_shape)
    
    # Reshape for 1D convolution: (batch, channels, timesteps) -> (batch, timesteps, channels)
    # This allows us to convolve over time dimension
    x = layers.Permute((2, 1))(inputs)  # Swap channels and timesteps
    # Now shape is (batch, timesteps, channels)
    
    # First 1D convolution block
    x = layers.Conv1D(
        filters=32,
        kernel_size=5,
        activation='relu',
        padding='same'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Second 1D convolution block
    x = layers.Conv1D(
        filters=64,
        kernel_size=5,
        activation='relu',
        padding='same'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Global average pooling over time dimension
    x = layers.GlobalAveragePooling1D()(x)
    
    # Dense layers
    x = layers.Dense(64, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Output layer (binary classification)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'AUC']
    )
    
    logger.info(f"Model built. Total parameters: {model.count_params():,}")
    
    return model


def train_cnn_fold(
    fold: WalkForwardFold,
    config: dict,
    model_dir: Path,
    fold_id: int
) -> Tuple[keras.Model, Dict[str, float]]:
    """
    Train CNN model on a single walk-forward fold.
    
    Args:
        fold: WalkForwardFold object
        config: Configuration dictionary
        model_dir: Directory to save model weights
        fold_id: Fold identifier
        
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    logger.info(f"Training CNN for fold {fold_id}")
    
    # Build model
    model = build_cnn_model(
        input_shape=(fold.train_sequences.shape[1], fold.train_sequences.shape[2]),
        dropout_rate=0.3
    )
    
    # Prepare data
    X_train = fold.train_sequences
    y_train = fold.train_labels.astype(np.float32)
    X_val = fold.val_sequences
    y_val = fold.val_labels.astype(np.float32)
    
    # Check class balance
    positive_rate = y_train.mean()
    logger.info(f"Training set positive rate: {positive_rate:.2%}")
    
    # Class weights for imbalanced data
    class_weight = {
        0: 1.0,
        1: len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if (y_train == 1).sum() > 0 else 1.0
    }
    
    # Callbacks
    model_checkpoint = callbacks.ModelCheckpoint(
        filepath=str(model_dir / f"cnn_fold_{fold_id}_best.h5"),
        monitor='val_auc',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = callbacks.EarlyStopping(
        monitor='val_auc',
        patience=config.get('model', {}).get('early_stopping_patience', 5),
        mode='max',
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train
    history = model.fit(
        X_train,
        y_train,
        batch_size=config.get('model', {}).get('batch_size', 32),
        epochs=config.get('model', {}).get('epochs', 50),
        validation_data=(X_val, y_val),
        class_weight=class_weight,
        callbacks=[model_checkpoint, early_stopping, reduce_lr],
        verbose=1
    )
    
    # Load best model
    best_model = keras.models.load_model(str(model_dir / f"cnn_fold_{fold_id}_best.h5"))
    
    # Evaluate on validation set
    val_pred_proba = best_model.predict(X_val, verbose=0).flatten()
    val_pred = (val_pred_proba >= 0.5).astype(int)
    
    from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
    
    # Check if both classes exist in validation set
    unique_classes = np.unique(y_val)
    if len(unique_classes) < 2:
        logger.warning(
            f"Fold {fold_id}: Only one class present in validation set: {unique_classes}. "
            f"Cannot compute AUC. Setting to NaN."
        )
        val_auc = np.nan
    else:
        val_auc = roc_auc_score(y_val, val_pred_proba)
    
    metrics = {
        'val_auc': val_auc,
        'val_precision': precision_score(y_val, val_pred, zero_division=0),
        'val_recall': recall_score(y_val, val_pred, zero_division=0),
        'val_f1': f1_score(y_val, val_pred, zero_division=0),
        'val_accuracy': (val_pred == y_val).mean(),
        'best_epoch': len(history.history['loss']),
    }
    
    auc_str = f"{metrics['val_auc']:.4f}" if not np.isnan(metrics['val_auc']) else "NaN"
    logger.info(
        f"Fold {fold_id} - "
        f"Val AUC: {auc_str}, "
        f"Val F1: {metrics['val_f1']:.4f}, "
        f"Best epoch: {metrics['best_epoch']}"
    )
    
    # Check for overfitting
    train_loss = history.history['loss'][-1]
    val_loss = history.history['val_loss'][-1]
    if val_loss > train_loss * 1.2:
        logger.warning(f"Potential overfitting detected: val_loss ({val_loss:.4f}) > train_loss ({train_loss:.4f}) * 1.2")
    
    return best_model, metrics


def train_cnn_models(
    symbol: str,
    config: dict
) -> Dict[str, any]:
    """
    Train CNN models across all walk-forward folds.
    
    Args:
        symbol: Stock symbol
        config: Configuration dictionary
        
    Returns:
        Dictionary with training results
    """
    logger.info(f"Training CNN models for {symbol}")
    
    # Create model directory
    model_dir = Path(config['paths']['experiments']) / "models" / symbol
    model_dir.mkdir(parents=True, exist_ok=True)
    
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
    
    logger.info(f"Training {len(folds)} folds")
    
    # Train each fold
    all_metrics = []
    for fold in folds:
        model, metrics = train_cnn_fold(
            fold=fold,
            config=config,
            model_dir=model_dir,
            fold_id=fold.fold_id
        )
        all_metrics.append(metrics)
    
    # Aggregate results - handle NaN AUCs
    def safe_mean(values):
        """Compute mean, ignoring NaN values."""
        values = [v for v in values if not np.isnan(v)]
        return np.mean(values) if len(values) > 0 else np.nan
    
    avg_metrics = {
        'val_auc': safe_mean([m['val_auc'] for m in all_metrics]),
        'val_precision': np.mean([m['val_precision'] for m in all_metrics]),
        'val_recall': np.mean([m['val_recall'] for m in all_metrics]),
        'val_f1': np.mean([m['val_f1'] for m in all_metrics]),
        'val_accuracy': np.mean([m['val_accuracy'] for m in all_metrics]),
    }
    
    logger.info("=" * 80)
    logger.info("CNN Training Summary")
    logger.info("=" * 80)
    logger.info(f"Average metrics across {len(folds)} folds:")
    val_auc_str = f"{avg_metrics['val_auc']:.4f}" if not np.isnan(avg_metrics['val_auc']) else "NaN"
    logger.info(f"  Val AUC: {val_auc_str}")
    logger.info(f"  Val Precision: {avg_metrics['val_precision']:.4f}")
    logger.info(f"  Val Recall: {avg_metrics['val_recall']:.4f}")
    logger.info(f"  Val F1: {avg_metrics['val_f1']:.4f}")
    logger.info(f"  Val Accuracy: {avg_metrics['val_accuracy']:.4f}")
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
        'avg_metrics': nan_to_none(avg_metrics),
        'fold_metrics': nan_to_none(all_metrics),
        'model_dir': str(model_dir)
    }


def main():
    """Main entry point for CNN training."""
    parser = argparse.ArgumentParser(description="Train CNN models")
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
    logger.info("Starting CNN model training")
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
    
    # Train CNN for each symbol
    all_results = []
    for symbol in symbols:
        try:
            result = train_cnn_models(symbol=symbol, config=config)
            all_results.append(result)
        except Exception as e:
            logger.error(f"Failed to train CNN for {symbol}: {e}")
            logger.exception(e)
            all_results.append({
                'symbol': symbol,
                'status': 'failed',
                'reason': str(e)
            })
    
    # Summary
    logger.info("=" * 80)
    logger.info("CNN Training Complete")
    logger.info("=" * 80)
    for result in all_results:
        if result['status'] == 'success':
            val_auc = result['avg_metrics'].get('val_auc', np.nan)
            val_auc_str = f"{val_auc:.4f}" if val_auc is not None and not np.isnan(val_auc) else "NaN"
            logger.info(
                f"{result['symbol']}: {result['n_folds']} folds, "
                f"Avg Val AUC: {val_auc_str}"
            )
        else:
            logger.warning(f"{result['symbol']}: {result['status']} - {result.get('reason', 'unknown')}")


if __name__ == "__main__":
    main()
