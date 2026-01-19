# Intraday Volatility Pattern Prediction System

A research-grade system for predicting the probability that a high-volatility stock will touch +3% within the next 60 minutes, based on the previous 60 minutes of 1-minute bar data.

## Overview

This is a **research and backtesting system**, not a live trading bot. It focuses exclusively on high-volatility equities (e.g., QBTS, IONQ, ACHR) and operates only during market hours (09:30-16:00 ET) with no overnight positions.

## Key Features

- **Strict engineering principles**: No hard-coding, comprehensive logging, walk-forward validation
- **Modular architecture**: Each component is independently testable and replaceable
- **Observability**: All operations are logged with config snapshots and progress tracking
- **Reproducibility**: Versioned features, models, and configurations

## Project Structure

```
stock2/
├── config/              # YAML configuration files
├── data/               # Raw data, features, labels
├── src/                # Source code modules
│   ├── ingestion/      # Data fetching from Polygon.io
│   ├── features/       # Feature engineering
│   ├── labels/         # Label generation
│   ├── datasets/       # Walk-forward dataset builder
│   ├── models/         # Baseline and CNN models
│   ├── backtest/       # Backtesting engine
│   ├── portfolio/      # Portfolio management
│   └── utils/          # Logging, time utilities
├── experiments/        # Experiment logs and outputs
├── tests/              # Unit tests
└── README.md
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up Polygon.io API key:
   - Option 1: Set environment variable `POLYGON_API_KEY`
   - Option 2: Add to `config/base.yaml`:
     ```yaml
     polygon:
       api_key: "your_api_key_here"
     ```

## Usage

### Phase 1: Data Ingestion

Fetch minute-level OHLCV data from Polygon.io:

```bash
# Fetch for a specific symbol and date range
python -m src.ingestion.fetch_intraday \
    --symbol QBTS \
    --start-date 2024-01-01 \
    --end-date 2024-12-31

# Fetch for all symbols in config/symbols.yaml
python -m src.ingestion.fetch_intraday \
    --start-date 2024-01-01 \
    --end-date 2024-12-31
```

The script is idempotent - it will skip dates that already have data files unless `--force-refresh` is used.

Data is stored as Parquet files in `data/raw/` with format: `{SYMBOL}_{YYYY-MM-DD}.parquet`

## Development Phases

The system is built in 9 sequential phases:

1. **Data Ingestion** ✅ (Current)
2. Feature Engineering
3. Label Generation
4. Walk-Forward Dataset Builder
5. Baseline Models (Gatekeeper)
6. CNN Model
7. Probability Calibration
8. Backtesting Engine
9. Portfolio Layer

Each phase must be completed and validated before proceeding to the next.

## Testing

Run unit tests:

```bash
pytest tests/
```

## Configuration

All runtime behavior is controlled by YAML config files:

- `config/base.yaml`: Core parameters (lookback, horizons, thresholds, slippage)
- `config/symbols.yaml`: Symbol universe
- `config/logging.yaml`: Logging configuration

**Never hard-code values in source code.**

## Engineering Principles

1. **No silent execution**: Every script logs config, progress, and counts
2. **No hard-coding**: All values come from config files
3. **No data leakage**: Strictly causal operations, walk-forward validation only
4. **No monolithic scripts**: Modular, testable, replaceable components
5. **No premature optimization**: Clarity over performance

## Logging

All operations are logged to:
- Console (INFO level and above)
- `experiments/logs/{run_id}.log` (DEBUG level and above)

Each run gets a unique run_id based on timestamp.

## License

[Add license information]
