# API and Web Application Guide

## Overview

The system now includes a FastAPI-based REST API and web frontend that demonstrates the configurability of all scripts. This shows how well-structured the codebase is for API integration.

## Architecture

```
┌─────────────────┐
│  Web Frontend   │  (HTML/CSS/JavaScript)
│  (index.html)   │
└────────┬────────┘
         │ HTTP/REST
         ▼
┌─────────────────┐
│  FastAPI App    │  (api/main.py)
│  REST API       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Service Layer  │  (api/services/)
│  - Pipeline     │
│  - Config       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Core Scripts   │  (src/)
│  - Ingestion    │
│  - Features     │
│  - Models       │
│  - Backtest     │
└─────────────────┘
```

## API Endpoints

### Configuration Management

**GET /api/config**
- Returns current configuration
- Response includes config and schema

**PUT /api/config**
- Updates configuration
- Validates before saving
- Supports `validate_only` mode

**GET /api/config/schema**
- Returns configuration schema for validation

### Data Management

**POST /api/data/ingest**
- Triggers data ingestion
- Parameters: `symbol`, `start_date`, `end_date`, `force_refresh`
- Returns job ID for tracking

**GET /api/data/status/{symbol}**
- Checks data collection status
- Shows collected dates, missing dates, completion percentage
- Parameters: `start_date`, `end_date` (query params)

### Pipeline Execution

**POST /api/pipeline/features**
- Builds features for a symbol
- Parameters: `symbol`, `force_rebuild`

**POST /api/pipeline/labels**
- Generates labels for a symbol
- Parameters: `symbol`, `force_rebuild`

**POST /api/pipeline/train/baselines**
- Trains baseline models
- Parameters: `symbol`

**POST /api/pipeline/train/cnn**
- Trains CNN model
- Parameters: `symbol`

### Backtesting

**POST /api/backtest/run**
- Runs backtest simulation
- Parameters: `symbol`, `test_date`, `initial_capital`, `prob_threshold`
- Returns job ID

### Job Management

**GET /api/jobs/{job_id}**
- Get job status and results
- Returns: status, progress, result, error

**GET /api/jobs**
- List recent jobs
- Query param: `limit` (default: 50)

## Web Interface Features

### Data Management Panel
- Symbol selector
- Date range picker
- Fetch data button
- **Check Status button** - Shows:
  - Collected dates count
  - Missing dates list
  - Completion percentage
  - Total bars collected
- Allows retry of missing dates

### Configuration Panel
- Live configuration editor
- Organized by sections (Data, Trading, Model, Portfolio)
- Validation feedback
- Save/Load functionality
- Compare configs

### Pipeline Execution
- One-click execution of each phase
- Real-time job status
- Results display

### Trading Simulation
- Date picker for test date
- Configurable parameters (capital, threshold)
- Real-time backtest execution
- Results with metrics and trade log

## Running the Application

### Start API Server

```bash
cd /Users/debchow/Documents/coco/stock2
python3 -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### Access Web Interface

- Web UI: http://localhost:8000
- API Docs: http://localhost:8000/docs
- API ReDoc: http://localhost:8000/redoc

## Configuration Demonstration

All scripts are fully configurable through the API/web interface:

1. **Data Parameters**: `lookback_minutes`, `prediction_horizon`, `target_pct`
2. **Trading Rules**: `slippage.entry/exit`, `stop_pct`, `portfolio.global_prob_floor`
3. **Model Parameters**: `batch_size`, `epochs`, `early_stopping_patience`
4. **Portfolio Settings**: `max_positions`, position sizing

Changes are immediately reflected in execution - no code changes needed.

## Data Collection Status Feature

The web app includes a **Data Collection Status** feature that:

1. Shows what dates have been collected
2. Lists missing dates
3. Displays completion percentage
4. Allows user to retry fetching missing dates
5. Provides clear feedback on data quality

This addresses the Polygon API rate limiting issue by:
- Showing exactly what's missing
- Allowing incremental data collection
- Providing retry capability
- Giving visibility into collection progress

## API-Ready Design

All scripts are designed for API use:

✅ **No hard-coding** - All values from config  
✅ **Modular functions** - Core logic separated from CLI  
✅ **Structured returns** - Functions return dicts, not just logs  
✅ **Error handling** - Proper exceptions with messages  
✅ **Logging** - Comprehensive but non-blocking  
✅ **Validation** - Config validation before execution  

## Example API Usage

### Check Data Status
```bash
curl http://localhost:8000/api/data/status/IONQ?start_date=2025-08-01&end_date=2025-08-31
```

### Update Configuration
```bash
curl -X PUT http://localhost:8000/api/config \
  -H "Content-Type: application/json" \
  -d '{"config": {"portfolio": {"global_prob_floor": 0.5}}}'
```

### Run Backtest
```bash
curl -X POST http://localhost:8000/api/backtest/run \
  -H "Content-Type: application/json" \
  -d '{"symbol": "IONQ", "test_date": "2025-09-03", "prob_threshold": 0.4}'
```

## Next Steps

1. Test API with IONQ data collection
2. Complete IONQ pipeline execution
3. Run September 3, 2025 trading simulation
4. Demonstrate configurability through web interface
