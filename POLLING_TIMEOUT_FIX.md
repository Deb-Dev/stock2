# Polling Timeout Fix

## Issue
Data ingestion jobs were timing out after 2 minutes (60 attempts × 2 seconds) because:
1. Polygon API rate limits cause delays and retries
2. Fetching multiple dates can take 5-10+ minutes
3. No progress feedback during long-running jobs

## Fixes Applied

### 1. Increased Timeout for Data Ingestion
- General jobs: 60 attempts (2 minutes)
- Data ingestion jobs: **600 attempts (20 minutes)**
- Allows sufficient time for rate-limited API calls

### 2. Enhanced Progress Display
- Shows elapsed time
- Shows estimated remaining time
- Shows polling attempt count
- Displays current job status

### 3. Better Error Messages
- Shows elapsed time on timeout
- Provides direct link to check job status manually
- More informative error messages

### 4. Improved Status Updates
- Logs job start/completion
- Updates job status with progress
- Better exception handling in background tasks

## Usage

The web interface now:
1. Shows "This may take several minutes..." message
2. Displays real-time progress during polling
3. Automatically handles longer timeouts for data ingestion
4. Provides manual check links if timeout occurs

## Testing

To test:
1. Start API server: `python3 -m uvicorn api.main:app --host 0.0.0.0 --port 8000`
2. Open web interface: http://localhost:8000
3. Go to Data Management tab
4. Click "Fetch Data"
5. Watch progress updates (should not timeout for reasonable date ranges)

## Manual Job Check

If timeout occurs, you can manually check job status:
- API: `GET /api/jobs/{job_id}`
- Web: Click the provided link in the error message
