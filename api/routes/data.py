"""
Data ingestion API routes.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Dict, Any

from api.schemas.models import DataIngestionRequest, DataStatusResponse, JobResponse
from api.services.pipeline_service import PipelineService
from api.services.config_service import ConfigService

router = APIRouter(prefix="/api/data", tags=["data"])

# Initialize services
config_service = ConfigService()
pipeline_service = PipelineService(config_service)


@router.post("/ingest", response_model=JobResponse)
async def ingest_data(request: DataIngestionRequest, background_tasks: BackgroundTasks):
    """
    Trigger data ingestion for a symbol and date range.
    
    Returns job ID for tracking progress.
    """
    job_id = pipeline_service.create_job("data_ingestion", request.dict())
    
    # Execute in background
    background_tasks.add_task(
        execute_data_ingestion,
        job_id,
        request.symbol,
        request.start_date,
        request.end_date,
        request.force_refresh
    )
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Data ingestion job created",
        endpoint=f"/api/jobs/{job_id}"
    )


@router.get("/status/{symbol}", response_model=DataStatusResponse)
async def get_data_status(symbol: str, start_date: str, end_date: str):
    """
    Get data collection status for a symbol.
    
    Shows what dates have been collected and what's missing.
    """
    try:
        status = pipeline_service.check_data_status(symbol, start_date, end_date)
        return DataStatusResponse(**status)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def execute_data_ingestion(
    job_id: str,
    symbol: str,
    start_date: str,
    end_date: str,
    force_refresh: bool
):
    """Execute data ingestion (background task)."""
    import traceback
    from src.utils.logging import get_logger, setup_logging
    from datetime import datetime
    
    # Setup logging for this background task
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id=run_id)
    logger = get_logger(__name__)
    
    try:
        logger.info(f"=" * 80)
        logger.info(f"Starting data ingestion job {job_id} for {symbol}")
        logger.info(f"Date range: {start_date} to {end_date}")
        logger.info(f"=" * 80)
        
        # Update job status
        pipeline_service.update_job(job_id, "running", progress=0.0)
        logger.info(f"Job {job_id} status updated to 'running'")
        
        # Fetch data (this may take a while due to rate limits)
        logger.info(f"Calling pipeline_service.ingest_data for {symbol}")
        result = pipeline_service.ingest_data(symbol, start_date, end_date, force_refresh)
        
        logger.info(f"Data ingestion job {job_id} completed successfully")
        logger.info(f"Result: {result}")
        
        # Update job status
        pipeline_service.update_job(job_id, "completed", result=result, progress=1.0)
        logger.info(f"Job {job_id} status updated to 'completed'")
        
    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        logger.error(f"Data ingestion job {job_id} failed: {error_msg}", exc_info=True)
        logger.error(f"Exception type: {type(e).__name__}")
        
        # Update job status with error
        try:
            pipeline_service.update_job(job_id, "failed", error=error_msg)
            logger.info(f"Job {job_id} status updated to 'failed'")
        except Exception as update_error:
            logger.error(f"Failed to update job status: {update_error}")
