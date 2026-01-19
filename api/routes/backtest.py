"""
Backtesting API routes.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Dict, Any

from api.schemas.models import BacktestRequest, JobResponse
from api.services.pipeline_service import PipelineService
from api.services.config_service import ConfigService

router = APIRouter(prefix="/api/backtest", tags=["backtest"])

# Use shared instances (jobs will be shared via class variable)
config_service = ConfigService()
pipeline_service = PipelineService(config_service)


@router.post("/run", response_model=JobResponse)
async def run_backtest(request: BacktestRequest, background_tasks: BackgroundTasks):
    """Trigger backtest execution."""
    job_id = pipeline_service.create_job("backtest", request.dict())
    
    background_tasks.add_task(
        execute_backtest,
        job_id,
        request.symbol,
        request.test_date,
        request.initial_capital,
        request.prob_threshold,
        request.auto_download
    )
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Backtest job created",
        endpoint=f"/api/jobs/{job_id}"
    )


def execute_backtest(
    job_id: str,
    symbol: str,
    test_date: str,
    initial_capital: float,
    prob_threshold: float = None,
    auto_download: bool = True
):
    """Execute backtest."""
    try:
        pipeline_service.update_job(job_id, "running")
        result = pipeline_service.run_backtest(
            symbol, test_date, initial_capital, prob_threshold, auto_download
        )
        pipeline_service.update_job(job_id, "completed", result=result)
    except Exception as e:
        pipeline_service.update_job(job_id, "failed", error=str(e))
