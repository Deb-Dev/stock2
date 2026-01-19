"""
Pipeline execution API routes.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Dict, Any

from api.schemas.models import PipelineRequest, JobResponse
from api.services.pipeline_service import PipelineService
from api.services.config_service import ConfigService

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])

# Use shared instances (jobs will be shared via class variable)
config_service = ConfigService()
pipeline_service = PipelineService(config_service)


@router.post("/features", response_model=JobResponse)
async def build_features(request: PipelineRequest, background_tasks: BackgroundTasks):
    """Trigger feature engineering."""
    job_id = pipeline_service.create_job("features", request.dict())
    
    background_tasks.add_task(
        execute_build_features,
        job_id,
        request.symbol,
        request.force_rebuild
    )
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Feature engineering job created",
        endpoint=f"/api/jobs/{job_id}"
    )


@router.post("/labels", response_model=JobResponse)
async def generate_labels(request: PipelineRequest, background_tasks: BackgroundTasks):
    """Trigger label generation."""
    job_id = pipeline_service.create_job("labels", request.dict())
    
    background_tasks.add_task(
        execute_generate_labels,
        job_id,
        request.symbol,
        request.force_rebuild
    )
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Label generation job created",
        endpoint=f"/api/jobs/{job_id}"
    )


@router.post("/train/baselines", response_model=JobResponse)
async def train_baselines(request: PipelineRequest, background_tasks: BackgroundTasks):
    """Trigger baseline model training."""
    job_id = pipeline_service.create_job("train_baselines", request.dict())
    
    background_tasks.add_task(
        execute_train_baselines,
        job_id,
        request.symbol
    )
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Baseline training job created",
        endpoint=f"/api/jobs/{job_id}"
    )


@router.post("/train/cnn", response_model=JobResponse)
async def train_cnn(request: PipelineRequest, background_tasks: BackgroundTasks):
    """Trigger CNN model training."""
    job_id = pipeline_service.create_job("train_cnn", request.dict())
    
    background_tasks.add_task(
        execute_train_cnn,
        job_id,
        request.symbol
    )
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="CNN training job created",
        endpoint=f"/api/jobs/{job_id}"
    )


def execute_build_features(job_id: str, symbol: str, force_rebuild: bool):
    """Execute feature engineering."""
    try:
        pipeline_service.update_job(job_id, "running")
        result = pipeline_service.build_features(symbol, force_rebuild)
        pipeline_service.update_job(job_id, "completed", result=result)
    except Exception as e:
        pipeline_service.update_job(job_id, "failed", error=str(e))


def execute_generate_labels(job_id: str, symbol: str, force_rebuild: bool):
    """Execute label generation."""
    try:
        pipeline_service.update_job(job_id, "running")
        result = pipeline_service.generate_labels(symbol, force_rebuild)
        pipeline_service.update_job(job_id, "completed", result=result)
    except Exception as e:
        pipeline_service.update_job(job_id, "failed", error=str(e))


def execute_train_baselines(job_id: str, symbol: str):
    """Execute baseline training."""
    try:
        pipeline_service.update_job(job_id, "running")
        result = pipeline_service.train_baselines(symbol)
        pipeline_service.update_job(job_id, "completed", result=result)
    except Exception as e:
        pipeline_service.update_job(job_id, "failed", error=str(e))


def execute_train_cnn(job_id: str, symbol: str):
    """Execute CNN training."""
    try:
        pipeline_service.update_job(job_id, "running")
        result = pipeline_service.train_cnn(symbol)
        pipeline_service.update_job(job_id, "completed", result=result)
    except Exception as e:
        pipeline_service.update_job(job_id, "failed", error=str(e))
