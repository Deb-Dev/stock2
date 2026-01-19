"""
Job status and results API routes.
"""

from fastapi import APIRouter, HTTPException
from typing import List

from api.schemas.models import JobStatusResponse
from api.services.pipeline_service import PipelineService
from api.services.config_service import ConfigService

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

# Use shared instance with config service
config_service = ConfigService()
pipeline_service = PipelineService(config_service)


@router.get("/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get job status by ID."""
    job = pipeline_service.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return JobStatusResponse(**job)


@router.get("", response_model=List[JobStatusResponse])
async def list_jobs(limit: int = 50):
    """List recent jobs."""
    jobs = list(pipeline_service.jobs.values())
    jobs.sort(key=lambda x: x['created_at'], reverse=True)
    return [JobStatusResponse(**job) for job in jobs[:limit]]
