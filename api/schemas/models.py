"""
Pydantic models for API request/response validation.
"""

from typing import Optional, List, Dict, Any
from datetime import date, datetime
from pydantic import BaseModel, Field, validator


class DataIngestionRequest(BaseModel):
    """Request model for data ingestion."""
    symbol: str = Field(..., description="Stock symbol (e.g., IONQ)")
    start_date: str = Field(..., description="Start date (YYYY-MM-DD)")
    end_date: str = Field(..., description="End date (YYYY-MM-DD)")
    force_refresh: bool = Field(False, description="Overwrite existing data files")
    
    @validator('start_date', 'end_date')
    def validate_date_format(cls, v):
        try:
            date.fromisoformat(v)
            return v
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format")


class DataStatusResponse(BaseModel):
    """Response model for data collection status."""
    symbol: str
    start_date: str
    end_date: str
    expected_trading_days: int
    collected_dates: int
    missing_dates: int
    completion_pct: float
    total_bars: int
    collected_dates_list: List[str]
    missing_dates_list: List[str]
    date_bar_counts: Dict[str, int]


class PipelineRequest(BaseModel):
    """Request model for pipeline execution."""
    symbol: str
    force_rebuild: bool = False
    config_overrides: Optional[Dict[str, Any]] = None


class BacktestRequest(BaseModel):
    """Request model for backtesting."""
    symbol: str
    test_date: str
    initial_capital: float = 100000.0
    prob_threshold: Optional[float] = None
    auto_download: bool = Field(True, description="Automatically download missing test data")
    config_overrides: Optional[Dict[str, Any]] = None


class JobResponse(BaseModel):
    """Response model for job submission."""
    job_id: str
    status: str
    message: str
    endpoint: str


class JobStatusResponse(BaseModel):
    """Response model for job status."""
    job_id: str
    status: str  # pending, running, completed, failed
    progress: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConfigUpdateRequest(BaseModel):
    """Request model for configuration updates."""
    config: Dict[str, Any]
    validate_only: bool = False


class ConfigResponse(BaseModel):
    """Response model for configuration."""
    config: Dict[str, Any]
    config_schema: Optional[Dict[str, Any]] = Field(None, alias="schema")
    
    class Config:
        populate_by_name = True
