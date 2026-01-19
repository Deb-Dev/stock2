"""
Configuration management API routes.
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from api.schemas.models import ConfigUpdateRequest, ConfigResponse
from api.services.config_service import ConfigService

router = APIRouter(prefix="/api/config", tags=["config"])

config_service = ConfigService()


@router.get("", response_model=ConfigResponse)
async def get_config():
    """Get current configuration."""
    config = config_service.load_config()
    schema = config_service.get_config_schema()
    
    return ConfigResponse(config=config, config_schema=schema)


@router.put("", response_model=ConfigResponse)
async def update_config(request: ConfigUpdateRequest):
    """
    Update configuration.
    
    Validates and saves configuration updates.
    """
    try:
        if request.validate_only:
            # Just validate, don't save
            current_config = config_service.load_config()
            updated_config = config_service._deep_merge(current_config, request.config)
            config_service._validate_config(updated_config)
            return ConfigResponse(config=updated_config, config_schema=None)
        else:
            # Update and save
            updated_config = config_service.update_config(request.config, validate=True)
            schema = config_service.get_config_schema()
            return ConfigResponse(config=updated_config, config_schema=schema)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/schema")
async def get_config_schema():
    """Get configuration schema for validation."""
    schema = config_service.get_config_schema()
    return {"schema": schema}
