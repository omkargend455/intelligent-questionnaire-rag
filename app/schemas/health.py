"""Health check schemas."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema representing service operational status."""

    status: str = Field(default="ok", description="Current operational status of the service")
    environment: str = Field(..., description="Active runtime environment")
    version: str = Field(..., description="Application semantic version")
