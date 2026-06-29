"""Pydantic request/response schemas for the upscaler HTTP API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    # `model_*` fields trip Pydantic v2's protected namespace; allow them
    # explicitly since the wire name is part of our public API.
    model_config = {"protected_namespaces": ()}

    status: str = "ok"
    model_loaded: bool
    active_providers: list[str]
    available_providers: list[str]
    tile_size: int
    scale: Optional[int]


class UpscaleSummary(BaseModel):
    width_in: int
    height_in: int
    width_out: int
    height_out: int
    scale: int = Field(..., description="Upscale factor applied")
    format: str = Field(..., description="Format of the returned image bytes")
    elapsed_ms: float
