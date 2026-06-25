"""
Epigraph API — Pydantic data models.

Exports the core request and response contracts used by the ingestion gateway.
All models are defined with strict typing and field-level validation to ensure
that malformed payloads are rejected at the API boundary before any enrichment
work is performed by the Celery worker layer.

Public exports:
    IngestContract      — full single-observation request body
    KeypointData        — DeepLabCut landmark sub-model
    MoSeqData           — Keypoint-MoSeq syllable sub-model
    SourceType          — source type enum (AI_INFERENCE / BORIS_HUMAN_CURATION)
    ObservationResponse — 202 response body
    BatchResponse       — 202 response body for batch endpoint
    BatchError          — per-item error record within a BatchResponse
    HealthResponse      — /health endpoint response body
"""

from api.models.keypoint import KeypointData
from api.models.moseq import MoSeqData
from api.models.observation import (
    BatchError,
    BatchResponse,
    HealthResponse,
    IngestContract,
    ObservationResponse,
    SourceType,
)

__all__ = [
    "IngestContract",
    "KeypointData",
    "MoSeqData",
    "SourceType",
    "ObservationResponse",
    "BatchResponse",
    "BatchError",
    "HealthResponse",
]
