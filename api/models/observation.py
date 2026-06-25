"""
Epigraph API — Core Observation Models

Defines the IngestContract Pydantic model (the primary request body schema
for POST /v1/observation/log and POST /v1/observations/batch), the SourceType
enum, and all API response body models.

Design principles:
  - The IngestContract validates structural correctness only. Ontological
    correctness of behavior_label (does it resolve to a known OBO URI?),
    spatial plausibility of coordinates, and SHACL graph structure are all
    deferred to the Celery worker layer, which has the runtime context
    (ontology maps, SHACL shapes) to evaluate them.
  - timestamp is accepted as a raw ISO-8601 string and parsed to a
    timezone-aware datetime by the validator. Naive datetimes (no tzinfo)
    are assumed to be UTC and annotated accordingly. The enrichment layer
    always serializes to UTC before writing xsd:dateTime triples.
  - coordinates follow [latitude, longitude] order (WGS84 decimal degrees).
    This matches the EarthRanger GeoJSON convention and Ecoscope's
    GeoPandas expectations. Note this is the *opposite* of GeoJSON
    [longitude, latitude] order — the conversion to WKT POINT(lon lat)
    is handled in the RDF builder, not here.
  - confidence is validated as a float in [0.0, 1.0]. BORIS human curation
    records conventionally carry confidence=1.0 (ground truth).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from api.models.keypoint import KeypointData
from api.models.moseq import MoSeqData

# ---------------------------------------------------------------------------
# Compiled regex for loose ISO-8601 datetime validation.
# Pydantic's built-in datetime parser handles most cases, but we use this
# to provide a cleaner error message when the string is clearly malformed
# before delegating to datetime.fromisoformat().
# ---------------------------------------------------------------------------
_ISO8601_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}"           # YYYY-MM-DD
    r"[T ]\d{2}:\d{2}:\d{2}"        # THH:MM:SS (T or space separator)
    r"(\.\d+)?"                      # Optional fractional seconds
    r"(Z|[+-]\d{2}:?\d{2})?$"       # Optional timezone (Z, +HH:MM, -HH:MM)
)

# Maximum number of observations accepted per batch request.
BATCH_MAX_SIZE: int = 1_000


class SourceType(str, Enum):
    """
    Source type of an observation payload.

    Determines which ECO evidence code is assigned during semantic enrichment:
      AI_INFERENCE        → ECO:0008025 (computer vision) or ECO:0000204
                            (ML curation warning, if keypoints fail threshold)
      BORIS_HUMAN_CURATION → ECO:0000218 (manual assertion evidence)
    """

    AI_INFERENCE = "AI_INFERENCE"
    BORIS_HUMAN_CURATION = "BORIS_HUMAN_CURATION"


# ---------------------------------------------------------------------------
# Core request body
# ---------------------------------------------------------------------------

class IngestContract(BaseModel):
    """
    Complete request body for a single behavioral observation submission.

    Required fields define the minimum viable observation: a sensor, a
    timestamp, a taxon, a location, a model identifier, a confidence score,
    and a source type. All other fields are optional and enrich the record
    with pose, syllable, and behavioral classification data.

    Attributes:
        sensor_id:            Unique identifier for the camera trap or field
                              sensor (e.g., "cam_corridor_04"). Becomes the
                              URI fragment for the sosa:Sensor node.
        timestamp:            ISO-8601 UTC datetime string. Parsed and
                              normalized to UTC during validation.
        taxon:                Darwin Core scientific name (e.g., "Sus scrofa").
                              Used verbatim as dwc:scientificName.
        coordinates:          [latitude, longitude] in decimal degrees (WGS84).
        behavior_label:       Free-text behavioral label resolved to an OBO
                              Foundry URI by the fuzzy mapping engine.
                              Optional — observations without a label record
                              presence/location only.
        confidence:           Model detection confidence (0.0–1.0). Set to
                              1.0 for BORIS_HUMAN_CURATION records.
        model_name:           Model identifier including version string. Used
                              for PROV-O provenance linkage.
        source_type:          SourceType enum value controlling ECO code
                              assignment.
        keypoints:            Optional list of DeepLabCut keypoint objects.
                              Triggers active learning evaluation if any
                              likelihood falls below threshold.
        moseq_syllable_id:    Optional Keypoint-MoSeq hidden state index.
        moseq_duration_frames: Optional frame count for the MoSeq syllable.
    """

    # ------------------------------------------------------------------
    # Base metadata — required
    # ------------------------------------------------------------------

    sensor_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description=(
            "Unique identifier for the camera trap or field sensor. "
            "Used as the URI fragment for the sosa:Sensor node in the RDF graph."
        ),
        examples=["cam_corridor_04", "sa_fari_cam_trap_04", "cam_perimeter_07"],
    )

    timestamp: str = Field(
        ...,
        description=(
            "ISO-8601 UTC datetime string representing when the observation "
            "was recorded (e.g., '2026-06-13T14:15:00Z'). "
            "Naive datetimes (no timezone) are assumed to be UTC."
        ),
        examples=["2026-06-13T14:15:00Z", "2026-06-13T12:04:23+00:00"],
    )

    taxon: str = Field(
        default="Sus scrofa",
        min_length=1,
        max_length=256,
        description=(
            "Darwin Core scientific name for the observed species. "
            "Used verbatim as dwc:scientificName in the RDF graph."
        ),
        examples=["Sus scrofa", "Canis lupus", "Panthera leo"],
    )

    coordinates: tuple[float, float] = Field(
        ...,
        description=(
            "[latitude, longitude] in decimal degrees (WGS84). "
            "Latitude must be in [-90, 90], longitude in [-180, 180]. "
            "Note: Epigraph uses [lat, lon] order, not GeoJSON [lon, lat]. "
            "The RDF builder converts to POINT(lon lat) WKT automatically."
        ),
        examples=[[-2.1543, 34.6821], [45.1234, -121.5678]],
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Overall model detection confidence score (0.0–1.0). "
            "Set to 1.0 for BORIS_HUMAN_CURATION (ground truth) records."
        ),
        examples=[0.942, 1.0, 0.88],
    )

    model_name: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description=(
            "Model identifier string including version where applicable. "
            "Used for PROV-O provenance linkage in the RDF graph. "
            "For BORIS records, use 'human_boris_ethogram_export' or similar."
        ),
        examples=[
            "yolov11x_sus_scrofa_v2",
            "megadetector_v5",
            "human_boris_ethogram_export",
            "superanimal_quadruped_v2",
        ],
    )

    source_type: SourceType = Field(
        ...,
        description=(
            "Source type of this observation. Controls ECO evidence code "
            "assignment in the semantic enrichment layer. "
            "Use 'AI_INFERENCE' for computer vision model outputs. "
            "Use 'BORIS_HUMAN_CURATION' for manual ethogram annotations."
        ),
        examples=["AI_INFERENCE", "BORIS_HUMAN_CURATION"],
    )

    # ------------------------------------------------------------------
    # Optional behavioral classification
    # ------------------------------------------------------------------

    behavior_label: str | None = Field(
        default=None,
        max_length=512,
        description=(
            "Free-text behavioral label (e.g., 'rooting', 'head raised alert', "
            "'locomotion'). Resolved to an OBO Foundry URI by the fuzzy "
            "mapping engine in the Celery worker. Labels that do not match "
            "any controlled vocabulary entry with score >= 80 are mapped to "
            "MCAB:0000000 (unclassified behavior). "
            "If omitted, the observation records presence/location only."
        ),
        examples=["rooting", "head raised alert", "foraging", "locomotion", "resting"],
    )

    # ------------------------------------------------------------------
    # Optional DeepLabCut keypoint array
    # ------------------------------------------------------------------

    keypoints: list[KeypointData] | None = Field(
        default=None,
        description=(
            "Anatomical landmark detections from DeepLabCut or SuperAnimal. "
            "If any keypoint likelihood is below KEYPOINT_CONFIDENCE_THRESHOLD "
            "(default 0.85), the observation is flagged for active learning "
            "review and tagged with ECO:0000204."
        ),
    )

    # ------------------------------------------------------------------
    # Optional Keypoint-MoSeq syllable data
    # Stored as flat fields rather than a nested MoSeqData object so the
    # API consumer doesn't need to nest an additional object for the common
    # case where only one or neither field is present.
    # The MoSeqData model is used internally for validation when both fields
    # are provided together.
    # ------------------------------------------------------------------

    moseq_syllable_id: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Keypoint-MoSeq hidden state index for this frame. "
            "Non-negative integer. State meanings are model-version-specific; "
            "see ontology/mappings/ for confirmed syllable-to-behavior mappings."
        ),
        examples=[12, 42],
    )

    moseq_duration_frames: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Number of consecutive frames assigned to this MoSeq syllable "
            "state, beginning at the current frame."
        ),
        examples=[18, 6],
    )

    # ------------------------------------------------------------------
    # Field-level validators
    # ------------------------------------------------------------------

    @field_validator("timestamp")
    @classmethod
    def parse_and_normalize_timestamp(cls, v: str) -> str:
        """
        Validates and normalizes the timestamp string.

        Accepts any ISO-8601 formatted datetime string. Naive datetimes
        (without timezone information) are assumed to be UTC. Returns the
        string representation of a timezone-aware UTC datetime, which the
        RDF builder will serialize as xsd:dateTime.

        Raises:
            ValueError: If the string cannot be parsed as an ISO-8601 datetime.
        """
        stripped = v.strip()

        if not _ISO8601_RE.match(stripped):
            raise ValueError(
                f"'{v}' does not appear to be a valid ISO-8601 datetime string. "
                "Expected format: 'YYYY-MM-DDTHH:MM:SSZ' or "
                "'YYYY-MM-DDTHH:MM:SS+HH:MM'."
            )

        # Normalize 'Z' suffix to '+00:00' for fromisoformat compatibility
        # (Python < 3.11 does not accept 'Z' in fromisoformat).
        normalized = stripped.replace("Z", "+00:00")

        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Could not parse '{v}' as an ISO-8601 datetime: {exc}"
            ) from exc

        # If the datetime is naive (no tzinfo), assume UTC.
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            # Convert any timezone-aware datetime to UTC.
            dt = dt.astimezone(timezone.utc)

        return dt.isoformat()

    @field_validator("coordinates")
    @classmethod
    def validate_wgs84_coordinates(
        cls, v: tuple[float, float]
    ) -> tuple[float, float]:
        """
        Validates that coordinates are within WGS84 bounds.

        Latitude must be in [-90, 90].
        Longitude must be in [-180, 180].

        Note: coordinates are [lat, lon], not GeoJSON [lon, lat].
        The WKT conversion (POINT(lon lat)) is handled in the RDF builder.
        """
        lat, lon = v
        if not (-90.0 <= lat <= 90.0):
            raise ValueError(
                f"Latitude {lat} is out of WGS84 range [-90, 90]. "
                "Remember: coordinates are [latitude, longitude] order."
            )
        if not (-180.0 <= lon <= 180.0):
            raise ValueError(
                f"Longitude {lon} is out of WGS84 range [-180, 180]. "
                "Remember: coordinates are [latitude, longitude] order."
            )
        return v

    @field_validator("taxon")
    @classmethod
    def taxon_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("taxon must not be blank or whitespace only.")
        return stripped

    @field_validator("sensor_id")
    @classmethod
    def sensor_id_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("sensor_id must not be blank or whitespace only.")
        return stripped

    # ------------------------------------------------------------------
    # Model-level validators
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def validate_moseq_field_pairing(self) -> "IngestContract":
        """
        Validates that moseq_syllable_id and moseq_duration_frames are
        submitted together, not independently.

        An observation with only one of the two MoSeq fields is likely a
        parser error. Both fields are required to construct a meaningful
        MoSeq RDF triple (state + duration).
        """
        has_id = self.moseq_syllable_id is not None
        has_duration = self.moseq_duration_frames is not None

        if has_id and not has_duration:
            raise ValueError(
                "moseq_syllable_id is present but moseq_duration_frames is missing. "
                "Both fields are required when submitting Keypoint-MoSeq data. "
                "If duration is genuinely unknown, omit both fields."
            )
        if has_duration and not has_id:
            raise ValueError(
                "moseq_duration_frames is present but moseq_syllable_id is missing. "
                "Both fields are required when submitting Keypoint-MoSeq data."
            )
        return self

    @model_validator(mode="after")
    def boris_records_should_not_have_keypoints(self) -> "IngestContract":
        """
        Soft validation: BORIS manual curation records should not carry
        DeepLabCut keypoint data. BORIS produces behavioral event annotations,
        not pose estimates. Mixing source types in a single record is likely
        a parser configuration error.

        This is a warning-level check encoded as a ValueError so it surfaces
        as a 422 during development, making integration errors visible early.
        In a future release this may be relaxed to a logged warning to support
        hybrid annotation workflows.
        """
        if (
            self.source_type == SourceType.BORIS_HUMAN_CURATION
            and self.keypoints is not None
            and len(self.keypoints) > 0
        ):
            raise ValueError(
                "source_type is 'BORIS_HUMAN_CURATION' but keypoints are present. "
                "BORIS ethogram exports do not produce keypoint data. "
                "If this observation combines human behavioral annotation with "
                "pose estimation data, submit as 'AI_INFERENCE' with "
                "confidence=1.0 and annotate the human verification status "
                "separately, or contact the Epigraph team about hybrid workflow "
                "support."
            )
        return self

    def to_task_dict(self) -> dict[str, Any]:
        """
        Serializes the validated payload to a plain Python dictionary
        suitable for Celery task dispatch via .delay().

        Uses model_dump() with mode="json" to ensure all values are JSON-
        serializable primitives (no datetime objects, no Enum instances).
        The SourceType enum is serialized to its string value.
        """
        return self.model_dump(mode="json")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "AI inference with pose data",
                    "value": {
                        "sensor_id": "cam_corridor_04",
                        "timestamp": "2026-06-13T14:15:00Z",
                        "taxon": "Sus scrofa",
                        "coordinates": [-2.1543, 34.6821],
                        "behavior_label": "rooting",
                        "confidence": 0.942,
                        "model_name": "yolov11x_sus_scrofa_v2",
                        "source_type": "AI_INFERENCE",
                        "keypoints": [
                            {"name": "snout", "coords": [312.4, 508.1], "likelihood": 0.97},
                            {"name": "tail_base", "coords": [198.2, 442.6], "likelihood": 0.91},
                            {"name": "left_ear", "coords": [285.0, 390.5], "likelihood": 0.78},
                        ],
                        "moseq_syllable_id": 12,
                        "moseq_duration_frames": 18,
                    },
                },
                {
                    "summary": "BORIS human curation",
                    "value": {
                        "sensor_id": "sa_fari_cam_trap_04",
                        "timestamp": "2026-06-13T12:04:23Z",
                        "taxon": "Sus scrofa",
                        "coordinates": [-2.1543, 34.6821],
                        "behavior_label": "foraging",
                        "confidence": 1.0,
                        "model_name": "human_boris_ethogram_export",
                        "source_type": "BORIS_HUMAN_CURATION",
                    },
                },
                {
                    "summary": "Minimal presence-only observation",
                    "value": {
                        "sensor_id": "cam_perimeter_07",
                        "timestamp": "2026-06-13T09:32:00Z",
                        "taxon": "Sus scrofa",
                        "coordinates": [-2.2010, 34.7105],
                        "confidence": 0.88,
                        "model_name": "megadetector_v5",
                        "source_type": "AI_INFERENCE",
                    },
                },
            ]
        }
    }


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class ObservationResponse(BaseModel):
    """
    Response body for POST /v1/observation/log (202 Accepted).

    Attributes:
        message:  Human-readable confirmation string.
        task_id:  Celery task UUID. Can be used to query task status if the
                  Celery result backend (Flower) is enabled.
    """

    message: str = Field(
        default="Observation telemetry accepted into queuing matrix pipeline.",
        description="Human-readable confirmation message.",
    )
    task_id: str = Field(
        ...,
        description="Celery task UUID for this observation.",
        examples=["3f8a2c19-7b44-4e01-9f12-abc123def456"],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "message": "Observation telemetry accepted into queuing matrix pipeline.",
                    "task_id": "3f8a2c19-7b44-4e01-9f12-abc123def456",
                }
            ]
        }
    }


class BatchError(BaseModel):
    """
    A single validation failure record within a BatchResponse.

    Attributes:
        index:  Zero-based position of the failing observation in the
                submitted batch array.
        detail: Pydantic validation error detail list. Mirrors the structure
                of FastAPI's built-in 422 response body.
    """

    index: int = Field(..., description="Zero-based index of the failing observation.")
    detail: list[dict[str, Any]] = Field(
        ..., description="Pydantic validation error details."
    )


class BatchResponse(BaseModel):
    """
    Response body for POST /v1/observations/batch (202 Accepted).

    Attributes:
        accepted:  Number of observations successfully enqueued.
        rejected:  Number of observations that failed validation.
        task_ids:  Celery task UUIDs for the accepted observations, in
                   submission order. Rejected observations have no task ID.
        errors:    Validation error details for each rejected observation,
                   indexed by position in the original batch array.
    """

    accepted: int = Field(..., description="Number of observations accepted and enqueued.")
    rejected: int = Field(..., description="Number of observations that failed validation.")
    task_ids: list[str] = Field(
        ..., description="Celery task UUIDs for accepted observations."
    )
    errors: list[BatchError] = Field(
        default_factory=list,
        description="Validation errors for rejected observations.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "accepted": 998,
                    "rejected": 2,
                    "task_ids": ["abc123", "def456"],
                    "errors": [
                        {
                            "index": 4,
                            "detail": [
                                {
                                    "type": "missing",
                                    "loc": ["sensor_id"],
                                    "msg": "Field required",
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """
    Response body for GET /health.

    Attributes:
        status:   Always "ok" when the service is running and can respond.
        service:  Service identifier string.
        version:  Application version string from api.__version__.
    """

    status: str = Field(default="ok")
    service: str = Field(default="Epigraph-api")
    version: str = Field(default="1.0.0")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"status": "ok", "service": "Epigraph-api", "version": "1.0.0"}
            ]
        }
    }
