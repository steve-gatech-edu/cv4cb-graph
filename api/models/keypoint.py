"""
Epigraph API — DeepLabCut Keypoint Data Model

Represents a single anatomical landmark detection from a DeepLabCut or
SuperAnimal pose estimation run. Each keypoint carries pixel coordinates
within the source image frame and a confidence (likelihood) score produced
by the pose model.

Keypoint names are free-form strings at the API boundary. The semantic
enrichment layer (semantic/mapping_engine.py) resolves them to UBERON
anatomy ontology URIs using the controlled vocabulary in
ontology/mappings/anatomy_map.json.

Active learning flagging: if any keypoint in an observation's keypoints
array has likelihood < KEYPOINT_CONFIDENCE_THRESHOLD (env var, default 0.85),
the Celery worker sets active_learning_flag=True and assigns ECO:0000204
instead of ECO:0008025 to the observation. This surfaces the frame for
human review in the dashboard.

Coordinate conventions:
  - coords are pixel-space [x, y] values relative to the source image
    resolution. They are stored as floating-point because DLC outputs
    sub-pixel precision.
  - Normalized (0.0–1.0) coordinates from other models must be
    denormalized to pixel space before submission, or annotated clearly
    in the model_name field so downstream consumers can account for it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class KeypointData(BaseModel):
    """
    A single anatomical landmark from a pose estimation model.

    Attributes:
        name:       Landmark label as produced by the model (e.g., "snout",
                    "tail_base", "left_ear"). Resolved to a UBERON URI by
                    the semantic enrichment engine.
        coords:     Pixel-space [x, y] coordinates in the source image frame.
                    Both values must be non-negative.
        likelihood: Model confidence for this keypoint (0.0–1.0).
                    Values below KEYPOINT_CONFIDENCE_THRESHOLD trigger active
                    learning flagging on the parent observation.
    """

    name: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description=(
            "Anatomical landmark name as produced by the pose model "
            "(e.g., 'snout', 'tail_base', 'left_ear'). "
            "Resolved to a UBERON URI during semantic enrichment."
        ),
        examples=["snout", "tail_base", "left_ear", "left_forepaw"],
    )

    coords: tuple[float, float] = Field(
        ...,
        description=(
            "Pixel-space [x, y] coordinates of the landmark in the source "
            "image frame. Both values must be non-negative floats."
        ),
        examples=[[312.4, 508.1]],
    )

    likelihood: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "DeepLabCut confidence score for this keypoint (0.0–1.0). "
            "Values below the configured threshold trigger active learning "
            "flagging on the parent observation."
        ),
        examples=[0.97, 0.78],
    )

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Keypoint name must not be blank or whitespace only.")
        return stripped

    @field_validator("coords")
    @classmethod
    def coords_must_be_non_negative(cls, v: tuple[float, float]) -> tuple[float, float]:
        x, y = v
        if x < 0 or y < 0:
            raise ValueError(
                f"Keypoint pixel coordinates must be non-negative. "
                f"Received x={x}, y={y}."
            )
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "name": "snout",
                    "coords": [312.4, 508.1],
                    "likelihood": 0.97,
                },
                {
                    "name": "left_ear",
                    "coords": [285.0, 390.5],
                    "likelihood": 0.78,
                },
            ]
        }
    }
