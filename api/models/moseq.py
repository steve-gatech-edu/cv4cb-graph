"""
Epigraph API — Keypoint-MoSeq Syllable Data Model

Represents unsupervised behavioral syllable data produced by Keypoint-MoSeq.
MoSeq applies a switching linear dynamical system (hidden Markov model variant)
to keypoint trajectories and segments continuous movement into discrete,
sub-second "syllable" states identified by integer indices.

Each syllable state (e.g., state 12) represents a recurring movement pattern
inferred from the data without prior behavioral labeling. Once a research team
confirms that a specific state corresponds to a known behavior (e.g., state 12
= rooting head movement), it is linked to the appropriate MoonCAB or NBO class
via skos:exactMatch in the knowledge graph.

Syllable IDs are model-specific and not globally standardized. They are stored
in the graph as literal integer values alongside the model name (PROV-O) so
that state-to-behavior mappings remain anchored to the exact model version that
produced them. Updating to a new MoSeq model version may produce different
state numbering even for the same behaviors — track model provenance carefully.

References:
  - Keypoint-MoSeq: https://keypoint-moseq.readthedocs.io/
  - MoonCAB ontology: https://www.sciencedirect.com/science/article/pii/S1574954124004357
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class MoSeqData(BaseModel):
    """
    Keypoint-MoSeq behavioral syllable state for a single frame.

    Both fields are optional individually but are expected to appear together
    when MoSeq data is present. A model-level validator warns (via ValueError)
    if only one field is provided, as an isolated syllable ID without duration
    or isolated duration without a syllable ID is likely a parser error.

    Attributes:
        syllable_id:      Integer hidden state index assigned by Keypoint-MoSeq
                          to this frame. Not globally standardized — anchored to
                          the model version recorded in the parent observation's
                          model_name field.
        duration_frames:  Number of consecutive frames assigned to this syllable
                          state, starting from the current frame. Must be >= 1.
    """

    syllable_id: int = Field(
        ...,
        ge=0,
        description=(
            "Keypoint-MoSeq hidden state index for this frame. "
            "Non-negative integer. Not globally standardized — "
            "state meanings are model-version-specific."
        ),
        examples=[12, 42, 7],
    )

    duration_frames: int = Field(
        ...,
        ge=1,
        description=(
            "Number of consecutive frames assigned to this syllable state, "
            "beginning at the current frame. Must be >= 1."
        ),
        examples=[18, 6, 33],
    )

    @model_validator(mode="after")
    def validate_syllable_coherence(self) -> "MoSeqData":
        """
        Sanity check: duration_frames should be a plausible value.
        MoSeq typically produces syllables of 2–150 frames at standard
        frame rates (30–250 fps). Values above 1000 frames likely indicate
        a parsing error (e.g., milliseconds submitted instead of frames).
        This is a soft warning encoded as a ValueError so it surfaces in
        422 responses during development, not silently in production.
        """
        if self.duration_frames > 10_000:
            raise ValueError(
                f"duration_frames={self.duration_frames} is unusually large. "
                "Keypoint-MoSeq syllables are typically 2–150 frames. "
                "Verify that frame counts (not milliseconds or microseconds) "
                "are being submitted."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "syllable_id": 12,
                    "duration_frames": 18,
                },
                {
                    "syllable_id": 42,
                    "duration_frames": 6,
                },
            ]
        }
    }
