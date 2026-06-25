"""
Epigraph — tests/unit/test_api_models.py

Unit tests for api/models/observation.py: IngestContract field validation,
the timestamp normalisation validator, coordinate range checks, and the
model-level validators (MoSeq field pairing, BORIS+keypoints rejection).

These tests exercise pydantic validation directly (no HTTP layer involved)
so failures are attributable precisely to the Pydantic model logic, not to
FastAPI request parsing. See tests/integration/test_api_ingest.py for the
full HTTP round-trip equivalent of these same cases.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pydantic")

from pydantic import ValidationError

from api.models.observation import IngestContract, SourceType

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Valid payloads construct cleanly
# ---------------------------------------------------------------------------

class TestValidConstruction:
    def test_full_pose_payload_constructs(self, ai_inference_full_pose):
        contract = IngestContract.model_validate(ai_inference_full_pose)
        assert contract.sensor_id == "test_cam_corridor_04"
        assert contract.source_type == SourceType.AI_INFERENCE
        assert len(contract.keypoints) == 3

    def test_minimal_payload_constructs_without_optional_fields(self, ai_inference_minimal):
        contract = IngestContract.model_validate(ai_inference_minimal)
        assert contract.behavior_label is None
        assert contract.keypoints is None
        assert contract.moseq_syllable_id is None

    def test_boris_payload_constructs(self, boris_human_curation):
        contract = IngestContract.model_validate(boris_human_curation)
        assert contract.source_type == SourceType.BORIS_HUMAN_CURATION
        assert contract.confidence == 1.0

    def test_taxon_defaults_to_sus_scrofa_when_omitted(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "model_v1",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        assert contract.taxon == "Sus scrofa"


# ---------------------------------------------------------------------------
# Required field validation
# ---------------------------------------------------------------------------

class TestRequiredFields:
    def test_missing_sensor_id_raises(self, invalid_payloads):
        with pytest.raises(ValidationError) as exc_info:
            IngestContract.model_validate(invalid_payloads["invalid_missing_sensor_id"])
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("sensor_id",) for e in errors)

    def test_blank_sensor_id_raises(self):
        payload = {
            "sensor_id": "   ",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)


# ---------------------------------------------------------------------------
# source_type enum validation
# ---------------------------------------------------------------------------

class TestSourceTypeValidation:
    def test_invalid_source_type_value_raises(self, invalid_payloads):
        with pytest.raises(ValidationError) as exc_info:
            IngestContract.model_validate(invalid_payloads["invalid_bad_source_type"])
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("source_type",) for e in errors)

    def test_both_valid_enum_values_accepted(self):
        base = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 1.0,
            "model_name": "m",
        }
        ai = IngestContract.model_validate({**base, "source_type": "AI_INFERENCE"})
        boris = IngestContract.model_validate({**base, "source_type": "BORIS_HUMAN_CURATION"})
        assert ai.source_type == SourceType.AI_INFERENCE
        assert boris.source_type == SourceType.BORIS_HUMAN_CURATION


# ---------------------------------------------------------------------------
# Coordinate range validation
# ---------------------------------------------------------------------------

class TestCoordinateValidation:
    def test_latitude_out_of_range_raises(self, invalid_payloads):
        with pytest.raises(ValidationError) as exc_info:
            IngestContract.model_validate(invalid_payloads["invalid_out_of_range_latitude"])
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("coordinates",) for e in errors)

    def test_longitude_out_of_range_raises(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [10.0, 200.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)

    def test_boundary_coordinates_accepted(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [90.0, 180.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        assert contract.coordinates == (90.0, 180.0)


# ---------------------------------------------------------------------------
# Confidence range validation
# ---------------------------------------------------------------------------

class TestConfidenceValidation:
    @pytest.mark.parametrize("bad_confidence", [-0.1, 1.1, 2.0])
    def test_out_of_range_confidence_raises(self, bad_confidence):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": bad_confidence,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)

    @pytest.mark.parametrize("good_confidence", [0.0, 0.5, 1.0])
    def test_in_range_confidence_accepted(self, good_confidence):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": good_confidence,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        assert contract.confidence == good_confidence


# ---------------------------------------------------------------------------
# Timestamp normalisation
# ---------------------------------------------------------------------------

class TestTimestampNormalisation:
    def test_z_suffix_normalised_to_utc_offset(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T14:15:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        assert contract.timestamp.endswith("+00:00")

    def test_naive_datetime_assumed_utc(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T14:15:00",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        assert contract.timestamp.endswith("+00:00")

    def test_malformed_timestamp_raises(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "not-a-real-timestamp",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)

    def test_non_utc_offset_converted_to_utc(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T14:15:00+05:00",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        # 14:15 +05:00 -> 09:15 UTC
        assert "09:15:00" in contract.timestamp


# ---------------------------------------------------------------------------
# MoSeq field pairing validator
# ---------------------------------------------------------------------------

class TestMoseqFieldPairing:
    def test_syllable_id_without_duration_raises(self, invalid_payloads):
        with pytest.raises(ValidationError):
            IngestContract.model_validate(
                invalid_payloads["invalid_moseq_id_without_duration"]
            )

    def test_duration_without_syllable_id_raises(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
            "moseq_duration_frames": 10,
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)

    def test_both_fields_together_accepted(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
            "moseq_syllable_id": 12,
            "moseq_duration_frames": 18,
        }
        contract = IngestContract.model_validate(payload)
        assert contract.moseq_syllable_id == 12
        assert contract.moseq_duration_frames == 18

    def test_neither_field_accepted(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
        }
        contract = IngestContract.model_validate(payload)
        assert contract.moseq_syllable_id is None
        assert contract.moseq_duration_frames is None


# ---------------------------------------------------------------------------
# BORIS + keypoints mutual exclusion validator
# ---------------------------------------------------------------------------

class TestBorisKeypointsExclusion:
    def test_boris_with_keypoints_raises(self, invalid_payloads):
        with pytest.raises(ValidationError):
            IngestContract.model_validate(invalid_payloads["invalid_boris_with_keypoints"])

    def test_boris_without_keypoints_accepted(self, boris_human_curation):
        contract = IngestContract.model_validate(boris_human_curation)
        assert contract.keypoints is None

    def test_ai_inference_with_keypoints_accepted(self, ai_inference_full_pose):
        contract = IngestContract.model_validate(ai_inference_full_pose)
        assert len(contract.keypoints) == 3


# ---------------------------------------------------------------------------
# Keypoint sub-model validation
# ---------------------------------------------------------------------------

class TestKeypointValidation:
    def test_negative_pixel_coordinates_rejected(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
            "keypoints": [
                {"name": "snout", "coords": [-5.0, 10.0], "likelihood": 0.9}
            ],
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)

    def test_likelihood_out_of_range_rejected(self):
        payload = {
            "sensor_id": "cam_01",
            "timestamp": "2026-06-13T00:00:00Z",
            "coordinates": [0.0, 0.0],
            "confidence": 0.9,
            "model_name": "m",
            "source_type": "AI_INFERENCE",
            "keypoints": [
                {"name": "snout", "coords": [10.0, 10.0], "likelihood": 1.5}
            ],
        }
        with pytest.raises(ValidationError):
            IngestContract.model_validate(payload)


# ---------------------------------------------------------------------------
# to_task_dict() serialisation
# ---------------------------------------------------------------------------

class TestToTaskDict:
    def test_serialises_to_plain_dict(self, ai_inference_full_pose):
        contract = IngestContract.model_validate(ai_inference_full_pose)
        task_dict = contract.to_task_dict()
        assert isinstance(task_dict, dict)
        assert task_dict["source_type"] == "AI_INFERENCE"  # enum -> str
        assert isinstance(task_dict["keypoints"], list)

    def test_serialised_dict_is_json_safe(self, ai_inference_full_pose):
        import json
        contract = IngestContract.model_validate(ai_inference_full_pose)
        task_dict = contract.to_task_dict()
        # Should not raise — every value must be a JSON-serialisable primitive
        json.dumps(task_dict)
