"""
Epigraph — tests/unit/test_camtrap_dp_parser.py

Unit tests for parsers/camtrap_dp_parser.py, run against the real fixture
file tests/fixtures/sample_camtrap_dp.zip.

Fixture content summary:
    2 deployments: dep_001 (cam_01, Waterhole_A), dep_002 (cam_02, Corridor_B)
    4 observations: o_001 (machine, 0.94, rooting), o_002 (human, alert),
                     o_003 (machine, 0.88, no behavior), o_004 (blank -> excluded)

Verified live against the actual parser implementation:
    list_deployments() -> 2 deployments, dep_001 has observation_count=3,
                           dep_002 has observation_count=1
    parse_camtrap_dp()  -> 3 payloads (blank o_004 excluded):
                           AI_INFERENCE/0.94/rooting/test_cam_01
                           BORIS_HUMAN_CURATION/1.0/alert/test_cam_01
                           AI_INFERENCE/0.88/None/test_cam_02
"""

from __future__ import annotations

import pytest

from parsers.camtrap_dp_parser import (
    _infer_source_type,
    list_deployments,
    parse_camtrap_dp,
)

pytestmark = pytest.mark.unit


class TestInferSourceType:
    def test_human_maps_to_boris_curation_with_full_confidence(self):
        source_type, confidence = _infer_source_type("human")
        assert source_type == "BORIS_HUMAN_CURATION"
        assert confidence == 1.0

    def test_machine_maps_to_ai_inference_with_none_confidence(self):
        """None signals 'use classificationProbability from the row'."""
        source_type, confidence = _infer_source_type("machine")
        assert source_type == "AI_INFERENCE"
        assert confidence is None

    def test_unknown_maps_to_ai_inference_with_half_confidence(self):
        source_type, confidence = _infer_source_type("unknown")
        assert source_type == "AI_INFERENCE"
        assert confidence == 0.5

    def test_case_insensitive(self):
        source_type, _ = _infer_source_type("HUMAN")
        assert source_type == "BORIS_HUMAN_CURATION"


class TestListDeployments:
    def test_returns_two_deployments(self, camtrap_dp_zip_path):
        deployments = list_deployments(camtrap_dp_zip_path)
        assert len(deployments) == 2

    def test_deployment_observation_counts(self, camtrap_dp_zip_path):
        deployments = list_deployments(camtrap_dp_zip_path)
        by_id = {d["deployment_id"]: d for d in deployments}
        assert by_id["dep_001"]["observation_count"] == 3
        assert by_id["dep_002"]["observation_count"] == 1

    def test_deployment_coordinates_parsed(self, camtrap_dp_zip_path):
        deployments = list_deployments(camtrap_dp_zip_path)
        by_id = {d["deployment_id"]: d for d in deployments}
        assert by_id["dep_001"]["lat"] == pytest.approx(-2.1543)
        assert by_id["dep_001"]["lon"] == pytest.approx(34.6821)


class TestParseCamtrapDP:
    def test_blank_observation_excluded(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path))
        assert len(payloads) == 3  # o_004 (blank) is excluded

    def test_sensor_prefix_applied(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path, sensor_prefix="sa_fari_"))
        assert all(p["sensor_id"].startswith("sa_fari_") for p in payloads)

    def test_machine_observation_source_type_and_confidence(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path))
        machine_payloads = [p for p in payloads if p["source_type"] == "AI_INFERENCE"]
        assert len(machine_payloads) == 2
        rooting = next(p for p in machine_payloads if p.get("behavior_label") == "rooting")
        assert rooting["confidence"] == pytest.approx(0.94)

    def test_human_observation_source_type_and_confidence(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path))
        human_payloads = [p for p in payloads if p["source_type"] == "BORIS_HUMAN_CURATION"]
        assert len(human_payloads) == 1
        assert human_payloads[0]["confidence"] == 1.0
        assert human_payloads[0]["behavior_label"] == "alert"

    def test_observation_without_behavior_has_no_behavior_label_key(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path))
        no_behavior = [p for p in payloads if "behavior_label" not in p]
        assert len(no_behavior) == 1

    def test_deployment_filter_restricts_to_one_deployment(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path, deployment_id_filter="dep_002"))
        assert len(payloads) == 1
        assert payloads[0]["sensor_id"] == "cam_02"

    def test_taxon_propagated_from_observations(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path))
        assert all(p["taxon"] == "Sus scrofa" for p in payloads)

    def test_coordinates_come_from_deployment(self, camtrap_dp_zip_path):
        payloads = list(parse_camtrap_dp(camtrap_dp_zip_path, deployment_id_filter="dep_001"))
        for p in payloads:
            lat, lon = p["coordinates"]
            assert lat == pytest.approx(-2.1543)
            assert lon == pytest.approx(34.6821)


class TestParseCamtrapDPErrors:
    def test_missing_file_raises(self, tmp_path):
        missing = tmp_path / "nonexistent.zip"
        with pytest.raises(FileNotFoundError):
            list(parse_camtrap_dp(missing))

    def test_zip_missing_required_csv_raises_value_error(self, tmp_path):
        import zipfile
        bad_zip = tmp_path / "incomplete.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("deployments.csv", "deploymentID\ndep_001\n")
            # media.csv and observations.csv deliberately missing

        with pytest.raises(ValueError):
            list(parse_camtrap_dp(bad_zip))
