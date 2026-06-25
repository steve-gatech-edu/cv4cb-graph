"""
Epigraph — tests/unit/test_deeplabcut_parser.py

Unit tests for parsers/deeplabcut_parser.py, run against the real fixture
file tests/fixtures/sample_dlc_output.csv (the 3-header-row CSV format).

Fixture content: 5 frames, 2 bodyparts (snout, tail_base), scorer
'DLC_resnet50_SusScrofaJun13'.

Verified live against the actual implementation:
    5 payloads returned, frame 0 keypoints = [(snout, 0.97), (tail_base, 0.91)],
    confidence (mean likelihood) for frame 0 = 0.94,
    timestamps step by 1/30s starting at the base timestamp.

The HDF5 code path (_parse_h5) requires pandas+tables and is not exercised
here directly — see tests/integration/ for an HDF5 round-trip test gated on
pandas availability.
"""

from __future__ import annotations

import pytest

from parsers.deeplabcut_parser import _mean_likelihood, parse_deeplabcut

pytestmark = pytest.mark.unit


class TestMeanLikelihood:
    def test_simple_mean(self):
        keypoints = [{"likelihood": 0.9}, {"likelihood": 0.8}]
        assert _mean_likelihood(keypoints) == pytest.approx(0.85)

    def test_empty_list_returns_zero(self):
        assert _mean_likelihood([]) == 0.0

    def test_missing_likelihood_keys_ignored(self):
        keypoints = [{"likelihood": 0.9}, {"name": "no_likelihood_key"}]
        assert _mean_likelihood(keypoints) == pytest.approx(0.9)


class TestParseDeeplabcutCSV:
    def test_yields_one_payload_per_frame(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            fps=30.0,
        ))
        assert len(payloads) == 5

    def test_keypoints_per_frame_match_bodyparts(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        first = payloads[0]
        names = {kp["name"] for kp in first["keypoints"]}
        assert names == {"snout", "tail_base"}

    def test_first_frame_keypoint_values(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        first = payloads[0]
        snout = next(kp for kp in first["keypoints"] if kp["name"] == "snout")
        assert snout["coords"] == [312.4, 508.1]
        assert snout["likelihood"] == pytest.approx(0.97)

    def test_confidence_is_mean_keypoint_likelihood(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        first = payloads[0]
        # mean(0.97, 0.91) = 0.94
        assert first["confidence"] == pytest.approx(0.94)

    def test_model_name_from_scorer(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert payloads[0]["model_name"] == "DLC_resnet50_SusScrofaJun13"

    def test_all_payloads_are_ai_inference(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert all(p["source_type"] == "AI_INFERENCE" for p in payloads)

    def test_timestamps_increment_by_frame_interval(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            fps=30.0,
        ))
        assert payloads[0]["timestamp"].startswith("2026-06-13T12:00:00")
        # frame 1 at 1/30s ~ 0.0333s offset
        assert "00.033" in payloads[1]["timestamp"]

    def test_every_nth_subsamples_frames(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            every_nth=2,
        ))
        # Frames 0, 2, 4 -> 3 payloads
        assert len(payloads) == 3

    def test_no_moseq_fields_without_moseq_results_path(self, dlc_csv_path):
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert "moseq_syllable_id" not in payloads[0]


class TestParseDeeplabcutCombinedWithMoseq:
    def test_moseq_data_merged_when_path_provided(self, dlc_csv_path, moseq_pickle_path):
        """The DLC fixture has 5 frames; the MoSeq fixture has 10. Only the
        first 5 frame indices overlap and should receive merged syllable data."""
        payloads = list(parse_deeplabcut(
            file_path=dlc_csv_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            moseq_results_path=moseq_pickle_path,
        ))
        assert payloads[0]["moseq_syllable_id"] == 7
        assert payloads[0]["moseq_duration_frames"] == 3
        assert payloads[3]["moseq_syllable_id"] == 12


class TestParseDeeplabcutErrors:
    def test_missing_file_raises(self, tmp_path):
        missing = tmp_path / "nonexistent.csv"
        with pytest.raises(FileNotFoundError):
            list(parse_deeplabcut(
                file_path=missing,
                sensor_id="cam",
                taxon="Sus scrofa",
                base_timestamp="2026-06-13T00:00:00Z",
                coordinates=[0.0, 0.0],
            ))

    def test_unsupported_extension_raises_value_error(self, tmp_path):
        bad_file = tmp_path / "data.txt"
        bad_file.write_text("not a dlc file")
        with pytest.raises(ValueError):
            list(parse_deeplabcut(
                file_path=bad_file,
                sensor_id="cam",
                taxon="Sus scrofa",
                base_timestamp="2026-06-13T00:00:00Z",
                coordinates=[0.0, 0.0],
            ))
