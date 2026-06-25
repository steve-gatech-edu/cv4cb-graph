"""
Epigraph — tests/unit/test_moseq_parser.py

Unit tests for parsers/moseq_parser.py, run against the real fixture file
tests/fixtures/sample_moseq_results.pkl.

Fixture content: a single recording 'sa_fari_video01' with syllable sequence
[7, 7, 7, 12, 12, 4, 4, 4, 4, 19] and no explicit 'durations' array, forcing
the parser's _compute_run_lengths() fallback to be exercised.

Verified live against the actual implementation, the expected frame index is:
    frame 0 -> (syllable=7,  duration=3)
    frame 1 -> (syllable=7,  duration=3)
    frame 2 -> (syllable=7,  duration=3)
    frame 3 -> (syllable=12, duration=2)
    frame 4 -> (syllable=12, duration=2)
    frame 5 -> (syllable=4,  duration=4)
    frame 6 -> (syllable=4,  duration=4)
    frame 7 -> (syllable=4,  duration=4)
    frame 8 -> (syllable=4,  duration=4)
    frame 9 -> (syllable=19, duration=1)
"""

from __future__ import annotations

import pytest

from parsers.moseq_parser import (
    _compute_run_lengths,
    list_recordings,
    load_syllable_index,
    parse_moseq,
)

pytestmark = pytest.mark.unit


class TestComputeRunLengths:
    def test_simple_run(self):
        assert _compute_run_lengths([1, 1, 1, 2, 2, 3]) == [3, 3, 3, 2, 2, 1]

    def test_no_repeats(self):
        assert _compute_run_lengths([1, 2, 3]) == [1, 1, 1]

    def test_single_element(self):
        assert _compute_run_lengths([5]) == [1]

    def test_all_same(self):
        assert _compute_run_lengths([9, 9, 9, 9]) == [4, 4, 4, 4]


class TestListRecordings:
    def test_finds_recording_name(self, moseq_pickle_path):
        recordings = list_recordings(moseq_pickle_path)
        assert recordings == ["sa_fari_video01"]


class TestLoadSyllableIndex:
    def test_correct_frame_count(self, moseq_pickle_path):
        index = load_syllable_index(moseq_pickle_path)
        assert len(index) == 10

    def test_first_frame_syllable_and_duration(self, moseq_pickle_path):
        index = load_syllable_index(moseq_pickle_path)
        assert index[0] == (7, 3)

    def test_transition_frame_correct(self, moseq_pickle_path):
        index = load_syllable_index(moseq_pickle_path)
        assert index[3] == (12, 2)

    def test_final_single_frame_run(self, moseq_pickle_path):
        index = load_syllable_index(moseq_pickle_path)
        assert index[9] == (19, 1)

    def test_explicit_recording_name_selection(self, moseq_pickle_path):
        index = load_syllable_index(moseq_pickle_path, recording_name="sa_fari_video01")
        assert len(index) == 10

    def test_unknown_recording_name_raises_key_error(self, moseq_pickle_path):
        with pytest.raises(KeyError):
            load_syllable_index(moseq_pickle_path, recording_name="nonexistent_recording")

    def test_missing_file_raises(self, tmp_path):
        missing = tmp_path / "nonexistent.pkl"
        with pytest.raises(FileNotFoundError):
            load_syllable_index(missing)


class TestParseMoseq:
    def test_yields_one_payload_per_frame(self, moseq_pickle_path):
        payloads = list(parse_moseq(
            results_path=moseq_pickle_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            fps=30.0,
        ))
        assert len(payloads) == 10

    def test_every_payload_is_ai_inference(self, moseq_pickle_path):
        payloads = list(parse_moseq(
            results_path=moseq_pickle_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert all(p["source_type"] == "AI_INFERENCE" for p in payloads)

    def test_no_keypoints_field_in_moseq_only_payloads(self, moseq_pickle_path):
        payloads = list(parse_moseq(
            results_path=moseq_pickle_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert all("keypoints" not in p for p in payloads)

    def test_every_nth_reduces_frame_count(self, moseq_pickle_path):
        payloads = list(parse_moseq(
            results_path=moseq_pickle_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            every_nth=2,
        ))
        # Frames 0,2,4,6,8 -> 5 payloads
        assert len(payloads) == 5

    def test_syllable_and_duration_fields_present(self, moseq_pickle_path):
        payloads = list(parse_moseq(
            results_path=moseq_pickle_path,
            sensor_id="test_cam_01",
            taxon="Sus scrofa",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        first = payloads[0]
        assert first["moseq_syllable_id"] == 7
        assert first["moseq_duration_frames"] == 3
