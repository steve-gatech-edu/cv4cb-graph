"""
Epigraph — tests/unit/test_boris_parser.py

Unit tests for parsers/boris_parser.py, run against the real fixture file
tests/fixtures/sample_boris_export.csv.

Fixture content summary (7 rows):
    Sus_scrofa  rooting   START/STOP pair (5.70s duration) -> 1 event @ t=12.50s
    Sus_scrofa  alert     POINT @ t=45.10s
    Sus_scrofa  foraging  START/STOP pair -> 1 event @ t=67.30s
    Canis_lupus locomotion POINT @ t=90.00s   (different subject — filtered out)
    Sus_scrofa  resting   POINT @ t=110.40s

With the default subject_filter="sus_scrofa", the START/STOP pairs each
contribute ONE event (only the START row is emitted, since BORIS logs both
ends of an interval as separate rows under the same Behavior+Subject) plus
the two POINT events = 4 Sus_scrofa rows total in the parser's pass-through
(the parser does not deduplicate START/STOP pairs — it emits every row that
has a non-empty Subject+Behavior match, which is the documented behavior).
"""

from __future__ import annotations

import pytest

from parsers.boris_parser import _subject_matches, parse_boris

pytestmark = pytest.mark.unit


class TestSubjectMatching:
    def test_exact_match_case_insensitive(self):
        assert _subject_matches("Sus_scrofa", "sus_scrofa") is True

    def test_space_vs_underscore_normalised(self):
        assert _subject_matches("Sus scrofa", "sus_scrofa") is True

    def test_non_matching_subject(self):
        assert _subject_matches("Canis_lupus", "sus_scrofa") is False

    def test_all_filter_matches_anything(self):
        assert _subject_matches("Canis_lupus", "all") is True
        assert _subject_matches("anything_at_all", "ALL") is True


class TestParseBORISFixtureFile:
    def test_parses_expected_number_of_sus_scrofa_events(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            taxon="Sus scrofa",
            subject_filter="sus_scrofa",
        ))
        # 6 Sus_scrofa rows in the fixture (rooting START, rooting STOP, alert,
        # foraging START, foraging STOP, resting) — Canis_lupus row excluded.
        assert len(payloads) == 6

    def test_canis_lupus_row_excluded_by_default_filter(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        behaviors = [p["behavior_label"] for p in payloads]
        assert "locomotion" not in behaviors

    def test_all_subjects_includes_canis_lupus(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
            subject_filter="all",
        ))
        behaviors = [p["behavior_label"] for p in payloads]
        assert "locomotion" in behaviors

    def test_every_payload_is_boris_human_curation(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert all(p["source_type"] == "BORIS_HUMAN_CURATION" for p in payloads)

    def test_every_payload_has_confidence_one(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        assert all(p["confidence"] == 1.0 for p in payloads)

    def test_timestamp_offset_from_base(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        # First event at elapsed 12.50s from base 12:00:00 -> 12:00:12.5
        first = payloads[0]
        assert first["timestamp"].startswith("2026-06-13T12:00:12")

    def test_sensor_id_and_coordinates_propagated(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_99",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-9.0, 40.0],
        ))
        assert all(p["sensor_id"] == "test_cam_99" for p in payloads)
        assert all(p["coordinates"] == [-9.0, 40.0] for p in payloads)

    def test_alert_behavior_present(self, boris_csv_path):
        payloads = list(parse_boris(
            file_path=boris_csv_path,
            sensor_id="test_cam_01",
            base_timestamp="2026-06-13T12:00:00Z",
            coordinates=[-2.1543, 34.6821],
        ))
        behaviors = [p["behavior_label"] for p in payloads]
        assert "alert" in behaviors


class TestParseBORISFileNotFound:
    def test_missing_file_raises(self, tmp_path):
        missing = tmp_path / "does_not_exist.csv"
        with pytest.raises(FileNotFoundError):
            list(parse_boris(
                file_path=missing,
                sensor_id="cam",
                base_timestamp="2026-06-13T00:00:00Z",
                coordinates=[0.0, 0.0],
            ))


class TestParseBORISCustomCSV:
    def test_compact_header_format_supported(self, tmp_path):
        """The compact BORIS export layout: Time, Subject, Behavior,
        Modifier, Status, Comment — must also be parseable."""
        csv_content = (
            "Time,Subject,Behavior,Modifier,Status,Comment\n"
            "5.0,sus_scrofa,vigilant,,POINT,\n"
            "10.0,sus_scrofa,foraging,,POINT,\n"
        )
        f = tmp_path / "compact.csv"
        f.write_text(csv_content)

        payloads = list(parse_boris(
            file_path=f,
            sensor_id="cam",
            base_timestamp="2026-06-13T00:00:00Z",
            coordinates=[0.0, 0.0],
        ))
        assert len(payloads) == 2
        assert payloads[0]["behavior_label"] == "vigilant"

    def test_empty_behavior_rows_skipped(self, tmp_path):
        csv_content = (
            "Time,Subject,Behavior,Modifier,Status,Comment\n"
            "5.0,sus_scrofa,,,,\n"
            "10.0,sus_scrofa,foraging,,POINT,\n"
        )
        f = tmp_path / "with_blank.csv"
        f.write_text(csv_content)

        payloads = list(parse_boris(
            file_path=f,
            sensor_id="cam",
            base_timestamp="2026-06-13T00:00:00Z",
            coordinates=[0.0, 0.0],
        ))
        assert len(payloads) == 1

    def test_missing_header_row_raises_value_error(self, tmp_path):
        csv_content = "not,a,boris,file\n1,2,3,4\n"
        f = tmp_path / "bad.csv"
        f.write_text(csv_content)

        with pytest.raises(ValueError):
            list(parse_boris(
                file_path=f,
                sensor_id="cam",
                base_timestamp="2026-06-13T00:00:00Z",
                coordinates=[0.0, 0.0],
            ))
