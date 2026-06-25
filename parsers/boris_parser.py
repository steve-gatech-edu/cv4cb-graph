#!/usr/bin/env python3
"""
Epigraph — parsers/boris_parser.py

Reads BORIS (Behavioral Observation Research Interactive Software) CSV
ethogram export files and emits IngestContract-compatible dicts with
source_type='BORIS_HUMAN_CURATION'.

About BORIS:
    BORIS is the standard open-source software for manual behavioral
    annotation in ethology research (https://www.boris.unito.it/).
    Researchers watch video recordings and log behavioral events with
    timestamps. BORIS exports these as structured CSV files.

    Epigraph uses BORIS exports as the ground-truth human curation layer.
    BORIS records carry confidence=1.0 (ground truth certainty) and are
    tagged with ECO:0000218 (manual assertion evidence) in the knowledge graph.

BORIS export format:
    BORIS exports come in several formats. Epigraph uses the default
    "Events list" export (File → Export events → Events list → CSV).

    Standard column layout:
        Observation id  (internal BORIS ID, skipped)
        Observation date
        Description
        Precision
        Time
        Media file path
        Total media length
        FPS
        Subject
        Behavior
        Behavioral category
        Modifier
        Behavior type   (START/STOP/POINT)
        Start (s)
        Stop (s)
        Duration (s)
        Comment

    Alternative compact layout (also supported):
        Time, Subject, Behavior, Modifier, Status, Comment

    The parser auto-detects layout by scanning header keywords.

Subject filtering:
    BORIS files may contain observations of multiple subjects (individual
    animals) in a single session. Set --subject to filter to a specific
    subject name. Default filter matches "sus_scrofa" (case-insensitive,
    underscore/space normalised) for the SA-FARI reference deployment.

    Set --subject "all" to accept all subjects.

Timestamp calculation:
    BORIS records elapsed seconds from video start, not absolute UTC times.
    The --base-timestamp argument provides the UTC start time of the video
    session. Absolute timestamps are computed as:
        base_timestamp + elapsed_seconds

CLI usage:
    python parsers/boris_parser.py \\
        --file path/to/boris_export.csv \\
        --sensor sa_fari_cam_04 \\
        --base-timestamp 2026-06-13T12:00:00Z \\
        --coordinates -2.1543 34.6821 \\
        [--subject "Sus_scrofa"] \\
        [--taxon "Sus scrofa"] \\
        [--api-url http://localhost:8000] \\
        [--api-key ev_live_dev_key] \\
        [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# Default subject filter — matches "sus_scrofa", "sus scrofa", "Sus_scrofa" etc.
_DEFAULT_SUBJECT = "sus_scrofa"

# Columns searched for the elapsed time value (varies by BORIS version)
_TIME_KEYS = frozenset({"time", "start (s)", "start(s)", "elapsed", "time(s)"})
# Columns searched for subject name
_SUBJECT_KEYS = frozenset({"subject", "individual", "animal"})
# Columns searched for behavior label
_BEHAVIOR_KEYS = frozenset({"behavior", "behaviour", "action", "activity"})
# Columns searched for modifier / behavioral category
_MODIFIER_KEYS = frozenset({"modifier", "modifier 1", "behavioral category", "category"})


def _normalise_key(s: str) -> str:
    return s.strip().lower().replace(" ", "_").replace("(", "").replace(")", "")


def _find_header_row(rows: list[list[str]]) -> tuple[int, dict[str, int]]:
    """
    Scans rows to find the header row containing 'time' and 'behavior' columns.
    Returns (header_row_index, {normalised_column_name: column_index}).
    """
    for i, row in enumerate(rows):
        normalised = [_normalise_key(c) for c in row]
        if any(k in normalised for k in _TIME_KEYS) and \
           any(k in normalised for k in _BEHAVIOR_KEYS):
            return i, {col: idx for idx, col in enumerate(normalised)}
    raise ValueError(
        "Could not find a header row with 'time' and 'behavior' columns in the "
        "BORIS CSV file. Ensure the file was exported using "
        "File → Export events → Events list → CSV."
    )


def _subject_matches(subject: str, filter_str: str) -> bool:
    """Case-insensitive, space/underscore-normalised subject name match."""
    if filter_str.lower() == "all":
        return True
    normalised_subject = subject.strip().lower().replace(" ", "_")
    normalised_filter = filter_str.strip().lower().replace(" ", "_")
    return normalised_subject == normalised_filter


def parse_boris(
    file_path: str | Path,
    sensor_id: str,
    base_timestamp: str,
    coordinates: list[float],
    taxon: str = "Sus scrofa",
    subject_filter: str = _DEFAULT_SUBJECT,
    model_name: str = "human_boris_ethogram_export",
) -> Iterator[dict[str, Any]]:
    """
    Parses a BORIS CSV export and yields IngestContract-compatible payload dicts.

    Args:
        file_path:       Path to the BORIS CSV export file.
        sensor_id:       Camera trap / session sensor identifier.
        base_timestamp:  ISO-8601 UTC timestamp of the video session start.
        coordinates:     [latitude, longitude] of the recording location.
        taxon:           Darwin Core scientific name (default "Sus scrofa").
        subject_filter:  Subject name to filter to, or "all" for all subjects.
        model_name:      Model/tool name for PROV-O provenance records.

    Yields:
        IngestContract-compatible dict per BORIS behavioral event.
        source_type is always 'BORIS_HUMAN_CURATION'.
        confidence is always 1.0 (human ground truth).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"BORIS CSV file not found: {path}")

    # Parse base timestamp to UTC-aware datetime
    ts_normalised = base_timestamp.strip().replace("Z", "+00:00")
    base_dt = datetime.fromisoformat(ts_normalised)
    if base_dt.tzinfo is None:
        base_dt = base_dt.replace(tzinfo=timezone.utc)
    base_dt = base_dt.astimezone(timezone.utc)

    # Load all rows
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        all_rows = list(reader)

    header_idx, col_map = _find_header_row(all_rows)
    data_rows = all_rows[header_idx + 1:]

    logger.info(
        "BORIS CSV: header at row %d, %d data rows, subject_filter='%s'",
        header_idx, len(data_rows), subject_filter,
    )

    # Resolve column indices for required fields
    time_col = next(
        (col_map[k] for k in _TIME_KEYS if k in col_map), None
    )
    subject_col = next(
        (col_map[k] for k in _SUBJECT_KEYS if k in col_map), None
    )
    behavior_col = next(
        (col_map[k] for k in _BEHAVIOR_KEYS if k in col_map), None
    )
    modifier_col = next(
        (col_map[k] for k in _MODIFIER_KEYS if k in col_map), None
    )

    if time_col is None:
        raise ValueError("No time column found in BORIS CSV.")
    if behavior_col is None:
        raise ValueError("No behavior column found in BORIS CSV.")

    emitted = 0
    skipped_subject = 0
    skipped_empty = 0

    for row_idx, row in enumerate(data_rows):
        if not row or all(c.strip() == "" for c in row):
            skipped_empty += 1
            continue

        # Subject filter
        if subject_col is not None and subject_col < len(row):
            subject = row[subject_col].strip()
            if not _subject_matches(subject, subject_filter):
                skipped_subject += 1
                continue

        # Elapsed time
        try:
            elapsed = float(row[time_col])
        except (IndexError, ValueError):
            logger.debug("Row %d: could not parse time column — skipping.", row_idx)
            continue

        # Behavior label
        behavior = ""
        if behavior_col < len(row):
            behavior = row[behavior_col].strip()
        if not behavior:
            logger.debug("Row %d: empty behavior — skipping.", row_idx)
            continue

        # Optional modifier (appended to behavior label if present)
        if modifier_col is not None and modifier_col < len(row):
            modifier = row[modifier_col].strip()
            if modifier and modifier.lower() not in ("", "none", "na", "n/a"):
                behavior = f"{behavior} {modifier}"

        # Absolute UTC timestamp
        abs_dt = base_dt + timedelta(seconds=elapsed)

        yield {
            "sensor_id":     sensor_id,
            "timestamp":     abs_dt.isoformat(),
            "taxon":         taxon,
            "coordinates":   coordinates,
            "behavior_label": behavior,
            "confidence":    1.0,
            "model_name":    model_name,
            "source_type":   "BORIS_HUMAN_CURATION",
        }
        emitted += 1

    logger.info(
        "BORIS parse complete: emitted=%d skipped_subject=%d skipped_empty=%d",
        emitted, skipped_subject, skipped_empty,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse a BORIS ethogram CSV and submit to Epigraph."
    )
    parser.add_argument("--file", required=True, help="Path to BORIS .csv export file")
    parser.add_argument("--sensor", required=True, help="Camera trap or session sensor ID")
    parser.add_argument("--base-timestamp", required=True,
                        help="ISO-8601 UTC timestamp of video session start")
    parser.add_argument("--coordinates", nargs=2, type=float, required=True,
                        metavar=("LAT", "LON"))
    parser.add_argument("--taxon", default="Sus scrofa")
    parser.add_argument("--subject", default=_DEFAULT_SUBJECT,
                        help="Subject name to filter (default: sus_scrofa). Use 'all' for all.")
    parser.add_argument("--model-name", default="human_boris_ethogram_export")
    parser.add_argument("--api-url", default=os.environ.get("Epigraph_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("Epigraph_API_KEY", "ev_live_dev_key"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import http.client, json, urllib.parse

    submitted = errors = 0
    for payload in parse_boris(
        file_path=args.file,
        sensor_id=args.sensor,
        base_timestamp=args.base_timestamp,
        coordinates=args.coordinates,
        taxon=args.taxon,
        subject_filter=args.subject,
        model_name=args.model_name,
    ):
        if args.dry_run:
            print(json.dumps(payload, indent=2))
            submitted += 1
            continue

        parsed_url = urllib.parse.urlparse(args.api_url)
        use_ssl = parsed_url.scheme == "https"
        host = parsed_url.hostname or "localhost"
        port = parsed_url.port or (443 if use_ssl else 8000)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Epigraph-Key": args.api_key,
            "Content-Length": str(len(body)),
        }
        conn = (
            http.client.HTTPSConnection(host, port, timeout=15) if use_ssl
            else http.client.HTTPConnection(host, port, timeout=15)
        )
        try:
            conn.request("POST", "/v1/observation/log", body=body, headers=headers)
            resp = conn.getresponse(); resp.read()
            submitted += 1 if resp.status == 202 else 0
            errors += 0 if resp.status == 202 else 1
        except Exception as exc:
            errors += 1
            if errors <= 5:
                logger.warning("Request failed: %s", exc)
        finally:
            conn.close()

    print(f"Complete: submitted={submitted} errors={errors}")


if __name__ == "__main__":
    main()
