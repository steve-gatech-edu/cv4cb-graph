#!/usr/bin/env python3
"""
Epigraph — parsers/moseq_parser.py

Reads Keypoint-MoSeq analysis results and provides two interfaces:

  1. load_syllable_index(results_path)
     Returns a frame → (syllable_id, duration_frames) dict consumed by
     deeplabcut_parser.py to merge MoSeq states into per-frame payloads.

  2. parse_moseq(results_path, ...)
     Standalone generator that yields complete IngestContract payloads with
     MoSeq data but without keypoint arrays. Use when you have MoSeq results
     but not the corresponding DLC keypoint file.

  3. parse_moseq_combined(dlc_path, moseq_path, ...)
     Convenience wrapper that calls parse_deeplabcut() with the MoSeq path,
     producing fully merged per-frame payloads.

Keypoint-MoSeq result format:
    MoSeq saves results as a Python pickle (.pkl) file containing a dict with
    per-recording results. The structure varies slightly between MoSeq versions:

    Standard structure (MoSeq 0.x):
        results = {
            "recording_name": {
                "syllable":    np.ndarray, shape=(n_frames,), dtype=int
                "durations":   np.ndarray, shape=(n_frames,), dtype=int
                "latent_state": ...  (optional)
            }
        }

    The parser supports both single-recording pickles (one key) and
    multi-recording pickles (multiple keys). When multiple recordings are
    present, the recording_name must be specified explicitly via --recording.

    Some MoSeq versions store additional fields (e.g., 'centroid', 'heading').
    These are ignored — only 'syllable' and 'durations' are used.

References:
    - Keypoint-MoSeq documentation: https://keypoint-moseq.readthedocs.io/
    - MoSeq paper: Wiltschko et al., Neuron 2015

CLI usage:
    # Standalone MoSeq-only submission:
    python parsers/moseq_parser.py \\
        --file path/to/moseq_results.pkl \\
        --sensor sa_fari_cam_04 \\
        --taxon "Sus scrofa" \\
        --base-timestamp 2026-06-13T12:00:00Z \\
        --coordinates -2.1543 34.6821 \\
        --fps 30

    # List recordings in a multi-recording pickle:
    python parsers/moseq_parser.py --file results.pkl --list-recordings
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result loading
# ---------------------------------------------------------------------------


def _load_pickle(path: Path) -> dict[str, Any]:
    """Loads a MoSeq results pickle file."""
    if not path.exists():
        raise FileNotFoundError(f"MoSeq results file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def _get_recording_data(
    results: dict[str, Any],
    recording_name: str | None,
) -> tuple[str, dict[str, Any]]:
    """
    Extracts data for the target recording from the results dict.
    Returns (recording_name, recording_data).
    """
    # Filter to dicts that look like recording results (have 'syllable' key)
    recording_keys = [
        k for k, v in results.items()
        if isinstance(v, dict) and "syllable" in v
    ]

    if not recording_keys:
        # Flat structure — results dict IS the recording data
        if "syllable" in results:
            return ("default", results)
        raise ValueError(
            "MoSeq pickle does not contain expected 'syllable' key. "
            "Check that the file is a valid Keypoint-MoSeq results pickle."
        )

    if recording_name is not None:
        if recording_name not in results:
            raise KeyError(
                f"Recording '{recording_name}' not found in MoSeq results. "
                f"Available recordings: {list(recording_keys)}"
            )
        return (recording_name, results[recording_name])

    if len(recording_keys) > 1:
        logger.warning(
            "MoSeq pickle contains %d recordings: %s. "
            "Using first recording '%s'. Specify --recording to select another.",
            len(recording_keys),
            recording_keys,
            recording_keys[0],
        )

    key = recording_keys[0]
    return (key, results[key])


def load_syllable_index(
    results_path: str | Path,
    recording_name: str | None = None,
) -> dict[int, tuple[int, int]]:
    """
    Loads a MoSeq results pickle and returns a frame-indexed syllable dict.

    Used by deeplabcut_parser.py to merge MoSeq states into per-frame payloads.

    Args:
        results_path:    Path to the MoSeq .pkl file.
        recording_name:  Specific recording to extract from a multi-recording
                         pickle. If None, uses the first recording found.

    Returns:
        Dict mapping frame_index (int) → (syllable_id (int), duration_frames (int)).
        Duration is the run-length of the syllable state starting at that frame.
    """
    path = Path(results_path)
    raw = _load_pickle(path)
    name, data = _get_recording_data(raw, recording_name)

    syllables = data["syllable"]
    durations = data.get("durations")

    # Compute run-length durations if not provided
    if durations is None:
        durations = _compute_run_lengths(syllables)

    n_frames = len(syllables)
    index: dict[int, tuple[int, int]] = {}
    for frame_idx in range(n_frames):
        syl_id = int(syllables[frame_idx])
        dur = int(durations[frame_idx])
        index[frame_idx] = (syl_id, dur)

    logger.info(
        "MoSeq syllable index loaded: recording=%s frames=%d", name, n_frames
    )
    return index


def _compute_run_lengths(syllables) -> list[int]:
    """
    Computes per-frame run-length durations from a syllable sequence.
    Frame i gets the number of consecutive frames sharing the same state.
    """
    n = len(syllables)
    durations = [1] * n
    # Forward scan: for each run, assign its length to all frames in the run
    i = 0
    while i < n:
        j = i
        while j < n and syllables[j] == syllables[i]:
            j += 1
        run_len = j - i
        for k in range(i, j):
            durations[k] = run_len
        i = j
    return durations


# ---------------------------------------------------------------------------
# Standalone MoSeq parser
# ---------------------------------------------------------------------------


def parse_moseq(
    results_path: str | Path,
    sensor_id: str,
    taxon: str,
    base_timestamp: str,
    coordinates: list[float],
    fps: float = 30.0,
    every_nth: int = 1,
    recording_name: str | None = None,
    model_name: str = "keypoint_moseq",
) -> Iterator[dict[str, Any]]:
    """
    Parses a Keypoint-MoSeq results pickle and yields IngestContract payloads.

    Produces presence + syllable records without keypoint arrays. Use when
    you only have the MoSeq pickle and need to submit behavioral state data
    independently of the full DLC keypoint stream.

    Args:
        results_path:    Path to the MoSeq .pkl file.
        sensor_id:       Camera trap sensor identifier.
        taxon:           Darwin Core scientific name.
        base_timestamp:  ISO-8601 UTC timestamp of frame 0.
        coordinates:     [latitude, longitude] of the camera trap.
        fps:             Video frame rate (default 30.0).
        every_nth:       Submit every Nth frame (default 1).
        recording_name:  Specific recording in a multi-recording pickle.
        model_name:      Model name for PROV-O provenance.

    Yields:
        IngestContract-compatible dict per selected frame.
    """
    syllable_index = load_syllable_index(results_path, recording_name)

    ts_normalised = base_timestamp.strip().replace("Z", "+00:00")
    base_dt = datetime.fromisoformat(ts_normalised)
    if base_dt.tzinfo is None:
        base_dt = base_dt.replace(tzinfo=timezone.utc)
    base_dt = base_dt.astimezone(timezone.utc)

    frame_indices = sorted(syllable_index.keys())

    for frame_idx in frame_indices:
        if frame_idx % every_nth != 0:
            continue

        syl_id, syl_dur = syllable_index[frame_idx]
        frame_ts = base_dt + timedelta(seconds=frame_idx / fps)

        yield {
            "sensor_id":            sensor_id,
            "timestamp":            frame_ts.isoformat(),
            "taxon":                taxon,
            "coordinates":          coordinates,
            "confidence":           0.85,   # MoSeq does not produce confidence scores
            "model_name":           model_name,
            "source_type":          "AI_INFERENCE",
            "moseq_syllable_id":    syl_id,
            "moseq_duration_frames": syl_dur,
        }


def list_recordings(results_path: str | Path) -> list[str]:
    """
    Returns the list of recording names in a MoSeq results pickle.

    Useful for inspecting multi-session pickle files before parsing.
    """
    path = Path(results_path)
    raw = _load_pickle(path)
    return [
        k for k, v in raw.items()
        if isinstance(v, dict) and "syllable" in v
    ] or (["default"] if "syllable" in raw else [])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse Keypoint-MoSeq results and submit to Epigraph."
    )
    parser.add_argument("--file", required=True, help="Path to MoSeq .pkl results file")
    parser.add_argument("--list-recordings", action="store_true",
                        help="List recording names and exit")
    parser.add_argument("--recording", default=None, help="Recording name in multi-session pickle")
    parser.add_argument("--sensor", help="Camera trap sensor ID")
    parser.add_argument("--taxon", default="Sus scrofa")
    parser.add_argument("--base-timestamp", help="ISO-8601 UTC timestamp of frame 0")
    parser.add_argument("--coordinates", nargs=2, type=float, metavar=("LAT", "LON"))
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--every-nth", type=int, default=1)
    parser.add_argument("--model-name", default="keypoint_moseq")
    parser.add_argument("--api-url", default=os.environ.get("Epigraph_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("Epigraph_API_KEY", "ev_live_dev_key"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list_recordings:
        recordings = list_recordings(args.file)
        print(f"Recordings in {args.file}:")
        for r in recordings:
            print(f"  {r}")
        sys.exit(0)

    if not all([args.sensor, args.base_timestamp, args.coordinates]):
        parser.error("--sensor, --base-timestamp, and --coordinates are required for submission.")

    import http.client, json, urllib.parse

    submitted = errors = 0
    for payload in parse_moseq(
        results_path=args.file,
        sensor_id=args.sensor,
        taxon=args.taxon,
        base_timestamp=args.base_timestamp,
        coordinates=args.coordinates,
        fps=args.fps,
        every_nth=args.every_nth,
        recording_name=args.recording,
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
            http.client.HTTPSConnection(host, port, timeout=15)
            if use_ssl else
            http.client.HTTPConnection(host, port, timeout=15)
        )
        try:
            conn.request("POST", "/v1/observation/log", body=body, headers=headers)
            resp = conn.getresponse(); resp.read()
            if resp.status == 202:
                submitted += 1
            else:
                errors += 1
        except Exception as exc:
            errors += 1
            if errors <= 5:
                logger.warning("Request failed: %s", exc)
        finally:
            conn.close()

    print(f"Complete: submitted={submitted} errors={errors}")


if __name__ == "__main__":
    main()
