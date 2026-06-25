#!/usr/bin/env python3
"""
Epigraph — parsers/deeplabcut_parser.py

Reads DeepLabCut (DLC) or SuperAnimal pose estimation output files and emits
a stream of IngestContract-compatible dicts, one per video frame.

DeepLabCut output formats:
    DLC writes results in two formats:
      - HDF5 (.h5): Multi-level column index with (scorer, bodypart, coordinate)
        hierarchy. One row per frame. The standard output for full runs.
      - CSV (.csv): Same data as HDF5, written as a flat CSV with a three-row
        header (scorer, bodypart, x/y/likelihood).

    Both formats are supported. The parser auto-detects format from file extension.

    SuperAnimal outputs follow the same format as standard DLC — use this same
    parser for SuperAnimal-Quadruped model outputs.

Column structure (HDF5):
    The HDF5 file has a pandas MultiIndex with three levels:
        Level 0: scorer (model name, e.g., "DLC_resnet50_SusScrofaJun13")
        Level 1: bodypart (e.g., "snout", "left_ear")
        Level 2: coordinate (x, y, likelihood)

    Access pattern:
        df[scorer][bodypart]["x"]         → float column
        df[scorer][bodypart]["likelihood"] → float column

Combined DLC + MoSeq:
    Pass a moseq_results_path to merge Keypoint-MoSeq syllable states into the
    per-frame payload. The moseq_parser module handles the MoSeq loading;
    this parser calls it internally when the path is provided.

CLI usage:
    python parsers/deeplabcut_parser.py \\
        --file path/to/output.h5 \\
        --sensor sa_fari_cam_04 \\
        --taxon "Sus scrofa" \\
        --base-timestamp 2026-06-13T12:00:00Z \\
        --coordinates -2.1543 34.6821 \\
        --fps 30 \\
        --api-url http://localhost:8000 \\
        --api-key ev_live_dev_key \\
        [--moseq-results path/to/moseq_results.pkl] \\
        [--dry-run] \\
        [--every-nth 5]

    --every-nth N: Submit only every Nth frame to reduce volume when FPS
                   is high. Default 1 (every frame).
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


# ---------------------------------------------------------------------------
# Frame payload assembly
# ---------------------------------------------------------------------------


def _make_frame_payload(
    frame_idx: int,
    fps: float,
    base_dt: datetime,
    sensor_id: str,
    taxon: str,
    coordinates: list[float],
    model_name: str,
    keypoints: list[dict[str, Any]],
    moseq_syllable_id: int | None = None,
    moseq_duration_frames: int | None = None,
    behavior_label: str | None = None,
) -> dict[str, Any]:
    """Constructs a single IngestContract-compatible payload dict for one frame."""
    frame_ts = base_dt + timedelta(seconds=frame_idx / fps)
    payload: dict[str, Any] = {
        "sensor_id":   sensor_id,
        "timestamp":   frame_ts.isoformat(),
        "taxon":       taxon,
        "coordinates": coordinates,
        "confidence":  _mean_likelihood(keypoints),
        "model_name":  model_name,
        "source_type": "AI_INFERENCE",
        "keypoints":   keypoints,
    }
    if behavior_label:
        payload["behavior_label"] = behavior_label
    if moseq_syllable_id is not None:
        payload["moseq_syllable_id"] = moseq_syllable_id
    if moseq_duration_frames is not None:
        payload["moseq_duration_frames"] = moseq_duration_frames
    return payload


def _mean_likelihood(keypoints: list[dict[str, Any]]) -> float:
    """Overall confidence = mean of individual keypoint likelihoods."""
    if not keypoints:
        return 0.0
    likelihoods = [
        float(kp.get("likelihood", 0.0)) for kp in keypoints
        if kp.get("likelihood") is not None
    ]
    return round(sum(likelihoods) / len(likelihoods), 4) if likelihoods else 0.0


# ---------------------------------------------------------------------------
# HDF5 parser
# ---------------------------------------------------------------------------


def _parse_h5(
    path: Path,
    sensor_id: str,
    taxon: str,
    base_dt: datetime,
    coordinates: list[float],
    fps: float,
    every_nth: int,
    moseq_syllables: dict[int, tuple[int, int]] | None,
) -> Iterator[dict[str, Any]]:
    """
    Parses a DLC HDF5 output file and yields per-frame payload dicts.

    Args:
        moseq_syllables: Dict mapping frame_idx → (syllable_id, duration_frames).
                         None if no MoSeq data provided.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(
            "pandas is required to read DLC HDF5 files. "
            "Install with: pip install pandas tables"
        )

    try:
        df = pd.read_hdf(str(path), key="df_with_missing")
    except KeyError:
        df = pd.read_hdf(str(path))

    # Extract scorer name from the top-level column index
    scorer = df.columns.get_level_values(0).unique()[0]
    bodyparts = df[scorer].columns.get_level_values(0).unique().tolist()
    model_name = str(scorer)

    logger.info(
        "DLC HDF5: scorer=%s bodyparts=%d frames=%d",
        scorer, len(bodyparts), len(df),
    )

    for frame_idx in range(0, len(df), every_nth):
        row = df.iloc[frame_idx]
        keypoints: list[dict[str, Any]] = []

        for bp in bodyparts:
            try:
                x = float(row[scorer][bp]["x"])
                y = float(row[scorer][bp]["y"])
                likelihood = float(row[scorer][bp]["likelihood"])
            except (KeyError, TypeError, ValueError):
                continue
            keypoints.append({
                "name":       bp,
                "coords":     [round(x, 2), round(y, 2)],
                "likelihood": round(likelihood, 4),
            })

        moseq_id, moseq_dur = None, None
        if moseq_syllables and frame_idx in moseq_syllables:
            moseq_id, moseq_dur = moseq_syllables[frame_idx]

        yield _make_frame_payload(
            frame_idx=frame_idx,
            fps=fps,
            base_dt=base_dt,
            sensor_id=sensor_id,
            taxon=taxon,
            coordinates=coordinates,
            model_name=model_name,
            keypoints=keypoints,
            moseq_syllable_id=moseq_id,
            moseq_duration_frames=moseq_dur,
        )


# ---------------------------------------------------------------------------
# CSV parser
# ---------------------------------------------------------------------------


def _parse_csv(
    path: Path,
    sensor_id: str,
    taxon: str,
    base_dt: datetime,
    coordinates: list[float],
    fps: float,
    every_nth: int,
    moseq_syllables: dict[int, tuple[int, int]] | None,
) -> Iterator[dict[str, Any]]:
    """
    Parses a DLC CSV output file and yields per-frame payload dicts.

    DLC CSV files have three header rows:
        Row 0: scorer (repeated across all columns)
        Row 1: bodypart names (repeated for x, y, likelihood)
        Row 2: coordinate types (x, y, likelihood)
        Row 3+: data rows, first column is frame index
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 4:
        raise ValueError(f"DLC CSV at {path} has fewer than 4 rows — unexpected format.")

    scorer_row = rows[0]
    bodypart_row = rows[1]
    coord_row = rows[2]
    model_name = scorer_row[1] if len(scorer_row) > 1 else path.stem

    # Build column index: list of (bodypart, coord) tuples, skipping first col
    col_index = list(zip(bodypart_row[1:], coord_row[1:]))

    # Group columns by bodypart
    bodypart_cols: dict[str, dict[str, int]] = {}
    for col_pos, (bp, coord) in enumerate(col_index):
        if bp not in bodypart_cols:
            bodypart_cols[bp] = {}
        bodypart_cols[bp][coord] = col_pos + 1  # +1 for frame idx column

    logger.info(
        "DLC CSV: scorer=%s bodyparts=%d frames=%d",
        model_name, len(bodypart_cols), len(rows) - 3,
    )

    data_rows = rows[3:]
    for frame_idx, row in enumerate(data_rows):
        if frame_idx % every_nth != 0:
            continue
        if not row:
            continue

        keypoints: list[dict[str, Any]] = []
        for bp, cols in bodypart_cols.items():
            try:
                x = float(row[cols["x"]])
                y = float(row[cols["y"]])
                likelihood = float(row[cols["likelihood"]])
            except (IndexError, KeyError, ValueError):
                continue
            keypoints.append({
                "name":       bp,
                "coords":     [round(x, 2), round(y, 2)],
                "likelihood": round(likelihood, 4),
            })

        moseq_id, moseq_dur = None, None
        if moseq_syllables and frame_idx in moseq_syllables:
            moseq_id, moseq_dur = moseq_syllables[frame_idx]

        yield _make_frame_payload(
            frame_idx=frame_idx,
            fps=fps,
            base_dt=base_dt,
            sensor_id=sensor_id,
            taxon=taxon,
            coordinates=coordinates,
            model_name=model_name,
            keypoints=keypoints,
            moseq_syllable_id=moseq_id,
            moseq_duration_frames=moseq_dur,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_deeplabcut(
    file_path: str | Path,
    sensor_id: str,
    taxon: str,
    base_timestamp: str,
    coordinates: list[float],
    fps: float = 30.0,
    every_nth: int = 1,
    moseq_results_path: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Parses a DeepLabCut output file and yields IngestContract payload dicts.

    Args:
        file_path:          Path to the DLC output (.h5 or .csv).
        sensor_id:          Camera trap identifier.
        taxon:              Darwin Core scientific name.
        base_timestamp:     ISO-8601 UTC timestamp of the first video frame.
        coordinates:        [latitude, longitude] of the camera trap.
        fps:                Video frame rate (default 30.0).
        every_nth:          Submit only every Nth frame (default 1).
        moseq_results_path: Optional path to a Keypoint-MoSeq results pickle.
                            When provided, MoSeq syllable data is merged.

    Yields:
        IngestContract-compatible dict for each selected frame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"DLC output file not found: {path}")

    # Parse base timestamp
    ts_normalised = base_timestamp.strip().replace("Z", "+00:00")
    base_dt = datetime.fromisoformat(ts_normalised)
    if base_dt.tzinfo is None:
        base_dt = base_dt.replace(tzinfo=timezone.utc)
    base_dt = base_dt.astimezone(timezone.utc)

    # Load MoSeq syllables if provided
    moseq_syllables: dict[int, tuple[int, int]] | None = None
    if moseq_results_path:
        from parsers.moseq_parser import load_syllable_index
        moseq_syllables = load_syllable_index(moseq_results_path)
        logger.info("Loaded %d MoSeq syllable frames.", len(moseq_syllables))

    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        yield from _parse_h5(
            path, sensor_id, taxon, base_dt, coordinates,
            fps, every_nth, moseq_syllables,
        )
    elif suffix == ".csv":
        yield from _parse_csv(
            path, sensor_id, taxon, base_dt, coordinates,
            fps, every_nth, moseq_syllables,
        )
    else:
        raise ValueError(
            f"Unsupported DLC file format: {suffix}. Expected .h5 or .csv."
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _submit_payloads(payloads: Iterator[dict], api_url: str, api_key: str, dry_run: bool) -> None:
    """Submits a stream of payloads to the API gateway."""
    import http.client, json, urllib.parse

    submitted = 0
    errors = 0

    for payload in payloads:
        if dry_run:
            print(json.dumps(payload, indent=2))
            submitted += 1
            continue

        parsed = urllib.parse.urlparse(api_url)
        use_ssl = parsed.scheme == "https"
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if use_ssl else 8000)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Epigraph-Key": api_key,
            "Content-Length": str(len(body)),
        }
        conn = (
            http.client.HTTPSConnection(host, port, timeout=15)
            if use_ssl
            else http.client.HTTPConnection(host, port, timeout=15)
        )
        try:
            conn.request("POST", "/v1/observation/log", body=body, headers=headers)
            resp = conn.getresponse()
            resp.read()
            if resp.status == 202:
                submitted += 1
            else:
                errors += 1
                if errors <= 5:
                    logger.warning("HTTP %d for frame payload", resp.status)
        except Exception as exc:
            errors += 1
            if errors <= 5:
                logger.warning("Request failed: %s", exc)
        finally:
            conn.close()

        if (submitted + errors) % 100 == 0:
            print(f"  Progress: submitted={submitted} errors={errors}", file=sys.stderr)

    print(f"\nComplete: submitted={submitted} errors={errors}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse a DeepLabCut output file and submit to Epigraph."
    )
    parser.add_argument("--file", required=True, help="Path to DLC .h5 or .csv file")
    parser.add_argument("--sensor", required=True, help="Camera trap sensor ID")
    parser.add_argument("--taxon", default="Sus scrofa", help="Scientific name")
    parser.add_argument("--base-timestamp", required=True, help="ISO-8601 UTC timestamp of frame 0")
    parser.add_argument("--coordinates", nargs=2, type=float, required=True,
                        metavar=("LAT", "LON"))
    parser.add_argument("--fps", type=float, default=30.0, help="Video frame rate")
    parser.add_argument("--every-nth", type=int, default=1, help="Submit every Nth frame")
    parser.add_argument("--moseq-results", default=None, help="Path to MoSeq .pkl results")
    parser.add_argument("--api-url", default=os.environ.get("Epigraph_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("Epigraph_API_KEY", "ev_live_dev_key"))
    parser.add_argument("--dry-run", action="store_true", help="Print payloads, don't submit")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    payloads = parse_deeplabcut(
        file_path=args.file,
        sensor_id=args.sensor,
        taxon=args.taxon,
        base_timestamp=args.base_timestamp,
        coordinates=args.coordinates,
        fps=args.fps,
        every_nth=args.every_nth,
        moseq_results_path=args.moseq_results,
    )

    _submit_payloads(payloads, args.api_url, args.api_key, args.dry_run)


if __name__ == "__main__":
    main()
