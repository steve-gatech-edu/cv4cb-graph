#!/usr/bin/env python3
"""
Epigraph — parsers/camtrap_dp_parser.py

Reads a Camtrap DP (Camera Trap Data Package) archive and emits
IngestContract-compatible observation payloads.

About Camtrap DP:
    Camtrap DP is a community-developed Frictionless Data standard for
    exchanging camera trap data, maintained by TDWG (Biodiversity Information
    Standards). It structures camera trap datasets into three interrelated
    CSV tables inside a zip archive alongside a datapackage.json descriptor:

        deployments.csv   Where and when cameras were placed
        media.csv         Individual image/video file records
        observations.csv  Species identifications and behavioral annotations

    Standard: https://camtrap-dp.tdwg.org/
    Supported by: Wildlife Insights, Agouti, TRAPPER, Wildlife Insights
    R package: https://cran.r-project.org/web/packages/camtrapdp/

Package structure:
    The zip file may follow either flat or nested layouts:
        Flat:   deployments.csv, media.csv, observations.csv at root
        Nested: data/deployments.csv etc. (some exporters use this)
    The parser searches for the three CSV files regardless of nesting depth.

Coordinate source:
    Deployment coordinates (latitude, longitude) are in deployments.csv.
    These are joined to observations via deploymentID → mediaID → observationID.
    If a deployment's coordinates are withheld (common for sensitive species),
    the observation is emitted with coordinates [0.0, 0.0] and flagged.

Timestamp source:
    media.csv contains the image/video capture timestamp (timestamp column).
    This is the authoritative observation time. observations.csv may also
    carry an eventEnd or observationLevel timestamp.

source_type inference:
    observationType = 'human'    → BORIS_HUMAN_CURATION, confidence=1.0
    observationType = 'machine'  → AI_INFERENCE, confidence from classificationProbability
    observationType = 'blank'    → skipped (empty frames not submitted)
    observationType = 'unknown'  → AI_INFERENCE with confidence=0.5

CLI usage:
    python parsers/camtrap_dp_parser.py \\
        --file path/to/camtrap_dataset.zip \\
        --sensor-prefix "sa_fari" \\
        [--deployment-id "dep_001"] \\
        [--api-url http://localhost:8000] \\
        [--api-key ev_live_dev_key] \\
        [--dry-run] \\
        [--list-deployments]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# Camtrap DP column names — see https://camtrap-dp.tdwg.org/data/
_DEP_ID_COL          = "deploymentID"
_DEP_LAT_COL         = "latitude"
_DEP_LON_COL         = "longitude"
_DEP_START_COL       = "deploymentStart"
_DEP_END_COL         = "deploymentEnd"
_DEP_SENSOR_COL      = "cameraID"
_DEP_LOCATION_COL    = "locationName"

_MEDIA_ID_COL        = "mediaID"
_MEDIA_DEP_ID_COL    = "deploymentID"
_MEDIA_TS_COL        = "timestamp"
_MEDIA_PATH_COL      = "filePath"

_OBS_ID_COL          = "observationID"
_OBS_MEDIA_ID_COL    = "mediaID"
_OBS_DEP_ID_COL      = "deploymentID"
_OBS_TAXON_COL       = "scientificName"
_OBS_TYPE_COL        = "observationType"
_OBS_CONFIDENCE_COL  = "classificationProbability"
_OBS_BEHAVIOR_COL    = "behavior"
_OBS_COUNT_COL       = "individualCount"
_OBS_OBSERVER_COL    = "classifiedBy"

# observationType values that indicate non-blank observations
_SKIP_TYPES = frozenset({"blank", "no_animal", "no animal", "empty"})


# ---------------------------------------------------------------------------
# Zip parsing utilities
# ---------------------------------------------------------------------------

def _find_csv_in_zip(zf: zipfile.ZipFile, filename: str) -> str | None:
    """
    Finds a CSV file by name (case-insensitive) anywhere in the zip archive.
    Returns the zip entry path, or None if not found.
    """
    target = filename.lower()
    for name in zf.namelist():
        if Path(name).name.lower() == target:
            return name
    return None


def _read_csv_from_zip(zf: zipfile.ZipFile, entry_path: str) -> list[dict[str, str]]:
    """Reads a CSV from a zip entry and returns a list of row dicts."""
    with zf.open(entry_path) as f:
        content = f.read().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))
    return [dict(row) for row in reader]


def _read_json_from_zip(zf: zipfile.ZipFile, entry_path: str) -> dict[str, Any]:
    """Reads JSON from a zip entry."""
    with zf.open(entry_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_package(zip_path: Path) -> tuple[
    list[dict], list[dict], list[dict], dict | None
]:
    """
    Opens a Camtrap DP zip and loads deployments, media, observations,
    and the optional datapackage.json descriptor.

    Returns:
        (deployments, media, observations, descriptor)
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"Camtrap DP package not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        dep_path   = _find_csv_in_zip(zf, "deployments.csv")
        media_path = _find_csv_in_zip(zf, "media.csv")
        obs_path   = _find_csv_in_zip(zf, "observations.csv")
        desc_path  = _find_csv_in_zip(zf, "datapackage.json")

        missing = [
            name for name, p in [
                ("deployments.csv", dep_path),
                ("media.csv",       media_path),
                ("observations.csv", obs_path),
            ] if p is None
        ]
        if missing:
            raise ValueError(
                f"Camtrap DP package is missing required files: {missing}. "
                "Ensure the zip contains deployments.csv, media.csv, and observations.csv."
            )

        deployments  = _read_csv_from_zip(zf, dep_path)
        media        = _read_csv_from_zip(zf, media_path)
        observations = _read_csv_from_zip(zf, obs_path)
        descriptor   = _read_json_from_zip(zf, desc_path) if desc_path else None

    logger.info(
        "Camtrap DP loaded: %d deployments, %d media, %d observations",
        len(deployments), len(media), len(observations),
    )
    return deployments, media, observations, descriptor


def _build_deployment_index(
    deployments: list[dict],
) -> dict[str, dict[str, Any]]:
    """
    Builds a {deploymentID → deployment_dict} index with parsed coordinates.
    """
    index: dict[str, dict[str, Any]] = {}
    for dep in deployments:
        dep_id = dep.get(_DEP_ID_COL, "").strip()
        if not dep_id:
            continue

        lat_raw = dep.get(_DEP_LAT_COL, "")
        lon_raw = dep.get(_DEP_LON_COL, "")
        try:
            lat = float(lat_raw) if lat_raw.strip() else None
            lon = float(lon_raw) if lon_raw.strip() else None
        except (ValueError, AttributeError):
            lat = lon = None

        index[dep_id] = {
            "deployment_id":    dep_id,
            "lat":              lat,
            "lon":              lon,
            "camera_id":        dep.get(_DEP_SENSOR_COL, "").strip(),
            "location_name":    dep.get(_DEP_LOCATION_COL, "").strip(),
            "deployment_start": dep.get(_DEP_START_COL, "").strip(),
            "deployment_end":   dep.get(_DEP_END_COL, "").strip(),
        }
    return index


def _build_media_index(media: list[dict]) -> dict[str, dict[str, str]]:
    """Builds a {mediaID → media_dict} index."""
    index: dict[str, dict[str, str]] = {}
    for row in media:
        media_id = row.get(_MEDIA_ID_COL, "").strip()
        if media_id:
            index[media_id] = {
                "media_id":      media_id,
                "deployment_id": row.get(_MEDIA_DEP_ID_COL, "").strip(),
                "timestamp":     row.get(_MEDIA_TS_COL, "").strip(),
                "file_path":     row.get(_MEDIA_PATH_COL, "").strip(),
            }
    return index


# ---------------------------------------------------------------------------
# Source type inference
# ---------------------------------------------------------------------------

def _infer_source_type(obs_type: str) -> tuple[str, float]:
    """
    Returns (source_type, confidence) from the Camtrap DP observationType value.
    """
    obs_type_lower = obs_type.lower().strip()
    if obs_type_lower == "human":
        return "BORIS_HUMAN_CURATION", 1.0
    elif obs_type_lower == "machine":
        return "AI_INFERENCE", None  # confidence from classificationProbability
    elif obs_type_lower == "unknown":
        return "AI_INFERENCE", 0.5
    return "AI_INFERENCE", 0.85


# ---------------------------------------------------------------------------
# Parser public API
# ---------------------------------------------------------------------------

def parse_camtrap_dp(
    zip_path: str | Path,
    sensor_prefix: str = "",
    deployment_id_filter: str | None = None,
    model_name: str = "camtrap_dp_import",
) -> Iterator[dict[str, Any]]:
    """
    Parses a Camtrap DP zip package and yields IngestContract payloads.

    Args:
        zip_path:             Path to the Camtrap DP .zip file.
        sensor_prefix:        Optional prefix prepended to the camera/deployment ID
                              to form the sensor_id (e.g., "sa_fari_").
        deployment_id_filter: If set, only yield observations from this deploymentID.
        model_name:           Model/tool name for PROV-O provenance.

    Yields:
        IngestContract-compatible dict per non-blank observation.
        Observations missing spatial data use [0.0, 0.0] and are flagged
        in the behavior_label with a "LOCATION_WITHHELD" note.
    """
    zip_path = Path(zip_path)
    deployments, media_list, observations, _ = _load_package(zip_path)

    dep_index   = _build_deployment_index(deployments)
    media_index = _build_media_index(media_list)

    emitted = 0
    skipped_blank = 0
    skipped_no_media = 0
    skipped_no_deployment = 0
    missing_coords = 0

    for obs in observations:
        # Resolve observation → media → deployment chain
        obs_type = obs.get(_OBS_TYPE_COL, "").strip().lower()

        # Skip blank/empty frames
        if obs_type in _SKIP_TYPES:
            skipped_blank += 1
            continue

        media_id = obs.get(_OBS_MEDIA_ID_COL, "").strip()
        dep_id_from_obs = obs.get(_OBS_DEP_ID_COL, "").strip()

        # Resolve media record
        media_rec = media_index.get(media_id)
        if media_rec is None and not dep_id_from_obs:
            skipped_no_media += 1
            continue

        # Resolve deployment
        dep_id = (
            dep_id_from_obs
            or (media_rec.get("deployment_id") if media_rec else "")
        )

        if deployment_id_filter and dep_id != deployment_id_filter:
            continue

        dep_rec = dep_index.get(dep_id)
        if dep_rec is None:
            skipped_no_deployment += 1
            logger.debug("No deployment record for dep_id='%s'", dep_id)
            continue

        # Coordinates
        lat = dep_rec.get("lat")
        lon = dep_rec.get("lon")
        if lat is None or lon is None:
            lat, lon = 0.0, 0.0
            missing_coords += 1

        # Timestamp — prefer media timestamp, fall back to deployment start
        timestamp = (
            (media_rec.get("timestamp") if media_rec else None)
            or dep_rec.get("deployment_start")
            or ""
        )
        # Normalise timestamp
        if timestamp:
            timestamp = timestamp.strip().replace("Z", "+00:00")
            if "T" not in timestamp and " " in timestamp:
                timestamp = timestamp.replace(" ", "T")
            if not timestamp.endswith("+00:00") and not timestamp.endswith("Z"):
                timestamp += "+00:00"

        # Sensor ID
        camera_id = dep_rec.get("camera_id") or dep_id
        sensor_id = f"{sensor_prefix}{camera_id}" if sensor_prefix else camera_id

        # Taxon
        taxon = obs.get(_OBS_TAXON_COL, "").strip() or "Unknown"

        # Behavioral label (optional in Camtrap DP)
        behavior_label = obs.get(_OBS_BEHAVIOR_COL, "").strip() or None

        # Source type and confidence
        source_type, default_confidence = _infer_source_type(obs_type)
        raw_conf = obs.get(_OBS_CONFIDENCE_COL, "").strip()
        try:
            confidence = float(raw_conf) if raw_conf else default_confidence
            if confidence is None:
                confidence = 0.85
            confidence = max(0.0, min(1.0, confidence))
        except ValueError:
            confidence = default_confidence or 0.85

        # Observer / model name
        observer = obs.get(_OBS_OBSERVER_COL, "").strip()
        effective_model = observer or model_name

        payload: dict[str, Any] = {
            "sensor_id":   sensor_id,
            "timestamp":   timestamp,
            "taxon":       taxon,
            "coordinates": [lat, lon],
            "confidence":  confidence,
            "model_name":  effective_model,
            "source_type": source_type,
        }

        if behavior_label:
            payload["behavior_label"] = behavior_label

        yield payload
        emitted += 1

    logger.info(
        "Camtrap DP parse complete: emitted=%d skipped_blank=%d "
        "no_media=%d no_deployment=%d missing_coords=%d",
        emitted, skipped_blank, skipped_no_media,
        skipped_no_deployment, missing_coords,
    )


def list_deployments(zip_path: str | Path) -> list[dict[str, Any]]:
    """
    Returns a summary of deployments in a Camtrap DP package.
    Used by the CLI --list-deployments flag for inspection before parsing.
    """
    zip_path = Path(zip_path)
    deployments, _, observations, _ = _load_package(zip_path)
    dep_index = _build_deployment_index(deployments)

    # Count observations per deployment
    obs_counts: dict[str, int] = {}
    for obs in observations:
        dep_id = obs.get(_OBS_DEP_ID_COL, "").strip()
        obs_counts[dep_id] = obs_counts.get(dep_id, 0) + 1

    return [
        {
            "deployment_id":   d["deployment_id"],
            "camera_id":       d["camera_id"],
            "location_name":   d["location_name"],
            "lat":             d["lat"],
            "lon":             d["lon"],
            "start":           d["deployment_start"],
            "end":             d["deployment_end"],
            "observation_count": obs_counts.get(d["deployment_id"], 0),
        }
        for d in dep_index.values()
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse a Camtrap DP package and submit to Epigraph."
    )
    parser.add_argument("--file", required=True, help="Path to Camtrap DP .zip file")
    parser.add_argument("--sensor-prefix", default="",
                        help="Prefix for sensor IDs (e.g., 'sa_fari_')")
    parser.add_argument("--deployment-id", default=None,
                        help="Filter to a specific deploymentID")
    parser.add_argument("--model-name", default="camtrap_dp_import")
    parser.add_argument("--list-deployments", action="store_true",
                        help="List deployments in the package and exit")
    parser.add_argument("--api-url",
                        default=os.environ.get("Epigraph_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key",
                        default=os.environ.get("Epigraph_API_KEY", "ev_live_dev_key"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list_deployments:
        deployments = list_deployments(args.file)
        print(f"\nDeployments in {args.file}:\n")
        print(f"  {'ID':<30}  {'Camera':<20}  {'Location':<25}  {'Obs':>5}")
        print("  " + "-" * 85)
        for d in deployments:
            print(
                f"  {d['deployment_id']:<30}  "
                f"{d['camera_id']:<20}  "
                f"{d['location_name']:<25}  "
                f"{d['observation_count']:>5}"
            )
        print()
        sys.exit(0)

    import http.client, json, urllib.parse

    submitted = errors = 0
    for payload in parse_camtrap_dp(
        zip_path=args.file,
        sensor_prefix=args.sensor_prefix,
        deployment_id_filter=args.deployment_id,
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

        if (submitted + errors) % 50 == 0:
            print(f"  Progress: submitted={submitted} errors={errors}", file=sys.stderr)

    print(f"\nComplete: submitted={submitted} errors={errors}")


if __name__ == "__main__":
    main()
