#!/usr/bin/env python3
"""
Epigraph — export/lila_coco.py

Generates a LILA.science-compatible COCO Camera Traps JSON manifest from
the Epigraph Neo4j knowledge graph.

About LILA.science:
    LILA (Labeled Information Library of Alexandria) is an open-science
    repository of labeled camera trap datasets used to benchmark wildlife
    computer vision models. It is led by AI for Earth / Microsoft Research
    and accepts submissions in the COCO Camera Traps format.

    Repository: https://lila.science/
    Format FAQ: https://lila.science/faq/

COCO Camera Traps format:
    An extension of the Microsoft COCO object detection format. The JSON
    manifest contains four top-level arrays:

    info        — Dataset metadata (description, version, contributor, date)

    images[]    — One entry per image/frame, with fields:
                    id, file_name, width, height, location,
                    datetime, seq_id, frame_num

    annotations[] — One entry per detection event, with fields:
                    id, image_id, category_id, bbox, sequence_level_annotation
                    bbox format: [x_min, y_min, width, height] in raw pixels

    categories[]  — Species vocabulary: [{id, name}, ...]

Bounding box conventions:
    LILA requires pixel-space bounding boxes [x_min, y_min, width, height].
    Epigraph stores keypoint pixel coordinates but not bounding boxes.
    When keypoint data is present, a bounding box is estimated from the
    extreme keypoint coordinates (min/max x,y). When absent, a full-frame
    placeholder is used (requires downstream correction if exact boxes matter).

Empty frames:
    Empty (blank) frames are highly valued by LILA for background subtraction
    model training. Observations are submitted as detections; the pipeline
    does not currently export blank frames. Add blank frame records manually
    from camera trap batches that contained no detections before submission.

Usage:
    python export/lila_coco.py \\
        --output outputs/lila_manifest.json \\
        [--dataset-name "Epigraph SA-FARI Sus scrofa 2026"] \\
        [--contributor "Your Institution"] \\
        [--taxon "Sus scrofa"] \\
        [--image-width 1920] [--image-height 1080] \\
        [--limit 50000] \\
        [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_OUTPUT = Path(os.environ.get("Epigraph_EXPORT_DIR", "outputs")) / "lila_manifest.json"
_WKT_POINT_RE = re.compile(r"POINT\s*\(\s*([+-]?\d+\.?\d*)\s+([+-]?\d+\.?\d*)\s*\)", re.I)

# ---------------------------------------------------------------------------
# Cypher queries
# ---------------------------------------------------------------------------

_QUERY_OBSERVATIONS = """
MATCH (obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
OPTIONAL MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs)
WHERE ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
RETURN
    obs.uri                      AS obs_uri,
    obs.DWC__scientificName      AS taxon,
    obs.sosa__resultTime         AS timestamp,
    obs.EX__moseqSyllableId      AS moseq_syllable_id,
    obs.EX__sourceType           AS source_type,
    sensor.uri                   AS sensor_uri,
    geo.geo__asWKT               AS wkt
ORDER BY obs.sosa__resultTime ASC
LIMIT $limit
"""

_QUERY_KEYPOINTS = """
MATCH (obs:SOSA__Observation {uri: $obs_uri})-[:EX__hasKeypoint]->(kp:EX__Keypoint)
RETURN kp.EX__pixelX AS x, kp.EX__pixelY AS y
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_wkt(wkt: str | None) -> tuple[float, float] | None:
    if not wkt:
        return None
    m = _WKT_POINT_RE.match(wkt.strip())
    if not m:
        return None
    return float(m.group(2)), float(m.group(1))  # lat, lon (note: WKT is lon lat)


def _format_datetime(ts: str | None) -> str:
    """Formats timestamp as LILA-required 'YYYY-MM-DD HH:MM:SS.mmm' format."""
    if not ts:
        return ""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S.000")
    except (ValueError, AttributeError):
        return ts or ""


def _sensor_label(sensor_uri: str | None) -> str:
    if not sensor_uri:
        return "unknown_location"
    return sensor_uri.split("/")[-1].replace("sensor_", "")


def _obs_id(obs_uri: str | None) -> str:
    if not obs_uri:
        return "unknown_obs"
    return obs_uri.split("/")[-1]


def _estimate_bbox(
    keypoints: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> list[float]:
    """
    Estimates a bounding box from keypoint pixel coordinates.
    Returns [x_min, y_min, width, height] in pixel space.
    Falls back to full-frame bbox when no keypoint data is available.
    """
    valid_x = [kp["x"] for kp in keypoints if kp.get("x") is not None]
    valid_y = [kp["y"] for kp in keypoints if kp.get("y") is not None]

    if not valid_x or not valid_y:
        return [0.0, 0.0, float(image_width), float(image_height)]

    x_min = max(0.0, min(valid_x) - 20)
    y_min = max(0.0, min(valid_y) - 20)
    x_max = min(float(image_width), max(valid_x) + 20)
    y_max = min(float(image_height), max(valid_y) + 20)

    return [
        round(x_min, 1),
        round(y_min, 1),
        round(x_max - x_min, 1),
        round(y_max - y_min, 1),
    ]


# ---------------------------------------------------------------------------
# Sequence grouping
# ---------------------------------------------------------------------------


def _group_into_sequences(
    records: list[dict[str, Any]],
    gap_seconds: float = 10.0,
) -> dict[str, tuple[str, int]]:
    """
    Groups consecutive observations from the same sensor into sequences.
    Observations within gap_seconds of each other form one sequence.

    Returns:
        Dict mapping obs_uri → (seq_id, frame_num_within_sequence).
    """
    # Sort by sensor + timestamp
    sorted_recs = sorted(
        records,
        key=lambda r: (r.get("sensor_uri") or "", r.get("timestamp") or ""),
    )

    seq_map: dict[str, tuple[str, int]] = {}
    seq_counter = 0
    current_seq_id = ""
    current_seq_start = ""
    current_sensor = ""
    frame_num = 0

    for rec in sorted_recs:
        obs_uri = rec.get("obs_uri", "")
        sensor = rec.get("sensor_uri", "")
        ts = rec.get("timestamp", "")

        # New sequence if sensor changed or time gap exceeded
        new_seq = False
        if sensor != current_sensor:
            new_seq = True
        elif current_seq_start and ts:
            try:
                t_current = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                t_start = datetime.fromisoformat(current_seq_start.replace("Z", "+00:00"))
                if (t_current - t_start).total_seconds() > gap_seconds:
                    new_seq = True
            except ValueError:
                new_seq = True

        if new_seq:
            seq_counter += 1
            current_seq_id = f"seq_{seq_counter:07d}"
            current_seq_start = ts
            current_sensor = sensor
            frame_num = 0
        else:
            frame_num += 1

        seq_map[obs_uri] = (current_seq_id, frame_num)

    return seq_map


# ---------------------------------------------------------------------------
# Export function
# ---------------------------------------------------------------------------


def export_lila_coco(
    output_path: str | Path = _DEFAULT_OUTPUT,
    dataset_name: str = "Epigraph Camera Trap Dataset",
    contributor: str = "Epigraph Project",
    dataset_version: str = "1.0",
    taxon_filter: str | None = None,
    image_width: int = 1920,
    image_height: int = 1080,
    limit: int = 100_000,
    neo4j_client=None,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Exports graph data as a LILA.science COCO Camera Traps JSON manifest.

    Args:
        output_path:     Path for the output JSON file.
        dataset_name:    Human-readable dataset name for the info block.
        contributor:     Contributor name or institution.
        dataset_version: Dataset version string.
        taxon_filter:    Scientific name to filter to, or None for all.
        image_width:     Default image width in pixels (for bbox estimation).
        image_height:    Default image height in pixels.
        limit:           Maximum observations to export.
        neo4j_client:    Existing Neo4jClient, or None to create one.
        dry_run:         If True, print counts without writing files.

    Returns:
        Dict with counts: {images, annotations, categories}.
    """
    if neo4j_client is None:
        from graph.neo4j_client import Neo4jClient
        neo4j_client = Neo4jClient()

    # ---- Query observations ----
    try:
        with neo4j_client._read_session() as session:
            records = session.run(
                _QUERY_OBSERVATIONS, taxon=taxon_filter, limit=limit
            ).data()
    except Exception as exc:
        logger.error("LILA export query failed: %s", exc)
        records = []

    logger.info("LILA export: %d observations queried.", len(records))

    # ---- Build sequence groups ----
    seq_map = _group_into_sequences(records)

    # ---- Build category vocab from distinct taxa ----
    taxa = sorted(set(
        r.get("taxon", "unknown") for r in records if r.get("taxon")
    ))
    category_map = {taxon: idx + 1 for idx, taxon in enumerate(taxa)}
    categories = [{"id": cat_id, "name": name} for name, cat_id in category_map.items()]

    # ---- Build images and annotations arrays ----
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []

    for rec in records:
        obs_uri = rec.get("obs_uri", "")
        obs_id_str = _obs_id(obs_uri)
        sensor_label = _sensor_label(rec.get("sensor_uri"))
        seq_id, frame_num = seq_map.get(obs_uri, ("seq_0000001", 0))

        images.append({
            "id":        obs_id_str,
            "file_name": f"{sensor_label}/{obs_id_str}.jpg",
            "width":     image_width,
            "height":    image_height,
            "location":  sensor_label,
            "datetime":  _format_datetime(rec.get("timestamp")),
            "seq_id":    seq_id,
            "frame_num": frame_num,
        })

        # Fetch keypoints for bbox estimation (only if available)
        kp_data: list[dict] = []
        try:
            with neo4j_client._read_session() as session:
                kp_records = session.run(
                    _QUERY_KEYPOINTS, obs_uri=obs_uri
                ).data()
            kp_data = [
                {"x": float(r["x"]) if r.get("x") is not None else None,
                 "y": float(r["y"]) if r.get("y") is not None else None}
                for r in kp_records
            ]
        except Exception:
            pass  # No keypoints — use full-frame bbox

        bbox = _estimate_bbox(kp_data, image_width, image_height)
        taxon = rec.get("taxon", "unknown")
        cat_id = category_map.get(taxon, 0)

        annotations.append({
            "id":                        f"ann_{obs_id_str}",
            "image_id":                  obs_id_str,
            "category_id":               cat_id,
            "bbox":                      bbox,
            "sequence_level_annotation": False,
        })

    manifest: dict[str, Any] = {
        "info": {
            "description":  dataset_name,
            "version":      dataset_version,
            "year":         datetime.now(timezone.utc).year,
            "contributor":  contributor,
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        },
        "images":      images,
        "annotations": annotations,
        "categories":  categories,
    }

    counts = {
        "images":      len(images),
        "annotations": len(annotations),
        "categories":  len(categories),
    }

    if dry_run:
        logger.info("Dry run — LILA export counts: %s", counts)
        return counts

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("LILA COCO manifest written to %s: %s", output_path, counts)
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Epigraph graph data as LILA.science COCO Camera Traps JSON."
    )
    parser.add_argument("--output", default=str(_DEFAULT_OUTPUT))
    parser.add_argument("--dataset-name", default="Epigraph Camera Trap Dataset")
    parser.add_argument("--contributor", default="Epigraph Project")
    parser.add_argument("--taxon", default=None)
    parser.add_argument("--image-width", type=int, default=1920)
    parser.add_argument("--image-height", type=int, default=1080)
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    counts = export_lila_coco(
        output_path=args.output,
        dataset_name=args.dataset_name,
        contributor=args.contributor,
        taxon_filter=args.taxon,
        image_width=args.image_width,
        image_height=args.image_height,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    print("\nLILA COCO export summary:")
    for key, count in counts.items():
        print(f"  {key:<12}: {count:>6}")
    if not args.dry_run:
        print(f"\nManifest written to: {args.output}")


if __name__ == "__main__":
    main()
