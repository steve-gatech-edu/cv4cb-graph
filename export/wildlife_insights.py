#!/usr/bin/env python3
"""
Epigraph — export/wildlife_insights.py

Generates the four mandatory CSV files required for Wildlife Insights
bulk data upload from the Epigraph Neo4j knowledge graph.

About Wildlife Insights:
    Wildlife Insights (wildlifeinsights.org) is a cloud platform developed
    by Conservation International and Google that stores and analyses camera
    trap imagery at scale. It is used by thousands of field teams globally
    and feeds into national and international biodiversity databases.

    Bulk upload documentation:
        https://www.wildlifeinsights.org/get-started/upload/bulk-data-uploads

Four mandatory CSV templates:
    1. project.csv       — Organisational ownership, license, and project scope
    2. camera.csv        — Physical device specifications
    3. deployment.csv    — Where and when each camera was deployed
    4. image.csv         — Per-image classification records

    These four tables are relational: project → cameras → deployments → images.
    Every image record must reference a valid deployment_id, which must
    reference a valid camera_id and project_id.

Column conventions:
    - latitude / longitude: decimal degrees, 4 decimal places
    - timestamps: YYYY-MM-DD HH:MM:SS (UTC)
    - identified_by: email address or model identifier string
    - count: integer number of individuals in the frame

GPS precision:
    Wildlife Insights is a public platform. Before submitting, run:
        python scripts/scrub_gps_for_export.py --input outputs/wi/ --precision 2
    to reduce coordinate precision to ~1.1 km resolution for sensitive species.

Usage:
    python export/wildlife_insights.py \\
        --output-dir outputs/wi/ \\
        [--project-name "SA-FARI Sus scrofa 2026"] \\
        [--project-id "PROJ_001"] \\
        [--license "CC BY 4.0"] \\
        [--taxon "Sus scrofa"]   # filter to one species
        [--dry-run]              # print row counts without writing files
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_OUTPUT_DIR = Path(os.environ.get("Epigraph_EXPORT_DIR", "outputs/wi"))
_WKT_POINT_RE = re.compile(r"POINT\s*\(\s*([+-]?\d+\.?\d*)\s+([+-]?\d+\.?\d*)\s*\)", re.I)

# ---------------------------------------------------------------------------
# Cypher queries
# ---------------------------------------------------------------------------

_QUERY_DEPLOYMENTS = """
MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
WHERE ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
WITH
    sensor.uri                       AS sensor_uri,
    min(obs.sosa__resultTime)        AS earliest,
    max(obs.sosa__resultTime)        AS latest,
    collect(DISTINCT geo.geo__asWKT) AS wkts
RETURN sensor_uri, earliest, latest, wkts[0] AS sample_wkt
ORDER BY sensor_uri
"""

_QUERY_IMAGES = """
MATCH (obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:ECO__hasEvidenceCode]->(evidence:Resource)
OPTIONAL MATCH (obs)-[:PROV__wasAttributedTo]->(agent:Resource)
OPTIONAL MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs)
WHERE ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
RETURN
    obs.uri                      AS obs_uri,
    obs.DWC__scientificName      AS taxon,
    obs.sosa__resultTime         AS timestamp,
    obs.EX__sourceType           AS source_type,
    obs.EX__confidenceScore      AS confidence,
    sensor.uri                   AS sensor_uri,
    agent.uri                    AS model_uri,
    behavior.uri                 AS behavior_uri,
    evidence.uri                 AS evidence_uri
ORDER BY obs.sosa__resultTime ASC
LIMIT $limit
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
    return float(m.group(2)), float(m.group(1))  # lat, lon


def _format_ts(ts: str | None) -> str:
    if not ts:
        return ""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, AttributeError):
        return ts or ""


def _sensor_id(sensor_uri: str | None) -> str:
    if not sensor_uri:
        return "unknown_sensor"
    return sensor_uri.split("/")[-1].replace("sensor_", "")


def _model_name(agent_uri: str | None) -> str:
    if not agent_uri:
        return "unknown_model"
    return agent_uri.split("/")[-1].replace("model_", "")


def _obs_id(obs_uri: str | None) -> str:
    if not obs_uri:
        return "unknown_obs"
    return obs_uri.split("/")[-1]


# ---------------------------------------------------------------------------
# Export function
# ---------------------------------------------------------------------------


def export_wildlife_insights(
    output_dir: str | Path = _DEFAULT_OUTPUT_DIR,
    project_name: str = "Epigraph Export",
    project_id: str = "Epigraph_PROJ_001",
    license_str: str = "CC BY 4.0",
    contact_email: str = "data@Epigraph.org",
    taxon_filter: str | None = None,
    limit: int = 100_000,
    neo4j_client=None,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Exports Neo4j graph data as Wildlife Insights bulk upload CSV package.

    Args:
        output_dir:     Directory to write the four CSV files.
        project_name:   Human-readable project name for project.csv.
        project_id:     Unique project identifier string.
        license_str:    Data license (e.g., "CC BY 4.0").
        contact_email:  Contact email for the project.csv metadata.
        taxon_filter:   Scientific name to filter to, or None for all taxa.
        limit:          Maximum observations to export.
        neo4j_client:   Existing Neo4jClient instance, or None to create one.
        dry_run:        If True, print counts without writing files.

    Returns:
        Dict with row counts: {project, camera, deployment, image}.
    """
    if neo4j_client is None:
        from graph.neo4j_client import Neo4jClient
        neo4j_client = Neo4jClient()

    output_path = Path(output_dir)
    if not dry_run:
        output_path.mkdir(parents=True, exist_ok=True)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # ---- 1. project.csv ----
    project_rows = [{
        "project_id":          project_id,
        "project_name":        project_name,
        "project_description": "Epigraph semantic behavioral observation export",
        "project_type":        "research",
        "project_license":     license_str,
        "project_embargo":     "0",
        "contact_email":       contact_email,
        "publication_date":    now_str,
    }]

    # ---- 2. Query deployments and cameras ----
    try:
        with neo4j_client._read_session() as session:
            dep_records = session.run(
                _QUERY_DEPLOYMENTS, taxon=taxon_filter
            ).data()
    except Exception as exc:
        logger.error("Deployment query failed: %s", exc)
        dep_records = []

    camera_rows: list[dict] = []
    deployment_rows: list[dict] = []
    seen_cameras: set[str] = set()

    for rec in dep_records:
        cam_id = _sensor_id(rec.get("sensor_uri"))
        dep_id = f"DEP_{cam_id}"

        if cam_id not in seen_cameras:
            camera_rows.append({
                "project_id":     project_id,
                "camera_id":      cam_id,
                "make":           "Epigraph",
                "model":          "CV-Pipeline",
                "serial_number":  cam_id,
                "year_purchased": "2026",
            })
            seen_cameras.add(cam_id)

        coords = _parse_wkt(rec.get("sample_wkt"))
        lat = round(coords[0], 4) if coords else ""
        lon = round(coords[1], 4) if coords else ""

        deployment_rows.append({
            "project_id":       project_id,
            "deployment_id":    dep_id,
            "camera_id":        cam_id,
            "placename":        cam_id.replace("_", " ").title(),
            "longitude":        lon,
            "latitude":         lat,
            "start_date":       _format_ts(rec.get("earliest")),
            "end_date":         _format_ts(rec.get("latest")),
            "feature_type":     "camera trap",
            "access_constraint": "none",
        })

    # ---- 3. Query images (observations) ----
    try:
        with neo4j_client._read_session() as session:
            img_records = session.run(
                _QUERY_IMAGES, taxon=taxon_filter, limit=limit
            ).data()
    except Exception as exc:
        logger.error("Image query failed: %s", exc)
        img_records = []

    image_rows: list[dict] = []
    for rec in img_records:
        cam_id = _sensor_id(rec.get("sensor_uri"))
        dep_id = f"DEP_{cam_id}"
        obs_id = _obs_id(rec.get("obs_uri"))
        identified_by = _model_name(rec.get("model_uri"))
        source_type = rec.get("source_type", "AI_INFERENCE")

        if source_type == "BORIS_HUMAN_CURATION":
            identified_by = identified_by or contact_email

        image_rows.append({
            "project_id":      project_id,
            "deployment_id":   dep_id,
            "image_id":        obs_id,
            "filename":        f"{obs_id}.jpg",
            "timestamp":       _format_ts(rec.get("timestamp")),
            "identified_by":   identified_by,
            "wi_taxon_id":     "",  # Populated by WI taxonomy matching
            "class":           "Mammalia",
            "order":           "Artiodactyla",
            "family":          "",
            "genus":           (rec.get("taxon") or "").split()[0] if rec.get("taxon") else "",
            "species":         " ".join((rec.get("taxon") or "").split()[1:]),
            "common_name":     "",
            "uncertainty":     "",
            "age":             "",
            "sex":             "",
            "individual_id":   "",
            "individual_animal_notes": "",
            "group_size":      "1",
            "behavior":        (rec.get("behavior_uri") or "").split("_")[-1],
            "human_transport": "false",
            "highlighted":     "false",
            "count":           "1",
        })

    counts = {
        "project":    len(project_rows),
        "camera":     len(camera_rows),
        "deployment": len(deployment_rows),
        "image":      len(image_rows),
    }

    if dry_run:
        logger.info("Dry run — WI export counts: %s", counts)
        return counts

    # ---- Write CSV files ----
    file_schemas = [
        ("wi_project.csv",    project_rows,    list(project_rows[0].keys()) if project_rows else []),
        ("wi_camera.csv",     camera_rows,     list(camera_rows[0].keys()) if camera_rows else []),
        ("wi_deployment.csv", deployment_rows, list(deployment_rows[0].keys()) if deployment_rows else []),
        ("wi_image.csv",      image_rows,      list(image_rows[0].keys()) if image_rows else []),
    ]

    for filename, rows, fieldnames in file_schemas:
        filepath = output_path / filename
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Wrote %s: %d rows → %s", filename, len(rows), filepath)

    logger.info("Wildlife Insights export complete: %s", counts)
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Epigraph graph data as Wildlife Insights bulk upload CSV package."
    )
    parser.add_argument("--output-dir", default=str(_DEFAULT_OUTPUT_DIR))
    parser.add_argument("--project-name", default="Epigraph Export")
    parser.add_argument("--project-id", default="Epigraph_PROJ_001")
    parser.add_argument("--license", default="CC BY 4.0")
    parser.add_argument("--contact-email", default="data@Epigraph.org")
    parser.add_argument("--taxon", default=None, help="Filter to one scientific name")
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    counts = export_wildlife_insights(
        output_dir=args.output_dir,
        project_name=args.project_name,
        project_id=args.project_id,
        license_str=args.license,
        contact_email=args.contact_email,
        taxon_filter=args.taxon,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    print("\nWildlife Insights export summary:")
    for table, count in counts.items():
        print(f"  {table:<12}: {count:>6} rows")
    if not args.dry_run:
        print(f"\nFiles written to: {args.output_dir}")
        print("Next step: python scripts/scrub_gps_for_export.py "
              f"--input {args.output_dir} --precision 2")


if __name__ == "__main__":
    main()
