#!/usr/bin/env python3
"""
Epigraph — export/manifest_generator.py

Generates a peer-review-grade scientific data manifest CSV that documents
the complete provenance lineage of every observation in the Epigraph graph.

Purpose:
    High-impact ecological journals and regulatory bodies increasingly require
    that AI-assisted wildlife monitoring datasets include explicit documentation
    of data provenance — which model produced each classification, what version
    of that model was used, what evidence tier the assertion carries, and whether
    a human expert has reviewed the output.

    This manifest provides that documentation in a single, flat CSV file that
    can be submitted as a supplementary table alongside a publication or
    provided to regulatory reviewers during environmental compliance procedures.

    The manifest is designed to satisfy the reproducibility requirements of:
      - Methods in Ecology and Evolution
      - Global Ecology and Biogeography
      - Remote Sensing in Ecology and Conservation
      - GBIF data quality framework
      - EU Habitats Directive compliance reporting

Manifest columns:
    observation_uri         Globally unique URI of the observation node
    taxon                   Darwin Core scientific name
    timestamp_utc           ISO-8601 UTC observation timestamp
    latitude                Decimal degrees WGS84 (may be scrubbed for public release)
    longitude               Decimal degrees WGS84 (may be scrubbed for public release)
    source_type             AI_INFERENCE or BORIS_HUMAN_CURATION
    behavior_label_raw      Original free-text behavioral label from model/annotator
    behavior_uri            Resolved OBO Foundry URI (MoonCAB / NBO)
    biome_uri               ENVO biome classification URI
    confidence_score        Model detection confidence (0.0–1.0)
    eco_evidence_code       ECO URI indicating scientific confidence tier
    eco_evidence_label      Human-readable ECO code meaning
    model_uri               PROV-O model provenance URI
    sensor_id               Camera trap identifier
    active_learning_flagged Whether the record requires human review
    moseq_syllable_id       Keypoint-MoSeq hidden state (if applicable)
    keypoint_count          Number of DLC landmarks in this record
    min_keypoint_likelihood Minimum keypoint confidence (triggers AL flag)
    export_timestamp_utc    When this manifest was generated

Usage:
    python export/manifest_generator.py \\
        --output outputs/data_manifest.csv \\
        [--taxon "Sus scrofa"] \\
        [--evidence-tier ai|boris|all] \\
        [--limit 100000] \\
        [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_OUTPUT = Path(os.environ.get("Epigraph_EXPORT_DIR", "outputs")) / "data_manifest.csv"
_WKT_POINT_RE = re.compile(r"POINT\s*\(\s*([+-]?\d+\.?\d*)\s+([+-]?\d+\.?\d*)\s*\)", re.I)

# Human-readable labels for ECO evidence codes
_ECO_LABELS = {
    "http://purl.obolibrary.org/obo/ECO_0008025": "Computer vision image analysis evidence",
    "http://purl.obolibrary.org/obo/ECO_0000204": "ML curation threshold warning evidence",
    "http://purl.obolibrary.org/obo/ECO_0000218": "Manual assertion evidence (human curation)",
    "http://purl.obolibrary.org/obo/ECO_0000203": "Automated combinatorial evidence",
    "http://purl.obolibrary.org/obo/ECO_0000322": "Computational model evidence (GDS predicted)",
}

# Cypher query for complete observation lineage
_QUERY_LINEAGE = """
MATCH (obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
OPTIONAL MATCH (obs)-[:ECO__hasEvidenceCode]->(evidence:Resource)
OPTIONAL MATCH (obs)-[:PROV__wasAttributedTo]->(agent:Resource)
OPTIONAL MATCH (obs)-[:EX__occursInBiome]->(biome:Resource)
OPTIONAL MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs)
WHERE ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
  AND ($source_type IS NULL OR obs.EX__sourceType = $source_type)
WITH obs, behavior, geo, evidence, agent, biome, sensor
OPTIONAL MATCH (obs)-[:EX__hasKeypoint]->(kp:EX__Keypoint)
RETURN
    obs.uri                              AS obs_uri,
    obs.DWC__scientificName              AS taxon,
    obs.sosa__resultTime                 AS timestamp,
    obs.EX__sourceType                   AS source_type,
    obs.EX__confidenceScore              AS confidence,
    obs.EX__requiresActiveLearningReview AS al_flagged,
    obs.EX__moseqSyllableId              AS moseq_syllable_id,
    obs.EX__minKeypointLikelihood        AS min_kp_likelihood,
    geo.geo__asWKT                       AS wkt,
    behavior.uri                         AS behavior_uri,
    biome.uri                            AS biome_uri,
    evidence.uri                         AS evidence_uri,
    agent.uri                            AS model_uri,
    sensor.uri                           AS sensor_uri,
    count(kp)                            AS keypoint_count
ORDER BY obs.sosa__resultTime ASC
LIMIT $limit
"""

_FIELDNAMES = [
    "observation_uri",
    "taxon",
    "timestamp_utc",
    "latitude",
    "longitude",
    "source_type",
    "behavior_uri",
    "biome_uri",
    "confidence_score",
    "eco_evidence_code",
    "eco_evidence_label",
    "model_uri",
    "sensor_id",
    "active_learning_flagged",
    "moseq_syllable_id",
    "keypoint_count",
    "min_keypoint_likelihood",
    "export_timestamp_utc",
]


def _parse_wkt(wkt: str | None) -> tuple[float | str, float | str]:
    if not wkt:
        return ("", "")
    m = _WKT_POINT_RE.match(wkt.strip())
    if not m:
        return ("", "")
    lon, lat = float(m.group(1)), float(m.group(2))
    return (round(lat, 6), round(lon, 6))


def _sensor_label(sensor_uri: str | None) -> str:
    if not sensor_uri:
        return ""
    return sensor_uri.split("/")[-1].replace("sensor_", "")


def export_manifest(
    output_path: str | Path = _DEFAULT_OUTPUT,
    taxon_filter: str | None = None,
    evidence_tier: str = "all",
    limit: int = 100_000,
    neo4j_client=None,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Generates a peer-review data lineage manifest CSV.

    Args:
        output_path:    Path for the output CSV file.
        taxon_filter:   Scientific name to filter to, or None for all.
        evidence_tier:  'ai' for AI_INFERENCE only, 'boris' for human only,
                        'all' for all records (default).
        limit:          Maximum observations to include.
        neo4j_client:   Existing Neo4jClient instance, or None to create one.
        dry_run:        If True, print row count without writing file.

    Returns:
        Dict with counts: {total, ai_inference, boris_human, al_flagged}.
    """
    if neo4j_client is None:
        from graph.neo4j_client import Neo4jClient
        neo4j_client = Neo4jClient()

    source_type_filter = None
    if evidence_tier == "ai":
        source_type_filter = "AI_INFERENCE"
    elif evidence_tier == "boris":
        source_type_filter = "BORIS_HUMAN_CURATION"

    try:
        with neo4j_client._read_session() as session:
            records = session.run(
                _QUERY_LINEAGE,
                taxon=taxon_filter,
                source_type=source_type_filter,
                limit=limit,
            ).data()
    except Exception as exc:
        logger.error("Manifest query failed: %s", exc)
        records = []

    export_ts = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []
    ai_count = boris_count = al_count = 0

    for rec in records:
        lat, lon = _parse_wkt(rec.get("wkt"))
        evidence_uri = rec.get("evidence_uri") or ""
        source_type = rec.get("source_type") or ""

        if source_type == "AI_INFERENCE":
            ai_count += 1
        elif source_type == "BORIS_HUMAN_CURATION":
            boris_count += 1

        al_flagged = bool(rec.get("al_flagged"))
        if al_flagged:
            al_count += 1

        rows.append({
            "observation_uri":        rec.get("obs_uri", ""),
            "taxon":                  rec.get("taxon", ""),
            "timestamp_utc":          rec.get("timestamp", ""),
            "latitude":               lat,
            "longitude":              lon,
            "source_type":            source_type,
            "behavior_uri":           rec.get("behavior_uri", ""),
            "biome_uri":              rec.get("biome_uri", ""),
            "confidence_score":       rec.get("confidence", ""),
            "eco_evidence_code":      evidence_uri,
            "eco_evidence_label":     _ECO_LABELS.get(evidence_uri, ""),
            "model_uri":              rec.get("model_uri", ""),
            "sensor_id":              _sensor_label(rec.get("sensor_uri")),
            "active_learning_flagged": al_flagged,
            "moseq_syllable_id":      rec.get("moseq_syllable_id", ""),
            "keypoint_count":         rec.get("keypoint_count", 0),
            "min_keypoint_likelihood": rec.get("min_kp_likelihood", ""),
            "export_timestamp_utc":   export_ts,
        })

    counts = {
        "total":       len(rows),
        "ai_inference": ai_count,
        "boris_human":  boris_count,
        "al_flagged":   al_count,
    }

    if dry_run:
        logger.info("Dry run — manifest counts: %s", counts)
        return counts

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Manifest written: %d rows → %s", len(rows), output_path)
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a peer-review data lineage manifest from the Epigraph graph."
    )
    parser.add_argument("--output", default=str(_DEFAULT_OUTPUT))
    parser.add_argument("--taxon", default=None)
    parser.add_argument("--evidence-tier", choices=["ai", "boris", "all"], default="all")
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    counts = export_manifest(
        output_path=args.output,
        taxon_filter=args.taxon,
        evidence_tier=args.evidence_tier,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    print("\nData manifest summary:")
    for key, count in counts.items():
        print(f"  {key:<22}: {count:>6}")
    if not args.dry_run:
        print(f"\nManifest written to: {args.output}")
        print("Columns: " + ", ".join(_FIELDNAMES))


if __name__ == "__main__":
    main()
