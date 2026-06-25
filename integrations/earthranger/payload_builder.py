"""
Epigraph — integrations/earthranger/payload_builder.py

Constructs EarthRanger Events API GeoJSON-compatible payloads from enriched
observation data retrieved from the Neo4j graph or directly from the Celery
task pipeline.

This module is the single source of truth for the EarthRanger payload schema.
The workers/tasks/earthranger_sync.py task contains a lightweight inline
version for fire-and-forget dispatch; this module is the authoritative
implementation used by EarthRangerClient and any script that needs to
construct payloads with full control over field population.

EarthRanger Events API schema:
    The Events API accepts GeoJSON-structured objects with a flat top-level
    structure and an arbitrary event_details dict for domain-specific fields.
    Epigraph populates event_details with the resolved ontology URI, model
    provenance, MoSeq syllable state, and active learning flag so operational
    map users can see the full semantic context of each behavioral detection
    in the popup tooltip.

    EarthRanger event_type strings are free-form identifiers configured per
    EarthRanger instance. Epigraph uses 'animal_behavior_detection' as the
    canonical event type — ensure this is configured in your EarthRanger
    instance before sending events.

Subject linking:
    EarthRanger can link events to tracked Subjects (individual animals with
    GPS collars). When the payload includes a subject_id, the event is
    associated with that Subject's track on the operational map. Subject IDs
    are managed externally to Epigraph — pass them via the obs_meta dict
    when constructing payloads from graph data that includes collar tracking.
"""

from __future__ import annotations

from typing import Any


def build_event_payload(
    sensor_id: str,
    timestamp: str,
    latitude: float,
    longitude: float,
    taxon: str,
    confidence: float,
    model_name: str,
    source_type: str,
    obs_uri: str,
    behavior_label: str | None = None,
    resolved_behavior_uri: str | None = None,
    moseq_syllable_id: int | None = None,
    moseq_duration_frames: int | None = None,
    keypoint_count: int | None = None,
    min_keypoint_likelihood: float | None = None,
    active_learning_flagged: bool = False,
    evidence_code: str | None = None,
    subject_id: str | None = None,
    priority: int = 100,
) -> dict[str, Any]:
    """
    Constructs a complete EarthRanger Events API payload.

    Args:
        sensor_id:               Camera trap or sensor identifier.
        timestamp:               ISO-8601 UTC observation timestamp.
        latitude:                Observation latitude (decimal degrees WGS84).
        longitude:               Observation longitude (decimal degrees WGS84).
        taxon:                   Darwin Core scientific name.
        confidence:              Model detection confidence (0.0–1.0).
        model_name:              Model identifier string.
        source_type:             'AI_INFERENCE' or 'BORIS_HUMAN_CURATION'.
        obs_uri:                 Neo4j observation node URI.
        behavior_label:          Raw behavioral label from the model/annotator.
        resolved_behavior_uri:   OBO Foundry URI resolved by mapping engine.
        moseq_syllable_id:       Keypoint-MoSeq hidden state index.
        moseq_duration_frames:   MoSeq syllable duration in frames.
        keypoint_count:          Number of DeepLabCut keypoints in this record.
        min_keypoint_likelihood: Minimum keypoint confidence (triggers AL flag).
        active_learning_flagged: True if any keypoint fell below threshold.
        evidence_code:           ECO evidence code URI applied to this record.
        subject_id:              Optional EarthRanger Subject ID for collar linking.
        priority:                EarthRanger event priority (default 100).

    Returns:
        EarthRanger Events API payload dict, ready for JSON serialisation.
    """
    event_details: dict[str, Any] = {
        "taxon_scientific_name":   taxon,
        "inference_confidence":    round(confidence, 4),
        "cv_model_signature":      model_name,
        "source_type":             source_type,
        "Epigraph_observation_uri": obs_uri,
        "sensor_id":               sensor_id,
    }

    if behavior_label:
        event_details["raw_behavior_label"] = behavior_label
    if resolved_behavior_uri:
        event_details["resolved_ontology_uri"] = resolved_behavior_uri
    if evidence_code:
        event_details["eco_evidence_code"] = evidence_code
    if moseq_syllable_id is not None:
        event_details["moseq_syllable_id"] = moseq_syllable_id
    if moseq_duration_frames is not None:
        event_details["moseq_duration_frames"] = moseq_duration_frames
    if keypoint_count is not None:
        event_details["keypoint_count"] = keypoint_count
    if min_keypoint_likelihood is not None:
        event_details["min_keypoint_likelihood"] = round(min_keypoint_likelihood, 4)
    if active_learning_flagged:
        event_details["active_learning_review_required"] = True

    payload: dict[str, Any] = {
        "event_type":    "animal_behavior_detection",
        "title":         f"CV Detected: {taxon}",
        "time":          timestamp,
        "location": {
            "longitude": longitude,
            "latitude":  latitude,
        },
        "priority":      priority,
        "state":         "active",
        "is_collection": False,
        "event_details": event_details,
    }

    if subject_id:
        payload["related_subjects"] = [
            {
                "subject": {
                    "id":           subject_id,
                    "content_type": "accounts.subject",
                }
            }
        ]

    return payload


def build_event_payload_from_graph_record(
    record: dict[str, Any],
    obs_uri: str,
) -> dict[str, Any]:
    """
    Constructs an EarthRanger payload from a Neo4j graph query result dict.

    This variant is used by batch sync operations and the dashboard when
    constructing payloads from graph data rather than raw pipeline output.
    It handles the Neosemantics-shortened property name conventions
    (e.g., ``DWC__scientificName`` rather than ``taxon``).

    Args:
        record:  Dict from a Neo4j query result, using Neosemantics-shortened
                 property names. Expected keys:
                   DWC__scientificName, sosa__resultTime, EX__confidenceScore,
                   EX__sourceType, behavior_uri, geo__asWKT, model_uri,
                   evidence_code (optional), sensor_id (optional).
        obs_uri: Full URI of the observation node.

    Returns:
        EarthRanger Events API payload dict.
    """
    # Extract WKT coordinates — POINT(lon lat) format
    lat, lon = 0.0, 0.0
    wkt = record.get("wkt_location") or record.get("geo__asWKT", "")
    if wkt and wkt.upper().startswith("POINT"):
        try:
            coords_str = wkt.upper().replace("POINT(", "").replace(")", "").strip()
            parts = coords_str.split()
            if len(parts) == 2:
                lon, lat = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            pass

    taxon = (
        record.get("taxon")
        or record.get("DWC__scientificName")
        or "Unknown"
    )
    timestamp = (
        record.get("timestamp")
        or record.get("sosa__resultTime")
        or ""
    )
    confidence = float(
        record.get("confidence")
        or record.get("EX__confidenceScore")
        or 0.0
    )
    source_type = (
        record.get("source_type")
        or record.get("EX__sourceType")
        or "AI_INFERENCE"
    )
    model_uri = record.get("model_uri") or record.get("model_provenance") or ""
    model_name = model_uri.split("/")[-1] if model_uri else "unknown_model"
    sensor_uri = record.get("sensor_uri") or ""
    sensor_id = sensor_uri.split("/")[-1].replace("sensor_", "") if sensor_uri else ""
    behavior_uri = record.get("behavior_uri") or record.get("resolved_behavior_uri")
    evidence_code = record.get("evidence_code")

    return build_event_payload(
        sensor_id=sensor_id,
        timestamp=timestamp,
        latitude=lat,
        longitude=lon,
        taxon=taxon,
        confidence=confidence,
        model_name=model_name,
        source_type=source_type,
        obs_uri=obs_uri,
        resolved_behavior_uri=behavior_uri,
        evidence_code=evidence_code,
    )
