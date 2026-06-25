"""
Epigraph — workers/tasks/earthranger_sync.py

Celery subtask for forwarding enriched observation data to the EarthRanger
Events API, enabling real-time behavioral event display on operational
conservation maps.

Architecture:
    This task runs after successful Neo4j ingestion as a fire-and-forget
    subtask. EarthRanger sync failures are logged but do not trigger a
    retry that would re-run graph ingestion — the two operations are
    deliberately decoupled. If EarthRanger is temporarily unavailable,
    the observation is already safely stored in the graph and can be
    re-synced via the run_earthranger_batch_sync task below.

    The task uses httpx for async-compatible HTTP rather than the stdlib
    http.client used in the simulate script, since it runs inside the
    Celery async environment and needs proper timeout and connection
    pooling behaviour under load.

EarthRanger payload:
    Maps the enriched observation to EarthRanger's GeoJSON-compatible
    Events API format. The resolved ontology URI, model signature, and
    MoSeq syllable ID are included in event_details so operational
    staff can see the behavioral classification on the map marker popup.

Gundi adapter:
    If GUNDI_ENDPOINT is configured, the payload is also forwarded to
    the Gundi integration hub, which normalises it for downstream
    EarthRanger routing. When both EARTHRANGER_EVENTS_URL and
    GUNDI_ENDPOINT are set, Gundi takes precedence (it routes to
    EarthRanger internally).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from celery import shared_task

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_ER_EVENTS_URL = os.environ.get("EARTHRANGER_EVENTS_URL", "")
_ER_TOKEN = os.environ.get("EARTHRANGER_AUTH_TOKEN", "")
_GUNDI_ENDPOINT = os.environ.get("GUNDI_ENDPOINT", "")
_GUNDI_KEY = os.environ.get("GUNDI_API_KEY", "")

# Timeout for outbound HTTP requests to EarthRanger / Gundi.
_REQUEST_TIMEOUT = float(os.environ.get("EARTHRANGER_TIMEOUT_SECONDS", "8.0"))


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------

def build_earthranger_payload(
    payload: dict[str, Any],
    resolved_behavior_uri: str | None,
    obs_uri: str,
) -> dict[str, Any]:
    """
    Constructs the EarthRanger Events API payload from an enriched
    observation dict and its resolved behavior URI.

    EarthRanger expects:
        event_type  — string identifier for the event category
        time        — ISO-8601 UTC timestamp
        location    — GeoJSON point {longitude, latitude}
        event_details — arbitrary key-value metadata

    Args:
        payload:               Validated observation dict from the task queue.
        resolved_behavior_uri: The OBO Foundry URI resolved by the mapping engine.
                               None for presence-only observations.
        obs_uri:               Full URI of the observation node in Neo4j.

    Returns:
        EarthRanger Events API payload dict.
    """
    coordinates = payload.get("coordinates", [0.0, 0.0])
    lat = float(coordinates[0]) if len(coordinates) > 0 else 0.0
    lon = float(coordinates[1]) if len(coordinates) > 1 else 0.0

    event_details: dict[str, Any] = {
        "taxon_scientific_name":  payload.get("taxon", ""),
        "raw_behavior_label":     payload.get("behavior_label", ""),
        "resolved_ontology_uri":  resolved_behavior_uri or "",
        "inference_confidence":   payload.get("confidence", 0.0),
        "cv_model_signature":     payload.get("model_name", ""),
        "source_type":            payload.get("source_type", ""),
        "Epigraph_obs_uri":      obs_uri,
    }

    moseq_id = payload.get("moseq_syllable_id")
    if moseq_id is not None:
        event_details["moseq_syllable_id"] = moseq_id
        event_details["moseq_duration_frames"] = payload.get(
            "moseq_duration_frames", 0
        )

    keypoints = payload.get("keypoints")
    if keypoints:
        event_details["keypoint_count"] = len(keypoints)
        lks = [kp.get("likelihood", 1.0) for kp in keypoints]
        event_details["min_keypoint_likelihood"] = min(lks) if lks else None

    return {
        "event_type":    "animal_behavior_detection",
        "title":         f"CV Detected: {payload.get('taxon', 'Unknown')}",
        "time":          payload.get("timestamp", ""),
        "location": {
            "longitude": lon,
            "latitude":  lat,
        },
        "priority":      100,
        "state":         "active",
        "is_collection": False,
        "event_details": event_details,
    }


def build_gundi_payload(
    payload: dict[str, Any],
    resolved_behavior_uri: str | None,
    obs_uri: str,
) -> dict[str, Any]:
    """
    Constructs a Gundi-compatible JSON payload.

    Gundi expects a flatter structure than the EarthRanger Events API.
    It normalizes the payload and routes it to the connected EarthRanger
    instance internally.

    Args:
        payload:               Validated observation dict.
        resolved_behavior_uri: Resolved OBO Foundry behavior URI.
        obs_uri:               Neo4j observation node URI.

    Returns:
        Gundi-compatible event payload dict.
    """
    coordinates = payload.get("coordinates", [0.0, 0.0])
    lat = float(coordinates[0]) if len(coordinates) > 0 else 0.0
    lon = float(coordinates[1]) if len(coordinates) > 1 else 0.0

    return {
        "source":       payload.get("sensor_id", ""),
        "type":         "animal_behavior_detection",
        "recorded_at":  payload.get("timestamp", ""),
        "location": {
            "lat": lat,
            "lon": lon,
        },
        "additional": {
            "taxon":                payload.get("taxon", ""),
            "behavior_label":       payload.get("behavior_label", ""),
            "behavior_uri":         resolved_behavior_uri or "",
            "confidence":           payload.get("confidence", 0.0),
            "model":                payload.get("model_name", ""),
            "source_type":          payload.get("source_type", ""),
            "Epigraph_obs_uri":    obs_uri,
        },
    }


# ---------------------------------------------------------------------------
# HTTP dispatch helpers
# ---------------------------------------------------------------------------

def _post_json(url: str, payload: dict, headers: dict) -> tuple[int, str]:
    """
    Posts JSON to a URL using httpx (preferred) or stdlib fallback.
    Returns (status_code, response_text).
    """
    try:
        import httpx
        with httpx.Client(timeout=_REQUEST_TIMEOUT) as client:
            response = client.post(url, json=payload, headers=headers)
            return response.status_code, response.text
    except ImportError:
        # httpx not available — fall back to stdlib
        import http.client
        import json
        import urllib.parse

        parsed = urllib.parse.urlparse(url)
        use_ssl = parsed.scheme == "https"
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if use_ssl else 80)
        path = parsed.path or "/"

        body = json.dumps(payload).encode("utf-8")
        headers["Content-Length"] = str(len(body))

        conn = (
            http.client.HTTPSConnection(host, port, timeout=int(_REQUEST_TIMEOUT))
            if use_ssl
            else http.client.HTTPConnection(host, port, timeout=int(_REQUEST_TIMEOUT))
        )
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8", errors="replace")
        finally:
            conn.close()


def _send_to_earthranger(er_payload: dict) -> tuple[int, str]:
    """Posts the payload to the EarthRanger Events API endpoint."""
    headers = {
        "Content-Type":  "application/json",
        "Authorization": f"Bearer {_ER_TOKEN}",
    }
    return _post_json(_ER_EVENTS_URL, er_payload, headers)


def _send_to_gundi(gundi_payload: dict) -> tuple[int, str]:
    """Posts the payload to the Gundi integration hub endpoint."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_GUNDI_KEY}",
    }
    return _post_json(_GUNDI_ENDPOINT, gundi_payload, headers)


# ---------------------------------------------------------------------------
# Celery task
# ---------------------------------------------------------------------------

@shared_task(
    name="workers.tasks.earthranger_sync.forward_to_earthranger",
    bind=True,
    max_retries=2,
    default_retry_delay=10,
    acks_late=True,
    # EarthRanger sync failures are soft failures — don't mark the task
    # as ERROR in the result backend on final failure, just log and move on.
    ignore_result=True,
)
def forward_to_earthranger(
    self,
    payload: dict[str, Any],
    resolved_behavior_uri: str | None,
    obs_uri: str,
) -> None:
    """
    Forwards an enriched observation to EarthRanger (via Gundi if configured).

    This is a fire-and-forget subtask. Failures are logged at WARNING level
    and retried up to 2 times, but do not block the primary ingestion
    pipeline or trigger a rollback of the Neo4j write.

    Args:
        payload:               Validated observation dict from the task queue.
        resolved_behavior_uri: OBO Foundry behavior URI from the mapping engine.
        obs_uri:               Neo4j observation node URI.
    """
    if not _ER_EVENTS_URL and not _GUNDI_ENDPOINT:
        logger.debug(
            "EarthRanger and Gundi endpoints not configured — "
            "skipping sync for obs=%s",
            obs_uri,
        )
        return

    # Prefer Gundi when configured — it handles EarthRanger routing internally.
    if _GUNDI_ENDPOINT and _GUNDI_KEY:
        gundi_payload = build_gundi_payload(payload, resolved_behavior_uri, obs_uri)
        try:
            status, body = _send_to_gundi(gundi_payload)
            if 200 <= status < 300:
                logger.info(
                    "Gundi sync OK for obs=%s: HTTP %d", obs_uri, status
                )
            else:
                logger.warning(
                    "Gundi sync returned HTTP %d for obs=%s: %s",
                    status, obs_uri, body[:200],
                )
                raise self.retry(
                    countdown=10 * (2 ** self.request.retries),
                    exc=RuntimeError(f"Gundi HTTP {status}"),
                )
        except Exception as exc:
            if self.request.retries < self.max_retries:
                logger.warning(
                    "Gundi sync failed for obs=%s (attempt %d): %s",
                    obs_uri, self.request.retries + 1, exc,
                )
                raise self.retry(
                    exc=exc, countdown=10 * (2 ** self.request.retries)
                )
            logger.error(
                "Gundi sync permanently failed for obs=%s after %d attempts: %s",
                obs_uri, self.max_retries + 1, exc,
            )
        return

    # Direct EarthRanger Events API
    if _ER_EVENTS_URL and _ER_TOKEN:
        er_payload = build_earthranger_payload(
            payload, resolved_behavior_uri, obs_uri
        )
        try:
            status, body = _send_to_earthranger(er_payload)
            if 200 <= status < 300:
                logger.info(
                    "EarthRanger sync OK for obs=%s: HTTP %d", obs_uri, status
                )
            else:
                logger.warning(
                    "EarthRanger sync returned HTTP %d for obs=%s: %s",
                    status, obs_uri, body[:200],
                )
                raise self.retry(
                    countdown=10 * (2 ** self.request.retries),
                    exc=RuntimeError(f"EarthRanger HTTP {status}"),
                )
        except Exception as exc:
            if self.request.retries < self.max_retries:
                logger.warning(
                    "EarthRanger sync failed for obs=%s (attempt %d): %s",
                    obs_uri, self.request.retries + 1, exc,
                )
                raise self.retry(
                    exc=exc, countdown=10 * (2 ** self.request.retries)
                )
            logger.error(
                "EarthRanger sync permanently failed for obs=%s: %s",
                obs_uri, exc,
            )


@shared_task(
    name="workers.tasks.earthranger_sync.run_earthranger_batch_sync",
    ignore_result=True,
)
def run_earthranger_batch_sync(limit: int = 100) -> None:
    """
    Batch re-sync task for observations that failed EarthRanger forwarding.

    Queries Neo4j for recent observations that have no corresponding
    EarthRanger event (identified by the absence of ex:earthRangerSynced
    property) and re-dispatches them. Called manually or via Beat schedule
    when EarthRanger recovers from downtime.

    Args:
        limit: Maximum number of observations to re-sync per run.
    """
    from workers.celery_app import get_neo4j_client

    client = get_neo4j_client()

    query = """
    MATCH (obs:SOSA__Observation)
    WHERE obs.EX__earthRangerSynced IS NULL
       OR obs.EX__earthRangerSynced = false
    OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(b:Resource)
    RETURN
        obs.uri                     AS obs_uri,
        obs.sosa__resultTime        AS timestamp,
        obs.DWC__scientificName     AS taxon,
        obs.EX__sourceType          AS source_type,
        obs.EX__confidenceScore     AS confidence,
        obs.SOSA__madeBySensor      AS sensor_uri,
        obs.PROV__wasAttributedTo   AS model_uri,
        b.uri                       AS behavior_uri,
        obs.EX__moseqSyllableId     AS moseq_syllable_id
    ORDER BY obs.sosa__resultTime DESC
    LIMIT $limit
    """

    try:
        records = client._read_session().__enter__().run(
            query, limit=limit
        ).data()
    except Exception as exc:
        logger.error("Batch sync query failed: %s", exc)
        return

    logger.info("Batch EarthRanger sync: %d observations to re-sync.", len(records))

    for rec in records:
        # Reconstruct a minimal payload from graph data
        minimal_payload = {
            "sensor_id":    rec.get("sensor_uri", "").split("/")[-1],
            "timestamp":    rec.get("timestamp", ""),
            "taxon":        rec.get("taxon", ""),
            "coordinates":  [0.0, 0.0],  # Coordinates not stored in graph properties
            "confidence":   rec.get("confidence", 0.0),
            "model_name":   rec.get("model_uri", "").split("/")[-1],
            "source_type":  rec.get("source_type", "AI_INFERENCE"),
            "moseq_syllable_id": rec.get("moseq_syllable_id"),
        }
        forward_to_earthranger.apply_async(
            args=[minimal_payload, rec.get("behavior_uri"), rec.get("obs_uri")],
            queue="sync",
        )
