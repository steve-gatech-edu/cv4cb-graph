"""
Epigraph — workers/tasks/neo4j_ingest.py

Celery subtask for ingesting a validated RDF Turtle string into the Neo4j
knowledge graph via the Neosemantics n10s.rdf.import.inline() procedure.

This task is called from process_observation as a subtask rather than
inline so that it can be independently retried on transient database
failures without re-running the semantic enrichment pipeline.

Retry policy:
    Retries on neo4j ServiceUnavailable, SessionExpired, and generic
    connection errors. Does NOT retry on IngestError (n10s KO status)
    which indicates a semantic or constraint problem with the data itself.

    Max 3 retries with exponential backoff: 5s, 10s, 20s.
"""

from __future__ import annotations

import logging
from typing import Any

from celery import shared_task

logger = logging.getLogger(__name__)


@shared_task(
    name="workers.tasks.neo4j_ingest.ingest_turtle",
    bind=True,
    max_retries=3,
    default_retry_delay=5,
    acks_late=True,
    reject_on_worker_lost=True,
)
def ingest_turtle(
    self,
    turtle_str: str,
    obs_uri: str,
    payload_meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Ingests a validated Turtle string into Neo4j via n10s.

    Args:
        turtle_str:   Final Turtle string (with evidence code appended).
        obs_uri:      URI of the observation node (for logging and verification).
        payload_meta: Minimal payload metadata for failure node construction:
                      {sensor_id, taxon, source_type}.

    Returns:
        Dict with ingestion result: {status, triples_imported, obs_uri}.

    Raises:
        celery.exceptions.Retry: On transient database failures (auto-retry).
        IngestError:             On n10s KO status (non-retryable).
    """
    from graph.neo4j_client import IngestError, Neo4jClient
    from workers.celery_app import get_neo4j_client

    client: Neo4jClient = get_neo4j_client()

    try:
        result = client.ingest_turtle(turtle_str)

        logger.info(
            "Ingested obs=%s: status=%s triples=%d",
            obs_uri,
            result.termination_status,
            result.triples_imported,
        )

        return {
            "status": result.termination_status,
            "triples_imported": result.triples_imported,
            "obs_uri": obs_uri,
        }

    except IngestError as exc:
        # n10s KO — data problem, not transient. Write failure node and abort.
        logger.error(
            "n10s ingest KO for obs=%s: %s", obs_uri, exc.result.extra_info
        )
        _write_ingest_failure(client, obs_uri, payload_meta, str(exc))
        raise  # Non-retryable: let the task fail without retry

    except Exception as exc:
        logger.warning(
            "Transient error during Neo4j ingest for obs=%s (attempt %d): %s",
            obs_uri,
            self.request.retries + 1,
            exc,
        )
        raise self.retry(exc=exc, countdown=5 * (2 ** self.request.retries))


def _write_ingest_failure(
    client,
    obs_uri: str,
    payload_meta: dict[str, Any],
    error_msg: str,
) -> None:
    """Writes a ValidationFailure node for an n10s ingest error."""
    import uuid
    from datetime import datetime, timezone
    failure_uri = f"http://Epigraph.org/data/failure_{uuid.uuid4().hex[:12]}"
    client.write_validation_failure(
        failure_uri=failure_uri,
        timestamp=datetime.now(timezone.utc).isoformat(),
        sensor_id=payload_meta.get("sensor_id", "unknown"),
        taxon=payload_meta.get("taxon", "unknown"),
        source_type=payload_meta.get("source_type", "unknown"),
        error_report=f"n10s IngestError: {error_msg}",
    )
