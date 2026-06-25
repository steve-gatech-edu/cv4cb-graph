"""
Epigraph — workers/tasks/process_observation.py

Primary Celery task that executes the full semantic enrichment pipeline
for a single observation, plus the scheduled syllable clustering task.

process_and_route_observation() implements Steps 1–5 of the data flow
documented in docs/data_flow.md:

    Step 1: Fuzzy behavior resolution         (mapping_engine.enrich)
    Step 2: Active learning evaluation        (mapping_engine.enrich)
    Step 3: RDF graph construction            (rdf_builder.build_graph)
    Step 4: SHACL validation                  (shacl_validator.validate)
    Step 5: Evidence code assignment          (rdf_builder.add_evidence_code)

After these steps:
    Step 6: Neo4j ingestion                   (neo4j_ingest.ingest_turtle)
    Step 7: EarthRanger sync                  (earthranger_sync.forward_to_earthranger)
    Step 8 (BORIS only): Final SHACL pass     (shacl_validator.validate_final)

Failure handling:
    SHACL failures (Step 4 or Step 8) — non-retryable. A ValidationFailure
    node is written to Neo4j for dashboard review. The task raises
    SHACLValidationError.

    Neo4j transient failures (Step 6) — retried by the neo4j_ingest subtask
    (up to 3 times with exponential backoff).

    EarthRanger failures (Step 7) — fire-and-forget. Logged and retried
    independently by the earthranger_sync subtask. Does not affect the
    primary pipeline outcome.

run_syllable_clustering() is a lightweight Beat-scheduled task that
delegates to the cluster_syllables.cypher file via neo4j_client.run_cypher_file().
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from celery import shared_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Primary ingestion task
# ---------------------------------------------------------------------------

@shared_task(
    name="workers.tasks.process_observation.process_and_route_observation",
    bind=True,
    max_retries=0,           # Outer task does not retry — subtasks handle retries
    acks_late=True,
    reject_on_worker_lost=True,
    track_started=True,
)
def process_and_route_observation(
    self,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Executes the full semantic enrichment pipeline for one observation.

    This is the primary task dispatched by the FastAPI gateway via
    POST /v1/observation/log. It runs synchronously within the worker
    process, using the per-process singleton instances for all pipeline
    components.

    Args:
        payload: Validated observation dict serialized by
                 IngestContract.to_task_dict() in the API layer.

    Returns:
        Dict summarising the pipeline outcome:
        {obs_uri, triples_imported, behavior_uri, evidence_code,
         active_learning_flagged, shacl_passed}.

    Raises:
        SHACLValidationError: If the constructed graph fails SHACL validation.
                              Non-retryable — the task fails with this error.
        IngestError:          If n10s returns a KO status (re-raised from subtask).
    """
    from semantic.shacl_validator import SHACLValidationError
    from workers.celery_app import (
        get_mapping_engine,
        get_neo4j_client,
        get_rdf_builder,
        get_shacl_validator,
    )

    task_id = self.request.id or uuid.uuid4().hex[:12]
    sensor_id = payload.get("sensor_id", "unknown")
    taxon = payload.get("taxon", "unknown")
    source_type = payload.get("source_type", "AI_INFERENCE")

    logger.info(
        "Task %s: processing obs sensor=%s taxon=%s source=%s",
        task_id, sensor_id, taxon, source_type,
    )

    # Retrieve per-process singletons
    engine    = get_mapping_engine()
    builder   = get_rdf_builder()
    validator = get_shacl_validator()
    client    = get_neo4j_client()

    # ------------------------------------------------------------------
    # Step 1 + 2: Fuzzy mapping and active learning evaluation
    # ------------------------------------------------------------------
    try:
        enrichment = engine.enrich(payload)
    except Exception as exc:
        logger.error(
            "Task %s: mapping engine failed for sensor=%s: %s",
            task_id, sensor_id, exc,
        )
        raise

    behavior_uri = enrichment.behavior.uri if enrichment.behavior else None
    al_flagged = enrichment.active_learning.flagged

    logger.debug(
        "Task %s: behavior=%s al_flagged=%s",
        task_id, behavior_uri, al_flagged,
    )

    # ------------------------------------------------------------------
    # Step 3: RDF graph construction
    # ------------------------------------------------------------------
    try:
        turtle_str, obs_uri = builder.build_graph(payload, enrichment)
    except Exception as exc:
        logger.error(
            "Task %s: RDF builder failed for sensor=%s: %s",
            task_id, sensor_id, exc,
        )
        raise

    logger.debug("Task %s: built graph obs=%s", task_id, obs_uri)

    # ------------------------------------------------------------------
    # Step 4: SHACL validation (pre-evidence-code)
    # ------------------------------------------------------------------
    validation_result = validator.validate(turtle_str, source_type)

    if not validation_result.passed:
        logger.warning(
            "Task %s: SHACL validation failed obs=%s: %s",
            task_id, obs_uri, validation_result.report_text[:500],
        )
        _handle_validation_failure(
            client, builder, payload, obs_uri, validation_result.report_text
        )
        raise SHACLValidationError(validation_result)

    logger.debug(
        "Task %s: SHACL passed (%s)",
        task_id,
        ", ".join(validation_result.shapes_applied),
    )

    # ------------------------------------------------------------------
    # Step 5: Evidence code assignment
    # ------------------------------------------------------------------
    try:
        final_turtle = builder.add_evidence_code(
            turtle_str=turtle_str,
            obs_uri_str=obs_uri,
            source_type=source_type,
            active_learning_flagged=al_flagged,
        )
    except Exception as exc:
        logger.error(
            "Task %s: evidence code assignment failed obs=%s: %s",
            task_id, obs_uri, exc,
        )
        raise

    # Determine assigned evidence code for return value
    from semantic.namespaces import ECO_CODES
    if source_type == "BORIS_HUMAN_CURATION":
        evidence_code = str(ECO_CODES.MANUAL_ASSERTION)
    elif al_flagged:
        evidence_code = str(ECO_CODES.ML_THRESHOLD_WARNING)
    else:
        evidence_code = str(ECO_CODES.COMPUTER_VISION)

    # ------------------------------------------------------------------
    # Step 8 (BORIS only): Final SHACL pass on the complete graph
    # ------------------------------------------------------------------
    if source_type == "BORIS_HUMAN_CURATION":
        final_validation = validator.validate_final(final_turtle, source_type)
        if not final_validation.passed:
            logger.warning(
                "Task %s: final SHACL validation failed for BORIS record obs=%s: %s",
                task_id, obs_uri, final_validation.report_text[:500],
            )
            _handle_validation_failure(
                client, builder, payload, obs_uri, final_validation.report_text
            )
            raise SHACLValidationError(final_validation)

    # ------------------------------------------------------------------
    # Step 6: Neo4j ingestion (via subtask for independent retry)
    # ------------------------------------------------------------------
    payload_meta = {
        "sensor_id":   sensor_id,
        "taxon":       taxon,
        "source_type": source_type,
    }

    from workers.tasks.neo4j_ingest import ingest_turtle
    ingest_result = ingest_turtle.apply(
        args=[final_turtle, obs_uri, payload_meta],
        throw=True,         # Propagate IngestError to this task
    ).get(timeout=30)

    triples_imported = ingest_result.get("triples_imported", 0) if ingest_result else 0

    logger.info(
        "Task %s: ingested obs=%s triples=%d evidence=%s al=%s",
        task_id, obs_uri, triples_imported,
        evidence_code.split("ECO_")[-1],
        al_flagged,
    )

    # ------------------------------------------------------------------
    # Step 7: EarthRanger sync (fire-and-forget subtask)
    # ------------------------------------------------------------------
    try:
        from workers.tasks.earthranger_sync import forward_to_earthranger
        forward_to_earthranger.apply_async(
            args=[payload, behavior_uri, obs_uri],
            queue="sync",
        )
    except Exception as exc:
        # Non-critical — log and continue
        logger.warning(
            "Task %s: failed to dispatch EarthRanger sync for obs=%s: %s",
            task_id, obs_uri, exc,
        )

    return {
        "obs_uri":               obs_uri,
        "triples_imported":      triples_imported,
        "behavior_uri":          behavior_uri,
        "evidence_code":         evidence_code,
        "active_learning_flagged": al_flagged,
        "shacl_passed":          True,
        "source_type":           source_type,
    }


# ---------------------------------------------------------------------------
# Failure handler
# ---------------------------------------------------------------------------

def _handle_validation_failure(
    client,
    builder,
    payload: dict[str, Any],
    obs_uri: str,
    error_report: str,
) -> None:
    """
    Writes a ValidationFailure node to Neo4j for dashboard review.

    Called when SHACL validation fails at Step 4 (pre-evidence-code) or
    Step 8 (post-evidence-code, BORIS only). The failure node carries the
    SHACL violation report text so the reviewing ecologist can understand
    what constraint was violated and fix the source data.

    Failures here are swallowed — a failure to write the failure record
    should not mask the original SHACL error or cause a confusing double
    exception.
    """
    failure_uri = f"http://Epigraph.org/data/failure_{uuid.uuid4().hex[:12]}"
    try:
        client.write_validation_failure(
            failure_uri=failure_uri,
            timestamp=datetime.now(timezone.utc).isoformat(),
            sensor_id=payload.get("sensor_id", "unknown"),
            taxon=payload.get("taxon", "unknown"),
            source_type=payload.get("source_type", "unknown"),
            error_report=error_report,
        )
    except Exception as exc:
        logger.error(
            "Failed to write ValidationFailure node for obs=%s: %s",
            obs_uri, exc,
        )


# ---------------------------------------------------------------------------
# Beat-scheduled maintenance task
# ---------------------------------------------------------------------------

@shared_task(
    name="workers.tasks.process_observation.run_syllable_clustering",
    ignore_result=True,
    bind=True,
    max_retries=1,
    default_retry_delay=60,
)
def run_syllable_clustering(self) -> None:
    """
    Scheduled Celery Beat task that runs the temporal syllable clustering
    pipeline against the full observation graph.

    Executes graph/queries/cluster_syllables.cypher via
    neo4j_client.run_cypher_file(), which runs each SQL block in sequence.
    The Cypher pipeline creates TEMPORAL_NEXT_SIBLING chains, runs WCC,
    and materializes Epigraph__BehavioralEvent macro-event nodes.

    Runs every CLUSTER_INTERVAL_HOURS (default 6h) as configured in
    workers/celery_app.py beat_schedule.
    """
    from workers.celery_app import get_neo4j_client

    logger.info("Starting scheduled syllable clustering run.")
    client = get_neo4j_client()

    try:
        # The cluster_syllables.cypher file contains multiple Cypher statements.
        # run_cypher_file executes the full file content as one transaction.
        # For multi-statement files, each statement must complete before the
        # next begins — this is handled by the Neo4j driver's session.run() call.
        results = client.run_cypher_file(
            "graph/queries/cluster_syllables.cypher"
        )
        logger.info(
            "Syllable clustering complete. Steps returned %d result rows.",
            len(results),
        )
    except FileNotFoundError:
        logger.error(
            "cluster_syllables.cypher not found. "
            "Check that graph/queries/ is present in the container."
        )
    except Exception as exc:
        logger.error("Syllable clustering failed: %s", exc)
        raise self.retry(exc=exc, countdown=60)
