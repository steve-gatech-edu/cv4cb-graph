"""
Epigraph — workers/celery_app.py

Celery application instance and configuration.

This module defines the single shared Celery app used by both the FastAPI
gateway (for task dispatch via .apply_async()) and the worker processes
(for task execution). Import ``celery_app`` from here wherever Celery
context is needed.

Queue routing:
    Three named queues separate task types by priority and processing
    characteristics:

    observations  Primary ingestion path. High-frequency, latency-sensitive.
                  Runs the full enrichment pipeline per observation.
                  Worker concurrency: configured via CELERY_WORKER_CONCURRENCY.

    exports       Batch export jobs (Wildlife Insights, LILA, manifests).
                  Lower priority. Long-running. Typically one job per day.

    sync          Periodic maintenance tasks scheduled by Celery Beat:
                  syllable clustering, GPS scrub triggers, manifest generation.

    Tasks that do not specify a queue default to 'observations'.

Retry policy:
    process_and_route_observation uses autoretry_for on transient database
    errors (ServiceUnavailable, SessionExpired from the neo4j driver).
    SHACL validation failures and IngestError (n10s KO status) are NOT
    retried — they are data quality problems, not transient failures.

Worker lifecycle:
    The worker_init signal creates per-process singletons for:
      - MappingEngine (loads vocabulary dicts into memory)
      - RDFBuilder (stateless, but instantiated for clean dependency injection)
      - SHACLValidator (parses shape files into memory)
      - Neo4jClient (initialises connection pool)

    The worker_shutdown signal calls Neo4jClient.close() to drain the
    connection pool before the process exits.

    These singletons are stored in celery_app.conf.worker_state (a plain
    dict) so they are accessible from task functions without global state.

Beat schedule:
    Celery Beat runs the syllable clustering job every 6 hours and the
    GPS scrub check daily. Override intervals via environment variables:
      CLUSTER_INTERVAL_HOURS   (default: 6)
      GPS_SCRUB_HOUR           (default: 2, runs at 02:00 UTC daily)
"""

from __future__ import annotations

import logging
import os

from celery import Celery, signals
from celery.schedules import crontab

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App instantiation
# ---------------------------------------------------------------------------

celery_app = Celery(
    "Epigraph",
    broker=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    backend=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    include=[
        "workers.tasks.process_observation",
        "workers.tasks.earthranger_sync",
        "workers.tasks.neo4j_ingest",
    ],
)

# ---------------------------------------------------------------------------
# Celery configuration
# ---------------------------------------------------------------------------

celery_app.conf.update(
    # Serialization
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # Queue routing
    task_default_queue="observations",
    task_queues={
        "observations": {"exchange": "observations", "routing_key": "observations"},
        "exports":      {"exchange": "exports",      "routing_key": "exports"},
        "sync":         {"exchange": "sync",          "routing_key": "sync"},
    },
    task_routes={
        "workers.tasks.process_observation.*": {"queue": "observations"},
        "workers.tasks.earthranger_sync.*":    {"queue": "sync"},
        "workers.tasks.neo4j_ingest.*":        {"queue": "observations"},
    },

    # Acknowledgement — ack after the task completes, not when received.
    # This ensures failed tasks are re-queued if the worker crashes mid-execution.
    task_acks_late=True,
    task_reject_on_worker_lost=True,

    # Concurrency — override via CELERY_WORKER_CONCURRENCY env var.
    # Default of 4 is safe for a single EC2 t3.medium or equivalent.
    worker_concurrency=int(os.environ.get("CELERY_WORKER_CONCURRENCY", "4")),

    # Prefetch — fetch one task at a time per worker to avoid holding
    # multiple long-running observation tasks simultaneously.
    worker_prefetch_multiplier=1,

    # Result expiry — results are kept in Redis for 1 hour.
    # After expiry, task_id lookups from the gateway return PENDING.
    result_expires=3600,

    # Soft and hard time limits.
    # Observations should complete in under 30s; hard kill at 60s.
    task_soft_time_limit=30,
    task_time_limit=60,

    # Beat schedule — periodic maintenance tasks.
    beat_schedule={
        "cluster-syllables": {
            "task": "workers.tasks.process_observation.run_syllable_clustering",
            "schedule": crontab(
                minute="0",
                hour=f"*/{os.environ.get('CLUSTER_INTERVAL_HOURS', '6')}",
            ),
            "options": {"queue": "sync"},
        },
    },
)

# ---------------------------------------------------------------------------
# Worker-level singletons
# Created once per worker process on startup, reused across all task calls.
# ---------------------------------------------------------------------------

# Mutable dict used as a per-process state store.
# Avoids module-level globals while keeping objects accessible from tasks.
_worker_state: dict = {}


def get_mapping_engine():
    """Returns the per-process MappingEngine singleton."""
    if "mapping_engine" not in _worker_state:
        from semantic.mapping_engine import MappingEngine
        _worker_state["mapping_engine"] = MappingEngine()
        logger.info("MappingEngine singleton initialised.")
    return _worker_state["mapping_engine"]


def get_rdf_builder():
    """Returns the per-process RDFBuilder singleton."""
    if "rdf_builder" not in _worker_state:
        from semantic.rdf_builder import RDFBuilder
        _worker_state["rdf_builder"] = RDFBuilder()
        logger.info("RDFBuilder singleton initialised.")
    return _worker_state["rdf_builder"]


def get_shacl_validator():
    """Returns the per-process SHACLValidator singleton."""
    if "shacl_validator" not in _worker_state:
        from semantic.shacl_validator import SHACLValidator
        _worker_state["shacl_validator"] = SHACLValidator()
        logger.info("SHACLValidator singleton initialised.")
    return _worker_state["shacl_validator"]


def get_neo4j_client():
    """Returns the per-process Neo4jClient singleton."""
    if "neo4j_client" not in _worker_state:
        from graph.neo4j_client import Neo4jClient
        _worker_state["neo4j_client"] = Neo4jClient()
        logger.info("Neo4jClient singleton initialised.")
    return _worker_state["neo4j_client"]


# ---------------------------------------------------------------------------
# Worker lifecycle signals
# ---------------------------------------------------------------------------

@signals.worker_init.connect
def on_worker_init(sender=None, **kwargs) -> None:
    """
    Pre-warms all per-process singletons on worker startup.

    Pre-warming ensures that the first observation task handled by a fresh
    worker does not bear the cold-start latency of loading vocabulary files,
    parsing SHACL shapes, and opening the Neo4j connection pool.

    Any singleton that fails to initialise here logs an error but does not
    prevent the worker from starting — tasks will fail individually with
    clear error messages rather than the whole worker refusing to start.
    """
    logger.info("Worker initialising — pre-warming singletons...")

    try:
        get_mapping_engine()
    except Exception as exc:
        logger.error("MappingEngine init failed: %s", exc)

    try:
        get_rdf_builder()
    except Exception as exc:
        logger.error("RDFBuilder init failed: %s", exc)

    try:
        get_shacl_validator()
    except Exception as exc:
        logger.error("SHACLValidator init failed: %s", exc)

    try:
        get_neo4j_client()
    except Exception as exc:
        logger.error("Neo4jClient init failed: %s", exc)

    logger.info("Worker pre-warm complete.")


@signals.worker_shutdown.connect
def on_worker_shutdown(sender=None, **kwargs) -> None:
    """
    Closes the Neo4j connection pool on worker shutdown.

    Called when the worker receives SIGTERM (graceful shutdown) or
    when Celery Beat restarts workers. Ensures connections are returned
    to the pool and closed cleanly rather than timing out on the server.
    """
    client = _worker_state.get("neo4j_client")
    if client is not None:
        try:
            client.close()
            logger.info("Neo4j connection pool closed on worker shutdown.")
        except Exception as exc:
            logger.warning("Error closing Neo4j client on shutdown: %s", exc)
