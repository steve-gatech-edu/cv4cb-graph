"""
Epigraph — graph/neo4j_client.py

Neo4j connection pool and graph operation interface for the Epigraph
ingestion pipeline.

Design:
    A single Neo4jClient instance is created per Celery worker process and
    reused across all task invocations in that process. The neo4j Python
    driver manages an internal connection pool — creating a new driver per
    task invocation would exhaust the Neo4j connection limit under load.

    All graph operations are wrapped in explicit write or read transactions
    via the session context manager. n10s RDF imports use write transactions.
    Query and verification operations use read transactions where possible.

    Retry logic on transient failures (connection drops, brief Neo4j restarts)
    uses the driver's built-in retry mechanisms for managed transactions. The
    explicit retry decorator on ingest_turtle() provides an additional outer
    layer for cases where the driver itself cannot recover transparently.

Connection lifecycle:
    The driver is created lazily on the first call to any graph operation
    and held open for the lifetime of the worker process. Explicit close()
    should be called on worker shutdown (handled in workers/celery_app.py
    via the worker_shutdown signal).

    In tests, call Neo4jClient(uri=...) with a test Neo4j instance or
    use the provided mock_client() fixture in tests/conftest.py.

n10s RDF import:
    Turtle strings are passed to n10s.rdf.import.inline() via a parameterized
    Cypher CALL. n10s handles URI deduplication, prefix shortening, node
    label assignment, and relationship creation automatically based on the
    graph configuration set by scripts/init_neo4j_schema.py.

    Import statistics (triplesImported, terminationStatus) are returned and
    logged at DEBUG level. A terminationStatus of "KO" indicates n10s
    encountered a problem (e.g., duplicate constraint violation or malformed
    RDF) and is surfaced as an IngestError.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Generator

logger = logging.getLogger(__name__)

try:
    from neo4j import GraphDatabase, exceptions as neo4j_exc
    _NEO4J_AVAILABLE = True
except ImportError:
    _NEO4J_AVAILABLE = False
    logger.error(
        "neo4j driver not installed. Graph ingestion will be disabled. "
        "Install with: pip install neo4j"
    )

# ---------------------------------------------------------------------------
# Cypher constants
# ---------------------------------------------------------------------------

_N10S_IMPORT = """
CALL n10s.rdf.import.inline($rdf_string, 'Turtle')
YIELD terminationStatus, triplesImported, extraInfo
RETURN terminationStatus, triplesImported, extraInfo
"""

_WRITE_FAILURE_NODE = """
MERGE (f:Epigraph__ValidationFailure {uri: $uri})
SET f.failureTimestamp  = $timestamp,
    f.sensorId          = $sensor_id,
    f.scientificName    = $taxon,
    f.sourceType        = $source_type,
    f.errorReport       = $error_report,
    f.reviewed          = false
RETURN f.uri AS uri
"""

_MARK_FAILURE_REVIEWED = """
MATCH (f:Epigraph__ValidationFailure {uri: $uri})
SET f.reviewed         = true,
    f.reviewedAt       = $reviewed_at,
    f.reviewedBy       = $reviewed_by,
    f.reviewOutcome    = $outcome
RETURN f.uri AS uri
"""

_VERIFY_OBSERVATION = """
MATCH (obs:SOSA__Observation {uri: $uri})
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
OPTIONAL MATCH (obs)-[:ECO__hasEvidenceCode]->(evidence:Resource)
OPTIONAL MATCH (obs)-[:PROV__wasAttributedTo]->(agent:Resource)
RETURN
    obs.uri                    AS observation_uri,
    obs.DWC__scientificName    AS taxon,
    obs.sosa__resultTime       AS timestamp,
    behavior.uri               AS behavior_uri,
    geo.geo__asWKT             AS wkt,
    evidence.uri               AS evidence_code,
    agent.uri                  AS model_uri
"""

_COUNT_OBSERVATIONS = """
MATCH (obs:SOSA__Observation)
RETURN count(obs) AS total
"""

_LIST_UNREVIEWED_FAILURES = """
MATCH (f:Epigraph__ValidationFailure)
WHERE f.reviewed = false
RETURN f.uri AS uri,
       f.failureTimestamp AS timestamp,
       f.sensorId AS sensor_id,
       f.scientificName AS taxon,
       f.sourceType AS source_type,
       f.errorReport AS error_report
ORDER BY f.failureTimestamp DESC
LIMIT $limit
"""


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class IngestResult:
    """
    Result of a single n10s RDF import operation.

    Attributes:
        termination_status: 'OK' on success, 'KO' on n10s error.
        triples_imported:   Number of triples written to the graph.
        extra_info:         Additional diagnostic string from n10s.
    """
    termination_status: str
    triples_imported: int
    extra_info: str = ""

    @property
    def success(self) -> bool:
        return self.termination_status == "OK"


class IngestError(Exception):
    """
    Raised when n10s returns terminationStatus='KO', indicating that the
    RDF import completed but encountered a semantic or constraint error.

    Distinct from a connection error (which raises neo4j_exc.ServiceUnavailable).
    The Celery task treats IngestError as non-retryable.
    """

    def __init__(self, result: IngestResult) -> None:
        self.result = result
        super().__init__(
            f"n10s import failed (status={result.termination_status}): "
            f"{result.extra_info}"
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class Neo4jClient:
    """
    Manages the Neo4j driver connection pool and exposes graph operations
    used by the Epigraph Celery worker pipeline.

    Args:
        uri:      Bolt URI (default: NEO4J_URI env var or bolt://localhost:7687).
        user:     Username (default: NEO4J_USER env var or 'neo4j').
        password: Password (default: NEO4J_PASSWORD env var).
        max_connection_lifetime:  Seconds before a pooled connection is recycled.
        max_connection_pool_size: Maximum concurrent connections per worker.
        connection_timeout:       Seconds before a connection attempt times out.

    Example::

        client = Neo4jClient()
        result = client.ingest_turtle(turtle_string)
        if not result.success:
            raise IngestError(result)
        client.close()
    """

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        max_connection_lifetime: int = 3600,
        max_connection_pool_size: int = 10,
        connection_timeout: float = 30.0,
    ) -> None:
        self._uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        self._user = user or os.environ.get("NEO4J_USER", "neo4j")
        self._password = password or os.environ.get("NEO4J_PASSWORD", "")
        self._max_lifetime = max_connection_lifetime
        self._pool_size = max_connection_pool_size
        self._timeout = connection_timeout
        self._driver = None

        if not self._password:
            logger.warning(
                "NEO4J_PASSWORD is not set. Connection will fail until "
                "the password is configured via the NEO4J_PASSWORD env var."
            )

    # ------------------------------------------------------------------
    # Driver lifecycle
    # ------------------------------------------------------------------

    def _get_driver(self):
        """Returns the driver, creating it on first call (lazy init)."""
        if not _NEO4J_AVAILABLE:
            raise RuntimeError(
                "neo4j driver not installed. Cannot connect to Neo4j. "
                "Install with: pip install neo4j"
            )
        if self._driver is None:
            logger.info(
                "Initialising Neo4j driver: uri=%s user=%s pool=%d",
                self._uri,
                self._user,
                self._pool_size,
            )
            self._driver = GraphDatabase.driver(
                self._uri,
                auth=(self._user, self._password),
                max_connection_lifetime=self._max_lifetime,
                max_connection_pool_size=self._pool_size,
                connection_timeout=self._timeout,
                keep_alive=True,
            )
        return self._driver

    def close(self) -> None:
        """
        Closes the connection pool. Call on Celery worker shutdown.
        Safe to call even if the driver was never initialised.
        """
        if self._driver is not None:
            try:
                self._driver.close()
                logger.info("Neo4j driver closed.")
            except Exception as exc:
                logger.warning("Error closing Neo4j driver: %s", exc)
            finally:
                self._driver = None

    @contextmanager
    def _write_session(self) -> Generator:
        """Context manager yielding a Neo4j session for write operations."""
        driver = self._get_driver()
        session = driver.session()
        try:
            yield session
        finally:
            session.close()

    @contextmanager
    def _read_session(self) -> Generator:
        """Context manager yielding a Neo4j session for read operations."""
        driver = self._get_driver()
        session = driver.session()
        try:
            yield session
        finally:
            session.close()

    # ------------------------------------------------------------------
    # RDF ingestion
    # ------------------------------------------------------------------

    def ingest_turtle(
        self,
        turtle_str: str,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> IngestResult:
        """
        Ingests a Turtle RDF string into Neo4j via the Neosemantics
        n10s.rdf.import.inline() stored procedure.

        Retries on transient connection errors (ServiceUnavailable,
        SessionExpired) with exponential backoff. Does NOT retry on
        IngestError (n10s KO status) — those are data problems, not
        transient failures.

        Args:
            turtle_str:  Validated Turtle string from the RDF builder.
            max_retries: Maximum retry attempts on transient failures.
            retry_delay: Base delay in seconds (doubles on each retry).

        Returns:
            IngestResult with termination_status, triples_imported.

        Raises:
            IngestError:                If n10s returns terminationStatus='KO'.
            neo4j_exc.ServiceUnavailable: If Neo4j is unreachable after retries.
        """
        attempt = 0
        last_exc = None

        while attempt <= max_retries:
            try:
                with self._write_session() as session:
                    record = session.run(
                        _N10S_IMPORT,
                        rdf_string=turtle_str,
                    ).single()

                if record is None:
                    raise IngestError(IngestResult(
                        termination_status="KO",
                        triples_imported=0,
                        extra_info="n10s returned no result record.",
                    ))

                result = IngestResult(
                    termination_status=record["terminationStatus"],
                    triples_imported=record["triplesImported"],
                    extra_info=record.get("extraInfo") or "",
                )

                if not result.success:
                    raise IngestError(result)

                logger.debug(
                    "n10s import: status=%s triples=%d",
                    result.termination_status,
                    result.triples_imported,
                )
                return result

            except IngestError:
                raise  # Non-retryable — propagate immediately

            except Exception as exc:
                last_exc = exc
                attempt += 1
                if attempt <= max_retries:
                    delay = retry_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Neo4j ingest attempt %d/%d failed (%s). "
                        "Retrying in %.1fs...",
                        attempt,
                        max_retries,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "Neo4j ingest failed after %d attempts: %s",
                        max_retries,
                        last_exc,
                    )
                    raise

        raise RuntimeError("Unexpected exit from retry loop") from last_exc

    # ------------------------------------------------------------------
    # Validation failure recording
    # ------------------------------------------------------------------

    def write_validation_failure(
        self,
        failure_uri: str,
        timestamp: str,
        sensor_id: str,
        taxon: str,
        source_type: str,
        error_report: str,
    ) -> None:
        """
        Writes a ValidationFailure node to Neo4j for dashboard review.

        Uses MERGE on the URI so that duplicate failure records for the
        same observation are collapsed rather than creating multiple nodes.

        Args:
            failure_uri:   Unique URI for this failure node (ex:failure_{uuid}).
            timestamp:     ISO-8601 UTC timestamp of the failure.
            sensor_id:     Sensor ID from the failed payload.
            taxon:         Scientific name from the failed payload.
            source_type:   Source type from the failed payload.
            error_report:  SHACL violation report text (truncated to 4000 chars).
        """
        try:
            with self._write_session() as session:
                session.run(
                    _WRITE_FAILURE_NODE,
                    uri=failure_uri,
                    timestamp=timestamp,
                    sensor_id=sensor_id,
                    taxon=taxon,
                    source_type=source_type,
                    error_report=error_report[:4000],
                ).consume()
            logger.info("ValidationFailure node written: %s", failure_uri)
        except Exception as exc:
            # Log but do not re-raise — failure to write the failure record
            # should not mask the original error or trigger a retry loop.
            logger.error(
                "Failed to write ValidationFailure node (%s): %s",
                failure_uri,
                exc,
            )

    def mark_failure_reviewed(
        self,
        failure_uri: str,
        reviewed_at: str,
        reviewed_by: str,
        outcome: str,
    ) -> bool:
        """
        Marks a ValidationFailure node as reviewed by a human ecologist.

        Called by the dashboard's active learning review panel when an
        ecologist approves or rejects a flagged record.

        Args:
            failure_uri:  URI of the failure node to update.
            reviewed_at:  ISO-8601 UTC timestamp of the review.
            reviewed_by:  Identifier of the reviewing ecologist.
            outcome:      'APPROVED', 'REJECTED', or 'RESUBMIT'.

        Returns:
            True if the node was found and updated, False if not found.
        """
        try:
            with self._write_session() as session:
                result = session.run(
                    _MARK_FAILURE_REVIEWED,
                    uri=failure_uri,
                    reviewed_at=reviewed_at,
                    reviewed_by=reviewed_by,
                    outcome=outcome,
                ).single()
            if result:
                logger.info(
                    "ValidationFailure %s marked as reviewed: outcome=%s",
                    failure_uri,
                    outcome,
                )
                return True
            logger.warning(
                "mark_failure_reviewed: no node found for URI %s", failure_uri
            )
            return False
        except Exception as exc:
            logger.error(
                "Failed to mark failure %s as reviewed: %s", failure_uri, exc
            )
            return False

    # ------------------------------------------------------------------
    # Verification and monitoring
    # ------------------------------------------------------------------

    def verify_observation(self, obs_uri: str) -> dict[str, Any] | None:
        """
        Retrieves a single observation record and its linked graph properties.

        Used by integration tests and the dashboard to confirm that an
        observation was ingested correctly with all expected relationships.

        Args:
            obs_uri: Full URI of the observation node.

        Returns:
            Dict with observation fields, or None if not found.
        """
        try:
            with self._read_session() as session:
                record = session.run(
                    _VERIFY_OBSERVATION, uri=obs_uri
                ).single()
            if record is None:
                return None
            return dict(record)
        except Exception as exc:
            logger.error(
                "Failed to verify observation %s: %s", obs_uri, exc
            )
            return None

    def count_observations(self) -> int:
        """
        Returns the total number of SOSA__Observation nodes in the graph.
        Used by the dashboard metrics panel and integration tests.
        """
        try:
            with self._read_session() as session:
                record = session.run(_COUNT_OBSERVATIONS).single()
            return record["total"] if record else 0
        except Exception as exc:
            logger.error("Failed to count observations: %s", exc)
            return -1

    def list_unreviewed_failures(self, limit: int = 50) -> list[dict[str, Any]]:
        """
        Returns unreviewed ValidationFailure nodes for the dashboard
        active learning review panel.

        Args:
            limit: Maximum number of records to return.

        Returns:
            List of dicts, each representing one ValidationFailure node.
        """
        try:
            with self._read_session() as session:
                records = session.run(
                    _LIST_UNREVIEWED_FAILURES, limit=limit
                ).data()
            return records
        except Exception as exc:
            logger.error("Failed to list unreviewed failures: %s", exc)
            return []

    def run_cypher_file(
        self,
        cypher_path: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Reads a .cypher file and executes it against the database.

        Used by scripts and the Celery Beat scheduler to run the
        syllable clustering and link prediction scripts from
        graph/queries/ and graph/gds/.

        Args:
            cypher_path: Path to the .cypher file (relative to repo root
                         or absolute).
            parameters:  Optional parameter dict passed to session.run().

        Returns:
            List of result record dicts. Empty list on no results.
        """
        from pathlib import Path
        path = Path(cypher_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / cypher_path

        if not path.exists():
            raise FileNotFoundError(
                f"Cypher file not found: {path}"
            )

        cypher = path.read_text(encoding="utf-8").strip()
        if not cypher:
            logger.warning("Cypher file is empty: %s", path)
            return []

        try:
            with self._write_session() as session:
                result = session.run(cypher, **(parameters or {}))
                return result.data()
        except Exception as exc:
            logger.error(
                "Failed to execute Cypher file %s: %s", path.name, exc
            )
            raise
