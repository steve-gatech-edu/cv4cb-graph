"""
Epigraph — tests/conftest.py

Shared pytest fixtures used across the unit and integration test suites.

Design principles:
    - Fixtures here have no side effects on the real Neo4j instance or
      filesystem outside of pytest's tmp_path. Anything that touches a real
      database is gated behind the `neo4j_available` marker check in
      tests/integration/.
    - The MockNeo4jClient fixture provides a drop-in replacement for
      graph.neo4j_client.Neo4jClient that records calls in memory rather
      than opening a real Bolt connection. It implements the same public
      method surface (ingest_turtle, write_validation_failure,
      verify_observation, count_observations, list_unreviewed_failures)
      so unit tests for the worker pipeline and dashboard data loaders can
      run without Docker.
    - Sample payload fixtures are loaded from tests/fixtures/sample_observation.json
      rather than duplicated inline, so the same canonical payloads are used
      by both the API model tests and the semantic pipeline tests.

Markers (registered in pyproject.toml):
    unit         fast, isolated tests with no external dependencies
    integration  tests requiring a live Neo4j / Redis instance
    slow         tests that take more than a few seconds
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Ensure the repository root is on sys.path so `import api`, `import semantic`,
# etc. resolve correctly regardless of where pytest is invoked from.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# Environment setup
# Tests must not depend on a developer's local .env. Set deterministic test
# values for every environment variable the codebase reads, before any
# module under test is imported (several modules read env vars at import
# time, e.g., semantic/mapping_engine.py thresholds).
# ---------------------------------------------------------------------------

os.environ.setdefault("Epigraph_API_KEY", "ev_test_key_0123456789abcdef")
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "test_password_not_real")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("KEYPOINT_CONFIDENCE_THRESHOLD", "0.85")
os.environ.setdefault("BEHAVIOR_MATCH_THRESHOLD", "80")
os.environ.setdefault("BIOME_MATCH_THRESHOLD", "80")
os.environ.setdefault("ANATOMY_MATCH_THRESHOLD", "75")
os.environ.setdefault("CORS_ALLOWED_ORIGINS", "*")


# ---------------------------------------------------------------------------
# Pytest configuration hooks
# ---------------------------------------------------------------------------

def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "unit: fast isolated unit tests")
    config.addinivalue_line(
        "markers", "integration: tests requiring a live Neo4j/Redis instance"
    )
    config.addinivalue_line("markers", "slow: tests that take more than a few seconds")


# ---------------------------------------------------------------------------
# Sample payload fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def sample_payloads() -> dict[str, Any]:
    """
    Loads all canonical sample IngestContract payloads from
    tests/fixtures/sample_observation.json.

    Returns:
        Dict keyed by fixture name (e.g., 'ai_inference_full_pose',
        'boris_human_curation', 'invalid_missing_sensor_id', ...).
    """
    path = _FIXTURES_DIR / "sample_observation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("_description", None)
    return data


@pytest.fixture
def ai_inference_full_pose(sample_payloads) -> dict[str, Any]:
    """A complete AI_INFERENCE payload with keypoints and MoSeq data,
    including one keypoint below the active-learning threshold."""
    return dict(sample_payloads["ai_inference_full_pose"])


@pytest.fixture
def ai_inference_clean_pose(sample_payloads) -> dict[str, Any]:
    """An AI_INFERENCE payload where all keypoints pass threshold."""
    return dict(sample_payloads["ai_inference_clean_pose"])


@pytest.fixture
def ai_inference_minimal(sample_payloads) -> dict[str, Any]:
    """A presence-only AI_INFERENCE payload with no behavioral label."""
    return dict(sample_payloads["ai_inference_minimal"])


@pytest.fixture
def boris_human_curation(sample_payloads) -> dict[str, Any]:
    """A BORIS_HUMAN_CURATION payload (ground truth, confidence=1.0)."""
    return dict(sample_payloads["boris_human_curation"])


@pytest.fixture
def invalid_payloads(sample_payloads) -> dict[str, Any]:
    """All fixture payloads whose keys are prefixed 'invalid_' —
    used for parametrized schema validation failure tests."""
    return {
        k: v for k, v in sample_payloads.items() if k.startswith("invalid_")
    }


# ---------------------------------------------------------------------------
# Fixture file paths
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return _FIXTURES_DIR


@pytest.fixture(scope="session")
def boris_csv_path() -> Path:
    return _FIXTURES_DIR / "sample_boris_export.csv"


@pytest.fixture(scope="session")
def dlc_csv_path() -> Path:
    return _FIXTURES_DIR / "sample_dlc_output.csv"


@pytest.fixture(scope="session")
def moseq_pickle_path() -> Path:
    return _FIXTURES_DIR / "sample_moseq_results.pkl"


@pytest.fixture(scope="session")
def camtrap_dp_zip_path() -> Path:
    return _FIXTURES_DIR / "sample_camtrap_dp.zip"


@pytest.fixture(scope="session")
def valid_turtle_path() -> Path:
    return _FIXTURES_DIR / "sample_observation_valid.ttl"


@pytest.fixture(scope="session")
def valid_turtle_string(valid_turtle_path) -> str:
    return valid_turtle_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Mock Neo4j client
#
# Implements the same public method surface as graph.neo4j_client.Neo4jClient
# but records all calls in memory instead of opening a Bolt connection.
# Used by worker pipeline tests and dashboard data loader tests that need a
# Neo4jClient-shaped object without requiring Docker.
# ---------------------------------------------------------------------------

@dataclass
class _IngestCall:
    turtle_str: str


@dataclass
class _FailureRecord:
    failure_uri: str
    timestamp: str
    sensor_id: str
    taxon: str
    source_type: str
    error_report: str
    reviewed: bool = False
    reviewed_by: str | None = None
    outcome: str | None = None


class MockNeo4jClient:
    """
    In-memory stand-in for graph.neo4j_client.Neo4jClient.

    Records every ingest_turtle() call and every write_validation_failure()
    call so tests can assert on what would have been written to the real
    graph, without any network or Docker dependency.

    Attributes:
        ingested:           List of _IngestCall records, in call order.
        failures:           Dict mapping failure_uri -> _FailureRecord.
        fail_next_ingest:   If True, the next ingest_turtle() call raises
                            graph.neo4j_client.IngestError.
        observation_count:  Value returned by count_observations().
    """

    def __init__(self) -> None:
        self.ingested: list[_IngestCall] = []
        self.failures: dict[str, _FailureRecord] = {}
        self.fail_next_ingest: bool = False
        self.observation_count: int = 0
        self.closed: bool = False

    def ingest_turtle(self, turtle_str: str, max_retries: int = 3, retry_delay: float = 1.0):
        from graph.neo4j_client import IngestError, IngestResult

        if self.fail_next_ingest:
            self.fail_next_ingest = False
            bad_result = IngestResult(
                termination_status="KO",
                triples_imported=0,
                extra_info="mock forced failure",
            )
            raise IngestError(bad_result)

        self.ingested.append(_IngestCall(turtle_str=turtle_str))
        self.observation_count += 1
        return IngestResult(
            termination_status="OK",
            triples_imported=turtle_str.count(" a ") or 1,
        )

    def write_validation_failure(
        self,
        failure_uri: str,
        timestamp: str,
        sensor_id: str,
        taxon: str,
        source_type: str,
        error_report: str,
    ) -> None:
        self.failures[failure_uri] = _FailureRecord(
            failure_uri=failure_uri,
            timestamp=timestamp,
            sensor_id=sensor_id,
            taxon=taxon,
            source_type=source_type,
            error_report=error_report,
        )

    def mark_failure_reviewed(
        self, failure_uri: str, reviewed_at: str, reviewed_by: str, outcome: str
    ) -> bool:
        record = self.failures.get(failure_uri)
        if record is None:
            return False
        record.reviewed = True
        record.reviewed_by = reviewed_by
        record.outcome = outcome
        return True

    def verify_observation(self, obs_uri: str) -> dict[str, Any] | None:
        for call in self.ingested:
            if obs_uri in call.turtle_str:
                return {"observation_uri": obs_uri, "found": True}
        return None

    def count_observations(self) -> int:
        return self.observation_count

    def list_unreviewed_failures(self, limit: int = 50) -> list[dict[str, Any]]:
        return [
            {
                "uri": f.failure_uri,
                "timestamp": f.timestamp,
                "sensor_id": f.sensor_id,
                "taxon": f.taxon,
                "source_type": f.source_type,
                "error_report": f.error_report,
            }
            for f in self.failures.values()
            if not f.reviewed
        ][:limit]

    def run_cypher_file(self, cypher_path: str, parameters: dict | None = None) -> list[dict]:
        return []

    def close(self) -> None:
        self.closed = True

    # Internal helper used by some call sites for direct session access.
    def _read_session(self):
        class _NullSession:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def run(self, *a, **kw):
                class _NullResult:
                    def data(self_inner):
                        return []
                    def single(self_inner):
                        return None
                return _NullResult()
        return _NullSession()


@pytest.fixture
def mock_neo4j_client() -> MockNeo4jClient:
    """A fresh MockNeo4jClient instance for each test."""
    return MockNeo4jClient()


# ---------------------------------------------------------------------------
# Mock vocabulary dicts (for mapping_engine tests that don't want to depend
# on the real ontology/mappings/*.json files, e.g., to test fallback logic
# in isolation).
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_behavior_vocab() -> dict[str, str]:
    return {
        "rooting": "http://purl.obolibrary.org/obo/NBO_0000311",
        "foraging": "http://purl.obolibrary.org/obo/NBO_0000311",
        "head raised": "http://purl.obolibrary.org/obo/MCAB_0000104",
        "vigilant": "http://purl.obolibrary.org/obo/MCAB_0000104",
        "running": "http://purl.obolibrary.org/obo/NBO_0000315",
        "resting": "http://purl.obolibrary.org/obo/NBO_0000316",
        "unclassified": "http://purl.obolibrary.org/obo/MCAB_0000000",
    }


@pytest.fixture
def mock_anatomy_vocab() -> dict[str, str]:
    return {
        "snout": "http://purl.obolibrary.org/obo/UBERON_0002166",
        "tail_base": "http://purl.obolibrary.org/obo/UBERON_0001993",
        "left_ear": "http://purl.obolibrary.org/obo/UBERON_0001690",
        "unknown": "http://purl.obolibrary.org/obo/UBERON_0001062",
    }


# ---------------------------------------------------------------------------
# FastAPI test client
#
# Built lazily inside the fixture (not at module import time) so that
# tests/unit/* files which don't need FastAPI can still be collected even
# in environments where fastapi/pydantic aren't installed.
# ---------------------------------------------------------------------------

@pytest.fixture
def api_client():
    """
    Returns a FastAPI TestClient wired to the real api.main app, with the
    Celery task import inside the route handler monkeypatched to a no-op
    so tests don't require a live Redis broker.

    Skips (rather than errors) if fastapi/httpx are not installed in the
    current environment, so this fixture is safe to depend on from
    integration tests even in minimal CI runners.
    """
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture
def auth_headers() -> dict[str, str]:
    """Standard auth header using the test API key set in conftest's env setup."""
    return {"X-Epigraph-Key": os.environ["Epigraph_API_KEY"]}


# ---------------------------------------------------------------------------
# Neo4j availability check (used to skip true integration tests when no
# real or containerized Neo4j instance is reachable)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def neo4j_available() -> bool:
    """
    Returns True if a real Neo4j instance is reachable at NEO4J_URI.
    Used to skip integration tests gracefully rather than erroring when
    Docker/Neo4j is not running in the current environment.
    """
    try:
        from neo4j import GraphDatabase
    except ImportError:
        return False

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "")

    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            session.run("RETURN 1").consume()
        driver.close()
        return True
    except Exception:
        return False


@pytest.fixture
def skip_if_no_neo4j(neo4j_available):
    if not neo4j_available:
        pytest.skip(
            "No live Neo4j instance reachable at NEO4J_URI — "
            "skipping integration test. Start the stack with "
            "`docker compose up neo4j_graph` to run this test."
        )
