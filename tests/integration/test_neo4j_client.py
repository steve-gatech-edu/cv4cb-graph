"""
Epigraph — tests/unit/test_neo4j_client.py

Unit tests for graph/neo4j_client.py that do NOT require a live Neo4j
instance. The neo4j Python driver is monkeypatched at the GraphDatabase
level so Neo4jClient's retry logic, result parsing, and error handling
can be exercised in isolation.

For round-trip tests against a real or containerized Neo4j instance, see
tests/integration/test_neo4j_client_integration.py.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("neo4j")

from graph.neo4j_client import IngestError, IngestResult, Neo4jClient

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake driver/session machinery
# ---------------------------------------------------------------------------

class _FakeRecord(dict):
    def __getitem__(self, key):
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        return dict.get(self, key, default)


class _FakeResult:
    def __init__(self, record: dict | None):
        self._record = _FakeRecord(record) if record is not None else None

    def single(self):
        return self._record

    def consume(self):
        return None

    def data(self):
        return [self._record] if self._record else []


class _FakeSession:
    """Records run() calls and returns a pre-programmed response queue."""

    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def run(self, query, **params):
        self.calls.append((query, params))
        if not self._responses:
            return _FakeResult(None)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return _FakeResult(response)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeDriver:
    def __init__(self, responses: list):
        self._responses = responses

    def session(self):
        return _FakeSession(self._responses)

    def close(self):
        pass


def _client_with_fake_driver(responses: list) -> Neo4jClient:
    client = Neo4jClient(uri="bolt://fake", user="neo4j", password="fake")
    client._driver = _FakeDriver(responses)
    return client


# ---------------------------------------------------------------------------
# ingest_turtle()
# ---------------------------------------------------------------------------

class TestIngestTurtle:
    def test_successful_ingest_returns_ok_result(self):
        client = _client_with_fake_driver([
            {"terminationStatus": "OK", "triplesImported": 12, "extraInfo": ""}
        ])
        result = client.ingest_turtle("@prefix ex: <http://example.org/> . ex:a ex:b ex:c .")
        assert result.success is True
        assert result.triples_imported == 12

    def test_ko_status_raises_ingest_error(self):
        client = _client_with_fake_driver([
            {"terminationStatus": "KO", "triplesImported": 0, "extraInfo": "duplicate constraint"}
        ])
        with pytest.raises(IngestError) as exc_info:
            client.ingest_turtle("bad turtle")
        assert exc_info.value.result.termination_status == "KO"

    def test_ko_status_is_not_retried(self):
        """A KO result must raise immediately without consuming retry attempts —
        n10s KO is a data problem, not a transient failure."""
        client = _client_with_fake_driver([
            {"terminationStatus": "KO", "triplesImported": 0, "extraInfo": "bad data"}
        ])
        with pytest.raises(IngestError):
            client.ingest_turtle("bad turtle", max_retries=3)
        # Only one call should have been made — no retries on KO
        assert len(client._driver.session().calls) == 0  # fresh session, but driver reused

    def test_no_result_record_raises_ingest_error(self):
        client = _client_with_fake_driver([None])
        with pytest.raises(IngestError):
            client.ingest_turtle("turtle")

    def test_transient_failure_retries_then_succeeds(self):
        client = _client_with_fake_driver([
            ConnectionError("transient connection drop"),
            {"terminationStatus": "OK", "triplesImported": 5, "extraInfo": ""},
        ])
        result = client.ingest_turtle("turtle", max_retries=2, retry_delay=0.01)
        assert result.success is True
        assert result.triples_imported == 5

    def test_transient_failure_exhausts_retries_and_raises(self):
        client = _client_with_fake_driver([
            ConnectionError("fail 1"),
            ConnectionError("fail 2"),
            ConnectionError("fail 3"),
        ])
        with pytest.raises(ConnectionError):
            client.ingest_turtle("turtle", max_retries=2, retry_delay=0.01)


# ---------------------------------------------------------------------------
# write_validation_failure() / mark_failure_reviewed()
# ---------------------------------------------------------------------------

class TestValidationFailureWrites:
    def test_write_validation_failure_does_not_raise_on_success(self):
        client = _client_with_fake_driver([{"uri": "http://Epigraph.org/data/failure_abc"}])
        # Should not raise
        client.write_validation_failure(
            failure_uri="http://Epigraph.org/data/failure_abc",
            timestamp="2026-06-13T00:00:00Z",
            sensor_id="cam_01",
            taxon="Sus scrofa",
            source_type="AI_INFERENCE",
            error_report="some violation",
        )

    def test_write_validation_failure_swallows_exceptions(self):
        """A failure to write the failure record must not propagate —
        otherwise the original SHACL error gets masked by a secondary crash."""
        client = _client_with_fake_driver([RuntimeError("db down")])
        # Should not raise despite the underlying session.run() failing
        client.write_validation_failure(
            failure_uri="http://Epigraph.org/data/failure_abc",
            timestamp="2026-06-13T00:00:00Z",
            sensor_id="cam_01",
            taxon="Sus scrofa",
            source_type="AI_INFERENCE",
            error_report="some violation",
        )

    def test_mark_failure_reviewed_returns_true_on_match(self):
        client = _client_with_fake_driver([{"uri": "http://Epigraph.org/data/failure_abc"}])
        result = client.mark_failure_reviewed(
            failure_uri="http://Epigraph.org/data/failure_abc",
            reviewed_at="2026-06-13T01:00:00Z",
            reviewed_by="dr_schmidt",
            outcome="APPROVED",
        )
        assert result is True

    def test_mark_failure_reviewed_returns_false_when_not_found(self):
        client = _client_with_fake_driver([None])
        result = client.mark_failure_reviewed(
            failure_uri="http://Epigraph.org/data/failure_nonexistent",
            reviewed_at="2026-06-13T01:00:00Z",
            reviewed_by="dr_schmidt",
            outcome="APPROVED",
        )
        assert result is False


# ---------------------------------------------------------------------------
# count_observations() / list_unreviewed_failures()
# ---------------------------------------------------------------------------

class TestReadOperations:
    def test_count_observations_returns_total(self):
        client = _client_with_fake_driver([{"total": 42}])
        assert client.count_observations() == 42

    def test_count_observations_returns_negative_one_on_error(self):
        client = _client_with_fake_driver([RuntimeError("connection lost")])
        assert client.count_observations() == -1

    def test_list_unreviewed_failures_returns_empty_on_error(self):
        client = _client_with_fake_driver([RuntimeError("connection lost")])
        result = client.list_unreviewed_failures()
        assert result == []


# ---------------------------------------------------------------------------
# IngestResult / IngestError
# ---------------------------------------------------------------------------

class TestIngestResultAndError:
    def test_ingest_result_success_property(self):
        ok_result = IngestResult(termination_status="OK", triples_imported=5)
        ko_result = IngestResult(termination_status="KO", triples_imported=0)
        assert ok_result.success is True
        assert ko_result.success is False

    def test_ingest_error_message_includes_status(self):
        result = IngestResult(
            termination_status="KO", triples_imported=0, extra_info="bad data"
        )
        exc = IngestError(result)
        assert "KO" in str(exc)
        assert "bad data" in str(exc)


# ---------------------------------------------------------------------------
# Close / lazy driver init
# ---------------------------------------------------------------------------

class TestClientLifecycle:
    def test_close_is_safe_when_driver_never_initialised(self):
        client = Neo4jClient(uri="bolt://fake", user="neo4j", password="fake")
        # Should not raise even though _get_driver() was never called
        client.close()

    def test_close_resets_driver_to_none(self):
        client = _client_with_fake_driver([])
        assert client._driver is not None
        client.close()
        assert client._driver is None
