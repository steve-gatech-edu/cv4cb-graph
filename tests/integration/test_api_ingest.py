"""
Epigraph — tests/integration/test_api_ingest.py

Integration tests for the FastAPI gateway (api/main.py + api/routers/observations.py),
exercised via FastAPI's TestClient over the real ASGI app — full request parsing,
authentication dependency, Pydantic validation, and response serialization.

Celery isolation:
    The route handlers import `process_and_route_observation` lazily, inside
    the function body, specifically so the gateway can start without a live
    Celery/Redis broker (see api/routers/observations.py module docstring).
    These tests exploit that same property: rather than running a real Celery
    worker, we monkeypatch `workers.tasks.process_observation.process_and_route_observation`
    with a stand-in object exposing `.apply_async()`, so the HTTP layer is
    tested end-to-end without requiring Redis.

    This means these tests verify: auth -> schema validation -> task dispatch
    call shape -> response serialization. They do NOT verify that the Celery
    task itself runs correctly — that is covered by
    tests/unit/test_mapping_engine.py, test_rdf_builder.py, and
    test_shacl_validator.py, plus the full pipeline integration test in
    test_neo4j_roundtrip.py (gated on a live Neo4j instance).
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fake Celery task stand-in
# ---------------------------------------------------------------------------

@dataclass
class _FakeAsyncResult:
    id: str = "fake-task-id-00000000"


@dataclass
class _FakeCeleryTask:
    """Drop-in replacement for the Celery shared_task object exposing
    .apply_async(), recording every dispatched call for assertions."""
    calls: list = field(default_factory=list)
    next_id: str = "fake-task-id-00000000"

    def apply_async(self, args=None, queue=None, **kwargs):
        self.calls.append({"args": args, "queue": queue, **kwargs})
        return _FakeAsyncResult(id=self.next_id)


@pytest.fixture
def fake_celery_task(monkeypatch) -> _FakeCeleryTask:
    """
    Installs a fake `process_and_route_observation` task into
    sys.modules['workers.tasks.process_observation'] so the route handler's
    local `from workers.tasks.process_observation import
    process_and_route_observation` resolves to our fake object instead of
    attempting a real Redis connection.
    """
    fake_task = _FakeCeleryTask()

    fake_module = types.ModuleType("workers.tasks.process_observation")
    fake_module.process_and_route_observation = fake_task
    monkeypatch.setitem(sys.modules, "workers.tasks.process_observation", fake_module)

    yield fake_task


# ---------------------------------------------------------------------------
# /health — unauthenticated
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200_without_auth(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200

    def test_health_response_shape(self, api_client):
        response = api_client.get("/health")
        body = response.json()
        assert body["status"] == "ok"
        assert "service" in body
        assert "version" in body


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

class TestAuthentication:
    def test_missing_api_key_returns_403(self, api_client, ai_inference_minimal):
        response = api_client.post("/v1/observation/log", json=ai_inference_minimal)
        assert response.status_code == 403

    def test_wrong_api_key_returns_403(self, api_client, ai_inference_minimal):
        response = api_client.post(
            "/v1/observation/log",
            json=ai_inference_minimal,
            headers={"X-Epigraph-Key": "wrong_key_entirely"},
        )
        assert response.status_code == 403

    def test_correct_api_key_passes_auth(
        self, api_client, auth_headers, ai_inference_minimal, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=ai_inference_minimal,
            headers=auth_headers,
        )
        assert response.status_code != 403


# ---------------------------------------------------------------------------
# POST /v1/observation/log — success path
# ---------------------------------------------------------------------------

class TestLogObservationSuccess:
    def test_valid_payload_returns_202(
        self, api_client, auth_headers, ai_inference_full_pose, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=ai_inference_full_pose,
            headers=auth_headers,
        )
        assert response.status_code == 202

    def test_response_includes_task_id(
        self, api_client, auth_headers, ai_inference_minimal, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=ai_inference_minimal,
            headers=auth_headers,
        )
        body = response.json()
        assert body["task_id"] == fake_celery_task.next_id

    def test_task_dispatched_to_observations_queue(
        self, api_client, auth_headers, ai_inference_minimal, fake_celery_task
    ):
        api_client.post(
            "/v1/observation/log",
            json=ai_inference_minimal,
            headers=auth_headers,
        )
        assert len(fake_celery_task.calls) == 1
        assert fake_celery_task.calls[0]["queue"] == "observations"

    def test_dispatched_payload_preserves_sensor_id(
        self, api_client, auth_headers, ai_inference_full_pose, fake_celery_task
    ):
        api_client.post(
            "/v1/observation/log",
            json=ai_inference_full_pose,
            headers=auth_headers,
        )
        dispatched_args = fake_celery_task.calls[0]["args"]
        dispatched_payload = dispatched_args[0]
        assert dispatched_payload["sensor_id"] == ai_inference_full_pose["sensor_id"]

    def test_boris_payload_accepted(
        self, api_client, auth_headers, boris_human_curation, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=boris_human_curation,
            headers=auth_headers,
        )
        assert response.status_code == 202


# ---------------------------------------------------------------------------
# POST /v1/observation/log — validation failure path
# ---------------------------------------------------------------------------

class TestLogObservationValidationFailure:
    def test_missing_required_field_returns_422(
        self, api_client, auth_headers, invalid_payloads, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=invalid_payloads["invalid_missing_sensor_id"],
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_invalid_source_type_returns_422(
        self, api_client, auth_headers, invalid_payloads, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=invalid_payloads["invalid_bad_source_type"],
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_out_of_range_latitude_returns_422(
        self, api_client, auth_headers, invalid_payloads, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=invalid_payloads["invalid_out_of_range_latitude"],
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_validation_failure_does_not_dispatch_task(
        self, api_client, auth_headers, invalid_payloads, fake_celery_task
    ):
        api_client.post(
            "/v1/observation/log",
            json=invalid_payloads["invalid_missing_sensor_id"],
            headers=auth_headers,
        )
        assert len(fake_celery_task.calls) == 0

    def test_422_response_includes_field_detail(
        self, api_client, auth_headers, invalid_payloads, fake_celery_task
    ):
        response = api_client.post(
            "/v1/observation/log",
            json=invalid_payloads["invalid_missing_sensor_id"],
            headers=auth_headers,
        )
        body = response.json()
        assert "detail" in body
        locs = [tuple(e.get("loc", [])) for e in body["detail"]]
        assert any("sensor_id" in loc for loc in locs)


# ---------------------------------------------------------------------------
# POST /v1/observations/batch
# ---------------------------------------------------------------------------

class TestBatchEndpoint:
    def test_batch_with_mixed_valid_and_invalid_records(
        self, api_client, auth_headers, ai_inference_minimal,
        invalid_payloads, fake_celery_task,
    ):
        batch = [
            ai_inference_minimal,
            invalid_payloads["invalid_missing_sensor_id"],
            ai_inference_minimal,
        ]
        response = api_client.post(
            "/v1/observations/batch",
            json=batch,
            headers=auth_headers,
        )
        assert response.status_code == 202
        body = response.json()
        assert body["accepted"] == 2
        assert body["rejected"] == 1
        assert len(body["errors"]) == 1
        assert body["errors"][0]["index"] == 1

    def test_batch_all_valid_dispatches_all(
        self, api_client, auth_headers, ai_inference_minimal, fake_celery_task
    ):
        batch = [ai_inference_minimal, ai_inference_minimal, ai_inference_minimal]
        response = api_client.post(
            "/v1/observations/batch",
            json=batch,
            headers=auth_headers,
        )
        body = response.json()
        assert body["accepted"] == 3
        assert body["rejected"] == 0
        assert len(fake_celery_task.calls) == 3

    def test_batch_exceeding_max_size_returns_413(
        self, api_client, auth_headers, ai_inference_minimal, fake_celery_task
    ):
        from api.models.observation import BATCH_MAX_SIZE
        oversized_batch = [ai_inference_minimal] * (BATCH_MAX_SIZE + 1)
        response = api_client.post(
            "/v1/observations/batch",
            json=oversized_batch,
            headers=auth_headers,
        )
        assert response.status_code == 413

    def test_batch_requires_auth(self, api_client, ai_inference_minimal):
        response = api_client.post(
            "/v1/observations/batch", json=[ai_inference_minimal]
        )
        assert response.status_code == 403
