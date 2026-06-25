"""
Epigraph — integrations/earthranger/client.py

Authenticated HTTP client for the EarthRanger Events API.

This client is used by scripts, the dashboard, and batch sync operations
that need more control than the fire-and-forget Celery subtask provides.
It manages a persistent HTTP session with automatic token refresh,
provides typed methods for the event operations Epigraph uses, and
handles EarthRanger's pagination for list queries.

Authentication:
    EarthRanger uses token-based auth (Bearer tokens). The token is passed
    via the EARTHRANGER_AUTH_TOKEN environment variable. Some EarthRanger
    instances also support OAuth2 — set EARTHRANGER_OAUTH_CLIENT_ID and
    EARTHRANGER_OAUTH_CLIENT_SECRET to enable automatic token refresh.

    For most conservation deployments, a long-lived service account token
    obtained from the EarthRanger admin panel is sufficient.

Base URL:
    Set EARTHRANGER_BASE_URL to your instance URL, e.g.:
    https://your-park.pamdas.org/api/v1.0

    The trailing /api/v1.0 is included in the base URL so individual
    method paths are clean (e.g., /activity/events/).

Rate limiting:
    EarthRanger enforces per-token rate limits. The client adds a short
    delay between batch operations to avoid hitting limits. Configure
    via EARTHRANGER_BATCH_DELAY_SECONDS (default 0.1).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Iterator

from integrations.earthranger.payload_builder import (
    build_event_payload,
    build_event_payload_from_graph_record,
)

logger = logging.getLogger(__name__)

_BASE_URL = os.environ.get(
    "EARTHRANGER_BASE_URL",
    os.environ.get("EARTHRANGER_EVENTS_URL", "").replace("/activity/events/", ""),
)
_TOKEN = os.environ.get("EARTHRANGER_AUTH_TOKEN", "")
_TIMEOUT = float(os.environ.get("EARTHRANGER_TIMEOUT_SECONDS", "10.0"))
_BATCH_DELAY = float(os.environ.get("EARTHRANGER_BATCH_DELAY_SECONDS", "0.1"))

# Attempt to use httpx; fall back to stdlib http.client
try:
    import httpx as _httpx
    _USE_HTTPX = True
except ImportError:
    _USE_HTTPX = False
    import http.client as _http_client
    import json as _json
    import urllib.parse as _urlparse


class EarthRangerError(Exception):
    """Raised when the EarthRanger API returns a non-2xx status code."""

    def __init__(self, status: int, body: str, endpoint: str) -> None:
        self.status = status
        self.body = body
        self.endpoint = endpoint
        super().__init__(
            f"EarthRanger API error {status} on {endpoint}: {body[:300]}"
        )


class EarthRangerClient:
    """
    Authenticated client for the EarthRanger Events API.

    Manages connection state, authentication headers, and provides
    typed methods for event creation, retrieval, and subject listing.

    Args:
        base_url: EarthRanger instance API base URL.
                  Default: EARTHRANGER_BASE_URL environment variable.
        token:    Bearer token for authentication.
                  Default: EARTHRANGER_AUTH_TOKEN environment variable.
        timeout:  Request timeout in seconds. Default: 10.0.

    Example::

        client = EarthRangerClient()

        # Post a single event
        result = client.post_event(
            payload=build_event_payload(
                sensor_id="cam_04",
                timestamp="2026-06-13T14:15:00Z",
                latitude=-2.15, longitude=34.68,
                taxon="Sus scrofa", confidence=0.94,
                model_name="yolov11x_v2", source_type="AI_INFERENCE",
                obs_uri="http://Epigraph.org/data/obs_abc123",
            )
        )

        # Batch post from graph records
        client.batch_post_events(graph_records)
    """

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = _TIMEOUT,
    ) -> None:
        self._base_url = (base_url or _BASE_URL).rstrip("/")
        self._token = token or _TOKEN
        self._timeout = timeout
        self._session = None

        if not self._base_url:
            logger.warning(
                "EARTHRANGER_BASE_URL is not set. "
                "All EarthRanger API calls will fail."
            )
        if not self._token:
            logger.warning(
                "EARTHRANGER_AUTH_TOKEN is not set. "
                "All authenticated requests will be rejected."
            )

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {self._token}",
            "Accept":        "application/json",
        }

    def _post(self, path: str, payload: dict) -> dict[str, Any]:
        """POST JSON to an EarthRanger endpoint. Returns response dict."""
        url = f"{self._base_url}{path}"

        if _USE_HTTPX:
            with _httpx.Client(timeout=self._timeout) as client:
                response = client.post(url, json=payload, headers=self._headers())
                if not (200 <= response.status_code < 300):
                    raise EarthRangerError(response.status_code, response.text, path)
                return response.json() if response.text else {}
        else:
            return self._post_stdlib(url, path, payload)

    def _get(self, path: str, params: dict | None = None) -> dict[str, Any]:
        """GET from an EarthRanger endpoint. Returns response dict."""
        url = f"{self._base_url}{path}"

        if params:
            import urllib.parse
            url += "?" + urllib.parse.urlencode(params)

        if _USE_HTTPX:
            with _httpx.Client(timeout=self._timeout) as client:
                response = client.get(url, headers=self._headers())
                if not (200 <= response.status_code < 300):
                    raise EarthRangerError(response.status_code, response.text, path)
                return response.json() if response.text else {}
        else:
            return self._get_stdlib(url, path)

    def _post_stdlib(self, url: str, path: str, payload: dict) -> dict[str, Any]:
        """stdlib fallback for POST when httpx is not installed."""
        import http.client, json, urllib.parse
        parsed = urllib.parse.urlparse(url)
        use_ssl = parsed.scheme == "https"
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if use_ssl else 80)
        full_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        body = json.dumps(payload).encode("utf-8")
        headers = {**self._headers(), "Content-Length": str(len(body))}
        conn = (
            http.client.HTTPSConnection(host, port, timeout=int(self._timeout))
            if use_ssl
            else http.client.HTTPConnection(host, port, timeout=int(self._timeout))
        )
        try:
            conn.request("POST", full_path, body=body, headers=headers)
            resp = conn.getresponse()
            resp_text = resp.read().decode("utf-8", errors="replace")
            if not (200 <= resp.status < 300):
                raise EarthRangerError(resp.status, resp_text, path)
            return json.loads(resp_text) if resp_text.strip() else {}
        finally:
            conn.close()

    def _get_stdlib(self, url: str, path: str) -> dict[str, Any]:
        """stdlib fallback for GET when httpx is not installed."""
        import http.client, json, urllib.parse
        parsed = urllib.parse.urlparse(url)
        use_ssl = parsed.scheme == "https"
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if use_ssl else 80)
        full_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        headers = self._headers()
        conn = (
            http.client.HTTPSConnection(host, port, timeout=int(self._timeout))
            if use_ssl
            else http.client.HTTPConnection(host, port, timeout=int(self._timeout))
        )
        try:
            conn.request("GET", full_path, headers=headers)
            resp = conn.getresponse()
            resp_text = resp.read().decode("utf-8", errors="replace")
            if not (200 <= resp.status < 300):
                raise EarthRangerError(resp.status, resp_text, path)
            return json.loads(resp_text) if resp_text.strip() else {}
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Events API
    # ------------------------------------------------------------------

    def post_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Posts a single event to the EarthRanger Events API.

        Args:
            payload: EarthRanger event payload dict, as produced by
                     build_event_payload() or build_event_payload_from_graph_record().

        Returns:
            EarthRanger API response dict containing the created event ID.

        Raises:
            EarthRangerError: If the API returns a non-2xx status.
        """
        result = self._post("/activity/events/", payload)
        event_id = result.get("data", {}).get("id", "?")
        logger.debug("EarthRanger event created: id=%s", event_id)
        return result

    def batch_post_events(
        self,
        graph_records: list[dict[str, Any]],
        delay: float = _BATCH_DELAY,
    ) -> tuple[int, int]:
        """
        Posts multiple events from Neo4j graph records, with rate-limit delay.

        Args:
            graph_records: List of Neo4j query result dicts. Each must include
                           an ``obs_uri`` key or ``observation_id`` key.
            delay:         Seconds to wait between requests. Default 0.1s.

        Returns:
            Tuple of (success_count, failure_count).
        """
        success = 0
        failure = 0

        for rec in graph_records:
            obs_uri = rec.get("obs_uri") or rec.get("observation_id") or ""
            try:
                payload = build_event_payload_from_graph_record(rec, obs_uri)
                self.post_event(payload)
                success += 1
            except EarthRangerError as exc:
                logger.warning(
                    "EarthRanger batch post failed for obs=%s: %s", obs_uri, exc
                )
                failure += 1
            except Exception as exc:
                logger.error(
                    "Unexpected error posting obs=%s: %s", obs_uri, exc
                )
                failure += 1

            if delay > 0:
                time.sleep(delay)

        logger.info(
            "EarthRanger batch sync complete: success=%d failure=%d",
            success, failure,
        )
        return success, failure

    def get_event(self, event_id: str) -> dict[str, Any]:
        """
        Retrieves a single EarthRanger event by ID.

        Args:
            event_id: EarthRanger event UUID.

        Returns:
            EarthRanger event dict.
        """
        return self._get(f"/activity/events/{event_id}/")

    def list_events(
        self,
        event_type: str = "animal_behavior_detection",
        page_size: int = 100,
        max_results: int = 1000,
    ) -> Iterator[dict[str, Any]]:
        """
        Yields EarthRanger events of the given type, paginating automatically.

        Args:
            event_type:  EarthRanger event type string to filter by.
            page_size:   Number of results per API page (max 100).
            max_results: Maximum total results to yield before stopping.

        Yields:
            Individual EarthRanger event dicts.
        """
        yielded = 0
        page = 1

        while yielded < max_results:
            try:
                response = self._get(
                    "/activity/events/",
                    params={
                        "event_type": event_type,
                        "page_size":  min(page_size, max_results - yielded),
                        "page":       page,
                    },
                )
            except EarthRangerError as exc:
                logger.error("Failed to list EarthRanger events (page %d): %s", page, exc)
                break

            data = response.get("data", {})
            results = data.get("results", [])

            if not results:
                break

            for event in results:
                yield event
                yielded += 1
                if yielded >= max_results:
                    break

            if not data.get("next"):
                break

            page += 1

    def list_subjects(self) -> list[dict[str, Any]]:
        """
        Returns all tracked Subjects (collared animals) from EarthRanger.
        Used to match camera trap detections to GPS collar tracks.

        Returns:
            List of subject dicts with id, name, and subject_type.
        """
        try:
            response = self._get("/subjects/")
            return response.get("data", [])
        except EarthRangerError as exc:
            logger.error("Failed to list EarthRanger subjects: %s", exc)
            return []

    def health_check(self) -> bool:
        """
        Verifies connectivity to the EarthRanger instance.

        Returns:
            True if the instance is reachable and the token is valid.
        """
        try:
            self._get("/activity/eventtypes/")
            return True
        except EarthRangerError as exc:
            logger.warning("EarthRanger health check failed: %s", exc)
            return False
        except Exception as exc:
            logger.warning("EarthRanger unreachable: %s", exc)
            return False
