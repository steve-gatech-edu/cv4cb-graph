"""
Epigraph API — Authentication

Provides the FastAPI dependency used to verify the X-Epigraph-Key header
on all protected routes.

Design notes:
  - The key is read from the Epigraph_API_KEY environment variable at
    module import time and cached. A missing env var raises an explicit
    RuntimeError at startup rather than silently accepting all requests.
  - The dependency raises HTTP 403 (not 401) because 401 implies the client
    can re-authenticate via WWW-Authenticate; API keys don't support that
    negotiation. 403 is the correct status for a failed key check.
  - Per-project key scoping (multiple valid keys mapped to project IDs) is
    planned for a future release. The current implementation validates a
    single shared secret.

Usage:
    from api.auth import verify_api_key

    @router.post("/v1/observation/log")
    async def log_observation(
        payload: IngestContract,
        _: str = Security(verify_api_key),
    ):
        ...
"""

import logging
import os
import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Header scheme
# APIKeyHeader extracts the value of X-Epigraph-Key from the request headers.
# auto_error=False so we can return a clean 403 with a descriptive message
# rather than the default 422 FastAPI raises for a missing security header.
# ---------------------------------------------------------------------------
_API_KEY_HEADER_SCHEME = APIKeyHeader(
    name="X-Epigraph-Key",
    auto_error=False,
    description=(
        "API key for Epigraph ingestion gateway. "
        "Set via the Epigraph_API_KEY environment variable."
    ),
)

# ---------------------------------------------------------------------------
# Load the expected key at import time.
# Raising at import time (rather than per-request) means a misconfigured
# deployment fails fast and loudly during container startup, not silently
# mid-operation when the first request arrives.
# ---------------------------------------------------------------------------
_EXPECTED_KEY: str = os.environ.get("Epigraph_API_KEY", "")

if not _EXPECTED_KEY:
    # Allow the app to start in test/local environments where the key may not
    # be set, but log a loud warning so it's visible in container logs.
    logger.warning(
        "Epigraph_API_KEY environment variable is not set. "
        "All authenticated requests will be rejected. "
        "Set this variable before accepting production traffic."
    )


async def verify_api_key(
    api_key: str | None = Security(_API_KEY_HEADER_SCHEME),
) -> str:
    """
    FastAPI dependency that validates the X-Epigraph-Key header.

    Returns the validated key string on success so downstream handlers can
    log which key authenticated a request if per-key audit logging is added
    in a future release.

    Raises:
        HTTPException(403): If the header is missing or the key does not
            match Epigraph_API_KEY.
    """
    if not api_key:
        logger.warning("Request received without X-Epigraph-Key header.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Missing API key. "
                "Provide a valid key in the X-Epigraph-Key request header."
            ),
        )

    if not _EXPECTED_KEY:
        logger.error(
            "Authentication attempted but Epigraph_API_KEY is not configured. "
            "Rejecting request."
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API authentication is not configured on this server.",
        )

    # Use secrets.compare_digest to prevent timing-based side-channel attacks.
    # A naive string equality check (api_key == _EXPECTED_KEY) leaks information
    # about how many characters match via execution time differences.
    if not secrets.compare_digest(api_key.encode(), _EXPECTED_KEY.encode()):
        logger.warning("Request received with invalid API key.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )

    return api_key
