"""
Epigraph API — FastAPI Application Entry Point

This module defines the FastAPI application instance, configures middleware,
registers the health check route, and mounts all versioned routers.

Lifespan:
  The async lifespan context manager handles startup and shutdown events.
  On startup it logs the service version and validates that the
  Epigraph_API_KEY environment variable is set, so a misconfigured
  deployment fails visibly rather than silently accepting all requests.
  On shutdown it logs a clean exit message.

Middleware:
  - RequestLoggingMiddleware: logs method, path, status code, and wall-clock
    duration for every request. Kept lightweight — no body inspection.
  - CORSMiddleware: permissive by default for local development. Lock down
    allowed_origins via the CORS_ALLOWED_ORIGINS environment variable in
    production deployments where the dashboard and API are on separate origins.

OpenAPI:
  Swagger UI is served at /docs and ReDoc at /redoc. Both are enabled in
  all environments. If either needs to be disabled in production, set
  Epigraph_DISABLE_DOCS=true and the lifespan handler will patch them out.

Error handling:
  A global exception handler catches unhandled exceptions that escape route
  handlers and returns a clean JSON 500 rather than leaking stack traces.
  Pydantic ValidationErrors that escape via unexpected code paths are caught
  separately and returned as 422 with structured error detail.

Entry point:
  Run locally with:
      uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
  In the Docker container the command is set in docker-compose.yml.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from api import __service__, __version__
from api.models.observation import HealthResponse
from api.routers import observations

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
# Use a structured format that plays well with container log aggregators
# (CloudWatch, GCP Logging, Datadog). The format is plain text here;
# swap for python-json-logger in production if JSON log ingestion is required.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — startup and shutdown hooks
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Async context manager that runs on application startup and shutdown.

    Startup:
      - Logs the service name and version.
      - Warns if Epigraph_API_KEY is not set (all authenticated requests
        will be rejected until it is configured).
      - Warns if REDIS_URL is not set (task dispatch will fail at runtime).

    Shutdown:
      - Logs a clean exit message.
    """
    # ---- Startup ----
    logger.info("Starting %s v%s", __service__, __version__)

    api_key = os.environ.get("Epigraph_API_KEY", "")
    if not api_key:
        logger.warning(
            "Epigraph_API_KEY is not set. "
            "All authenticated requests will return 403 until this is configured."
        )

    redis_url = os.environ.get("REDIS_URL", "")
    if not redis_url:
        logger.warning(
            "REDIS_URL is not set. "
            "Task dispatch will fail when observations are submitted."
        )

    neo4j_uri = os.environ.get("NEO4J_URI", "")
    if not neo4j_uri:
        logger.warning(
            "NEO4J_URI is not set. "
            "Graph ingestion will fail in the Celery worker layer."
        )

    logger.info("%s startup complete. Accepting requests.", __service__)

    yield

    # ---- Shutdown ----
    logger.info("%s shutting down.", __service__)


# ---------------------------------------------------------------------------
# FastAPI application instance
# ---------------------------------------------------------------------------

# Determine whether to disable OpenAPI docs in production.
# Set Epigraph_DISABLE_DOCS=true to serve no /docs or /redoc endpoints.
_disable_docs = os.environ.get("Epigraph_DISABLE_DOCS", "").lower() in (
    "true", "1", "yes"
)

app = FastAPI(
    title="Epigraph Ingestion Gateway",
    description=(
        "Semantic knowledge graph infrastructure for wildlife behavioral data. "
        "Accepts observation payloads from computer vision pipelines, pose "
        "estimation models, and manual ethogram tools, validates schema, and "
        "enqueues them for ontological enrichment and graph ingestion.\n\n"
        "**Authentication:** All routes except `/health` require the "
        "`X-Epigraph-Key` header.\n\n"
        "**Processing:** All enrichment is asynchronous. The API returns "
        "`202 Accepted` immediately after enqueueing. Monitor processing "
        "via Celery Flower (if enabled) or the Neo4j Browser."
    ),
    version=__version__,
    contact={
        "name": "Epigraph Project",
        "url": "https://github.com/your-org/Epigraph",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
    docs_url=None if _disable_docs else "/docs",
    redoc_url=None if _disable_docs else "/redoc",
    openapi_url=None if _disable_docs else "/openapi.json",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# CORS middleware
# ---------------------------------------------------------------------------
# Default: allow all origins for local development.
# In production, set CORS_ALLOWED_ORIGINS to a comma-separated list of
# permitted origins (e.g., "https://dashboard.Epigraph.org,https://Epigraph.org").

_raw_origins = os.environ.get("CORS_ALLOWED_ORIGINS", "*")
_allowed_origins: list[str] = (
    ["*"]
    if _raw_origins.strip() == "*"
    else [o.strip() for o in _raw_origins.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_raw_origins.strip() != "*",  # credentials require explicit origins
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Epigraph-Key"],
)


# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> Response:
    """
    Logs the HTTP method, path, response status code, and wall-clock duration
    for every request. Does not inspect request or response bodies.

    Structured log line format:
        method=POST path=/v1/observation/log status=202 duration_ms=4.2
    """
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000

    # Skip logging the health check to avoid filling logs with liveness probes.
    if request.url.path != "/health":
        logger.info(
            "method=%s path=%s status=%d duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )

    return response


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catches any unhandled exception that escapes route handlers and returns
    a clean JSON 500 response. Logs the full traceback at ERROR level.

    This prevents stack traces from leaking to API consumers in production
    while ensuring the error is captured in logs.
    """
    logger.exception(
        "Unhandled exception on %s %s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": (
                "An unexpected server error occurred. "
                "This has been logged and will be investigated. "
                "If this persists, contact the Epigraph team."
            )
        },
    )


@app.exception_handler(ValidationError)
async def pydantic_validation_exception_handler(
    request: Request, exc: ValidationError
) -> JSONResponse:
    """
    Catches Pydantic ValidationErrors that escape the normal FastAPI
    request parsing path (e.g., from manual model_validate() calls in
    route handlers). Returns a structured 422 response matching FastAPI's
    built-in validation error format.
    """
    logger.warning(
        "Pydantic ValidationError on %s %s: %s",
        request.method,
        request.url.path,
        exc,
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(include_url=False)},
    )


# ---------------------------------------------------------------------------
# Health check — unauthenticated
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check",
    description=(
        "Returns service status. Does not require authentication. "
        "Used by Docker HEALTHCHECK, load balancers, and orchestration platforms "
        "to determine when the container is ready to receive traffic."
    ),
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    """
    Liveness probe endpoint.

    Returns 200 OK as long as the FastAPI process is running. Does not
    check Redis or Neo4j connectivity — those are infrastructure concerns
    monitored separately. A 200 here guarantees only that the gateway
    process is alive and can parse requests.
    """
    return HealthResponse(
        status="ok",
        service=__service__,
        version=__version__,
    )


# ---------------------------------------------------------------------------
# Router registration
# ---------------------------------------------------------------------------
# All versioned routes are defined in api/routers/ and registered here.
# The authentication dependency is applied at the router level in each
# router module, not here, so the /health route above remains unauthenticated.

app.include_router(observations.router)


# ---------------------------------------------------------------------------
# Root redirect — convenience for browser navigation
# ---------------------------------------------------------------------------

@app.get(
    "/",
    include_in_schema=False,
    status_code=status.HTTP_200_OK,
)
async def root() -> JSONResponse:
    """
    Root path. Returns a brief service description and links to documentation.
    Not included in the OpenAPI schema.
    """
    return JSONResponse(
        content={
            "service": __service__,
            "version": __version__,
            "description": (
                "Epigraph semantic knowledge graph ingestion gateway. "
                "See /docs for interactive API documentation."
            ),
            "endpoints": {
                "health": "/health",
                "docs": "/docs",
                "redoc": "/redoc",
                "log_observation": "POST /v1/observation/log",
                "batch_observations": "POST /v1/observations/batch",
            },
        }
    )
