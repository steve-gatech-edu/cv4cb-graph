"""
Epigraph API — Observation Route Handlers

Defines the FastAPI routes for submitting behavioral observations:

    POST /v1/observation/log        Single observation ingestion
    POST /v1/observations/batch     Batch ingestion (up to 1,000 per request)

Both routes follow the same pattern:
  1. Authenticate via X-Epigraph-Key (enforced by the verify_api_key dependency)
  2. Validate the Pydantic schema (enforced by FastAPI's request parsing)
  3. Dispatch to the Celery task queue via .delay()
  4. Return 202 Accepted immediately

Neither route performs semantic enrichment, ontology resolution, SHACL
validation, or database writes. All of that happens asynchronously in the
Celery worker layer (workers/tasks/process_observation.py).

Celery import handling:
  The Celery task is imported lazily inside the route handler functions rather
  than at module level. This allows the FastAPI app to start and serve /health
  requests even if the Celery/Redis connection is temporarily unavailable,
  making the gateway more resilient during container startup sequencing.
  The import will fail at request time (with a 500) if Celery is genuinely
  unavailable when an observation is submitted — which is the correct behavior.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Security, status
from pydantic import ValidationError

from api.auth import verify_api_key
from api.models.observation import (
    BATCH_MAX_SIZE,
    BatchError,
    BatchResponse,
    IngestContract,
    ObservationResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Observations"],
    dependencies=[Depends(verify_api_key)],
)


# ---------------------------------------------------------------------------
# Single observation
# ---------------------------------------------------------------------------

@router.post(
    "/v1/observation/log",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ObservationResponse,
    summary="Submit a single behavioral observation",
    description=(
        "Accepts a structured observation payload, validates the schema, and "
        "enqueues it for semantic enrichment, SHACL validation, graph ingestion, "
        "and EarthRanger sync. Returns 202 immediately — all processing is "
        "asynchronous. The task_id in the response can be used to monitor "
        "processing status via Celery Flower if enabled."
    ),
    responses={
        202: {"description": "Observation accepted and enqueued."},
        403: {"description": "Missing or invalid API key."},
        422: {"description": "Schema validation failed."},
        500: {"description": "Failed to enqueue observation."},
    },
)
async def log_observation(
    payload: IngestContract,
    _authenticated: str = Security(verify_api_key),
) -> ObservationResponse:
    """
    Submit a single behavioral observation.

    Validates the IngestContract schema and dispatches the payload to the
    Celery observations queue. Returns 202 with the Celery task ID.
    """
    # Lazy import — see module docstring for rationale.
    try:
        from workers.tasks.process_observation import process_and_route_observation
    except ImportError as exc:
        logger.exception("Failed to import Celery task module.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Worker task module is unavailable. "
                "Check that the Celery worker container is running."
            ),
        ) from exc

    task_dict = payload.to_task_dict()

    try:
        result = process_and_route_observation.apply_async(
            args=[task_dict],
            queue="observations",
        )
    except Exception as exc:
        logger.exception(
            "Failed to enqueue observation from sensor '%s'.",
            payload.sensor_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Failed to enqueue observation. "
                "The message broker may be temporarily unavailable. "
                f"Internal error: {exc!s}"
            ),
        ) from exc

    logger.info(
        "Observation enqueued. sensor=%s taxon=%s source=%s task_id=%s",
        payload.sensor_id,
        payload.taxon,
        payload.source_type.value,
        result.id,
    )

    return ObservationResponse(task_id=result.id)


# ---------------------------------------------------------------------------
# Batch observations
# ---------------------------------------------------------------------------

@router.post(
    "/v1/observations/batch",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=BatchResponse,
    summary="Submit multiple observations in a single request",
    description=(
        f"Accepts an array of up to {BATCH_MAX_SIZE} observation objects. "
        "Each observation is validated individually and enqueued as a separate "
        "Celery task. Observations that fail schema validation are returned in "
        "the 'errors' array with their zero-based index position. All valid "
        "observations are enqueued regardless of individual failures — a "
        "partially valid batch is not rolled back."
    ),
    responses={
        202: {"description": "Batch processed. See accepted/rejected counts in response."},
        403: {"description": "Missing or invalid API key."},
        413: {"description": f"Batch exceeds maximum size of {BATCH_MAX_SIZE} observations."},
        500: {"description": "Failed to enqueue one or more observations."},
    },
)
async def log_observations_batch(
    raw_payloads: list[dict[str, Any]],
    _authenticated: str = Security(verify_api_key),
) -> BatchResponse:
    """
    Submit multiple observations in a single request.

    Accepts a raw list of dicts (not pre-validated IngestContract objects) so
    that individual validation failures can be caught per-item and returned
    with index information, rather than failing the entire batch on the first
    invalid record.

    The response always carries HTTP 202, even if some records were rejected.
    Callers should inspect the 'rejected' count and 'errors' array.
    """
    if len(raw_payloads) > BATCH_MAX_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Batch size {len(raw_payloads)} exceeds the maximum of "
                f"{BATCH_MAX_SIZE} observations per request. "
                "Split the batch and resubmit."
            ),
        )

    # Lazy import — see module docstring for rationale.
    try:
        from workers.tasks.process_observation import process_and_route_observation
    except ImportError as exc:
        logger.exception("Failed to import Celery task module.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Worker task module is unavailable.",
        ) from exc

    task_ids: list[str] = []
    errors: list[BatchError] = []
    enqueue_failures: list[int] = []

    for idx, raw in enumerate(raw_payloads):
        # Step 1: Validate schema per item.
        try:
            contract = IngestContract.model_validate(raw)
        except ValidationError as exc:
            errors.append(
                BatchError(
                    index=idx,
                    detail=exc.errors(include_url=False),
                )
            )
            logger.debug("Batch item %d failed validation: %s", idx, exc)
            continue

        # Step 2: Enqueue the validated payload.
        try:
            result = process_and_route_observation.apply_async(
                args=[contract.to_task_dict()],
                queue="observations",
            )
            task_ids.append(result.id)
        except Exception as exc:
            enqueue_failures.append(idx)
            logger.error(
                "Failed to enqueue batch item %d (sensor=%s): %s",
                idx,
                contract.sensor_id,
                exc,
            )
            errors.append(
                BatchError(
                    index=idx,
                    detail=[
                        {
                            "type": "enqueue_error",
                            "msg": (
                                "Observation passed schema validation but could "
                                f"not be enqueued: {exc!s}"
                            ),
                        }
                    ],
                )
            )

    accepted = len(task_ids)
    rejected = len(errors)

    logger.info(
        "Batch processed: accepted=%d rejected=%d enqueue_failures=%d",
        accepted,
        rejected,
        len(enqueue_failures),
    )

    return BatchResponse(
        accepted=accepted,
        rejected=rejected,
        task_ids=task_ids,
        errors=errors,
    )
