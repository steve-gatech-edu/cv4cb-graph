# Epigraph API Reference

## Overview

The Epigraph API is a single-purpose ingestion gateway. It accepts structured behavioral observation payloads from computer vision pipelines, manual ethogram tools, and field sensor integrations, validates them, and enqueues them for semantic enrichment and graph ingestion.

The API does not return enriched data — it accepts it. Querying the knowledge graph is done directly via Neo4j Cypher, the Streamlit dashboard, or SPARQL-compatible tools. Export pipelines are invoked as CLI scripts or scheduled Celery tasks.

**Base URL:** `http://localhost:8000` (local) / `https://api.Epigraph.org` (production)

**Interactive documentation:** Available at `/docs` (Swagger UI) and `/redoc` (ReDoc) when the gateway is running.

-----

## Authentication

All routes except `/health` require authentication via an API key header.

```
X-Epigraph-Key: ev_live_your_key_here
```

Requests without a valid key return `403 Forbidden`. Keys are configured via the `Epigraph_API_KEY` environment variable. Per-project key scoping is planned for a future release.

-----

## Endpoints

-----

### `GET /health`

**Health check.** Returns service status. Used by Docker health checks and load balancers. Does not require authentication.

**Response:** `200 OK`

```json
{
  "status": "ok",
  "service": "Epigraph-api",
  "version": "1.0.0"
}
```

-----

### `POST /v1/observation/log`

**Submit a behavioral observation.** Validates the payload and enqueues it for semantic enrichment, SHACL validation, graph ingestion, and EarthRanger sync. Returns immediately without waiting for downstream processing to complete.

**Authentication:** Required

**Content-Type:** `application/json`

**Response:** `202 Accepted`

```json
{
  "message": "Observation telemetry accepted into queuing matrix pipeline.",
  "task_id": "3f8a2c19-7b44-4e01-9f12-abc123def456"
}
```

The `task_id` can be used to query task status if Celery result backend monitoring is enabled.

**Error responses:**

|Code                       |Meaning                                                             |
|---------------------------|--------------------------------------------------------------------|
|`403 Forbidden`            |Missing or invalid API key                                          |
|`422 Unprocessable Entity` |Schema validation failed — response body contains field-level errors|
|`500 Internal Server Error`|Gateway error — payload was not enqueued                            |

-----

#### Request Body Schema

The full request body is defined by the `IngestContract` Pydantic model. All fields are described below.

-----

##### Base Metadata Fields

|Field        |Type            |Required|Description                                                                                                        |
|-------------|----------------|--------|-------------------------------------------------------------------------------------------------------------------|
|`sensor_id`  |`string`        |Yes     |Unique identifier for the camera trap or sensor device                                                             |
|`timestamp`  |`string`        |Yes     |ISO-8601 UTC datetime string (e.g., `"2026-06-13T14:15:00Z"`)                                                      |
|`taxon`      |`string`        |Yes     |Darwin Core scientific name (e.g., `"Sus scrofa"`). Defaults to `"Sus scrofa"` if omitted in Sus scrofa deployments|
|`coordinates`|`[float, float]`|Yes     |`[latitude, longitude]` in decimal degrees (WGS84)                                                                 |
|`model_name` |`string`        |Yes     |Model identifier string — used for PROV-O provenance. Include version (e.g., `"yolov11x_sus_scrofa_v2"`)           |
|`confidence` |`float`         |Yes     |Overall model detection confidence score (0.0–1.0)                                                                 |
|`source_type`|`string`        |Yes     |Enum: `"AI_INFERENCE"` or `"BORIS_HUMAN_CURATION"`. Determines ECO evidence code assignment                        |

-----

##### Optional: Behavioral Label

|Field           |Type    |Required|Description                                                                                                                                                                                                              |
|----------------|--------|--------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|`behavior_label`|`string`|No      |Free-text behavioral label (e.g., `"rooting"`, `"head raised alert"`, `"locomotion"`). Resolved to an ontology URI by the fuzzy mapping engine. If omitted, the observation is stored without a behavioral classification|

The fuzzy resolver applies RapidFuzz `WRatio` scoring with a minimum match threshold of 80. Labels that do not meet threshold are mapped to `MCAB:0000000` (unclassified behavior) rather than being dropped.

**Examples of resolved mappings:**

|Input string      |Resolved URI  |Label                  |
|------------------|--------------|-----------------------|
|`"rooting"`       |`NBO:0000311` |Ingestive behavior     |
|`"head raised"`   |`MCAB:0000104`|Vigilant posture       |
|`"running sprint"`|`NBO:0000315` |Locomotion             |
|`"resting"`       |`NBO:0000316` |Inactive state         |
|`"foraging"`      |`NBO:0000311` |Ingestive behavior     |
|`"alert posture"` |`MCAB:0000104`|Vigilant posture       |
|`"xyzabc"`        |`MCAB:0000000`|Unclassified (fallback)|

-----

##### Optional: DeepLabCut Keypoint Array

Included when the upstream pose estimation model is DeepLabCut or SuperAnimal. If any keypoint `likelihood` falls below the configured threshold (default `0.85`), the observation is flagged for active learning review and tagged with `ECO:0000204`.

|Field                   |Type            |Required          |Description                                                                                    |
|------------------------|----------------|------------------|-----------------------------------------------------------------------------------------------|
|`keypoints`             |`array`         |No                |List of keypoint objects                                                                       |
|`keypoints[].name`      |`string`        |Yes (per keypoint)|Anatomical landmark name (e.g., `"snout"`, `"tail_base"`, `"left_ear"`). Resolved to UBERON URI|
|`keypoints[].coords`    |`[float, float]`|Yes (per keypoint)|Pixel coordinates `[x, y]` in the source image frame                                           |
|`keypoints[].likelihood`|`float`         |Yes (per keypoint)|DeepLabCut confidence score for this keypoint (0.0–1.0)                                        |

-----

##### Optional: Keypoint-MoSeq Syllable Data

Included when Keypoint-MoSeq has been applied to the keypoint trajectory. The `syllable_id` is the integer hidden Markov state assigned by MoSeq to this frame.

|Field                  |Type     |Required|Description                                        |
|-----------------------|---------|--------|---------------------------------------------------|
|`moseq_syllable_id`    |`integer`|No      |MoSeq hidden state index for this frame            |
|`moseq_duration_frames`|`integer`|No      |Number of consecutive frames in this syllable state|

-----

#### Full Request Example — AI Inference with Pose Data

```json
{
  "sensor_id": "cam_corridor_04",
  "timestamp": "2026-06-13T14:15:00Z",
  "taxon": "Sus scrofa",
  "coordinates": [-2.1543, 34.6821],
  "behavior_label": "rooting",
  "confidence": 0.942,
  "model_name": "yolov11x_sus_scrofa_v2",
  "source_type": "AI_INFERENCE",
  "keypoints": [
    {
      "name": "snout",
      "coords": [312.4, 508.1],
      "likelihood": 0.97
    },
    {
      "name": "tail_base",
      "coords": [198.2, 442.6],
      "likelihood": 0.91
    },
    {
      "name": "left_ear",
      "coords": [285.0, 390.5],
      "likelihood": 0.78
    }
  ],
  "moseq_syllable_id": 12,
  "moseq_duration_frames": 18
}
```

Note: `left_ear` has `likelihood: 0.78`, which is below the default threshold of `0.85`. This observation will be tagged with `ECO:0000204` and flagged for active learning review.

-----

#### Full Request Example — BORIS Human Curation

```json
{
  "sensor_id": "sa_fari_cam_trap_04",
  "timestamp": "2026-06-13T12:04:23Z",
  "taxon": "Sus scrofa",
  "coordinates": [-2.1543, 34.6821],
  "behavior_label": "foraging",
  "confidence": 1.0,
  "model_name": "human_boris_ethogram_export",
  "source_type": "BORIS_HUMAN_CURATION"
}
```

BORIS records carry `confidence: 1.0` (ground truth) and are tagged with `ECO:0000218` (manual assertion evidence). Keypoint and MoSeq fields are omitted.

-----

#### Full Request Example — Minimal Observation (No Behavioral Label)

```json
{
  "sensor_id": "cam_perimeter_07",
  "timestamp": "2026-06-13T09:32:00Z",
  "taxon": "Sus scrofa",
  "coordinates": [-2.2010, 34.7105],
  "confidence": 0.88,
  "model_name": "megadetector_v5",
  "source_type": "AI_INFERENCE"
}
```

Observations without a `behavior_label` are valid. They record the presence and location of the species without a behavioral classification. These are useful for occupancy modeling even when behavior cannot be determined.

-----

#### Validation Error Response Example

If the payload fails Pydantic schema validation, the gateway returns `422 Unprocessable Entity` with field-level error details:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "sensor_id"],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "value_error",
      "loc": ["body", "source_type"],
      "msg": "Input should be 'AI_INFERENCE' or 'BORIS_HUMAN_CURATION'",
      "input": "MANUAL"
    }
  ]
}
```

-----

## ECO Evidence Code Assignment Logic

The evidence code applied to each observation is determined automatically based on `source_type` and keypoint confidence:

```
if source_type == "BORIS_HUMAN_CURATION":
    → ECO:0000218  (manual assertion evidence)

elif source_type == "AI_INFERENCE":
    if any keypoint.likelihood < KEYPOINT_CONFIDENCE_THRESHOLD:
        → ECO:0000204  (ML curation threshold warning)
    else:
        → ECO:0008025  (computer vision image analysis evidence)
```

The threshold is configured via the `KEYPOINT_CONFIDENCE_THRESHOLD` environment variable (default `0.85`).

-----

## Rate Limits

No rate limits are enforced in the default local deployment. In production cloud deployments, rate limiting is applied at the API gateway level (AWS API Gateway or nginx). Contact your deployment administrator for specific limits.

For high-frequency deployments (e.g., streaming from a large camera trap array), batch observations at the client level by aggregating 100–500 frames into a single API call using the `/v1/observations/batch` endpoint (see Batch Ingestion below).

-----

### `POST /v1/observations/batch`

**Submit multiple observations in a single request.** Accepts an array of `IngestContract` objects. Each observation is validated individually and enqueued as a separate Celery task. Failed validations within a batch are returned with their index position; passing observations are enqueued regardless.

**Authentication:** Required

**Content-Type:** `application/json`

**Request body:** Array of observation objects (maximum 1000 per request)

```json
[
  { ...observation_1... },
  { ...observation_2... },
  { ...observation_N... }
]
```

**Response:** `202 Accepted`

```json
{
  "accepted": 998,
  "rejected": 2,
  "task_ids": ["abc123", "def456", "..."],
  "errors": [
    {
      "index": 4,
      "detail": [{ "type": "missing", "loc": ["sensor_id"], "msg": "Field required" }]
    },
    {
      "index": 71,
      "detail": [{ "type": "value_error", "loc": ["source_type"], "msg": "Input should be 'AI_INFERENCE' or 'BORIS_HUMAN_CURATION'" }]
    }
  ]
}
```

-----

## Client SDK Usage

The Python client SDK (`pip install Epigraph`) wraps the REST API with ontology-aware helper methods:

```python
import Epigraph as ev

ev.init(
    api_key="ev_live_your_key_here",
    endpoint="http://localhost:8000"
)

# Single observation
ev.log_observation(
    sensor_id="cam_corridor_04",
    timestamp="2026-06-13T14:15:00Z",
    taxon="Sus scrofa",
    coordinates=(-2.1543, 34.6821),
    behavior_label="rooting",
    confidence=0.942,
    model_name="yolov11x_sus_scrofa_v2",
    human_verified=False
)

# Batch from a DeepLabCut output DataFrame
ev.log_from_deeplabcut(
    h5_path="path/to/dlc_output.h5",
    sensor_id="cam_corridor_04",
    coordinates=(-2.1543, 34.6821),
    model_name="superanimal_quadruped_v2"
)
```

-----

## SHACL Validation Errors

If a payload passes Pydantic schema validation but fails SHACL graph validation in the worker (e.g., a behavior URI does not match the required OBO namespace pattern), the observation is rejected at the worker level. The rejection is logged to the Celery worker log with a structured SHACL violation report.

To surface these rejections in the dashboard, worker-level validation failures are written to a `Epigraph__ValidationFailure` node in Neo4j for review and reprocessing.

Common SHACL failure causes:

|Failure                                           |Cause                                                 |Fix                                                             |
|--------------------------------------------------|------------------------------------------------------|----------------------------------------------------------------|
|`sh:nodeKind` violation on `sosa:observedProperty`|Behavior resolved to placeholder string instead of IRI|Add the behavior string to `ontology/mappings/behavior_map.json`|
|`sh:hasValue` violation on `eco:hasEvidenceCode`  |BORIS record missing manual curation code             |Ensure BORIS parser sets `source_type: "BORIS_HUMAN_CURATION"`  |
|`sh:datatype` violation on `sosa:resultTime`      |Timestamp not parsed to `xsd:dateTime`                |Ensure timestamp string is valid ISO-8601 UTC                   |

-----

## Versioning

The API is versioned via URL path (`/v1/`). Breaking changes to the request schema will increment the version. The previous version will be maintained for a minimum of six months after a new version is released.

Current version: **v1**

-----

## Further Reading

- `docs/architecture.md` — full system architecture and layer descriptions
- `docs/data_flow.md` — step-by-step data lifecycle from ingestion to graph
- `docs/ontology_stack.md` — reference guide for all ontologies used
- `http://localhost:8000/docs` — interactive Swagger UI (requires running gateway)