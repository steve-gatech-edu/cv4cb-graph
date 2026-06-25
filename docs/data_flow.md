# Epigraph Data Flow

## Overview

This document traces the complete lifecycle of data through the Epigraph pipeline — from raw video frames and field observations to enriched knowledge graph triples and downstream operational outputs. It covers both the real-time ingestion path and the batch processing paths, and describes what happens at each transformation step and why.

Understanding the data flow is useful for debugging pipeline failures, extending the system with new source integrations, and explaining to peer reviewers exactly how a given observation record came to carry a specific set of ontological properties.

-----

## Source Systems

Epigraph accepts data from four source types. Each enters the pipeline through a different path but converges on the same enrichment and validation process.

```
┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐
│   DeepLabCut /      │   │  Keypoint-MoSeq     │   │  BORIS Ethogram     │   │  Camtrap DP         │
│   SuperAnimal       │   │                     │   │  Export             │   │  Package            │
│                     │   │                     │   │                     │   │                     │
│  .h5 / .csv         │   │  .pkl results       │   │  .csv export        │   │  .zip (3-table)     │
│  Keypoint coords    │   │  Syllable states    │   │  Manual labels      │   │  Deployments/Media/ │
│  + likelihoods      │   │  + frame durations  │   │  + timestamps       │   │  Observations       │
└────────┬────────────┘   └────────┬────────────┘   └────────┬────────────┘   └────────┬────────────┘
         │                         │                          │                          │
         ▼                         ▼                          ▼                          ▼
┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐
│ parsers/            │   │ parsers/             │   │ parsers/            │   │ parsers/            │
│ deeplabcut_parser   │   │ moseq_parser         │   │ boris_parser        │   │ camtrap_dp_parser   │
└────────┬────────────┘   └────────┬────────────┘   └────────┬────────────┘   └────────┬────────────┘
         │                         │                          │                          │
         └─────────────────────────┴──────────────────────────┴──────────────────────────┘
                                                    │
                                                    ▼
                                     ┌──────────────────────────┐
                                     │  IngestContract payload  │
                                     │  (Python dict / JSON)    │
                                     └──────────────────────────┘
```

-----

## Phase 1 — Source Parsing

### DeepLabCut / SuperAnimal

**Input:** HDF5 or CSV output file from a DeepLabCut analysis run, containing per-frame keypoint coordinates and likelihood scores for each anatomical landmark.

**Processing (`parsers/deeplabcut_parser.py`):**

- Reads the multi-level column index (scorer / bodypart / coordinate)
- Extracts `x`, `y`, and `likelihood` for each landmark per frame
- Normalizes landmark names against `ontology/mappings/anatomy_map.json` to catch variant naming conventions across model configurations
- Combines with user-supplied metadata (sensor ID, timestamp baseline, coordinates, model name)
- Emits one `IngestContract`-compatible dict per frame

**Output:** Stream of dicts with `keypoints` array populated, `source_type: "AI_INFERENCE"`

-----

### Keypoint-MoSeq

**Input:** MoSeq results pickle (`.pkl`) containing the inferred syllable sequence — a per-frame array of hidden state integers and their durations.

**Processing (`parsers/moseq_parser.py`):**

- Loads the pickle and extracts the `syllable` array and `durations` vector
- Aligns syllable indices with the corresponding DeepLabCut frame timestamps
- Emits one dict per frame with `moseq_syllable_id` and `moseq_duration_frames` populated

MoSeq output is typically paired with DeepLabCut output. The combined parser (`parsers/deeplabcut_parser.py` called with a MoSeq results path) merges both into a single payload per frame.

**Output:** Dicts with `moseq_syllable_id` and `moseq_duration_frames` fields

-----

### BORIS Ethogram Export

**Input:** CSV file exported from BORIS (Behavioral Observation Research Interactive Software). Standard BORIS exports contain columns for `Time`, `Subject`, `Behavior`, `Modifier`, `Status`, and `Comment`.

**Processing (`parsers/boris_parser.py`):**

- Skips the BORIS header block until the `Time` column header row is found
- Filters rows by subject name (configurable, default `"sus_scrofa"`)
- Calculates absolute UTC timestamps by adding elapsed seconds to a user-supplied base timestamp
- Sets `confidence: 1.0` (ground truth) and `source_type: "BORIS_HUMAN_CURATION"`
- Streams each behavior event as a dict to the API gateway

**Output:** Stream of dicts with no keypoint or MoSeq fields, `source_type: "BORIS_HUMAN_CURATION"`

-----

### Camtrap DP Package

**Input:** A Camtrap DP zip file containing three interrelated CSV tables: `deployments.csv`, `media.csv`, and `observations.csv`, plus a `datapackage.json` descriptor.

**Processing (`parsers/camtrap_dp_parser.py`):**

- Reads the three tables and joins them on `deploymentID` and `mediaID`
- Maps `deployments` fields to SOSA sensor nodes and GeoSPARQL geometry
- Maps `observations` fields to `IngestContract` base metadata
- Infers `source_type` from the `observationType` field (`"human"` → `BORIS_HUMAN_CURATION`, `"machine"` → `AI_INFERENCE`)

**Output:** Stream of dicts covering the full deployment scope

-----

## Phase 2 — API Ingestion

All source paths converge at the API gateway as `IngestContract`-compatible JSON payloads.

```
Parser output (dict)
        │
        │  HTTP POST /v1/observation/log
        │  Header: X-Epigraph-Key
        ▼
┌───────────────────────┐
│   FastAPI Gateway     │
│                       │
│  1. Auth check        │  → 403 if key invalid
│  2. Pydantic validate │  → 422 if schema fails
│  3. .delay() enqueue  │  → writes to Redis queue
│  4. return 202        │  → immediate response
└───────────────────────┘
        │
        ▼
   Redis queue: observations
```

**What the gateway validates:**

- All required base fields are present and correctly typed
- `source_type` is one of the two permitted enum values
- `timestamp` parses as a valid ISO-8601 string
- `coordinates` is a two-element numeric array
- `keypoints`, if present, is a properly structured array with name, coords, and likelihood per entry

**What the gateway does not validate:**

- Ontological correctness of `behavior_label` (handled in worker)
- Spatial plausibility of coordinates (handled in worker)
- SHACL graph structure (handled in worker)

The gateway’s sole responsibilities are authentication and structural schema validation. All semantic correctness is deferred to the worker layer, which has the context (ontology maps, SHACL shapes) to evaluate it properly.

-----

## Phase 3 — Async Enrichment (Celery Worker)

When a worker consumes a task from the `observations` queue, it executes a sequential five-step enrichment pipeline. Steps are not parallelized — each step’s output is the next step’s input.

```
Redis queue → Celery worker picks up task
                      │
        ┌─────────────▼─────────────┐
        │  Step 1: Fuzzy Behavior   │
        │       Resolution          │
        └─────────────┬─────────────┘
                      │  resolved_behavior_uri
        ┌─────────────▼─────────────┐
        │  Step 2: Active Learning  │
        │       Evaluation          │
        └─────────────┬─────────────┘
                      │  active_learning_flag
        ┌─────────────▼─────────────┐
        │  Step 3: RDF Graph        │
        │       Construction        │
        └─────────────┬─────────────┘
                      │  rdflib.Graph (in-memory)
        ┌─────────────▼─────────────┐
        │  Step 4: SHACL            │
        │       Validation          │
        └─────────────┬─────────────┘
                      │  validated Turtle string
        ┌─────────────▼─────────────┐
        │  Step 5: Evidence Code    │
        │       Assignment          │
        └─────────────┬─────────────┘
                      │  final enriched graph
                ┌─────┴──────┐
                ▼            ▼
          Neo4j ingest   EarthRanger sync
```

### Step 1 — Fuzzy Behavior Resolution

**Input:** `behavior_label` string from payload (e.g., `"head raised alert"`)

**Process:**

- Loads `ontology/mappings/behavior_map.json` (cached in worker memory after first load)
- Applies RapidFuzz `process.extractOne` with `fuzz.WRatio` scorer against all dictionary keys
- Returns the URI value of the highest-scoring match if score ≥ 80
- Falls back to `MCAB:0000000` (unclassified) if no match meets threshold

**Output:** `resolved_behavior_uri` — a fully qualified OBO Foundry URI string

**Example:**

```
Input:  "head raised alert"
Match:  "head raised alert" → score 100 → MCAB:0000104
Output: "http://purl.obolibrary.org/obo/MCAB_0000104"

Input:  "rooting behavior"
Match:  "rooting" → score 91 → NBO:0000311
Output: "http://purl.obolibrary.org/obo/NBO_0000311"

Input:  "xyzabc123"
Match:  no match ≥ 80
Output: "http://purl.obolibrary.org/obo/MCAB_0000000"
```

-----

### Step 2 — Active Learning Evaluation

**Input:** `keypoints` array (if present), `source_type`, `KEYPOINT_CONFIDENCE_THRESHOLD` env var

**Process:**

- If `source_type == "AI_INFERENCE"` and keypoints are present:
  - Checks each keypoint’s `likelihood` against threshold (default `0.85`)
  - If any keypoint falls below threshold, sets `active_learning_flag = True`
- If `source_type == "BORIS_HUMAN_CURATION"` or no keypoints: flag remains `False`

**Output:** `active_learning_flag` boolean

**Downstream effects of flag:**

- ECO evidence code is set to `ECO:0000204` (ML curation threshold warning) instead of `ECO:0008025`
- Observation is tagged with `ex:requiresActivelearningReview: true` in the RDF graph
- Dashboard surfaces the record in the active learning review panel

-----

### Step 3 — RDF Graph Construction

**Input:** Full enriched payload dict + `resolved_behavior_uri` + `active_learning_flag`

**Process (`semantic/rdf_builder.py`):**

The RDF builder assembles an `rdflib.Graph` object. Namespace declarations are imported from `semantic/namespaces.py`. A unique observation URI is minted as `ex:obs_{uuid4_hex[:12]}`. The following triples are added:

**Core observation structure:**

```turtle
ex:obs_f38a7c29019b
    a sosa:Observation ;
    sosa:madeBySensor ex:cam_corridor_04 ;
    sosa:resultTime "2026-06-13T14:15:00+00:00"^^xsd:dateTime ;
    sosa:observedProperty <http://purl.obolibrary.org/obo/MCAB_0000104> ;
    dwc:scientificName "Sus scrofa"^^xsd:string .
```

**Spatial geometry:**

```turtle
ex:obs_f38a7c29019b
    geo:hasGeometry ex:geo_c4a3182b8f80 .

ex:geo_c4a3182b8f80
    a geo:Geometry ;
    geo:asWKT "POINT(34.6821 -2.1543)"^^geo:wktLiteral .
```

**Provenance:**

```turtle
ex:obs_f38a7c29019b
    prov:wasAttributedTo ex:yolov11x_sus_scrofa_v2 ;
    ex:confidenceScore "0.942"^^xsd:float .
```

**Keypoints (if present):**

```turtle
ex:obs_f38a7c29019b
    ex:hasKeypoint ex:kp_snout_001 .

ex:kp_snout_001
    a ex:Keypoint ;
    ex:anatomyTerm <http://purl.obolibrary.org/obo/UBERON_0002166> ;
    ex:pixelX "312.4"^^xsd:float ;
    ex:pixelY "508.1"^^xsd:float ;
    ex:keypointLikelihood "0.97"^^xsd:float .
```

**MoSeq syllable (if present):**

```turtle
ex:obs_f38a7c29019b
    ex:moseqSyllableId "12"^^xsd:integer ;
    ex:moseqDurationFrames "18"^^xsd:integer .
```

**Output:** Serialized Turtle string

-----

### Step 4 — SHACL Validation

**Input:** Turtle string, `source_type`

**Process (`semantic/shacl_validator.py`):**

- Parses the Turtle string into a data graph
- Loads the appropriate SHACL shape:
  - `shacl/base_observation_shape.ttl` for all records
  - `shacl/ai_inference_shape.ttl` additionally for `AI_INFERENCE`
  - `shacl/boris_shape.ttl` additionally for `BORIS_HUMAN_CURATION`
- Runs `pyshacl.validate()` with `inference='rdfs'`

**On success:** Returns the validated Turtle string unchanged

**On failure:**

- Logs the structured SHACL violation report to the worker log
- Creates a `Epigraph__ValidationFailure` node in Neo4j recording the raw payload and violation text
- Raises a non-retryable Celery exception — the task does not retry validation failures, as they represent data quality issues, not transient errors

-----

### Step 5 — Evidence Code Assignment

**Input:** `source_type`, `active_learning_flag`

**Process:**
Adds the ECO evidence code triple to the graph before final serialization:

```
source_type == "BORIS_HUMAN_CURATION"
    → eco:hasEvidenceCode eco:ECO_0000218

source_type == "AI_INFERENCE" AND active_learning_flag == True
    → eco:hasEvidenceCode eco:ECO_0000204
      ex:requiresActiveLearningReview true

source_type == "AI_INFERENCE" AND active_learning_flag == False
    → eco:hasEvidenceCode eco:ECO_0008025
```

**Output:** Final Turtle string with evidence code triple appended

-----

## Phase 4 — Graph Ingestion

**Input:** Final Turtle string

**Process (`workers/tasks/neo4j_ingest.py`):**

- Opens a Neo4j write session using the connection pool from `graph/neo4j_client.py`
- Executes a transaction running `CALL n10s.rdf.import.inline($rdf_str, 'Turtle')`
- Neosemantics handles:
  - URI deduplication (existing resource nodes are merged, not duplicated)
  - Namespace prefix shortening (e.g., `sosa:Observation` → `SOSA__Observation` as a Neo4j label)
  - Relationship creation for all object properties
  - Literal value storage as node properties

**On success:** Returns import metrics (`terminationStatus`, `triplesImported`)

**On failure:** Raises a Celery exception with retry backoff (max 3 retries, exponential delay). If all retries fail, the task is moved to the dead-letter queue for manual inspection.

-----

## Phase 5 — EarthRanger Sync

Runs as a subtask after successful Neo4j ingestion, on the `sync` queue.

**Input:** Enriched payload + `resolved_behavior_uri`

**Process (`workers/tasks/earthranger_sync.py` via `integrations/earthranger/payload_builder.py`):**

- Formats the observation as a GeoJSON-compatible EarthRanger Events API payload
- Posts via `httpx` to the configured EarthRanger events endpoint
- Network errors are caught and logged but do not cause the parent task to fail — EarthRanger sync failure does not roll back graph ingestion

**EarthRanger payload structure:**

```json
{
  "event_type": "animal_behavior_detection",
  "time": "2026-06-13T14:15:00.000Z",
  "location": {
    "longitude": 34.6821,
    "latitude": -2.1543
  },
  "event_details": {
    "taxon_scientific_name": "Sus scrofa",
    "raw_user_label": "rooting",
    "resolved_ontology_uri": "http://purl.obolibrary.org/obo/NBO_0000311",
    "inference_confidence": 0.942,
    "cv_model_signature": "yolov11x_sus_scrofa_v2",
    "moseq_syllable_id": 12
  }
}
```

-----

## Phase 6 — Downstream Analytical Paths

Once observations are in the graph, three analytical paths are available.

### 6A — Streamlit Dashboard (Real-time)

The dashboard polls Neo4j every 60 seconds using `st.cache_data`. It assembles a `GeoPandas.GeoDataFrame` from Cypher query results and passes it to Ecoscope for trajectory computation and Folium for map rendering.

Active learning review decisions made in the dashboard fire PATCH requests back to the API (planned: `/v1/observation/{id}/review`) which trigger a Celery task to update the ECO evidence code from `ECO:0000204` to `ECO:0000218` in the graph.

### 6B — Graph Clustering (Scheduled)

Celery Beat schedules the syllable clustering job periodically. It runs `graph/queries/cluster_syllables.cypher` via the Neo4j client:

1. Creates `TEMPORAL_NEXT_SIBLING` relationships between consecutive syllable observations within a 3-second window
1. Projects these relationships into a GDS graph
1. Runs Weakly Connected Components (WCC) to identify contiguous behavioral sequences
1. Materializes `Epigraph__BehavioralEvent` nodes representing each discovered sequence, with `startTime`, `endTime`, `durationSeconds`, and `totalSyllableComponentsCount` properties

These macro-behavioral event nodes become queryable units for longitudinal behavioral analysis.

### 6C — Export Pipelines (On-demand or Scheduled)

Export jobs run on the `exports` Celery queue and produce files for external repositories:

```
Neo4j graph
      │
      │  SPARQL-like Cypher queries
      ├──► export/wildlife_insights.py  ──► wi_project.csv
      │                                    wi_camera.csv
      │                                    wi_deployment.csv
      │                                    wi_image.csv
      │
      ├──► export/lila_coco.py          ──► lila_coco_manifest.json
      │
      └──► export/manifest_generator.py ──► scientific_data_manifest.csv
```

Before any public export, `scripts/scrub_gps_for_export.py` reduces coordinate precision to the configured number of decimal places, obscuring exact locations for sensitive or endangered species.

-----

## Complete Flow Summary

```
SA-FARI Video
      │
      ▼
DeepLabCut / SuperAnimal        Keypoint-MoSeq         BORIS Export       Camtrap DP
(Keypoint coordinates)    +     (Syllable states)   +  (Manual labels) +  (Package)
      │                                │                     │                 │
      └────────────────────────────────┴─────────────────────┴─────────────────┘
                                       │
                                   parsers/
                                       │
                              IngestContract dict
                                       │
                          POST /v1/observation/log
                                       │
                            FastAPI: auth + schema
                                       │
                                Redis queue
                                       │
                              Celery worker:
                          1. Fuzzy resolve behavior
                          2. Active learning check
                          3. Build RDF graph
                          4. SHACL validate
                          5. Assign ECO code
                                       │
                          ┌────────────┴────────────┐
                          ▼                         ▼
                     Neo4j graph             EarthRanger API
                  (enriched triples)       (operational map)
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
         Dashboard    Clustering    Export
        (Streamlit)  (Celery Beat) (WI/LILA/CSV)
             │
             ▼
     Ecoscope analysis
   (trajectory, home range)
             │
             ▼
    GBIF / open science
       repositories
```

-----

## Error States and Recovery

|Failure point              |Behavior                                                        |Recovery                                                             |
|---------------------------|----------------------------------------------------------------|---------------------------------------------------------------------|
|API auth failure           |403 returned immediately                                        |Client corrects API key                                              |
|Pydantic validation failure|422 returned with field errors                                  |Client corrects payload                                              |
|SHACL validation failure   |Task fails (no retry); `ValidationFailure` node written to Neo4j|Review failure node; fix source data; resubmit                       |
|Neo4j connection failure   |Task retries 3× with exponential backoff                        |If all retries fail, task moves to dead-letter queue                 |
|EarthRanger sync failure   |Logged and swallowed; does not affect graph ingestion           |Re-sync from graph on next scheduled sync job                        |
|Redis unavailable          |API returns 503; payloads lost                                  |Restore Redis; parsers should be designed to replay from source files|

-----

## Data Lineage Traceability

Every observation in the graph carries sufficient information to reconstruct its full lineage:

- **Which sensor** detected it (`sosa:madeBySensor`)
- **When** it was detected (`sosa:resultTime`)
- **What species** was identified (`dwc:scientificName`)
- **What behavior** was classified, and to which ontology concept (`sosa:observedProperty`)
- **Where** it occurred (`geo:asWKT`)
- **What model** produced the classification (`prov:wasAttributedTo`)
- **How confident** the model was (`ex:confidenceScore`)
- **What evidence tier** the assertion carries (`eco:hasEvidenceCode`)
- **Whether human review** is required (`ex:requiresActiveLearningReview`)

A single Cypher query can retrieve all of these properties for any observation, and a multi-hop query can trace from an individual frame detection through to the macro-behavioral event it contributes to and the conservation corridor it occurred within.