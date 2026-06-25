# Epigraph System Architecture

## Overview

Epigraph is a federated semantic data pipeline. It accepts heterogeneous inputs from computer vision models, pose estimation frameworks, and manual ethogram tools, and produces standardized RDF knowledge graph triples that are simultaneously stored in a queryable graph database and forwarded to operational conservation platforms.

The architecture is organized around a single principle: **each concern is handled exactly once, by the layer responsible for it.** Schema validation happens at the API boundary. Semantic enrichment happens in the worker layer. Storage and routing happen as separate subtasks within the same worker transaction. No layer reaches into another layer’s domain.

This separation makes individual components replaceable. The graph database can migrate from Neo4j to GraphDB without touching the API. The behavior mapping dictionary can be updated by a domain ecologist without touching application code. The EarthRanger integration can be swapped for a different operational platform without touching the RDF build logic.

-----

## System Layers

### Layer 1 — Ingestion Boundary (FastAPI Gateway)

The gateway is the only public-facing component. It is responsible for two things: authentication and schema validation. It does nothing else.

Incoming HTTP POST requests carry a structured JSON payload representing a single behavioral observation. The gateway verifies the `X-Epigraph-Key` header, validates the payload against a Pydantic contract, and immediately enqueues the validated payload dictionary as a Celery task. It returns `202 Accepted` before any enrichment, validation, or storage occurs.

This design means the gateway can ingest at high frequency without blocking on downstream latency. A camera trap array streaming hundreds of detections per minute will not stall waiting for Neo4j write confirmation.

The gateway does not perform ontology resolution, RDF construction, or database writes. These are worker responsibilities.

**Key files:**

- `api/main.py` — FastAPI application and lifespan configuration
- `api/auth.py` — API key verification dependency
- `api/models/observation.py` — core Pydantic `IngestContract` model
- `api/models/keypoint.py` — DeepLabCut keypoint sub-model
- `api/models/moseq.py` — Keypoint-MoSeq syllable sub-model
- `api/routers/observations.py` — route handler

-----

### Layer 2 — Async Task Queue (Redis + Celery)

Redis acts as the message broker between the gateway and the worker pool. Validated payload dictionaries are serialized and written to Redis the moment the gateway accepts them. Workers consume from Redis independently.

Three named queues separate task types:

|Queue         |Purpose                                               |
|--------------|------------------------------------------------------|
|`observations`|Core enrichment pipeline — the primary ingestion path |
|`exports`     |Batch export jobs (Wildlife Insights, LILA, manifests)|
|`sync`        |Periodic maintenance tasks scheduled by Celery Beat   |

Celery Beat runs as a separate container and manages scheduled tasks: syllable clustering jobs, GPS scrub routines before public export, and data manifest generation for audit logs.

**Key files:**

- `workers/celery_app.py` — Celery initialization, broker config, queue routing
- `workers/tasks/process_observation.py` — primary enrichment task
- `workers/tasks/earthranger_sync.py` — EarthRanger forwarding subtask
- `workers/tasks/neo4j_ingest.py` — n10s RDF ingestion subtask

-----

### Layer 3 — Semantic Enrichment Engine

This is the intellectual core of the system. When a worker consumes an observation task, it passes the raw payload through a sequential enrichment pipeline before any data touches the database.

**Step 1: Fuzzy Behavior Resolution**

The `behavior_label` field from the incoming payload (e.g., `"head raised alert"`, `"rooting"`, `"running sprint"`) is passed to the mapping engine. The engine applies RapidFuzz `WRatio` scoring against a controlled vocabulary dictionary to identify the closest matching ontology URI. Matches below a score threshold of 80 fall back to an unclassified behavior placeholder URI rather than being dropped.

The vocabulary dictionaries (`ontology/mappings/`) are JSON files external to the application code. Domain ecologists can propose additions or corrections without touching Python.

**Step 2: Active Learning Evaluation**

If the payload includes DeepLabCut keypoint data and `source_type` is `AI_INFERENCE`, the engine checks each keypoint’s `likelihood` score against the configured threshold (default `0.85`). If any keypoint falls below threshold, an `active_learning_flag` is set. This flag propagates into the evidence code assignment and can be used by the dashboard to surface frames requiring human review.

**Step 3: RDF Graph Construction**

The `rdf_builder` module constructs an in-memory `rdflib.Graph` from the enriched payload. Each observation becomes a `sosa:Observation` node with typed literal properties and URI relationships to resolved behavior, biome, anatomy, and evidence code resources. Spatial coordinates are serialized as GeoSPARQL WKT points. Timestamps are normalized to UTC ISO-8601 `xsd:dateTime` literals. Model provenance is recorded using PROV-O.

**Step 4: SHACL Validation**

The constructed graph is serialized to Turtle and passed to the PySHACL validation engine alongside the appropriate shape file. If validation fails, the error report is logged, the task raises a non-retryable exception, and the record is not written to the database. This prevents schema-corrupt data from ever entering the graph.

**Step 5: Evidence Code Assignment**

Evidence codes are assigned based on `source_type` and `active_learning_flag`:

|Condition                             |ECO Code     |Meaning                       |
|--------------------------------------|-------------|------------------------------|
|`BORIS_HUMAN_CURATION`                |`ECO:0000218`|Manual assertion evidence     |
|`AI_INFERENCE` + active learning flag |`ECO:0000204`|ML curation threshold warning |
|`AI_INFERENCE` + all keypoints passing|`ECO:0008025`|Computer vision image analysis|

**Key files:**

- `semantic/mapping_engine.py` — RapidFuzz string resolver
- `semantic/rdf_builder.py` — rdflib graph compiler and serializer
- `semantic/shacl_validator.py` — PySHACL wrapper
- `semantic/namespaces.py` — centralized namespace registry
- `ontology/mappings/behavior_map.json` — behavior string → URI dictionary
- `ontology/mappings/biome_map.json` — biome string → ENVO URI dictionary
- `ontology/mappings/anatomy_map.json` — keypoint label → UBERON URI dictionary
- `shacl/boris_shape.ttl` — human curation validation shape
- `shacl/ai_inference_shape.ttl` — CV model output validation shape
- `shacl/base_observation_shape.ttl` — shared constraint supertype

-----

### Layer 4 — Graph Storage (Neo4j + Neosemantics)

Validated Turtle strings are ingested into Neo4j using the Neosemantics `n10s.rdf.import.inline` stored procedure. Neosemantics handles URI deduplication, namespace prefix shortening, and relationship creation automatically. Each call is wrapped in an explicit write transaction with connection pooling managed by the Neo4j Python driver.

The graph schema follows the ontological structure of the data:

- `SOSA__Observation` nodes represent discrete detection events
- `Resource` nodes represent ontology classes (behaviors, biomes, evidence codes)
- Relationships represent RDF predicates, shortened by Neosemantics to `NAMESPACE__predicate` format

**Initialization** — on first deployment, `scripts/init_neo4j_schema.py` runs two setup steps:

1. Creates a uniqueness constraint on `Resource.uri` (required by n10s)
1. Calls `n10s.graphconfig.init()` with `handleVocabUris: "SHORTEN"` and registers namespace prefixes

Syllable clustering uses the Neo4j Graph Data Science (GDS) library. The `graph/gds/link_prediction.cypher` script projects a GDS graph, generates FastRP embeddings, and trains a link prediction pipeline to forecast unobserved behavioral associations. The `graph/queries/cluster_syllables.cypher` script chains temporally adjacent identical syllables using `TEMPORAL_NEXT_SIBLING` relationships, then runs Weakly Connected Components (WCC) to materialize macro-behavioral event nodes.

**Key files:**

- `graph/neo4j_client.py` — driver connection pool and session management
- `graph/queries/ingest.cypher` — n10s inline import procedure call
- `graph/queries/cluster_syllables.cypher` — WCC macro-event clustering
- `graph/queries/verify_links.cypher` — cross-domain link verification
- `graph/gds/link_prediction.cypher` — FastRP + link prediction pipeline
- `infra/neo4j/init_n10s.cypher` — bootstrap Cypher (constraint + config)

-----

### Layer 5 — Downstream Routing

After successful graph ingestion, the worker dispatches enriched observation data to downstream platforms.

**EarthRanger / Gundi**

The `integrations/earthranger/` module formats the enriched observation as a GeoJSON-compatible EarthRanger Events API payload and posts it via `httpx`. The payload includes the resolved ontology URI, raw confidence score, model signature, and MoSeq syllable ID where present. EarthRanger renders this as a real-time behavioral event pin on operational maps.

Gundi normalization (`integrations/gundi/adapter.py`) handles cases where data originates from Gundi-connected field devices rather than the Python client SDK. The adapter translates Gundi’s standardized JSON event format into the `IngestContract` before it enters the enrichment pipeline.

**Ecoscope**

The `integrations/ecoscope/exporter.py` module queries the graph and returns a `GeoPandas.GeoDataFrame` structured for Ecoscope’s `Relocations` and `Trajectory` objects. Analysts using Ecoscope independently can pull this data directly rather than rebuilding it from raw files.

**Export Pipelines**

Batch export jobs run on the `exports` Celery queue:

- `export/wildlife_insights.py` — generates the four mandatory CSV templates for Wildlife Insights bulk upload
- `export/lila_coco.py` — packages detections as COCO Camera Traps JSON for LILA.science
- `export/manifest_generator.py` — produces a peer-review data manifest documenting observation lineage

**Key files:**

- `integrations/earthranger/client.py`
- `integrations/earthranger/payload_builder.py`
- `integrations/gundi/adapter.py`
- `integrations/ecoscope/exporter.py`
- `export/wildlife_insights.py`
- `export/lila_coco.py`
- `export/manifest_generator.py`

-----

### Layer 6 — Visualization (Streamlit Dashboard)

The dashboard provides an interactive analytical front-end for ecologists and conservation managers. It connects directly to Neo4j, not to the API gateway. Data is cached with `st.cache_data` (60-second TTL) to avoid redundant graph queries during interactive use.

Core views:

- **Map view** — Folium map with behavior-colored observation pins and Ecoscope trajectory polylines
- **Syllable chart** — MoSeq state distribution bar chart showing behavioral frequency across the dataset
- **Metrics panel** — KPI cards for total events, mean model confidence, and active MoSeq syllable count
- **Active learning panel** — filtered view of low-confidence frames (confidence < threshold) with approve/reject controls that update ECO evidence codes in Neo4j

**Key files:**

- `dashboard/app.py`
- `dashboard/components/map_view.py`
- `dashboard/components/syllable_chart.py`
- `dashboard/components/metrics_panel.py`
- `dashboard/data/neo4j_loader.py`

-----

## Parsers

Parsers are preprocessing utilities that translate source-specific file formats into `IngestContract`-compatible dictionaries before they reach the API. They are not part of the ingestion hot path — they run as standalone scripts or one-off batch jobs.

|Parser                |Input                 |Notes                                            |
|----------------------|----------------------|-------------------------------------------------|
|`boris_parser.py`     |BORIS CSV export      |Streams rows as `BORIS_HUMAN_CURATION` payloads  |
|`deeplabcut_parser.py`|DLC HDF5 / CSV        |Extracts keypoint arrays per frame               |
|`moseq_parser.py`     |MoSeq results pickle  |Extracts syllable state and duration per frame   |
|`camtrap_dp_parser.py`|Camtrap DP zip package|Maps three-table schema to SOSA + GeoSPARQL nodes|

-----

## Security Considerations

- API key authentication is applied at the gateway boundary. All routes require a valid `X-Epigraph-Key` header.
- Neo4j and Redis ports are not exposed to the public internet in production deployments. They communicate on the internal Docker network only.
- GPS coordinates for sensitive or endangered species should be scrubbed before any public export using `scripts/scrub_gps_for_export.py`, which reduces coordinate precision to a configurable decimal place count.
- PROV-O model provenance records include exact model version strings. If a model is found to produce systematic errors, all observations attributed to that model version can be identified and reprocessed or flagged via a single graph query.
- SHACL validation prevents malformed or injected records from reaching the graph. The validation firewall is not bypassable through the public API.

-----

## Deployment Topologies

### Local Development

Single-machine Docker Compose stack. All six services run on one host. Suitable for pipeline development, testing, and single-site field deployments with moderate data volumes.

### Cloud Production (Phase 2)

- API gateway deployed to AWS ECS Fargate or Google Cloud Run (auto-scaling container instances)
- Celery workers on ECS with task-based scaling
- Redis replaced with AWS ElastiCache (managed, multi-AZ)
- Neo4j replaced with Neo4j AuraDB Enterprise or self-managed on EC2 with EBS-backed storage
- Streamlit dashboard on Cloud Run or as a static export to S3 + CloudFront

### Edge Hybrid (Phase 3)

For deployments in areas with restricted connectivity or sensitive location data (e.g., tracking endangered rhinos where GPS coordinates must not transit public networks): a private Docker Compose instance runs on a local server behind a physical firewall. Anonymized, scrubbed observation subsets are synced asynchronously to a cloud endpoint when connectivity is available. The local instance maintains full-fidelity data; the public cloud instance receives only what has been explicitly approved for external access.

-----

## Hardware Requirements

The Epigraph backend services (API gateway, workers, graph database) run on CPU. Upstream pose estimation and behavioral classification pipelines require GPU acceleration.

|Component            |Minimum               |Recommended              |
|---------------------|----------------------|-------------------------|
|Backend services     |4 CPU cores, 16 GB RAM|8+ cores, 32 GB RAM      |
|Neo4j heap           |1 GB                  |16–32 GB for large graphs|
|Storage              |100 GB SSD            |500 GB NVMe              |
|GPU (CV pipeline)    |NVIDIA RTX 3080       |A100 / H100              |
|CUDA                 |11.8+                 |12.x                     |
|Video staging storage|1 TB                  |10+ TB NVMe RAID         |

Processing the SA-FARI wild boar dataset through DeepLabCut and Keypoint-MoSeq at full resolution before ingestion is the primary GPU bottleneck. The graph ingestion pipeline itself is I/O-bound, not compute-bound.