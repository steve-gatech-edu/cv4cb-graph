# Connected computer vision for conservation biology 
Easily link wildlife imagery projects across relevant research domains with a knowledge graph and semantic web

This project, "Epigraph", seeks to connect widllife computer vision pipelines to other conservation research domains by enriching common computer vision dataset formats and project into a structured and interoperable semantic knowledge graph. 

The library ingests outputs from pose estimation models, unsupervised behavioral classifiers, and manual ethogram tools, maps them to globally accepted ontological standards, validates them against SHACL constraints, and routes them to operational conservation platforms and biodiversity data systems.

The system is designed for interdisciplinary use. Computer vision researchers, field ecologists, conservation managers, and data scientists work from different tools and vocabularies. Epigraph seeks to bridge those gaps without requiring technical or multi-domain expertise.

-----

## Background

Camera traps, acoustic monitors, and GPS collars now generate more observational data than traditional analytical workflows can process. GPU-accelerated computer vision models can classify animal behaviors across thousands of hours of footage in the time typically required for a single manual annotation session. However, the outputs of those productive models typically remain siloed as disconnected JSON and CSV files, inaccessible to other relevant conservation domains.

Epigraph provides connective, semantic web infrastructure to connect those files and enable that useful access. Observations in a sytem enriched with Epigraph are mapped to species taxonomy (Darwin Core), behavioral classification (MoonCAB / Neurobehavior Ontology), spatial context (GeoSPARQL), habitat type (ENVO), and scientific evidence tier (ECO), then committed to a Neo4j knowledge graph where they becomes queryable alongside other observations in the system and downstream projects.

The architecture seeks to be species- and location-agnostic. This initial reference implementation targets wild boar (*Sus scrofa*) using a 10-year, globally representative, open license sample combined from the SA-FARI video dataset, WCS Camera Trap dataset, and Wildlife Insights.

-----

## Key Capabilities

- **Multi-source ingestion** — Epigraph is compatible with DeepLabCut keypoint arrays, Keypoint-MoSeq syllable states, Movebank telemetry, GBIF taxonomic data, BORIS ethograms, and Camtrap DP packages through a single validated API contract
- **Ontological mapping** — fuzzy string resolver maps heterogeneous behavioral labels to authoritative OBO Foundry URIs (MoonCAB, NBO, ENVO, UBERON) without requiring exact string matches
- **Evidence tiering** — every observation is tagged with an ECO evidence code distinguishing high-confidence model inference, active-learning-flagged frames, and human-curated ground truth
- **SHACL validation** — structural constraints block malformed or non-compliant records before they reach the graph database
- **Downstream routing** — enriched observations can be forwarded in real time to EarthRanger (via Gundi) for operational map display and made available to Ecoscope for geospatial analysis
- **Export pipelines** — data can be packaged for submission to Wildlife Insights, LILA.science (COCO Camera Traps format), and GBIF-compatible repositories
- **Graph machine learning** — Neo4j Graph Data Science integration supports link prediction and behavioral event clustering

-----

## Architecture Overview

```
[ Edge AI / CV Pipeline ]
  DeepLabCut · Keypoint-MoSeq · BORIS · Camtrap DP
          │
          │  HTTPS POST /v1/observation/log
          ▼
  ┌─────────────────────┐
  │   FastAPI Gateway   │  API key auth · Pydantic schema validation
  └────────┬────────────┘
           │  .delay()
           ▼
  ┌─────────────────────┐
  │    Redis Broker     │  Async task queue
  └────────┬────────────┘
           │
           ▼
  ┌─────────────────────┐
  │   Celery Workers    │  Fuzzy mapping · RDF build · SHACL validate
  └────────┬────────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
┌──────────┐  ┌──────────────────┐
│  Neo4j   │  │  EarthRanger API │
│  Graph   │  │  (via Gundi)     │
└──────────┘  └──────────────────┘
     │
     ▼
┌──────────────────────────────────┐
│  Ecoscope · Wildlife Insights    │
│  LILA.science · GBIF · Streamlit │
└──────────────────────────────────┘
```

-----

## Ontology Stack

|Layer      |Standard    |Purpose                                             |
|-----------|------------|----------------------------------------------------|
|Observation|SOSA / SSN  |Sensor and observation modeling                     |
|Taxonomy   |Darwin Core |Species identification and occurrence records       |
|Behavior   |MoonCAB, NBO|Postural and process-level behavioral classification|
|Anatomy    |UBERON      |Keypoint landmark anchoring                         |
|Habitat    |ENVO        |Biome and ecosystem context                         |
|Spatial    |GeoSPARQL   |Coordinate geometry and topological queries         |
|Evidence   |ECO         |Scientific confidence and provenance tiering        |
|Provenance |PROV-O      |Model lineage and data custody                      |
|Validation |SHACL       |Graph structure constraint enforcement              |

-----

## Repository Structure

```
Epigraph/
├── api/                    # FastAPI gateway, routes, Pydantic models
├── workers/                # Celery app, task modules
├── semantic/               # Mapping engine, RDF builder, SHACL validator
├── graph/                  # Neo4j client, Cypher queries, GDS scripts
├── ontology/mappings/      # Behavior, biome, anatomy URI dictionaries (JSON)
├── shacl/                  # SHACL shape files (.ttl)
├── integrations/           # EarthRanger, Gundi, Ecoscope clients
├── parsers/                # BORIS, DeepLabCut, MoSeq, Camtrap DP parsers
├── export/                 # Wildlife Insights, LILA, manifest generators
├── dashboard/              # Streamlit visualization app
├── tests/                  # Unit, integration, fixtures
├── scripts/                # Seed, init, simulate, scrub utilities
├── infra/                  # Docker Compose, Dockerfile, Neo4j init
└── docs/                   # Architecture, ontology reference, API docs
```

-----

## Requirements

### Software

- Python 3.11+
- Docker and Docker Compose v2
- Neo4j 5.x with APOC and Neosemantics (n10s) plugins

### Hardware

GPU-accelerated compute is required for upstream pose estimation and behavioral classification pipelines (DeepLabCut, SuperAnimal, Keypoint-MoSeq). The Epigraph backend service itself runs on CPU, but demonstrating end-to-end pipeline outcomes at meaningful dataset scale — processing multi-hour SA-FARI video sequences through pose estimation before ingestion — requires access to a CUDA-capable GPU (NVIDIA A100 or equivalent recommended) and sufficient NVMe storage for video staging and HDF5 keypoint outputs.

Minimum recommended configuration for backend services only:

|Resource         |Minimum   |Recommended|
|-----------------|----------|-----------|
|CPU              |4 cores   |8+ cores   |
|RAM              |16 GB     |32 GB      |
|Storage          |100 GB SSD|500 GB NVMe|
|GPU (CV pipeline)|RTX 3080  |A100 / H100|

-----

## Quickstart

### 1. Clone and configure

```bash
git clone https://github.com/your-org/Epigraph.git
cd Epigraph
cp .env.example .env
# Edit .env with your credentials and endpoint URLs
```

### 2. Initialize ontology maps and Neo4j schema

```bash
# Run after containers are up (see step 3)
python scripts/seed_ontology_maps.py
python scripts/init_neo4j_schema.py
```

### 3. Start the full stack

```bash
docker compose up --build
```

Services will be available at:

|Service            |URL                         |
|-------------------|----------------------------|
|FastAPI gateway    |<http://localhost:8000>     |
|API docs (Swagger) |<http://localhost:8000/docs>|
|Neo4j Browser      |<http://localhost:7474>     |
|Streamlit dashboard|<http://localhost:8501>     |
|Redis              |localhost:6379              |

### 4. Simulate a CV pipeline payload

```bash
python scripts/simulate_cv_payload.py
```

This sends a mock DeepLabCut + Keypoint-MoSeq observation through the full ingestion pipeline and logs the resulting graph triples to stdout.

### 5. Submit a BORIS ethogram export

```bash
python parsers/boris_parser.py \
  --file tests/fixtures/sample_boris_export.csv \
  --sensor sa_fari_cam_trap_04 \
  --base-timestamp 2026-06-13T12:00:00Z \
  --coordinates -2.1543 34.6821
```

-----

## API Reference

### `POST /v1/observation/log`

Accepts a structured observation payload and enqueues it for semantic enrichment and graph ingestion.

**Authentication:** `X-Epigraph-Key` header

**Request body (abbreviated):**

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
    {"name": "snout", "coords": [312.4, 508.1], "likelihood": 0.97},
    {"name": "tail_base", "coords": [198.2, 442.6], "likelihood": 0.91}
  ],
  "moseq_syllable_id": 12,
  "moseq_duration_frames": 18
}
```

**Response:** `202 Accepted`

Full API documentation is available at `/docs` when the gateway is running. See also `docs/api_reference.md`.

-----

## Environment Variables

Copy `.env.example` to `.env` and populate before starting the stack.

```bash
# API
Epigraph_API_KEY=ev_live_your_key_here

# Neo4j
NEO4J_URI=bolt://neo4j_graph:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here

# Redis
REDIS_URL=redis://redis_broker:6379/0

# EarthRanger
EARTHRANGER_EVENTS_URL=https://your-instance.earthranger.com/api/v1.0/activity/events/
EARTHRANGER_AUTH_TOKEN=your_token_here

# Gundi
GUNDI_ENDPOINT=https://api.gundi.io/api/v2/
GUNDI_API_KEY=your_gundi_key_here

# Confidence threshold for active learning flagging
KEYPOINT_CONFIDENCE_THRESHOLD=0.85
```

-----

## Development

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Run tests

```bash
pytest tests/ -v
```

### Run linting

```bash
ruff check .
black --check .
```

### Run only unit tests

```bash
pytest tests/unit/ -v
```

-----

## Data Export

Processed graph data can be exported to external repositories:

```bash
# Wildlife Insights batch CSV
python export/wildlife_insights.py --output ./outputs/wi_upload/

# LILA.science COCO Camera Traps JSON
python export/lila_coco.py --output ./outputs/lila_manifest.json

# Peer-review data manifest
python export/manifest_generator.py --output ./outputs/data_manifest.csv

# Scrub sensitive GPS coordinates before public export
python scripts/scrub_gps_for_export.py --input ./outputs/ --precision 2
```

-----

## References and Standards

- [SOSA/SSN Ontology](https://www.w3.org/TR/vocab-ssn/) — W3C
- [Darwin Core](https://dwc.tdwg.org/) — TDWG
- [MoonCAB](https://www.sciencedirect.com/science/article/pii/S1574954124004357)
- [Neurobehavior Ontology (NBO)](http://obofoundry.org/ontology/nbo.html) — OBO Foundry
- [Environment Ontology (ENVO)](http://obofoundry.org/ontology/envo.html) — OBO Foundry
- [Evidence and Conclusion Ontology (ECO)](http://obofoundry.org/ontology/eco.html) — OBO Foundry
- [GeoSPARQL](https://www.ogc.org/standard/geosparql/) — OGC
- [SHACL](https://www.w3.org/TR/shacl/) — W3C
- [Camtrap DP](https://camtrap-dp.tdwg.org/) — TDWG
- [Neosemantics (n10s)](https://neo4j.com/labs/neosemantics/) — Neo4j Labs
- [Ecoscope](https://github.com/wildlife-dynamics/ecoscope) — Wildlife Dynamics
- [EarthRanger](https://www.earthranger.com/) — Allen Institute for AI
- [Gundi](https://www.earthranger.com/news/gundi) — EarthRanger / AI2

-----

## License

Ontological content referenced by this system (NBO, ENVO, MoonCAB, ECO) is governed by the respective licenses of the OBO Foundry member ontologies, generally CC BY 4.0.