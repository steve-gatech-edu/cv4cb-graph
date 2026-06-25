# Epigraph Ontology Stack

## Purpose

Epigraph maps every observation to a set of globally accepted, machine-readable ontological standards. This is what makes the data interoperable — two observations recorded by different teams, using different models, in different countries, can be queried together as a single dataset because they share a common semantic vocabulary.

This document describes each ontology in the stack, why it was chosen, how it is used within the pipeline, and where to find authoritative reference material. It is intended as a reference for ecologists, data scientists, and ontology maintainers working with Epigraph data.

-----

## Stack Summary

|Layer               |Ontology   |Namespace Prefix|Authority  |Role in Epigraph                                                      |
|--------------------|-----------|----------------|-----------|-----------------------------------------------------------------------|
|Observation modeling|SOSA / SSN |`sosa:`         |W3C        |Structures the act of observation — sensor, time, property observed    |
|Taxonomy            |Darwin Core|`dwc:`          |TDWG       |Species identification and occurrence records                          |
|Behavior (postural) |MoonCAB    |`mcab:`         |OBO Foundry|Maps CV-derived postures and movement signatures to discrete concepts  |
|Behavior (process)  |NBO        |`nbo:`          |OBO Foundry|Cross-species behavioral process hierarchy (foraging, locomotion, etc.)|
|Anatomy             |UBERON     |`uberon:`       |OBO Foundry|Anchors DeepLabCut keypoint labels to anatomical structures            |
|Trait/phenotype     |OBA        |`oba:`          |OBO Foundry|Classifies broader behavioral attributes and biological characteristics|
|Habitat             |ENVO       |`envo:`         |OBO Foundry|Biome and ecosystem classification for spatial context                 |
|Spatial             |GeoSPARQL  |`geo:`          |OGC        |Coordinate geometry, WKT serialization, topological queries            |
|Climate/Earth       |SWEET      |`sweet:`        |NASA / ESIP|Macro-environmental variables (temperature, pressure, tidal cycles)    |
|Evidence            |ECO        |`eco:`          |OBO Foundry|Scientific confidence and provenance tiering                           |
|Provenance          |PROV-O     |`prov:`         |W3C        |Model lineage and data custody chain                                   |
|Population          |PCO        |`pco:`          |OBO Foundry|Group-level dynamics, collective behaviors, inter-species interactions |
|Cross-vocabulary    |SKOS       |`skos:`         |W3C        |Bridges MoSeq syllable states to NBO behavioral processes              |
|Validation          |SHACL      |`sh:`           |W3C        |Graph structure constraint enforcement                                 |

-----

## Ontologies in Detail

### SOSA / SSN

**Sensor, Observation, Sample, and Actuation / Semantic Sensor Network**

- **Authority:** W3C — <https://www.w3.org/TR/vocab-ssn/>
- **Namespace:** `http://www.w3.org/ns/sosa/`
- **OWL file:** <https://www.w3.org/ns/sosa/>

SOSA is the W3C standard for modeling the act of observation. In Epigraph, it provides the structural backbone of every record. A camera trap is a `sosa:Sensor`. A detection event is a `sosa:Observation`. The behavioral posture detected is the `sosa:observedProperty`. The timestamp is `sosa:resultTime`.

This framing separates what observed (the sensor), what was seen (the property), and when — which is fundamental for reproducibility and cross-study querying.

**Key properties used:**

|Property               |Type           |Description                       |
|-----------------------|---------------|----------------------------------|
|`sosa:Observation`     |Class          |A discrete detection event        |
|`sosa:Sensor`          |Class          |The camera trap or tracking device|
|`sosa:madeBySensor`    |Object property|Links observation to sensor       |
|`sosa:observedProperty`|Object property|The behavioral concept detected   |
|`sosa:resultTime`      |Data property  |ISO-8601 UTC timestamp            |

-----

### Darwin Core (DwC)

**Biodiversity occurrence and taxonomic identification standard**

- **Authority:** TDWG (Biodiversity Information Standards) — <https://dwc.tdwg.org/>
- **Namespace:** `http://rs.tdwg.org/dwc/terms/`
- **RDF vocabulary:** <https://dwc.tdwg.org/rdf/>

Darwin Core is the universal language for sharing biodiversity occurrence data. It is used by GBIF, iNaturalist, Wildlife Insights, and virtually every major biodiversity database. Epigraph uses Darwin Core terms to record taxonomic identification on each observation, ensuring data is recognizable and importable by external repositories without transformation.

**Key terms used:**

|Term                 |Description                               |
|---------------------|------------------------------------------|
|`dwc:scientificName` |Binomial taxon name (e.g., `"Sus scrofa"`)|
|`dwc:individualCount`|Number of individuals in the frame        |
|`dwc:sex`            |Sex of the individual where determinable  |
|`dwc:lifeStage`      |Life stage (adult, juvenile, etc.)        |
|`dwc:occurrenceID`   |Globally unique occurrence identifier     |

**Camtrap DP connection:** The Camtrap DP standard (used by TDWG for camera trap data exchange) extends Darwin Core with deployment and media tables. Epigraph’s `parsers/camtrap_dp_parser.py` reads these tables and maps them to SOSA + DwC triples.

-----

### MoonCAB

**Modular Ontology for Animal Behavior**

- **Authority:** OBO Foundry — <https://www.sciencedirect.com/science/article/pii/S1574954124004357>
- **Namespace:** `http://purl.obolibrary.org/obo/MCAB_`
- **Status:** Active development; designed explicitly for computer vision and camera trap integration

MoonCAB is the primary behavioral ontology for Epigraph’s computer vision layer. It was engineered to bridge the gap between machine learning video pipelines and ethology — translating gait signatures, postural states, and movement patterns into discrete, modular behavioral components that can be assembled into higher-level descriptions.

MoonCAB concepts map directly to the outputs of Keypoint-MoSeq syllable discovery. When a MoSeq hidden state is confirmed to represent a specific movement pattern (e.g., syllable 12 = rooting head movement), it is linked to the corresponding MoonCAB concept via `skos:exactMatch`.

**Key concepts used:**

|URI           |Label                |Description                   |
|--------------|---------------------|------------------------------|
|`MCAB:0000104`|Vigilant posture     |Head raised, alert stance     |
|`MCAB:0000000`|Unclassified behavior|Fallback for unmatched strings|

The behavior mapping dictionary (`ontology/mappings/behavior_map.json`) contains the full string-to-MCAB-URI vocabulary used by the fuzzy resolver.

-----

### NBO — Neurobehavior Ontology

**Cross-species behavioral process hierarchy**

- **Authority:** OBO Foundry — <http://obofoundry.org/ontology/nbo.html>
- **Namespace:** `http://purl.obolibrary.org/obo/NBO_`
- **OWL file:** <https://github.com/oborel/obo-relations/>

NBO provides a peer-reviewed, hierarchical vocabulary for behavioral processes used across biomedical and ecological research. Its `Behavioral Process` branch (`NBO:0000313`) is the most authoritative published hierarchy for cross-referencing core traits including foraging, locomotion, aggression, and circadian behaviors.

In Epigraph, NBO serves as the authoritative reference layer above MoonCAB. MoonCAB concepts (fine-grained postural states) are linked to NBO classes (behavioral process types) via SKOS mapping properties. This allows a query for `NBO:0000311` (ingestive behavior) to return all observations regardless of whether they were tagged as `MCAB rooting posture` or labeled as `foraging` by a BORIS annotator.

**Key concepts used:**

|URI          |Label                                           |
|-------------|------------------------------------------------|
|`NBO:0000311`|Ingestive behavior (foraging, feeding, drinking)|
|`NBO:0000313`|Behavioral process (top-level branch)           |
|`NBO:0000315`|Locomotion                                      |
|`NBO:0000316`|Inactive state / resting                        |

-----

### UBERON

**Cross-species anatomy ontology**

- **Authority:** OBO Foundry — <http://obofoundry.org/ontology/uberon.html>
- **Namespace:** `http://purl.obolibrary.org/obo/UBERON_`

UBERON provides a cross-species anatomical reference that works across vertebrate taxa. Epigraph uses UBERON to anchor DeepLabCut keypoint labels to standardized anatomical structures. This ensures that `snout`, `muzzle`, and `rostrum` all resolve to the same anatomical concept regardless of how a specific model labels its output landmarks.

**Key concepts used:**

|URI             |Label|
|----------------|-----|
|`UBERON:0002166`|Snout|
|`UBERON:0001993`|Tail |
|`UBERON:0002101`|Limb |

The anatomy mapping dictionary (`ontology/mappings/anatomy_map.json`) maps DeepLabCut landmark string names to UBERON URIs.

-----

### OBA — Ontology of Biological Attributes

- **Authority:** OBO Foundry — <http://obofoundry.org/ontology/oba.html>
- **Namespace:** `http://purl.obolibrary.org/obo/OBA_`

OBA classifies measurable biological traits and phenotypic attributes. In Epigraph it is used alongside UBERON to annotate DeepLabCut keypoint data with biomechanical properties — for example, characterizing a keypoint coordinate pair as a measurement of `locomotor speed` or `postural angle`. This is relevant for downstream biomechanical analysis rather than behavioral classification.

-----

### ENVO — Environment Ontology

- **Authority:** OBO Foundry — <http://obofoundry.org/ontology/envo.html>
- **Namespace:** `http://purl.obolibrary.org/obo/ENVO_`
- **OWL file:** <https://github.com/EnvironmentOntology/envo/>

ENVO is the gold standard for classifying biomes, habitats, and environmental features. Epigraph uses ENVO to inject habitat context into every observation. When an observation arrives with geographic coordinates, the system matches those coordinates against environmental base maps and stamps the record with the appropriate ENVO biome identifier.

This transforms a detection event from a point in space to a situated ecological observation — a wolf sighting in a temperate broadleaf forest (`ENVO:01000211`) carries different analytical meaning than the same species in a deforested buffer zone.

**Key concepts used:**

|URI            |Label                           |
|---------------|--------------------------------|
|`ENVO:01000211`|Temperate broadleaf forest biome|
|`ENVO:01000179`|Tropical savannah biome         |
|`ENVO:01000222`|Mangrove swamp biome            |
|`ENVO:01000018`|Wetland biome                   |
|`ENVO:00000428`|Habitat (general fallback)      |

The biome mapping dictionary (`ontology/mappings/biome_map.json`) maps string labels to ENVO URIs. Coordinate-based automatic ENVO assignment is handled in `workers/tasks/process_observation.py` via spatial lookup against a local ENVO geometry index.

-----

### GeoSPARQL

- **Authority:** Open Geospatial Consortium (OGC) — <https://www.ogc.org/standard/geosparql/>
- **Namespace:** `http://www.opengis.net/ont/geosparql#`

GeoSPARQL is the OGC standard for representing and querying spatial data in RDF. Epigraph serializes all coordinates as GeoSPARQL WKT (Well-Known Text) point literals attached to `geo:Geometry` nodes. This enables spatial filtering queries using GeoSPARQL topological functions (`geof:sfWithin`, `geof:sfContains`) — for example, returning all observations that occurred within a defined conservation corridor polygon.

**Key properties used:**

|Property         |Description                               |
|-----------------|------------------------------------------|
|`geo:hasGeometry`|Links observation to its geometry node    |
|`geo:Geometry`   |Geometry class                            |
|`geo:asWKT`      |WKT literal (e.g., `POINT(-121.57 45.12)`)|
|`geof:sfWithin`  |Topological containment filter            |

-----

### SWEET — Semantic Web for Earth and Environmental Terminology

- **Authority:** NASA / ESIP — <https://esipfed.github.io/sweet/>
- **Namespace:** `http://sweetontology.net/`

SWEET provides thousands of terms spanning Earth realms, environmental chemistry, and climate science. It is used in Epigraph for linking behavioral data to macro-environmental variables — temperature, barometric pressure, seasonality, and tidal state — where these are available from co-located sensor networks. SWEET terms allow a researcher to query whether behavioral shifts in a species correlate with specific climate conditions.

-----

### ECO — Evidence and Conclusion Ontology

- **Authority:** OBO Foundry — <http://obofoundry.org/ontology/eco.html>
- **Namespace:** `http://purl.obolibrary.org/obo/ECO_`

ECO is the mechanism that makes Epigraph data scientifically defensible. Every assertion in the graph carries an ECO evidence code that formally states how that assertion was produced. This prevents machine learning outputs from being treated as equivalent to expert-validated observations, and allows peer reviewers or regulatory bodies to filter data by confidence tier.

**Evidence codes used:**

|Code         |Label                                  |When Applied                                          |
|-------------|---------------------------------------|------------------------------------------------------|
|`ECO:0008025`|Computer vision image analysis evidence|Default for AI_INFERENCE with passing keypoints       |
|`ECO:0000204`|ML curation threshold warning evidence |AI_INFERENCE with keypoints below confidence threshold|
|`ECO:0000218`|Manual assertion evidence              |BORIS_HUMAN_CURATION source type                      |
|`ECO:0000203`|Automated combinatorial evidence       |Automated pipeline without keypoint data              |
|`ECO:0000322`|Computational model evidence           |GDS-predicted links written back to graph             |

-----

### PROV-O — Provenance Ontology

- **Authority:** W3C — <https://www.w3.org/TR/prov-o/>
- **Namespace:** `http://www.w3.org/ns/prov#`

PROV-O records the computational lineage of every observation. It links each record to the specific model version, deployment team, and processing timestamp that produced it. If a model is found to have systematic errors — misclassifying a specific body posture, for example — all observations attributed to that model version can be identified by a single graph query and flagged for reprocessing or exclusion.

**Key properties used:**

|Property              |Description                            |
|----------------------|---------------------------------------|
|`prov:wasAttributedTo`|Links observation to the model or agent|
|`prov:wasGeneratedBy` |Links to the processing activity       |
|`prov:wasDeployedBy`  |Links sensor to the field team         |

-----

### PCO — Population and Community Ontology

- **Authority:** OBO Foundry — <http://obofoundry.org/ontology/pco.html>
- **Namespace:** `http://purl.obolibrary.org/obo/PCO_`

PCO scales individual behavioral observations to group-level and inter-species dynamics. It provides the vocabulary for describing herds, packs, colonies, and predator-prey interactions. In Epigraph, PCO terms are used to annotate observations where multiple individuals are detected in the same frame, and to link individual detection records to population-level behavioral events discovered through graph clustering.

-----

### SKOS — Simple Knowledge Organization System

- **Authority:** W3C — <https://www.w3.org/TR/skos-reference/>
- **Namespace:** `http://www.w3.org/2004/02/skos/core#`

SKOS provides a set of lightweight mapping properties for linking concepts across different vocabularies. Epigraph uses SKOS mapping properties in two specific places:

1. **MoSeq syllable bridging** — when a Keypoint-MoSeq hidden state is confirmed to correspond to a known behavioral pattern, it is linked to the appropriate NBO or MoonCAB class via `skos:exactMatch`
1. **Cross-vocabulary alignment** — where behavioral labels from different source systems (e.g., BORIS vs. model outputs) refer to the same concept, `skos:exactMatch` or `skos:closeMatch` properties make this equivalence explicit and queryable

-----

### SHACL — Shapes Constraint Language

- **Authority:** W3C — <https://www.w3.org/TR/shacl/>
- **Namespace:** `http://www.w3.org/ns/shacl#`

SHACL is a W3C standard for validating RDF graph structures against declarative constraint shapes. Epigraph uses PySHACL to run validation before any record is committed to the database.

Three shape files are maintained:

|File                              |Target                   |Key Constraints                                                        |
|----------------------------------|-------------------------|-----------------------------------------------------------------------|
|`shacl/base_observation_shape.ttl`|All `sosa:Observation`   |Requires `dwc:scientificName`, `sosa:resultTime`, `eco:hasEvidenceCode`|
|`shacl/ai_inference_shape.ttl`    |AI_INFERENCE observations|Requires `sosa:observedProperty` URI matching MCAB or NBO pattern      |
|`shacl/boris_shape.ttl`           |BORIS_HUMAN_CURATION     |Requires `eco:hasEvidenceCode` = `ECO:0000218` exactly                 |

Validation failures produce structured SHACL violation reports that identify the failing node, the violated constraint, and the human-readable message defined in the shape file.

-----

## Vocabulary Maintenance

The behavior, biome, and anatomy mapping dictionaries are maintained as JSON files in `ontology/mappings/`. They are the primary point of contribution for domain ecologists who do not need to engage with application code.

**Adding a new behavioral label:**

Open `ontology/mappings/behavior_map.json` and add an entry:

```json
{
  "rooting head movement": "http://purl.obolibrary.org/obo/MCAB_0000104",
  "your_new_label": "http://purl.obolibrary.org/obo/NBO_0000311"
}
```

The key is the string (or strings) that a model or annotator might produce. The value is the authoritative OBO Foundry URI. The fuzzy resolver will match incoming strings against these keys with a configurable tolerance, so exact string matching is not required for aliases — but canonical forms should still be added for transparency.

After editing a dictionary, run:

```bash
python scripts/seed_ontology_maps.py
```

This validates JSON syntax, checks that all URI values resolve to known OBO namespaces, and logs a warning for any entries pointing to placeholder fallback URIs.

**Proposing ontology changes:**

If a behavioral concept you need is missing from MoonCAB or NBO, open a GitHub issue tagged `ontology-gap`. Include:

- The behavior string you are trying to map
- The source (BORIS label, model output class, literature term)
- The closest existing OBO concept and why it does not fit
- A proposed definition if you are suggesting a new concept

For concepts that genuinely require a new OBO term, the issue can be escalated to the relevant ontology maintainers (MoonCAB or NBO) as an upstream request.

-----

## Namespace Registry

All namespace declarations are centralized in `semantic/namespaces.py`. Import from this module rather than redeclaring namespaces in individual files.

```python
from semantic.namespaces import SOSA, DWC, MCAB, NBO, ENVO, GEO, ECO, PROV, UBERON, SKOS, PCO
```

This ensures consistency across the RDF builder, SHACL validator, and any future modules that need to reference ontology URIs.