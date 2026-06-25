// =============================================================================
// Epigraph — infra/neo4j/init_n10s.cypher
//
// Neosemantics (n10s) bootstrap script.
//
// This file is mounted into the Neo4j container at startup (see docker-compose.yml)
// and can be run manually via the Neo4j Browser or cypher-shell. It is also
// executed programmatically by scripts/init_neo4j_schema.py, which provides
// retry logic, idempotency checking, and human-readable status output.
//
// Running this script directly:
//   cypher-shell -u neo4j -p password < infra/neo4j/init_n10s.cypher
//
// Or in the Neo4j Browser — paste and run each block sequentially.
//
// Prerequisites:
//   - Neo4j 5.x with the Neosemantics (n10s) plugin loaded.
//     The docker-compose.yml configures NEO4J_PLUGINS=["apoc","neosemantics"]
//     which downloads and installs both plugins on first container start.
//   - Wait for the container to log "Remote interface available at
//     http://localhost:7474/" before running this script.
//
// What this script does:
//   1. Creates a uniqueness constraint on Resource.uri required by n10s
//      before any RDF can be imported.
//   2. Initialises the n10s graph configuration with the settings Epigraph
//      requires (URI shortening, RDF type → node label mapping, etc.).
//   3. Registers all 22 ontology namespace prefixes so n10s produces clean
//      PREFIX__localname node labels and relationship types.
//   4. Creates composite indexes for the dashboard's most common query patterns.
//
// Idempotency:
//   Each statement uses IF NOT EXISTS or is wrapped in an existence check so
//   the script can be re-run safely against an already-initialised database.
// =============================================================================


// ---------------------------------------------------------------------------
// Step 1: Uniqueness constraint — REQUIRED before n10s.graphconfig.init()
// ---------------------------------------------------------------------------

CREATE CONSTRAINT n10s_unique_uri IF NOT EXISTS
FOR (r:Resource) REQUIRE r.uri IS UNIQUE;


// ---------------------------------------------------------------------------
// Step 2: Observation uniqueness constraint
// ---------------------------------------------------------------------------

CREATE CONSTRAINT Epigraph_obs_uri IF NOT EXISTS
FOR (o:SOSA__Observation) REQUIRE o.uri IS UNIQUE;


// ---------------------------------------------------------------------------
// Step 3: n10s graph configuration
//
// handleVocabUris: "SHORTEN"  — shortens namespace URIs to PREFIX__localname
// handleRDFTypes:  "LABELS"   — rdf:type declarations become Neo4j node labels
// keepLangTag:     true       — preserves @lang tags on string literals
// handleMultival:  "ARRAY"    — multi-valued properties stored as arrays
// keepCustomDataTypes: true   — preserves XSD datatype information
// ---------------------------------------------------------------------------

CALL n10s.graphconfig.init({
  handleVocabUris:     "SHORTEN",
  handleRDFTypes:      "LABELS",
  keepLangTag:         true,
  handleMultival:      "ARRAY",
  multivalPropList:    [],
  keepCustomDataTypes: true,
  applyNeo4jNaming:    false
});


// ---------------------------------------------------------------------------
// Step 4: Namespace prefix registrations
//
// Prefixes must match semantic/namespaces.py exactly.
// n10s uses these to shorten URIs into PREFIX__localname format during import.
// ---------------------------------------------------------------------------

// W3C core standards
CALL n10s.nsprefixes.add("sosa",   "http://www.w3.org/ns/sosa/");
CALL n10s.nsprefixes.add("ssn",    "http://www.w3.org/ns/ssn/");
CALL n10s.nsprefixes.add("prov",   "http://www.w3.org/ns/prov#");
CALL n10s.nsprefixes.add("skos",   "http://www.w3.org/2004/02/skos/core#");
CALL n10s.nsprefixes.add("sh",     "http://www.w3.org/ns/shacl#");
CALL n10s.nsprefixes.add("xsd",    "http://www.w3.org/2001/XMLSchema#");
CALL n10s.nsprefixes.add("rdf",    "http://www.w3.org/1999/02/22-rdf-syntax-ns#");
CALL n10s.nsprefixes.add("rdfs",   "http://www.w3.org/2000/01/rdf-schema#");
CALL n10s.nsprefixes.add("owl",    "http://www.w3.org/2002/07/owl#");

// Biodiversity standards
CALL n10s.nsprefixes.add("dwc",    "http://rs.tdwg.org/dwc/terms/");
CALL n10s.nsprefixes.add("dwciri", "http://rs.tdwg.org/dwc/iri/");

// OBO Foundry behavioral ontologies
CALL n10s.nsprefixes.add("nbo",    "http://purl.obolibrary.org/obo/NBO_");
CALL n10s.nsprefixes.add("mcab",   "http://purl.obolibrary.org/obo/MCAB_");

// OBO Foundry anatomy and traits
CALL n10s.nsprefixes.add("uberon", "http://purl.obolibrary.org/obo/UBERON_");
CALL n10s.nsprefixes.add("oba",    "http://purl.obolibrary.org/obo/OBA_");

// OBO Foundry ecological ontologies
CALL n10s.nsprefixes.add("envo",   "http://purl.obolibrary.org/obo/ENVO_");
CALL n10s.nsprefixes.add("pco",    "http://purl.obolibrary.org/obo/PCO_");

// OBO Foundry evidence and provenance
CALL n10s.nsprefixes.add("eco",    "http://purl.obolibrary.org/obo/ECO_");

// Geospatial standards
CALL n10s.nsprefixes.add("geo",    "http://www.opengis.net/ont/geosparql#");
CALL n10s.nsprefixes.add("geof",   "http://www.opengis.net/def/function/geosparql/");

// Earth and climate
CALL n10s.nsprefixes.add("sweet",  "http://sweetontology.net/");

// Epigraph local data namespace
CALL n10s.nsprefixes.add("ex",     "http://Epigraph.org/data/");


// ---------------------------------------------------------------------------
// Step 5: Performance indexes
//
// These indexes support the most common query patterns used by the dashboard,
// export scripts, and Celery clustering jobs.
// ---------------------------------------------------------------------------

// Composite index: timestamp + taxon (most common dashboard filter combination)
CREATE INDEX Epigraph_obs_time_taxon IF NOT EXISTS
FOR (o:SOSA__Observation)
ON (o.sosa__resultTime, o.DWC__scientificName);

// Index: active learning review queue (dashboard AL panel)
CREATE INDEX Epigraph_al_review IF NOT EXISTS
FOR (o:SOSA__Observation)
ON (o.EX__requiresActiveLearningReview);

// Index: source type filter (AI vs BORIS split queries)
CREATE INDEX Epigraph_source_type IF NOT EXISTS
FOR (o:SOSA__Observation)
ON (o.EX__sourceType);

// Index: MoSeq syllable clustering (cluster_syllables.cypher)
CREATE INDEX Epigraph_moseq_syllable IF NOT EXISTS
FOR (o:SOSA__Observation)
ON (o.EX__moseqSyllableId);

// Index: validation failure review (dashboard failure panel)
CREATE INDEX Epigraph_validation_failure IF NOT EXISTS
FOR (v:Epigraph__ValidationFailure)
ON (v.reviewed);

// Index: behavioral event clustering results
CREATE INDEX Epigraph_behavioral_event IF NOT EXISTS
FOR (e:Epigraph__BehavioralEvent)
ON (e.taxon);


// ---------------------------------------------------------------------------
// Verification query — run after the above to confirm initialization
// ---------------------------------------------------------------------------

// CALL n10s.graphconfig.show() YIELD param, value RETURN param, value;
// CALL n10s.nsprefixes.list() YIELD prefix, namespace RETURN prefix, namespace ORDER BY prefix;
// SHOW CONSTRAINTS YIELD name, type RETURN name, type ORDER BY name;
// SHOW INDEXES YIELD name, state RETURN name, state ORDER BY name;
