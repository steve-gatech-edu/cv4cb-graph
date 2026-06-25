// =============================================================================
// Epigraph — graph/queries/verify_links.cypher
//
// Cross-domain link verification and graph health queries.
//
// Run these queries in the Neo4j Browser or via neo4j_client.run_cypher_file()
// to inspect the graph state after ingestion, validate ontological coverage,
// and surface incomplete or orphaned records.
//
// Each query is separated by a blank line and a comment header.
// Run individual queries by copying the block into the Neo4j Browser.
// =============================================================================


// ---------------------------------------------------------------------------
// Q1: Full cross-domain observation audit
// Returns the complete semantic record for each observation:
// taxon, behavior, biome, evidence tier, model provenance, location.
// Use to confirm that the enrichment pipeline is producing complete records.
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
OPTIONAL MATCH (obs)-[:ECO__hasEvidenceCode]->(evidence:Resource)
OPTIONAL MATCH (obs)-[:PROV__wasAttributedTo]->(agent:Resource)
OPTIONAL MATCH (obs)-[:EX__occursInBiome]->(biome:Resource)
RETURN
    obs.uri                    AS observation_id,
    obs.DWC__scientificName    AS taxon,
    obs.sosa__resultTime       AS timestamp,
    obs.EX__sourceType         AS source_type,
    obs.EX__confidenceScore    AS confidence,
    behavior.uri               AS behavior_uri,
    biome.uri                  AS biome_uri,
    geo.geo__asWKT             AS wkt_location,
    evidence.uri               AS evidence_code,
    agent.uri                  AS model_provenance
ORDER BY obs.sosa__resultTime DESC
LIMIT 25;


// ---------------------------------------------------------------------------
// Q2: Evidence code distribution
// Shows how many observations carry each ECO evidence code.
// Use to verify the AI/human split and active learning rate in the dataset.
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)-[:ECO__hasEvidenceCode]->(evidence:Resource)
RETURN
    evidence.uri   AS evidence_code,
    count(obs)     AS observation_count,
    round(100.0 * count(obs) / toFloat(total), 1) AS percentage
FROM (
    MATCH (all_obs:SOSA__Observation)
    RETURN count(all_obs) AS total
)
ORDER BY observation_count DESC;


// ---------------------------------------------------------------------------
// Q3: Behavioral concept coverage
// Shows which behavioral URIs are most frequently observed.
// Use to validate vocabulary coverage and identify common behavior gaps.
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)-[:SOSA__observedProperty]->(behavior:Resource)
RETURN
    behavior.uri   AS behavior_uri,
    count(obs)     AS observation_count
ORDER BY observation_count DESC
LIMIT 20;


// ---------------------------------------------------------------------------
// Q4: Active learning queue
// Returns all observations flagged for human review
// (requiresActiveLearningReview = true, not yet reviewed).
// Consumed by the Streamlit dashboard active learning panel.
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)
WHERE obs.EX__requiresActiveLearningReview = true
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:PROV__wasAttributedTo]->(agent:Resource)
RETURN
    obs.uri                         AS observation_id,
    obs.DWC__scientificName         AS taxon,
    obs.sosa__resultTime            AS timestamp,
    obs.SOSA__madeBySensor          AS sensor,
    obs.EX__confidenceScore         AS confidence,
    obs.EX__minKeypointLikelihood   AS min_keypoint_likelihood,
    behavior.uri                    AS behavior_uri,
    agent.uri                       AS model_uri
ORDER BY obs.EX__minKeypointLikelihood ASC
LIMIT 100;


// ---------------------------------------------------------------------------
// Q5: Observations missing behavioral classification
// Records with no sosa:observedProperty — presence-only or mapping failures.
// Helps distinguish intentional presence-only records from pipeline errors.
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)
WHERE NOT (obs)-[:SOSA__observedProperty]->()
RETURN
    obs.uri                  AS observation_id,
    obs.DWC__scientificName  AS taxon,
    obs.sosa__resultTime     AS timestamp,
    obs.EX__sourceType       AS source_type,
    obs.EX__confidenceScore  AS confidence
ORDER BY obs.sosa__resultTime DESC
LIMIT 50;


// ---------------------------------------------------------------------------
// Q6: Unreviewed validation failures
// Returns ValidationFailure nodes not yet reviewed by a human ecologist.
// Used by the dashboard's failure review panel.
// ---------------------------------------------------------------------------

MATCH (f:Epigraph__ValidationFailure)
WHERE f.reviewed = false
RETURN
    f.uri                AS failure_id,
    f.failureTimestamp   AS timestamp,
    f.sensorId           AS sensor_id,
    f.scientificName     AS taxon,
    f.sourceType         AS source_type,
    left(f.errorReport, 300) AS error_summary
ORDER BY f.failureTimestamp DESC
LIMIT 50;


// ---------------------------------------------------------------------------
// Q7: Macro-behavioral event summary
// Shows discovered Epigraph__BehavioralEvent nodes from syllable clustering.
// Use after running cluster_syllables.cypher to verify WCC results.
// ---------------------------------------------------------------------------

MATCH (ev:Epigraph__BehavioralEvent)-[:EX__macroBehaviorConcept]->(behavior:Resource)
RETURN
    ev.uri                           AS event_id,
    behavior.uri                     AS behavior_uri,
    ev.taxon                         AS taxon,
    ev.startTime                     AS start_time,
    ev.endTime                       AS end_time,
    ev.durationSeconds               AS duration_seconds,
    ev.totalSyllableComponentsCount  AS syllable_count
ORDER BY ev.durationSeconds DESC
LIMIT 20;


// ---------------------------------------------------------------------------
// Q8: Sensor deployment summary
// Shows how many observations each sensor has produced and the time range.
// Use to assess deployment coverage and identify inactive sensors.
// ---------------------------------------------------------------------------

MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs:SOSA__Observation)
RETURN
    sensor.uri                       AS sensor_uri,
    count(obs)                       AS total_observations,
    min(obs.sosa__resultTime)        AS earliest_observation,
    max(obs.sosa__resultTime)        AS latest_observation
ORDER BY total_observations DESC;


// ---------------------------------------------------------------------------
// Q9: Keypoint coverage per observation
// Returns counts of keypoints per observation to verify pose data ingestion.
// Presence-only observations will show keypoint_count = 0.
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:EX__hasKeypoint]->(kp:EX__Keypoint)
WITH obs, count(kp) AS keypoint_count
RETURN
    obs.uri                  AS observation_id,
    obs.DWC__scientificName  AS taxon,
    obs.EX__sourceType       AS source_type,
    keypoint_count
ORDER BY keypoint_count DESC
LIMIT 50;


// ---------------------------------------------------------------------------
// Q10: Graph node and relationship count summary
// Quick health check of the overall graph size.
// ---------------------------------------------------------------------------

MATCH (n)
WITH count(n) AS total_nodes
MATCH ()-[r]->()
WITH total_nodes, count(r) AS total_relationships
MATCH (obs:SOSA__Observation)
WITH total_nodes, total_relationships, count(obs) AS observation_count
MATCH (f:Epigraph__ValidationFailure)
RETURN
    total_nodes          AS total_nodes,
    total_relationships  AS total_relationships,
    observation_count    AS observations,
    count(f)             AS validation_failures;
