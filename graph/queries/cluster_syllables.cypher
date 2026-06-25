// =============================================================================
// Epigraph — graph/queries/cluster_syllables.cypher
//
// Temporal syllable clustering pipeline — discovers macro-behavioral events
// from chains of consecutive Keypoint-MoSeq syllable observations.
//
// Run via Celery Beat on a scheduled interval, or manually:
//   python -c "
//   from graph.neo4j_client import Neo4jClient
//   c = Neo4jClient()
//   c.run_cypher_file('graph/queries/cluster_syllables.cypher')
//   "
//
// Pipeline steps:
//   Step 1 — Build temporal chains
//     Links consecutive SOSA__Observation nodes that share the same
//     sosa:observedProperty (behavioral concept) and are separated by
//     <= MAX_GAP_SECONDS (default 3s). Creates TEMPORAL_NEXT_SIBLING
//     relationships representing the within-syllable sequence.
//
//   Step 2 — Project into GDS memory
//     Loads the TEMPORAL_NEXT_SIBLING graph into the GDS off-heap catalog
//     for algorithmic processing.
//
//   Step 3 — Weakly Connected Components (WCC)
//     Assigns a behavioral_event_cluster_id to each observation node,
//     grouping all syllables in the same continuous sequence.
//
//   Step 4 — Drop GDS projection
//     Frees the GDS memory catalog entry after the algorithm completes.
//
//   Step 5 — Materialize macro-behavioral event nodes
//     Creates Epigraph__BehavioralEvent nodes with:
//       startTime, endTime, durationSeconds, totalSyllableComponentsCount
//     Links each macro event to its ontological behavioral concept and
//     connects all contributing observation nodes.
//
// Notes:
//   - MAX_GAP_SECONDS = 3 is empirically calibrated for wild boar
//     (Sus scrofa) rooting and locomotion syllable durations at 30fps.
//     Adjust for other species or frame rates.
//   - GDS requires the Graph Data Science library to be installed.
//     Community Edition includes WCC; see Neo4j GDS documentation.
//   - This script is idempotent: re-running will update existing macro
//     event nodes rather than creating duplicates (MERGE on uri).
// =============================================================================


// ---------------------------------------------------------------------------
// Step 1: Build temporal chains between consecutive same-behavior syllables
// ---------------------------------------------------------------------------

// Collect all observations ordered by time, per sensor
MATCH (sensor:Resource)
WHERE sensor.uri STARTS WITH 'http://Epigraph.org/data/sensor_'
MATCH (sensor)<-[:SOSA__madeBySensor]-(obs:SOSA__Observation)
  WHERE obs.ex__moseqSyllableId IS NOT NULL
WITH sensor, obs
ORDER BY obs.sosa__resultTime ASC
WITH sensor, collect(obs) AS timeline

// Walk adjacent pairs
UNWIND range(0, size(timeline) - 2) AS idx
WITH timeline[idx] AS current, timeline[idx + 1] AS next_obs

// Link only if same behavioral concept and within time gap threshold
WHERE current.SOSA__observedProperty = next_obs.SOSA__observedProperty
  AND duration.between(
        datetime(current.sosa__resultTime),
        datetime(next_obs.sosa__resultTime)
      ).seconds <= 3

MERGE (current)-[:TEMPORAL_NEXT_SIBLING]->(next_obs);


// ---------------------------------------------------------------------------
// Step 2: Project the syllable chain graph into GDS memory
// ---------------------------------------------------------------------------

CALL gds.graph.project.cypher(
  'moseq-syllable-stream',
  'MATCH (obs:SOSA__Observation)
   WHERE obs.ex__moseqSyllableId IS NOT NULL
   RETURN id(obs) AS id',
  'MATCH (a:SOSA__Observation)-[:TEMPORAL_NEXT_SIBLING]->(b:SOSA__Observation)
   RETURN id(a) AS source, id(b) AS target'
)
YIELD graphName, nodeCount, relationshipCount
RETURN graphName, nodeCount, relationshipCount;


// ---------------------------------------------------------------------------
// Step 3: Run Weakly Connected Components to discover continuous sequences
// ---------------------------------------------------------------------------

CALL gds.wcc.write(
  'moseq-syllable-stream',
  {
    writeProperty: 'behavioral_event_cluster_id',
    consecutiveIds: true
  }
)
YIELD nodePropertiesWritten, componentCount
RETURN nodePropertiesWritten, componentCount;


// ---------------------------------------------------------------------------
// Step 4: Drop the GDS graph projection to free memory
// ---------------------------------------------------------------------------

CALL gds.graph.drop('moseq-syllable-stream', false)
YIELD graphName
RETURN graphName;


// ---------------------------------------------------------------------------
// Step 5: Materialize macro-behavioral event nodes from WCC clusters
// ---------------------------------------------------------------------------

MATCH (obs:SOSA__Observation)
WHERE obs.behavioral_event_cluster_id IS NOT NULL
  AND obs.ex__moseqSyllableId IS NOT NULL

WITH obs.behavioral_event_cluster_id        AS cluster_id,
     obs.SOSA__observedProperty             AS behavior_uri,
     obs.DWC__scientificName                AS taxon,
     collect(obs)                           AS components,
     min(datetime(obs.sosa__resultTime))    AS start_time,
     max(datetime(obs.sosa__resultTime))    AS end_time

// Materialize the macro event node
MERGE (macro:Epigraph__BehavioralEvent {
  uri: 'http://Epigraph.org/data/event_' + toString(cluster_id)
})
ON CREATE SET
  macro.startTime                    = toString(start_time),
  macro.endTime                      = toString(end_time),
  macro.durationSeconds              = duration.between(start_time, end_time).seconds,
  macro.totalSyllableComponentsCount = size(components),
  macro.taxon                        = taxon,
  macro.clusteringRunAt              = toString(datetime())
ON MATCH SET
  macro.endTime                      = toString(end_time),
  macro.durationSeconds              = duration.between(start_time, end_time).seconds,
  macro.totalSyllableComponentsCount = size(components),
  macro.clusteringRunAt              = toString(datetime())

// Link to the behavioral concept
WITH macro, behavior_uri, components
MATCH (behavior_class:Resource {uri: behavior_uri})
MERGE (macro)-[:EX__macroBehaviorConcept]->(behavior_class)

// Connect contributing observation nodes
WITH macro, components
UNWIND components AS comp
MERGE (comp)-[:EX__partOfMacroEvent]->(macro);
