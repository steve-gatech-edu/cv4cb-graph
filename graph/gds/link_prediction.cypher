// =============================================================================
// Epigraph — graph/gds/link_prediction.cypher
//
// Graph Data Science (GDS) link prediction pipeline for behavioral
// association forecasting.
//
// Purpose:
//   Predicts unobserved or future associations between SOSA__Observation
//   nodes and behavioral concept Resource nodes. Practically, this allows
//   the system to forecast which behaviors are likely occurring in a given
//   environment or sensor deployment that cameras have not yet explicitly
//   captured — useful for targeted camera repositioning and conservation
//   planning.
//
// Pipeline steps:
//   1. Project a heterogeneous GDS graph from observation and behavior nodes
//   2. Generate FastRP structural embeddings (64 dimensions)
//   3. Create a link prediction training pipeline
//   4. Add COSINE similarity features from the FastRP embeddings
//   5. Configure train/test/validation split with negative sampling
//   6. Train a Random Forest classifier on the projected graph
//   7. Stream predicted links above a confidence threshold
//   8. (Optional) Write predicted links back to Neo4j with PREDICTED_BEHAVIOR
//      relationship type and ECO:0000322 evidence code
//
// Requirements:
//   - Neo4j Graph Data Science library (GDS) 2.x+
//   - Sufficient observations in the graph to train a meaningful model
//     (recommended minimum: 500 observation nodes)
//   - Run cluster_syllables.cypher first to ensure macro-event nodes exist
//
// Execution:
//   Run each step block sequentially in the Neo4j Browser, or execute
//   via neo4j_client.run_cypher_file() for Steps 1–6 as a batch.
//   Step 7 (prediction streaming) is typically run interactively.
//
// IMPORTANT — peer-review defensibility:
//   Predicted links written back to the graph MUST use:
//     - PREDICTED_BEHAVIOR relationship type (never SOSA__observedProperty)
//     - eco:ECO_0000322 evidence code (computational model evidence)
//     - ex:predictionConfidence property recording the threshold score
//     - ex:gdsModelName property recording the model name and GDS version
//   This ensures reviewers can distinguish sensor-observed behaviors from
//   GDS-predicted associations in all downstream queries and exports.
// =============================================================================


// ---------------------------------------------------------------------------
// Step 1: Project graph into GDS memory
// Projects observation nodes and their links to behavior and biome Resources.
// ---------------------------------------------------------------------------

CALL gds.graph.project(
  'Epigraph-behavior-graph',
  {
    Observation: {
      label: 'SOSA__Observation',
      properties: ['EX__confidenceScore']
    },
    Behavior: {
      label: 'Resource'
    }
  },
  {
    HAS_BEHAVIOR: {
      type: 'SOSA__observedProperty',
      orientation: 'UNDIRECTED'
    },
    IN_BIOME: {
      type: 'EX__occursInBiome',
      orientation: 'UNDIRECTED'
    }
  }
)
YIELD graphName, nodeCount, relationshipCount
RETURN graphName, nodeCount, relationshipCount;


// ---------------------------------------------------------------------------
// Step 2: Generate FastRP structural embeddings (64 dimensions)
// Captures each node's position in the behavioral-environmental network.
// iterationWeights decay from 1.0 → 0.7 → 0.4 over 3 hops.
// ---------------------------------------------------------------------------

CALL gds.fastRP.mutate(
  'Epigraph-behavior-graph',
  {
    mutateProperty:    'fastRP_embedding',
    embeddingDimension: 64,
    iterationWeights:  [0.0, 1.0, 0.7, 0.4],
    randomSeed:        42
  }
)
YIELD nodePropertiesWritten, computeMillis
RETURN nodePropertiesWritten, computeMillis;


// ---------------------------------------------------------------------------
// Step 3: Create the link prediction pipeline
// ---------------------------------------------------------------------------

CALL gds.beta.pipeline.linkPrediction.create('Epigraph-behavior-prediction')
YIELD pipelineName, pipelineInfo
RETURN pipelineName;


// ---------------------------------------------------------------------------
// Step 4: Add COSINE similarity feature from FastRP embeddings
// Measures structural similarity between observation and behavior nodes.
// ---------------------------------------------------------------------------

CALL gds.beta.pipeline.linkPrediction.addFeature(
  'Epigraph-behavior-prediction',
  'COSINE',
  { nodeProperties: ['fastRP_embedding'] }
)
YIELD featureSteps
RETURN featureSteps;


// ---------------------------------------------------------------------------
// Step 5: Configure train/test/validation split with negative sampling
// testFraction 0.2 = 20% held out for final evaluation
// negativeSamplingRatio 2.0 = 2 negative examples per positive link
// ---------------------------------------------------------------------------

CALL gds.beta.pipeline.linkPrediction.configureSplit(
  'Epigraph-behavior-prediction',
  {
    testFraction:         0.2,
    trainFraction:        0.6,
    validationFractions:  [0.2],
    negativeSamplingRatio: 2.0
  }
)
YIELD splitConfiguration
RETURN splitConfiguration;


// ---------------------------------------------------------------------------
// Step 6: Train the link prediction model
// Random Forest with 100 trees. Evaluated on AUCPR (area under
// precision-recall curve) and ROC-AUC.
// ---------------------------------------------------------------------------

CALL gds.beta.pipeline.linkPrediction.train(
  'Epigraph-behavior-graph',
  {
    pipeline:    'Epigraph-behavior-prediction',
    modelName:   'Epigraph-behavior-model-v1',
    targetRelationshipType: 'HAS_BEHAVIOR',
    metrics:     ['AUCPR', 'ROC_AUC'],
    randomSeed:  42,
    randomForest: {
      numberOfDecisionTrees: 100
    }
  }
)
YIELD modelInfo, trainMillis
RETURN
    modelInfo.modelName                                  AS model_name,
    modelInfo.metrics.AUCPR.test                         AS aucpr_test,
    modelInfo.metrics.ROC_AUC.test                       AS roc_auc_test,
    trainMillis                                          AS train_ms;


// ---------------------------------------------------------------------------
// Step 7: Stream predicted links above 0.85 confidence threshold
// Returns observation-behavior pairs the model predicts are associated
// but which have no existing SOSA__observedProperty relationship.
// ---------------------------------------------------------------------------

CALL gds.beta.pipeline.linkPrediction.predict.stream(
  'Epigraph-behavior-graph',
  {
    modelName: 'Epigraph-behavior-model-v1',
    topN:      25,
    threshold: 0.85
  }
)
YIELD node1, node2, probability
WITH
    gds.util.asNode(node1) AS obs_node,
    gds.util.asNode(node2) AS behavior_node,
    probability
WHERE obs_node:SOSA__Observation
  AND behavior_node:Resource
  AND behavior_node.uri STARTS WITH 'http://purl.obolibrary.org/obo/'
RETURN
    obs_node.uri                    AS observation_uri,
    obs_node.DWC__scientificName    AS taxon,
    obs_node.sosa__resultTime       AS timestamp,
    behavior_node.uri               AS predicted_behavior_uri,
    round(probability * 1000) / 1000 AS prediction_confidence
ORDER BY prediction_confidence DESC;


// ---------------------------------------------------------------------------
// Step 8 (OPTIONAL): Write predicted links back to the graph
//
// Only run this step after peer review of the prediction quality.
// Predicted links use PREDICTED_BEHAVIOR (not SOSA__observedProperty)
// and carry ECO:0000322 (computational model evidence) for traceability.
//
// Uncomment to execute:
// ---------------------------------------------------------------------------

// CALL gds.beta.pipeline.linkPrediction.predict.stream(
//   'Epigraph-behavior-graph',
//   { modelName: 'Epigraph-behavior-model-v1', topN: 25, threshold: 0.85 }
// )
// YIELD node1, node2, probability
// WITH gds.util.asNode(node1) AS obs, gds.util.asNode(node2) AS behavior, probability
// WHERE obs:SOSA__Observation
//   AND behavior:Resource
//   AND behavior.uri STARTS WITH 'http://purl.obolibrary.org/obo/'
//
// // Create predicted relationship (never SOSA__observedProperty)
// MERGE (obs)-[r:PREDICTED_BEHAVIOR]->(behavior)
// ON CREATE SET
//   r.predictionConfidence = probability,
//   r.evidenceCode         = 'http://purl.obolibrary.org/obo/ECO_0000322',
//   r.gdsModelName         = 'Epigraph-behavior-model-v1',
//   r.predictedAt          = toString(datetime())
// RETURN count(r) AS predicted_links_written;


// ---------------------------------------------------------------------------
// Cleanup: Drop GDS projection and pipeline when done
// (Run after prediction is complete to free GDS memory)
// ---------------------------------------------------------------------------

// CALL gds.beta.pipeline.drop('Epigraph-behavior-prediction') YIELD pipelineName;
// CALL gds.graph.drop('Epigraph-behavior-graph') YIELD graphName;
