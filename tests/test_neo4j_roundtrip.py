"""
Epigraph — tests/integration/test_neo4j_roundtrip.py

End-to-end integration tests that exercise the complete enrichment pipeline
against a real Neo4j instance: mapping engine -> RDF builder -> SHACL
validation -> evidence code assignment -> n10s ingestion -> graph readback.

These tests are gated on the `skip_if_no_neo4j` fixture (see conftest.py),
which checks NEO4J_URI connectivity before running and skips cleanly with a
clear message if no instance is reachable. This means:

    `pytest`                          runs everything EXCEPT these tests
                                       skip automatically when Neo4j is down
    `docker compose up -d neo4j_graph`
    `pytest tests/integration -m integration`
                                       runs these tests against the real graph

Prerequisites for these tests to actually execute (not skip):
    1. A Neo4j instance reachable at $NEO4J_URI with $NEO4J_USER/$NEO4J_PASSWORD.
    2. scripts/init_neo4j_schema.py has been run against that instance
       (creates the Resource.uri uniqueness constraint and n10s graph config
       required by n10s.rdf.import.inline).

Test data isolation:
    Each test mints fresh observation URIs via the real pipeline (uuid4-based),
    so tests do not collide with each other or with pre-existing graph data.
    No test deletes data — the test database should be a disposable/local
    instance, not a shared production graph.
"""

from __future__ import annotations

import pytest

pytest.importorskip("neo4j")
pytest.importorskip("rdflib")
pytest.importorskip("pyshacl")
pytest.importorskip("rapidfuzz")

pytestmark = pytest.mark.integration


@pytest.fixture
def real_neo4j_client(skip_if_no_neo4j):
    """A real Neo4jClient connected to the instance at $NEO4J_URI.
    Depends on skip_if_no_neo4j so the test is skipped (not errored) when
    no instance is reachable."""
    from graph.neo4j_client import Neo4jClient
    client = Neo4jClient()
    yield client
    client.close()


class TestFullPipelineRoundTrip:
    def test_ai_inference_observation_ingests_and_is_readable(
        self, real_neo4j_client, ai_inference_clean_pose
    ):
        from semantic.mapping_engine import MappingEngine
        from semantic.rdf_builder import RDFBuilder
        from semantic.shacl_validator import SHACLValidator

        engine = MappingEngine()
        builder = RDFBuilder()
        validator = SHACLValidator()

        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        validation = validator.validate(turtle_str, source_type="AI_INFERENCE")
        assert validation.passed, validation.report_text

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="AI_INFERENCE",
            active_learning_flagged=enrichment.active_learning.flagged,
        )

        ingest_result = real_neo4j_client.ingest_turtle(final_turtle)
        assert ingest_result.success is True
        assert ingest_result.triples_imported > 0

        record = real_neo4j_client.verify_observation(obs_uri)
        assert record is not None
        assert record["taxon"] == "Sus scrofa"

    def test_boris_observation_round_trip_with_final_validation(
        self, real_neo4j_client, boris_human_curation
    ):
        from semantic.mapping_engine import MappingEngine
        from semantic.rdf_builder import RDFBuilder
        from semantic.shacl_validator import SHACLValidator

        engine = MappingEngine()
        builder = RDFBuilder()
        validator = SHACLValidator()

        enrichment = engine.enrich(boris_human_curation)
        turtle_str, obs_uri = builder.build_graph(boris_human_curation, enrichment)

        validation = validator.validate(turtle_str, source_type="BORIS_HUMAN_CURATION")
        assert validation.passed

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="BORIS_HUMAN_CURATION",
            active_learning_flagged=False,
        )

        # BORIS records require a second validation pass on the final graph
        # (boris_shape.ttl checks eco:hasEvidenceCode == ECO:0000218)
        final_validation = validator.validate_final(
            final_turtle, source_type="BORIS_HUMAN_CURATION"
        )
        assert final_validation.passed, final_validation.report_text

        ingest_result = real_neo4j_client.ingest_turtle(final_turtle)
        assert ingest_result.success is True

        record = real_neo4j_client.verify_observation(obs_uri)
        assert record is not None
        assert record["evidence_code"] == "http://purl.obolibrary.org/obo/ECO_0000218"

    def test_active_learning_flagged_observation_carries_correct_evidence(
        self, real_neo4j_client, ai_inference_full_pose
    ):
        """ai_inference_full_pose has one keypoint (left_ear @ 0.78) below
        the default 0.85 threshold — must be flagged and carry ECO:0000204."""
        from semantic.mapping_engine import MappingEngine
        from semantic.rdf_builder import RDFBuilder
        from semantic.shacl_validator import SHACLValidator

        engine = MappingEngine()
        builder = RDFBuilder()
        validator = SHACLValidator()

        enrichment = engine.enrich(ai_inference_full_pose)
        assert enrichment.active_learning.flagged is True

        turtle_str, obs_uri = builder.build_graph(ai_inference_full_pose, enrichment)
        validation = validator.validate(turtle_str, source_type="AI_INFERENCE")
        assert validation.passed

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="AI_INFERENCE",
            active_learning_flagged=True,
        )

        ingest_result = real_neo4j_client.ingest_turtle(final_turtle)
        assert ingest_result.success is True

        record = real_neo4j_client.verify_observation(obs_uri)
        assert record["evidence_code"] == "http://purl.obolibrary.org/obo/ECO_0000204"

    def test_shacl_failure_does_not_reach_graph(self, real_neo4j_client):
        """A deliberately malformed payload (behavior URI as plain string)
        must fail SHACL validation and never reach ingest_turtle()."""
        from rdflib import Graph, Literal, URIRef
        from rdflib.namespace import RDF, XSD
        from semantic.namespaces import DWC, EX, SOSA, bind_all
        from semantic.shacl_validator import SHACLValidator

        g = Graph()
        bind_all(g)
        obs_uri = EX["obs_deliberately_broken_test"]
        g.add((obs_uri, RDF.type, SOSA.Observation))
        g.add((obs_uri, DWC.scientificName, Literal("Sus scrofa", datatype=XSD.string)))
        g.add((obs_uri, SOSA.resultTime, Literal("2026-06-13T00:00:00+00:00", datatype=XSD.dateTime)))
        g.add((obs_uri, EX.confidenceScore, Literal(0.9, datatype=XSD.float)))
        g.add((obs_uri, EX.sourceType, Literal("AI_INFERENCE", datatype=XSD.string)))
        # The violation: a plain string instead of an OBO Foundry IRI
        g.add((obs_uri, SOSA.observedProperty, Literal("not_a_uri", datatype=XSD.string)))
        turtle_str = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(turtle_str, source_type="AI_INFERENCE")
        assert result.passed is False

        # Confirm this URI does NOT exist in the graph (since we never call ingest_turtle)
        record = real_neo4j_client.verify_observation(str(obs_uri))
        assert record is None


class TestNeo4jClientReadOperations:
    def test_count_observations_returns_non_negative_int(self, real_neo4j_client):
        count = real_neo4j_client.count_observations()
        assert isinstance(count, int)
        assert count >= 0

    def test_list_unreviewed_failures_returns_list(self, real_neo4j_client):
        failures = real_neo4j_client.list_unreviewed_failures(limit=5)
        assert isinstance(failures, list)
