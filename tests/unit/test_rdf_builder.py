"""
Epigraph — tests/unit/test_rdf_builder.py

Unit tests for semantic/rdf_builder.py: graph construction, evidence code
assignment, and validation failure graph construction.

These tests parse the resulting Turtle string back into an rdflib.Graph
and assert against actual triples, rather than asserting on raw string
content — this exercises the real serialization round-trip and is robust
to cosmetic changes in Turtle formatting (line breaks, prefix ordering).
"""

from __future__ import annotations

import pytest

pytest.importorskip("rdflib")

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, XSD

from semantic.mapping_engine import MappingEngine
from semantic.namespaces import DWC, ECO, EX, GEO, SOSA, ECO_CODES
from semantic.rdf_builder import RDFBuilder

pytestmark = pytest.mark.unit


def _parse(turtle_str: str) -> Graph:
    g = Graph()
    g.parse(data=turtle_str, format="turtle")
    return g


# ---------------------------------------------------------------------------
# build_graph() — core structure
# ---------------------------------------------------------------------------

class TestBuildGraphCoreStructure:
    def test_returns_turtle_and_obs_uri(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)

        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        assert isinstance(turtle_str, str)
        assert len(turtle_str) > 0
        assert obs_uri.startswith("http://Epigraph.org/data/obs_")

    def test_observation_typed_as_sosa_observation(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g = _parse(turtle_str)
        assert (URIRef(obs_uri), RDF.type, SOSA.Observation) in g

    def test_taxon_recorded_as_dwc_scientific_name(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g = _parse(turtle_str)
        taxa = list(g.objects(URIRef(obs_uri), DWC.scientificName))
        assert len(taxa) == 1
        assert str(taxa[0]) == "Sus scrofa"

    def test_timestamp_is_xsd_datetime(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g = _parse(turtle_str)
        timestamps = list(g.objects(URIRef(obs_uri), SOSA.resultTime))
        assert len(timestamps) == 1
        assert timestamps[0].datatype == XSD.dateTime

    def test_sensor_uri_is_deterministic(self, ai_inference_clean_pose):
        """Same sensor_id across two observations must mint the same sensor URI,
        so Neosemantics merges them into one Sensor node rather than duplicating."""
        engine = MappingEngine()
        builder = RDFBuilder()

        payload_a = dict(ai_inference_clean_pose)
        payload_b = dict(ai_inference_clean_pose)
        payload_b["timestamp"] = "2026-06-13T15:00:00Z"  # different obs, same sensor

        enrichment_a = engine.enrich(payload_a)
        enrichment_b = engine.enrich(payload_b)

        turtle_a, _ = builder.build_graph(payload_a, enrichment_a)
        turtle_b, _ = builder.build_graph(payload_b, enrichment_b)

        g_a = _parse(turtle_a)
        g_b = _parse(turtle_b)

        sensors_a = set(g_a.objects(None, SOSA.madeBySensor))
        sensors_b = set(g_b.objects(None, SOSA.madeBySensor))

        assert sensors_a == sensors_b
        assert len(sensors_a) == 1

    def test_observation_uri_is_unique_per_call(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)

        _, obs_uri_1 = builder.build_graph(ai_inference_clean_pose, enrichment)
        _, obs_uri_2 = builder.build_graph(ai_inference_clean_pose, enrichment)

        assert obs_uri_1 != obs_uri_2


# ---------------------------------------------------------------------------
# build_graph() — spatial geometry (WKT coordinate order)
# ---------------------------------------------------------------------------

class TestBuildGraphGeometry:
    def test_wkt_uses_lon_lat_order(self, ai_inference_clean_pose):
        """API payload coordinates are [lat, lon]; GeoSPARQL WKT requires
        POINT(lon lat) — this test catches an accidental coordinate swap."""
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g = _parse(turtle_str)
        geo_nodes = list(g.objects(URIRef(obs_uri), GEO.hasGeometry))
        assert len(geo_nodes) == 1

        wkt_values = list(g.objects(geo_nodes[0], GEO.asWKT))
        assert len(wkt_values) == 1

        lat, lon = ai_inference_clean_pose["coordinates"]
        expected_wkt = f"POINT({lon} {lat})"
        assert str(wkt_values[0]) == expected_wkt

    def test_geometry_node_typed_correctly(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g = _parse(turtle_str)
        geo_nodes = list(g.objects(URIRef(obs_uri), GEO.hasGeometry))
        assert (geo_nodes[0], RDF.type, GEO.Geometry) in g


# ---------------------------------------------------------------------------
# build_graph() — keypoints and MoSeq
# ---------------------------------------------------------------------------

class TestBuildGraphKeypointsAndMoseq:
    def test_keypoint_nodes_created_for_each_landmark(self, ai_inference_full_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_full_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_full_pose, enrichment)

        g = _parse(turtle_str)
        kp_nodes = list(g.objects(URIRef(obs_uri), EX.hasKeypoint))
        assert len(kp_nodes) == 3  # snout, tail_base, left_ear

    def test_keypoint_anatomy_term_is_uberon_uri(self, ai_inference_full_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_full_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_full_pose, enrichment)

        g = _parse(turtle_str)
        kp_nodes = list(g.objects(URIRef(obs_uri), EX.hasKeypoint))
        for kp in kp_nodes:
            anatomy_terms = list(g.objects(kp, EX.anatomyTerm))
            assert len(anatomy_terms) == 1
            assert "UBERON" in str(anatomy_terms[0])

    def test_moseq_syllable_id_and_duration_recorded(self, ai_inference_full_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_full_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_full_pose, enrichment)

        g = _parse(turtle_str)
        syllable_ids = list(g.objects(URIRef(obs_uri), EX.moseqSyllableId))
        durations = list(g.objects(URIRef(obs_uri), EX.moseqDurationFrames))

        assert int(syllable_ids[0]) == 12
        assert int(durations[0]) == 18

    def test_no_moseq_fields_when_absent(self, ai_inference_minimal):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_minimal)
        turtle_str, obs_uri = builder.build_graph(ai_inference_minimal, enrichment)

        g = _parse(turtle_str)
        assert list(g.objects(URIRef(obs_uri), EX.moseqSyllableId)) == []

    def test_active_learning_flag_present_when_flagged(self, ai_inference_full_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_full_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_full_pose, enrichment)

        g = _parse(turtle_str)
        flags = list(g.objects(URIRef(obs_uri), EX.requiresActiveLearningReview))
        assert len(flags) == 1
        assert bool(flags[0]) is True

    def test_active_learning_flag_absent_when_clean(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g = _parse(turtle_str)
        flags = list(g.objects(URIRef(obs_uri), EX.requiresActiveLearningReview))
        assert flags == []


# ---------------------------------------------------------------------------
# add_evidence_code() — evidence assignment logic
# ---------------------------------------------------------------------------

class TestAddEvidenceCode:
    def test_boris_gets_manual_assertion_code(self, boris_human_curation):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(boris_human_curation)
        turtle_str, obs_uri = builder.build_graph(boris_human_curation, enrichment)

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="BORIS_HUMAN_CURATION",
            active_learning_flagged=False,
        )

        g = _parse(final_turtle)
        codes = list(g.objects(URIRef(obs_uri), ECO.hasEvidenceCode))
        assert codes == [ECO_CODES.MANUAL_ASSERTION]

    def test_ai_inference_clean_gets_computer_vision_code(self, ai_inference_clean_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="AI_INFERENCE",
            active_learning_flagged=False,
        )

        g = _parse(final_turtle)
        codes = list(g.objects(URIRef(obs_uri), ECO.hasEvidenceCode))
        assert codes == [ECO_CODES.COMPUTER_VISION]

    def test_ai_inference_flagged_gets_threshold_warning_code(self, ai_inference_full_pose):
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_full_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_full_pose, enrichment)

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="AI_INFERENCE",
            active_learning_flagged=True,
        )

        g = _parse(final_turtle)
        codes = list(g.objects(URIRef(obs_uri), ECO.hasEvidenceCode))
        assert codes == [ECO_CODES.ML_THRESHOLD_WARNING]

    def test_evidence_code_preserves_prior_triples(self, ai_inference_clean_pose):
        """add_evidence_code() must not drop any triples already present
        in the graph it receives — it parses, adds one triple, re-serializes."""
        engine = MappingEngine()
        builder = RDFBuilder()
        enrichment = engine.enrich(ai_inference_clean_pose)
        turtle_str, obs_uri = builder.build_graph(ai_inference_clean_pose, enrichment)

        g_before = _parse(turtle_str)
        triple_count_before = len(g_before)

        final_turtle = builder.add_evidence_code(
            turtle_str, obs_uri,
            source_type="AI_INFERENCE",
            active_learning_flagged=False,
        )
        g_after = _parse(final_turtle)

        # Exactly one triple added (the evidence code)
        assert len(g_after) == triple_count_before + 1


# ---------------------------------------------------------------------------
# build_validation_failure_graph()
# ---------------------------------------------------------------------------

class TestBuildValidationFailureGraph:
    def test_failure_graph_records_sensor_and_taxon(self, ai_inference_minimal):
        builder = RDFBuilder()
        turtle_str = builder.build_validation_failure_graph(
            ai_inference_minimal,
            error_report="sh:Violation — missing required property X",
        )

        g = _parse(turtle_str)
        sensor_ids = list(g.objects(None, EX.sensorId))
        taxa = list(g.objects(None, DWC.scientificName))

        assert str(sensor_ids[0]) == ai_inference_minimal["sensor_id"]
        assert str(taxa[0]) == ai_inference_minimal["taxon"]

    def test_failure_graph_truncates_long_error_reports(self, ai_inference_minimal):
        builder = RDFBuilder()
        long_report = "X" * 10_000
        turtle_str = builder.build_validation_failure_graph(
            ai_inference_minimal, error_report=long_report
        )
        g = _parse(turtle_str)
        reports = list(g.objects(None, EX.validationErrorReport))
        assert len(str(reports[0])) <= 4000

    def test_failure_graph_node_typed_as_validation_failure(self, ai_inference_minimal):
        builder = RDFBuilder()
        turtle_str = builder.build_validation_failure_graph(
            ai_inference_minimal, error_report="some error"
        )
        g = _parse(turtle_str)
        assert (None, RDF.type, EX.ValidationFailure) in g
