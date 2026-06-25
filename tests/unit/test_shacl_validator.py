"""
Epigraph — tests/unit/test_shacl_validator.py

Unit tests for semantic/shacl_validator.py: shape composition, validation
pass/fail behavior, and the SHACLValidationError exception.

These tests run against the real shape files in shacl/ (base_observation_shape.ttl,
ai_inference_shape.ttl, boris_shape.ttl) using the fixture Turtle graph in
tests/fixtures/sample_observation_valid.ttl, plus deliberately corrupted
variants of that graph constructed inline to exercise each failure mode.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pyshacl")
pytest.importorskip("rdflib")

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

from semantic.namespaces import ECO, EX, SOSA, bind_all
from semantic.shacl_validator import (
    SHACLValidationError,
    SHACLValidator,
    ValidationStatus,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_OBS_URI = "http://Epigraph.org/data/obs_test0000001a"


def _add_evidence_code(turtle_str: str, obs_uri: str, code: str) -> str:
    """Parses a Turtle string, adds an eco:hasEvidenceCode triple, re-serializes."""
    g = Graph()
    bind_all(g)
    g.parse(data=turtle_str, format="turtle")
    g.add((URIRef(obs_uri), ECO.hasEvidenceCode, URIRef(code)))
    return g.serialize(format="turtle")


# ---------------------------------------------------------------------------
# Base shape — valid graph passes
# ---------------------------------------------------------------------------

class TestValidateBaseShapeSuccess:
    def test_valid_ai_inference_graph_passes(self, valid_turtle_string):
        validator = SHACLValidator()
        result = validator.validate(valid_turtle_string, source_type="AI_INFERENCE")

        assert result.conforms is True
        assert result.status == ValidationStatus.PASSED
        assert result.passed is True
        assert "base_observation_shape" in result.shapes_applied
        assert "ai_inference_shape" in result.shapes_applied

    def test_triple_count_reported(self, valid_turtle_string):
        validator = SHACLValidator()
        result = validator.validate(valid_turtle_string, source_type="AI_INFERENCE")
        assert result.triple_count > 0


# ---------------------------------------------------------------------------
# Base shape — missing required fields fail
# ---------------------------------------------------------------------------

class TestValidateBaseShapeFailures:
    def test_missing_scientific_name_fails(self, valid_turtle_string):
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")

        from semantic.namespaces import DWC
        g.remove((URIRef(_OBS_URI), DWC.scientificName, None))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")

        assert result.conforms is False
        assert result.status == ValidationStatus.FAILED
        assert result.passed is False
        assert len(result.report_text) > 0

    def test_missing_result_time_fails(self, valid_turtle_string):
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), SOSA.resultTime, None))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is False

    def test_confidence_out_of_range_fails(self, valid_turtle_string):
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), EX.confidenceScore, None))
        g.add((URIRef(_OBS_URI), EX.confidenceScore, Literal(1.5, datatype=XSD.float)))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is False

    def test_invalid_source_type_value_fails(self, valid_turtle_string):
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), EX.sourceType, None))
        g.add((URIRef(_OBS_URI), EX.sourceType, Literal("NOT_VALID", datatype=XSD.string)))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is False


# ---------------------------------------------------------------------------
# AI inference shape — behavioral URI pattern constraint
# ---------------------------------------------------------------------------

class TestAIInferenceShapeBehaviorURI:
    def test_plain_string_behavior_label_fails(self, valid_turtle_string):
        """The classic mapping-engine-failure case: a literal string instead
        of a resolved OBO Foundry IRI in sosa:observedProperty."""
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), SOSA.observedProperty, None))
        g.add((
            URIRef(_OBS_URI), SOSA.observedProperty,
            Literal("rooting_behavior", datatype=XSD.string),
        ))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is False

    def test_non_obo_uri_behavior_fails(self, valid_turtle_string):
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), SOSA.observedProperty, None))
        g.add((
            URIRef(_OBS_URI), SOSA.observedProperty,
            URIRef("http://example.org/not-an-obo-uri"),
        ))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is False

    def test_unclassified_fallback_uri_passes(self, valid_turtle_string):
        """MCAB:0000000 (unclassified behavior) is a VALID OBO Foundry URI
        and must pass — it represents an honest 'no match found' marker,
        not a pipeline error."""
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), SOSA.observedProperty, None))
        g.add((
            URIRef(_OBS_URI), SOSA.observedProperty,
            URIRef("http://purl.obolibrary.org/obo/MCAB_0000000"),
        ))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is True


# ---------------------------------------------------------------------------
# BORIS shape — evidence code, confidence, active-learning constraints
# ---------------------------------------------------------------------------

class TestBORISShape:
    def _build_boris_graph(self, valid_turtle_string: str) -> Graph:
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        g.remove((URIRef(_OBS_URI), EX.sourceType, None))
        g.add((URIRef(_OBS_URI), EX.sourceType, Literal("BORIS_HUMAN_CURATION", datatype=XSD.string)))
        g.remove((URIRef(_OBS_URI), EX.confidenceScore, None))
        g.add((URIRef(_OBS_URI), EX.confidenceScore, Literal(1.0, datatype=XSD.float)))
        g.remove((URIRef(_OBS_URI), ECO.hasEvidenceCode, None))
        return g

    def test_boris_with_correct_evidence_code_passes_final_validation(self, valid_turtle_string):
        g = self._build_boris_graph(valid_turtle_string)
        g.add((
            URIRef(_OBS_URI), ECO.hasEvidenceCode,
            URIRef("http://purl.obolibrary.org/obo/ECO_0000218"),
        ))
        turtle_str = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate_final(turtle_str, source_type="BORIS_HUMAN_CURATION")
        assert result.conforms is True

    def test_boris_with_wrong_evidence_code_fails(self, valid_turtle_string):
        g = self._build_boris_graph(valid_turtle_string)
        g.add((
            URIRef(_OBS_URI), ECO.hasEvidenceCode,
            URIRef("http://purl.obolibrary.org/obo/ECO_0008025"),  # wrong: CV code on a BORIS record
        ))
        turtle_str = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate_final(turtle_str, source_type="BORIS_HUMAN_CURATION")
        assert result.conforms is False

    def test_boris_with_active_learning_flag_fails(self, valid_turtle_string):
        """BORIS records must never carry the active-learning review flag —
        that concept only applies to AI model output."""
        g = self._build_boris_graph(valid_turtle_string)
        g.add((
            URIRef(_OBS_URI), ECO.hasEvidenceCode,
            URIRef("http://purl.obolibrary.org/obo/ECO_0000218"),
        ))
        g.add((URIRef(_OBS_URI), EX.requiresActiveLearningReview, Literal(True)))
        turtle_str = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate_final(turtle_str, source_type="BORIS_HUMAN_CURATION")
        assert result.conforms is False


# ---------------------------------------------------------------------------
# Malformed Turtle / engine errors
# ---------------------------------------------------------------------------

class TestValidatorErrorHandling:
    def test_malformed_turtle_returns_error_status(self):
        validator = SHACLValidator()
        result = validator.validate(
            "this is not valid turtle syntax {{{", source_type="AI_INFERENCE"
        )
        assert result.status == ValidationStatus.ERROR
        assert result.conforms is False
        assert result.passed is False


# ---------------------------------------------------------------------------
# ValidationResult helper methods
# ---------------------------------------------------------------------------

class TestValidationResultHelpers:
    def test_summary_includes_pass_or_fail(self, valid_turtle_string):
        validator = SHACLValidator()
        result = validator.validate(valid_turtle_string, source_type="AI_INFERENCE")
        summary = result.summary()
        assert "PASS" in summary or "FAIL" in summary


# ---------------------------------------------------------------------------
# SHACLValidationError exception
# ---------------------------------------------------------------------------

class TestSHACLValidationError:
    def test_exception_carries_result(self, valid_turtle_string):
        g = Graph()
        bind_all(g)
        g.parse(data=valid_turtle_string, format="turtle")
        from semantic.namespaces import DWC
        g.remove((URIRef(_OBS_URI), DWC.scientificName, None))
        corrupted = g.serialize(format="turtle")

        validator = SHACLValidator()
        result = validator.validate(corrupted, source_type="AI_INFERENCE")
        assert result.conforms is False

        exc = SHACLValidationError(result)
        assert exc.result is result
        assert "SHACL validation failed" in str(exc)
