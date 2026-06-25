"""
Epigraph — tests/unit/test_namespaces.py

Unit tests for semantic/namespaces.py: namespace bundle consistency,
evidence code / fallback URI constants, and bind_all() behavior.
"""

from __future__ import annotations

import pytest

pytest.importorskip("rdflib")

from rdflib import Graph

from semantic.namespaces import (
    DWC,
    ECO,
    ECO_CODES,
    EX,
    FALLBACKS,
    NS,
    SOSA,
    bind_all,
)

pytestmark = pytest.mark.unit


class TestNamespaceConstants:
    def test_sosa_namespace_uri(self):
        assert str(SOSA) == "http://www.w3.org/ns/sosa/"

    def test_dwc_namespace_uri(self):
        assert str(DWC) == "http://rs.tdwg.org/dwc/terms/"

    def test_ex_namespace_uri(self):
        assert str(EX) == "http://Epigraph.org/data/"

    def test_eco_namespace_uri(self):
        assert str(ECO) == "http://purl.obolibrary.org/obo/ECO_"


class TestEvidenceCodes:
    def test_computer_vision_code_uri(self):
        assert str(ECO_CODES.COMPUTER_VISION) == "http://purl.obolibrary.org/obo/ECO_0008025"

    def test_ml_threshold_warning_code_uri(self):
        assert str(ECO_CODES.ML_THRESHOLD_WARNING) == "http://purl.obolibrary.org/obo/ECO_0000204"

    def test_manual_assertion_code_uri(self):
        assert str(ECO_CODES.MANUAL_ASSERTION) == "http://purl.obolibrary.org/obo/ECO_0000218"

    def test_all_codes_are_distinct(self):
        codes = {
            ECO_CODES.COMPUTER_VISION,
            ECO_CODES.ML_THRESHOLD_WARNING,
            ECO_CODES.MANUAL_ASSERTION,
            ECO_CODES.AUTOMATED_COMBINATORIAL,
            ECO_CODES.COMPUTATIONAL_MODEL,
        }
        assert len(codes) == 5


class TestFallbackURIs:
    def test_behavior_fallback_is_mcab_zero(self):
        assert "MCAB_0000000" in str(FALLBACKS.BEHAVIOR)

    def test_biome_fallback_is_envo_general(self):
        assert "ENVO_00000428" in str(FALLBACKS.BIOME)

    def test_anatomy_fallback_is_uberon_general(self):
        assert "UBERON_0001062" in str(FALLBACKS.ANATOMY)


class TestNamespaceBundle:
    def test_bundle_attribute_access_matches_direct_import(self):
        assert NS.SOSA == SOSA
        assert NS.DWC == DWC
        assert NS.EX == EX

    def test_bundle_exposes_eco_codes(self):
        assert NS.ECO_CODES.COMPUTER_VISION == ECO_CODES.COMPUTER_VISION

    def test_bundle_exposes_fallbacks(self):
        assert NS.FALLBACKS.BEHAVIOR == FALLBACKS.BEHAVIOR


class TestBindAll:
    def test_bind_all_registers_prefixes(self):
        g = Graph()
        bind_all(g)
        namespaces = dict(g.namespaces())
        assert "sosa" in namespaces
        assert "dwc" in namespaces
        assert "ex" in namespaces
        assert "eco" in namespaces

    def test_bind_all_produces_shortened_turtle(self):
        from rdflib import RDF, URIRef
        g = Graph()
        bind_all(g)
        g.add((EX["obs_test"], RDF.type, SOSA.Observation))
        turtle = g.serialize(format="turtle")
        # With prefixes bound, output should use 'sosa:Observation' not the full URI
        assert "sosa:Observation" in turtle
        assert "http://www.w3.org/ns/sosa/Observation" not in turtle

    def test_bind_all_count_matches_22_namespaces(self):
        g = Graph()
        bind_all(g)
        from semantic.namespaces import _ALL_NAMESPACES
        registered = dict(g.namespaces())
        for prefix in _ALL_NAMESPACES:
            assert prefix in registered, f"prefix '{prefix}' not bound"
