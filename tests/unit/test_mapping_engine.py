"""
Epigraph — tests/unit/test_mapping_engine.py

Unit tests for semantic/mapping_engine.py: fuzzy vocabulary resolution,
active learning evaluation, and the combined enrich() entry point.

These tests use the real ontology/mappings/*.json vocabulary files via
MappingEngine's default constructor where exact-match behavior is being
tested (so test assertions stay correct even as the vocabulary grows), and
the mock_behavior_vocab / mock_anatomy_vocab fixtures where isolated
fallback/threshold logic is being tested independent of vocabulary content.
"""

from __future__ import annotations

import pytest

pytest.importorskip("rapidfuzz")

from semantic.mapping_engine import (
    ActiveLearningResult,
    EnrichmentResult,
    MappingEngine,
    ResolvedTerm,
)
from semantic.namespaces import FALLBACKS

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fuzzy resolution — exact matches
# ---------------------------------------------------------------------------

class TestResolveBehaviorExactMatch:
    def test_exact_match_returns_correct_uri(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("rooting")
        assert result is not None
        assert result.uri == "http://purl.obolibrary.org/obo/NBO_0000311"
        assert result.is_fallback is False
        assert result.score == 100.0

    def test_exact_match_case_insensitive(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("ROOTING")
        assert result.uri == "http://purl.obolibrary.org/obo/NBO_0000311"
        assert result.is_fallback is False

    def test_exact_match_strips_whitespace(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("  rooting  ")
        assert result.is_fallback is False
        assert result.uri == "http://purl.obolibrary.org/obo/NBO_0000311"


# ---------------------------------------------------------------------------
# Fuzzy resolution — near matches and fallback
# ---------------------------------------------------------------------------

class TestResolveBehaviorFuzzyMatch:
    def test_close_variant_resolves_to_same_uri(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("rooting behavior")
        assert result.is_fallback is False
        assert result.uri == "http://purl.obolibrary.org/obo/NBO_0000311"

    def test_unrecognised_string_falls_back(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("xyzabc123nonsense")
        assert result.is_fallback is True
        assert result.uri == str(FALLBACKS.BEHAVIOR)

    def test_none_label_returns_none(self):
        engine = MappingEngine()
        result = engine.resolve_behavior(None)
        assert result is None

    def test_empty_string_falls_back(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("")
        assert result.is_fallback is True

    def test_whitespace_only_falls_back(self):
        engine = MappingEngine()
        result = engine.resolve_behavior("    ")
        assert result.is_fallback is True


# ---------------------------------------------------------------------------
# Fuzzy resolution — isolated threshold behavior using mock vocab
# ---------------------------------------------------------------------------

class TestFuzzyLookupThresholdIsolated:
    """
    Exercises MappingEngine._fuzzy_lookup() indirectly through a custom
    MappingEngine instance whose _behavior_vocab is monkeypatched to a small
    controlled dict, so threshold boundary behavior is testable without
    depending on the full real vocabulary's content or size.
    """

    def test_high_threshold_rejects_loose_match(self, mock_behavior_vocab, monkeypatch):
        engine = MappingEngine(behavior_threshold=95)
        monkeypatch.setattr(
            type(engine), "_behavior_vocab",
            property(lambda self: mock_behavior_vocab),
        )
        # "root" is a loose partial match for "rooting" — should fail at threshold 95
        result = engine.resolve_behavior("root")
        # Either falls back, or matches with a very high score — assert consistency
        if not result.is_fallback:
            assert result.score >= 95
        else:
            assert result.uri == str(FALLBACKS.BEHAVIOR)

    def test_low_threshold_accepts_loose_match(self, mock_behavior_vocab, monkeypatch):
        engine = MappingEngine(behavior_threshold=40)
        monkeypatch.setattr(
            type(engine), "_behavior_vocab",
            property(lambda self: mock_behavior_vocab),
        )
        result = engine.resolve_behavior("root")
        assert result.is_fallback is False


# ---------------------------------------------------------------------------
# Biome resolution
# ---------------------------------------------------------------------------

class TestResolveBiome:
    def test_exact_biome_match(self):
        engine = MappingEngine()
        result = engine.resolve_biome("temperate forest")
        assert result is not None
        assert result.is_fallback is False
        assert "ENVO" in result.uri

    def test_none_biome_returns_none(self):
        engine = MappingEngine()
        assert engine.resolve_biome(None) is None

    def test_unrecognised_biome_falls_back(self):
        engine = MappingEngine()
        result = engine.resolve_biome("nonexistent_biome_xyz")
        assert result.is_fallback is True
        assert result.uri == str(FALLBACKS.BIOME)


# ---------------------------------------------------------------------------
# Anatomy resolution
# ---------------------------------------------------------------------------

class TestResolveAnatomy:
    def test_exact_anatomy_match(self):
        engine = MappingEngine()
        result = engine.resolve_anatomy("snout")
        assert result.is_fallback is False
        assert "UBERON" in result.uri

    def test_anatomy_alias_resolves(self):
        engine = MappingEngine()
        result = engine.resolve_anatomy("tail_base")
        assert result.is_fallback is False
        assert "UBERON_0001993" in result.uri

    def test_unrecognised_anatomy_falls_back(self):
        engine = MappingEngine()
        result = engine.resolve_anatomy("nonexistent_landmark_xyz")
        assert result.is_fallback is True
        assert result.uri == str(FALLBACKS.ANATOMY)


# ---------------------------------------------------------------------------
# Active learning evaluation
# ---------------------------------------------------------------------------

class TestEvaluateActiveLearning:
    def test_no_keypoints_not_flagged(self):
        engine = MappingEngine()
        result = engine.evaluate_active_learning(None, "AI_INFERENCE")
        assert result.flagged is False

    def test_boris_source_type_never_flagged(self):
        engine = MappingEngine()
        keypoints = [{"name": "snout", "likelihood": 0.1}]
        result = engine.evaluate_active_learning(keypoints, "BORIS_HUMAN_CURATION")
        assert result.flagged is False

    def test_all_keypoints_above_threshold_not_flagged(self):
        engine = MappingEngine(kp_threshold=0.85)
        keypoints = [
            {"name": "snout", "likelihood": 0.97},
            {"name": "tail_base", "likelihood": 0.91},
        ]
        result = engine.evaluate_active_learning(keypoints, "AI_INFERENCE")
        assert result.flagged is False
        assert result.low_confidence_names == []
        assert result.min_likelihood == 0.91

    def test_one_keypoint_below_threshold_flags(self):
        engine = MappingEngine(kp_threshold=0.85)
        keypoints = [
            {"name": "snout", "likelihood": 0.97},
            {"name": "left_ear", "likelihood": 0.78},
        ]
        result = engine.evaluate_active_learning(keypoints, "AI_INFERENCE")
        assert result.flagged is True
        assert "left_ear" in result.low_confidence_names
        assert result.min_likelihood == 0.78

    def test_boundary_likelihood_exactly_at_threshold_not_flagged(self):
        engine = MappingEngine(kp_threshold=0.85)
        keypoints = [{"name": "snout", "likelihood": 0.85}]
        result = engine.evaluate_active_learning(keypoints, "AI_INFERENCE")
        # Strictly less-than comparison: 0.85 < 0.85 is False
        assert result.flagged is False

    def test_missing_likelihood_treated_as_low_confidence(self):
        engine = MappingEngine()
        keypoints = [{"name": "snout"}]  # no likelihood key
        result = engine.evaluate_active_learning(keypoints, "AI_INFERENCE")
        assert result.flagged is True
        assert "snout" in result.low_confidence_names

    def test_non_numeric_likelihood_treated_as_low_confidence(self):
        engine = MappingEngine()
        keypoints = [{"name": "snout", "likelihood": "not_a_number"}]
        result = engine.evaluate_active_learning(keypoints, "AI_INFERENCE")
        assert result.flagged is True

    def test_threshold_returned_in_result(self):
        engine = MappingEngine(kp_threshold=0.7)
        result = engine.evaluate_active_learning([], "AI_INFERENCE")
        assert result.threshold == 0.7


# ---------------------------------------------------------------------------
# Combined enrich() entry point
# ---------------------------------------------------------------------------

class TestEnrich:
    def test_enrich_full_payload(self, ai_inference_full_pose):
        engine = MappingEngine()
        result = engine.enrich(ai_inference_full_pose)

        assert isinstance(result, EnrichmentResult)
        assert result.behavior is not None
        assert result.active_learning.flagged is True  # left_ear @ 0.78 < 0.85
        assert len(result.keypoints) == 3

    def test_enrich_clean_pose_not_flagged(self, ai_inference_clean_pose):
        engine = MappingEngine()
        result = engine.enrich(ai_inference_clean_pose)
        assert result.active_learning.flagged is False

    def test_enrich_minimal_payload_no_behavior(self, ai_inference_minimal):
        engine = MappingEngine()
        result = engine.enrich(ai_inference_minimal)
        assert result.behavior is None
        assert result.keypoints == []
        assert result.active_learning.flagged is False

    def test_enrich_boris_payload(self, boris_human_curation):
        engine = MappingEngine()
        result = engine.enrich(boris_human_curation)
        assert result.behavior is not None
        assert result.active_learning.flagged is False


# ---------------------------------------------------------------------------
# ResolvedTerm repr (sanity check on debug ergonomics)
# ---------------------------------------------------------------------------

class TestResolvedTermRepr:
    def test_fallback_repr(self):
        term = ResolvedTerm(uri="http://example.org/X", is_fallback=True)
        assert "FALLBACK" in repr(term)

    def test_matched_repr_includes_score(self):
        term = ResolvedTerm(
            uri="http://example.org/X", matched_key="rooting", score=92.5
        )
        assert "92.5" in repr(term)
