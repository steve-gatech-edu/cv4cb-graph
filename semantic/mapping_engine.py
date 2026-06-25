"""
Epigraph — semantic/mapping_engine.py

Translates free-text behavioral labels, biome descriptions, and anatomical
keypoint names into fully qualified OBO Foundry URIs using fuzzy string
matching. Also evaluates DeepLabCut keypoint confidence arrays for active
learning flagging.

Design:
    The mapping engine is instantiated once per Celery worker process and
    caches all three vocabulary dictionaries in memory after the first load.
    This avoids repeated disk reads during high-frequency ingestion. The
    cache is per-process (not shared across workers) — if the JSON files
    change, workers must be restarted to pick up the updated vocabulary.

    Fuzzy matching uses RapidFuzz ``process.extractOne`` with the ``WRatio``
    scorer. WRatio applies a combination of simple ratio, partial ratio,
    token-sort ratio, and token-set ratio and selects the highest score,
    making it robust to word-order variation, partial matches, and minor
    misspellings without being so permissive that unrelated terms match.

    The match threshold is 80 (configurable via BEHAVIOR_MATCH_THRESHOLD,
    BIOME_MATCH_THRESHOLD, ANATOMY_MATCH_THRESHOLD env vars). Matches below
    threshold fall back to the declared fallback URI for that vocabulary
    rather than being dropped or raising an exception — the observation is
    stored with an unclassified marker rather than lost.

    Comment keys (prefixed with ``_``) in the JSON maps are skipped so that
    human-readable annotations in the vocabulary files do not pollute the
    matching candidates.

Active learning evaluation:
    Evaluates the ``keypoints`` array from an ``AI_INFERENCE`` payload.
    If any keypoint's ``likelihood`` value falls below the configured
    threshold (default 0.85, set via KEYPOINT_CONFIDENCE_THRESHOLD env var),
    the observation is flagged for human review. The flag propagates to the
    RDF builder, which assigns ECO:0000204 (ML curation threshold warning)
    instead of ECO:0008025 (computer vision evidence).

Thread safety:
    The MappingEngine instance is safe to share across threads within a
    single process. The vocabulary caches are populated once at first use
    and never mutated thereafter. The RapidFuzz calls are stateless.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

try:
    from rapidfuzz import fuzz, process as rf_process
    _RAPIDFUZZ_AVAILABLE = True
except ImportError:
    _RAPIDFUZZ_AVAILABLE = False

from semantic.namespaces import FALLBACKS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MAPPINGS_DIR = _REPO_ROOT / "ontology" / "mappings"

# ---------------------------------------------------------------------------
# Thresholds — configurable via environment variables
# ---------------------------------------------------------------------------

BEHAVIOR_MATCH_THRESHOLD: int = int(
    os.environ.get("BEHAVIOR_MATCH_THRESHOLD", "80")
)
BIOME_MATCH_THRESHOLD: int = int(
    os.environ.get("BIOME_MATCH_THRESHOLD", "80")
)
ANATOMY_MATCH_THRESHOLD: int = int(
    os.environ.get("ANATOMY_MATCH_THRESHOLD", "75")
    # Anatomy threshold is slightly lower — keypoint naming conventions vary
    # significantly across DLC model configurations (e.g., "forepaw" vs
    # "front_paw" vs "left_wrist") and we prefer a lenient match over losing
    # anatomical context entirely.
)
KEYPOINT_CONFIDENCE_THRESHOLD: float = float(
    os.environ.get("KEYPOINT_CONFIDENCE_THRESHOLD", "0.85")
)

# Keys in JSON maps that are metadata / comments — skipped during matching.
_SKIP_KEY_PREFIX = "_"


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ResolvedTerm:
    """
    Result of a single vocabulary lookup.

    Attributes:
        uri:          Fully qualified OBO Foundry URI string.
        matched_key:  The key in the vocabulary dictionary that produced the
                      match. None if the fallback URI was used.
        score:        RapidFuzz WRatio score (0–100). None if fallback used.
        is_fallback:  True if no match met the threshold and the declared
                      fallback URI was used.
        input_string: The original input string before normalisation.
    """

    uri: str
    matched_key: str | None = None
    score: float | None = None
    is_fallback: bool = False
    input_string: str = ""

    def __repr__(self) -> str:
        if self.is_fallback:
            return f"ResolvedTerm(FALLBACK uri={self.uri!r})"
        return (
            f"ResolvedTerm(uri={self.uri!r} "
            f"key={self.matched_key!r} score={self.score:.1f})"
        )


@dataclass
class ActiveLearningResult:
    """
    Result of keypoint confidence evaluation.

    Attributes:
        flagged:              True if any keypoint likelihood fell below
                              the configured threshold.
        low_confidence_names: Names of keypoints that triggered the flag.
        min_likelihood:       The lowest likelihood score found across all
                              keypoints. None if no keypoints were provided.
        threshold:            The threshold value used for evaluation.
    """

    flagged: bool
    low_confidence_names: list[str] = field(default_factory=list)
    min_likelihood: float | None = None
    threshold: float = KEYPOINT_CONFIDENCE_THRESHOLD


@dataclass
class EnrichmentResult:
    """
    Aggregate result of the full mapping enrichment step for one observation.

    Consumed by the RDF builder to assemble the complete graph.

    Attributes:
        behavior:        Resolved behavior term (or fallback).
        biome:           Resolved biome term (or fallback). May be None if
                         no biome_type field was in the payload.
        keypoints:       List of (keypoint_name, ResolvedTerm) pairs for
                         anatomy resolution. Empty if no keypoints in payload.
        active_learning: Active learning evaluation result.
    """

    behavior: ResolvedTerm | None
    biome: ResolvedTerm | None
    keypoints: list[tuple[str, ResolvedTerm]] = field(default_factory=list)
    active_learning: ActiveLearningResult = field(
        default_factory=lambda: ActiveLearningResult(flagged=False)
    )


# ---------------------------------------------------------------------------
# Vocabulary loading
# ---------------------------------------------------------------------------


def _load_vocabulary(path: Path) -> dict[str, str]:
    """
    Loads a JSON mapping file and returns a dict of {label: uri} entries,
    stripping comment/metadata keys (those prefixed with ``_``).

    Raises:
        FileNotFoundError: If the mapping file does not exist at ``path``.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Ontology mapping file not found: {path}\n"
            f"Run 'python scripts/seed_ontology_maps.py' to validate the "
            f"ontology/mappings/ directory."
        )
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return {
        k: v
        for k, v in raw.items()
        if not k.startswith(_SKIP_KEY_PREFIX) and isinstance(v, str)
    }


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------


class MappingEngine:
    """
    Fuzzy vocabulary resolver and active learning evaluator.

    Instantiate once per Celery worker process. The vocabulary dictionaries
    are loaded lazily on first use via ``cached_property`` and held in
    memory for the lifetime of the process.

    Args:
        mappings_dir:  Path to the directory containing the three JSON
                       vocabulary files. Defaults to ontology/mappings/
                       relative to the repository root.
        behavior_threshold: WRatio threshold for behavior matching (0–100).
        biome_threshold:    WRatio threshold for biome matching (0–100).
        anatomy_threshold:  WRatio threshold for anatomy matching (0–100).
        kp_threshold:       Keypoint likelihood threshold for active learning.

    Example::

        engine = MappingEngine()

        result = engine.enrich({
            "behavior_label": "head raised alert",
            "biome_type": "temperate forest",
            "keypoints": [
                {"name": "snout", "coords": [312.4, 508.1], "likelihood": 0.97},
                {"name": "left_ear", "coords": [285.0, 390.5], "likelihood": 0.78},
            ],
            "source_type": "AI_INFERENCE",
        })

        print(result.behavior.uri)
        # http://purl.obolibrary.org/obo/MCAB_0000104

        print(result.active_learning.flagged)
        # True  (left_ear likelihood 0.78 < threshold 0.85)
    """

    def __init__(
        self,
        mappings_dir: Path | None = None,
        behavior_threshold: int = BEHAVIOR_MATCH_THRESHOLD,
        biome_threshold: int = BIOME_MATCH_THRESHOLD,
        anatomy_threshold: int = ANATOMY_MATCH_THRESHOLD,
        kp_threshold: float = KEYPOINT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self._mappings_dir = mappings_dir or _MAPPINGS_DIR
        self._behavior_threshold = behavior_threshold
        self._biome_threshold = biome_threshold
        self._anatomy_threshold = anatomy_threshold
        self._kp_threshold = kp_threshold

        if not _RAPIDFUZZ_AVAILABLE:
            logger.error(
                "rapidfuzz is not installed. Fuzzy behavior matching will be "
                "disabled and all labels will resolve to fallback URIs. "
                "Install with: pip install rapidfuzz"
            )

    # ------------------------------------------------------------------
    # Lazy vocabulary caches
    # ------------------------------------------------------------------

    @cached_property
    def _behavior_vocab(self) -> dict[str, str]:
        vocab = _load_vocabulary(self._mappings_dir / "behavior_map.json")
        logger.info(
            "Behavior vocabulary loaded: %d entries from %s",
            len(vocab),
            self._mappings_dir / "behavior_map.json",
        )
        return vocab

    @cached_property
    def _biome_vocab(self) -> dict[str, str]:
        vocab = _load_vocabulary(self._mappings_dir / "biome_map.json")
        logger.info(
            "Biome vocabulary loaded: %d entries from %s",
            len(vocab),
            self._mappings_dir / "biome_map.json",
        )
        return vocab

    @cached_property
    def _anatomy_vocab(self) -> dict[str, str]:
        vocab = _load_vocabulary(self._mappings_dir / "anatomy_map.json")
        logger.info(
            "Anatomy vocabulary loaded: %d entries from %s",
            len(vocab),
            self._mappings_dir / "anatomy_map.json",
        )
        return vocab

    # ------------------------------------------------------------------
    # Internal fuzzy lookup
    # ------------------------------------------------------------------

    def _fuzzy_lookup(
        self,
        label: str,
        vocab: dict[str, str],
        threshold: int,
        fallback_uri: str,
        vocab_name: str,
    ) -> ResolvedTerm:
        """
        Performs a single fuzzy lookup against a vocabulary dictionary.

        Normalises the input string (strip, lowercase) before matching so
        that minor formatting differences do not prevent valid matches.

        Args:
            label:        Raw input string to match.
            vocab:        Mapping of {label_string: uri}.
            threshold:    Minimum WRatio score required for a match (0–100).
            fallback_uri: URI to use if no match meets the threshold.
            vocab_name:   Descriptive name used in log messages.

        Returns:
            ResolvedTerm with the best matching URI, or the fallback.
        """
        if not label or not label.strip():
            logger.debug("Empty label passed to %s vocabulary lookup.", vocab_name)
            return ResolvedTerm(
                uri=fallback_uri,
                is_fallback=True,
                input_string=label,
            )

        normalised = label.strip().lower()

        # Exact match shortcut — avoids fuzzy scoring overhead for
        # common canonical labels that appear verbatim in the vocabulary.
        if normalised in vocab:
            uri = vocab[normalised]
            logger.debug(
                "%s: exact match '%s' → %s", vocab_name, normalised, uri
            )
            return ResolvedTerm(
                uri=uri,
                matched_key=normalised,
                score=100.0,
                is_fallback=False,
                input_string=label,
            )

        if not _RAPIDFUZZ_AVAILABLE:
            logger.warning(
                "%s: rapidfuzz unavailable, using fallback for '%s'.",
                vocab_name,
                label,
            )
            return ResolvedTerm(
                uri=fallback_uri,
                is_fallback=True,
                input_string=label,
            )

        # Fuzzy match against all vocabulary keys.
        candidates = list(vocab.keys())
        match = rf_process.extractOne(
            normalised,
            candidates,
            scorer=fuzz.WRatio,
            score_cutoff=threshold,
        )

        if match is None:
            logger.debug(
                "%s: no match ≥ %d for '%s'. Using fallback: %s",
                vocab_name,
                threshold,
                label,
                fallback_uri,
            )
            return ResolvedTerm(
                uri=fallback_uri,
                is_fallback=True,
                input_string=label,
            )

        matched_key, score, _ = match
        uri = vocab[matched_key]

        logger.debug(
            "%s: '%s' → '%s' (score %.1f) → %s",
            vocab_name,
            label,
            matched_key,
            score,
            uri,
        )

        return ResolvedTerm(
            uri=uri,
            matched_key=matched_key,
            score=float(score),
            is_fallback=False,
            input_string=label,
        )

    # ------------------------------------------------------------------
    # Public resolution methods
    # ------------------------------------------------------------------

    def resolve_behavior(self, label: str | None) -> ResolvedTerm | None:
        """
        Resolves a behavioral label string to a MoonCAB or NBO URI.

        Args:
            label: Free-text behavioral label from the observation payload
                   (e.g., ``"head raised alert"``, ``"rooting"``). May be
                   None if the observation carries no behavioral classification.

        Returns:
            ResolvedTerm with the matched URI, or None if label is None.
            When no vocabulary match meets the threshold, returns a
            ResolvedTerm pointing to MCAB:0000000 (unclassified behavior).
        """
        if label is None:
            return None
        return self._fuzzy_lookup(
            label=label,
            vocab=self._behavior_vocab,
            threshold=self._behavior_threshold,
            fallback_uri=str(FALLBACKS.BEHAVIOR),
            vocab_name="behavior",
        )

    def resolve_biome(self, biome: str | None) -> ResolvedTerm | None:
        """
        Resolves a biome/habitat string to an ENVO URI.

        Args:
            biome: Habitat or biome description from the payload or from
                   coordinate-based environmental lookup (e.g.,
                   ``"temperate forest"``, ``"savannah"``). May be None.

        Returns:
            ResolvedTerm with the matched ENVO URI, or None if biome is None.
            Fallback is ENVO:00000428 (general habitat).
        """
        if biome is None:
            return None
        return self._fuzzy_lookup(
            label=biome,
            vocab=self._biome_vocab,
            threshold=self._biome_threshold,
            fallback_uri=str(FALLBACKS.BIOME),
            vocab_name="biome",
        )

    def resolve_anatomy(self, keypoint_name: str) -> ResolvedTerm:
        """
        Resolves a DeepLabCut keypoint landmark name to a UBERON URI.

        Args:
            keypoint_name: Landmark label as produced by the pose model
                           (e.g., ``"snout"``, ``"left_ear"``, ``"tail_base"``).

        Returns:
            ResolvedTerm with the matched UBERON URI. Fallback is
            UBERON:0001062 (general anatomical entity).
        """
        return self._fuzzy_lookup(
            label=keypoint_name,
            vocab=self._anatomy_vocab,
            threshold=self._anatomy_threshold,
            fallback_uri=str(FALLBACKS.ANATOMY),
            vocab_name="anatomy",
        )

    # ------------------------------------------------------------------
    # Active learning evaluation
    # ------------------------------------------------------------------

    def evaluate_active_learning(
        self,
        keypoints: list[dict[str, Any]] | None,
        source_type: str,
    ) -> ActiveLearningResult:
        """
        Evaluates keypoint likelihood scores for active learning flagging.

        Only evaluates ``AI_INFERENCE`` observations with keypoint data.
        ``BORIS_HUMAN_CURATION`` records and observations without keypoints
        always return ``flagged=False``.

        Args:
            keypoints:   List of keypoint dicts from the observation payload.
                         Each dict must have ``name`` (str) and
                         ``likelihood`` (float) keys.
            source_type: Value of the ``source_type`` field from the payload.
                         ``"AI_INFERENCE"`` or ``"BORIS_HUMAN_CURATION"``.

        Returns:
            ActiveLearningResult with flag state and details.
        """
        if source_type != "AI_INFERENCE" or not keypoints:
            return ActiveLearningResult(
                flagged=False,
                threshold=self._kp_threshold,
            )

        low_confidence: list[str] = []
        likelihoods: list[float] = []

        for kp in keypoints:
            name = kp.get("name", "unknown")
            likelihood = kp.get("likelihood")

            if likelihood is None:
                logger.warning(
                    "Keypoint '%s' has no likelihood value — treating as low confidence.",
                    name,
                )
                low_confidence.append(name)
                likelihoods.append(0.0)
                continue

            try:
                likelihood_float = float(likelihood)
            except (TypeError, ValueError):
                logger.warning(
                    "Keypoint '%s' has non-numeric likelihood '%s' — "
                    "treating as low confidence.",
                    name,
                    likelihood,
                )
                low_confidence.append(name)
                likelihoods.append(0.0)
                continue

            likelihoods.append(likelihood_float)

            if likelihood_float < self._kp_threshold:
                low_confidence.append(name)
                logger.debug(
                    "Active learning flag triggered: keypoint '%s' likelihood "
                    "%.3f < threshold %.2f",
                    name,
                    likelihood_float,
                    self._kp_threshold,
                )

        flagged = len(low_confidence) > 0
        min_likelihood = min(likelihoods) if likelihoods else None

        if flagged:
            logger.info(
                "Active learning flagged: %d/%d keypoints below threshold "
                "(%.2f). Low-confidence: %s",
                len(low_confidence),
                len(keypoints),
                self._kp_threshold,
                low_confidence,
            )

        return ActiveLearningResult(
            flagged=flagged,
            low_confidence_names=low_confidence,
            min_likelihood=min_likelihood,
            threshold=self._kp_threshold,
        )

    # ------------------------------------------------------------------
    # Combined enrichment entry point
    # ------------------------------------------------------------------

    def enrich(self, payload: dict[str, Any]) -> EnrichmentResult:
        """
        Runs the full mapping enrichment step for a single observation payload.

        This is the primary entry point called by the Celery worker task.
        It resolves all vocabulary fields and evaluates active learning in
        a single call, returning a consolidated ``EnrichmentResult`` that
        the RDF builder consumes directly.

        Args:
            payload: Validated observation dict from the Celery task queue.
                     Expected keys: ``behavior_label`` (optional),
                     ``biome_type`` (optional), ``keypoints`` (optional),
                     ``source_type`` (required).

        Returns:
            EnrichmentResult with all resolved terms and active learning flag.
        """
        behavior_label = payload.get("behavior_label")
        biome_type = payload.get("biome_type")
        keypoints = payload.get("keypoints")
        source_type = payload.get("source_type", "AI_INFERENCE")

        # Step 1: Resolve behavioral label.
        behavior = self.resolve_behavior(behavior_label)

        # Step 2: Resolve biome.
        biome = self.resolve_biome(biome_type)

        # Step 3: Resolve all keypoint anatomy labels.
        resolved_keypoints: list[tuple[str, ResolvedTerm]] = []
        if keypoints:
            for kp in keypoints:
                name = kp.get("name", "")
                anatomy_term = self.resolve_anatomy(name)
                resolved_keypoints.append((name, anatomy_term))

        # Step 4: Evaluate active learning.
        active_learning = self.evaluate_active_learning(keypoints, source_type)

        return EnrichmentResult(
            behavior=behavior,
            biome=biome,
            keypoints=resolved_keypoints,
            active_learning=active_learning,
        )
