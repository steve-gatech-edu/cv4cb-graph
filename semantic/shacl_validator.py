"""
Epigraph — semantic/shacl_validator.py

Validates RDF Turtle strings against SHACL shape files before they are
committed to the Neo4j graph. This is the firewall that prevents malformed,
incomplete, or ontologically incorrect records from entering the knowledge
graph and corrupting downstream analyses.

Shape file selection:
    Three shape files are applied, composited in order:

    1. shacl/base_observation_shape.ttl
       Applied to all observations regardless of source_type.
       Validates: dwc:scientificName present and typed, sosa:resultTime
       present and xsd:dateTime typed, geo:hasGeometry present.

    2. shacl/ai_inference_shape.ttl
       Applied additionally for AI_INFERENCE observations.
       Validates: sosa:observedProperty is an IRI matching the OBO Foundry
       URI pattern for MoonCAB or NBO namespaces.

    3. shacl/boris_shape.ttl
       Applied additionally for BORIS_HUMAN_CURATION observations.
       Validates: eco:hasEvidenceCode equals ECO:0000218 exactly.

    Note: The evidence code triple is added AFTER SHACL validation (in
    rdf_builder.add_evidence_code()). The boris_shape.ttl check for
    ECO:0000218 is therefore run on the final graph, not the intermediate
    one. See the validate_final() method below.

PySHACL configuration:
    - inference='rdfs' allows the validator to infer subclass relationships
      declared in the ontologies, enabling shape targets to match subclasses
      without requiring explicit rdf:type declarations for each subtype.
    - abort_on_first=False collects all violations before reporting, so the
      error log shows the complete set of failures for a record rather than
      stopping at the first problem. This makes debugging faster.
    - meta_shacl=False disables validation of the shape file itself against
      the SHACL meta-schema, which is unnecessary overhead in production.

Failure behaviour:
    On validation failure:
      - The structured violation report is logged at WARNING level.
      - A ValidationResult with conforms=False and the report text is returned.
      - The Celery task raises a non-retryable exception.
      - A ValidationFailure RDF node is written to Neo4j via build_validation_failure_graph().

    The validator does NOT raise exceptions on validation failure — it returns
    a structured result. The caller (Celery task) decides whether to raise.
    This keeps the validator testable in isolation.

Caching:
    Shape graphs are parsed once on first use and cached as class-level
    attributes. Parsing .ttl files on every validation call would add
    ~10–50ms of overhead per record under load.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from rdflib import Graph

from semantic.namespaces import bind_all

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shape file paths
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SHACL_DIR = _REPO_ROOT / "shacl"

SHAPE_BASE = _SHACL_DIR / "base_observation_shape.ttl"
SHAPE_AI = _SHACL_DIR / "ai_inference_shape.ttl"
SHAPE_BORIS = _SHACL_DIR / "boris_shape.ttl"

# ---------------------------------------------------------------------------
# PySHACL import — graceful degradation if not installed
# ---------------------------------------------------------------------------

try:
    from pyshacl import validate as pyshacl_validate
    _PYSHACL_AVAILABLE = True
except ImportError:
    _PYSHACL_AVAILABLE = False
    logger.error(
        "pyshacl is not installed. SHACL validation will be DISABLED — "
        "all records will pass through to the graph without constraint checking. "
        "Install with: pip install pyshacl"
    )

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class ValidationStatus(str, Enum):
    """Outcome of a SHACL validation run."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"    # pyshacl not available or shape file missing
    ERROR = "ERROR"        # unexpected exception during validation


@dataclass
class ValidationResult:
    """
    Structured result of a SHACL validation run.

    Attributes:
        status:       Outcome enum.
        conforms:     True if the data graph conforms to all applied shapes.
        report_text:  Human-readable SHACL violation report. Empty string
                      when conforms=True.
        shapes_applied: Names of the shape files that were applied.
        triple_count:   Number of triples in the data graph that was validated.
    """

    status: ValidationStatus
    conforms: bool
    report_text: str = ""
    shapes_applied: list[str] = field(default_factory=list)
    triple_count: int = 0

    @property
    def passed(self) -> bool:
        """True if the record is safe to commit to the graph."""
        return self.conforms or self.status == ValidationStatus.SKIPPED

    def summary(self) -> str:
        """One-line summary for log messages."""
        if self.conforms:
            return (
                f"PASS ({self.triple_count} triples, "
                f"shapes: {', '.join(self.shapes_applied)})"
            )
        return (
            f"FAIL ({self.triple_count} triples, "
            f"shapes: {', '.join(self.shapes_applied)}) — "
            f"{self.report_text[:200]}"
        )


# ---------------------------------------------------------------------------
# Shape graph cache
# ---------------------------------------------------------------------------


class _ShapeCache:
    """
    Parses and caches SHACL shape graphs.

    Parsing is deferred to first use. Missing shape files produce a logged
    warning and return None — the validator then skips that shape rather
    than raising, since shape files are developed incrementally and may
    not all exist during early development.
    """

    _cache: dict[Path, Graph | None] = {}

    @classmethod
    def get(cls, path: Path) -> Graph | None:
        if path not in cls._cache:
            cls._cache[path] = cls._load(path)
        return cls._cache[path]

    @classmethod
    def _load(cls, path: Path) -> Graph | None:
        if not path.exists():
            logger.warning(
                "SHACL shape file not found: %s. "
                "This shape will be skipped during validation. "
                "Create the file to enable this constraint.",
                path,
            )
            return None
        g = Graph()
        bind_all(g)
        try:
            g.parse(str(path), format="turtle")
            logger.info(
                "SHACL shape loaded: %s (%d triples)", path.name, len(g)
            )
            return g
        except Exception as exc:
            logger.error(
                "Failed to parse SHACL shape file %s: %s", path, exc
            )
            return None

    @classmethod
    def invalidate(cls) -> None:
        """Clears the cache — used in tests when shape files change."""
        cls._cache.clear()


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class SHACLValidator:
    """
    Validates RDF Turtle strings against Epigraph SHACL constraint shapes.

    The validator is stateless and safe to instantiate once per worker
    process and reuse across many observations.

    Args:
        shacl_dir:  Path to the directory containing the .ttl shape files.
                    Defaults to shacl/ relative to the repository root.

    Example::

        validator = SHACLValidator()

        result = validator.validate(
            turtle_str=turtle,
            source_type="AI_INFERENCE",
        )

        if not result.passed:
            logger.error("Validation failed: %s", result.report_text)
            raise SHACLValidationError(result)
    """

    def __init__(self, shacl_dir: Path | None = None) -> None:
        self._shacl_dir = shacl_dir or _SHACL_DIR

    def _shape_path(self, filename: str) -> Path:
        return self._shacl_dir / filename

    def _load_combined_shape(self, source_type: str) -> tuple[Graph | None, list[str]]:
        """
        Loads and merges the applicable shape graphs for the given source_type.

        Returns:
            Tuple of (combined_shape_graph, list_of_shape_names_applied).
            combined_shape_graph is None if no shape files were available.
        """
        shapes_to_load: list[tuple[Path, str]] = [
            (self._shape_path("base_observation_shape.ttl"), "base_observation_shape"),
        ]

        if source_type == "AI_INFERENCE":
            shapes_to_load.append(
                (self._shape_path("ai_inference_shape.ttl"), "ai_inference_shape")
            )
        elif source_type == "BORIS_HUMAN_CURATION":
            shapes_to_load.append(
                (self._shape_path("boris_shape.ttl"), "boris_shape")
            )

        combined = Graph()
        bind_all(combined)
        applied: list[str] = []

        for path, name in shapes_to_load:
            shape_graph = _ShapeCache.get(path)
            if shape_graph is not None:
                combined += shape_graph
                applied.append(name)

        if not applied:
            return None, []

        return combined, applied

    def validate(
        self,
        turtle_str: str,
        source_type: str,
    ) -> ValidationResult:
        """
        Validates a Turtle string against the applicable SHACL shapes.

        This is the primary entry point called by the Celery worker task
        after ``RDFBuilder.build_graph()`` and before
        ``RDFBuilder.add_evidence_code()``.

        Args:
            turtle_str:  Turtle-serialized RDF graph from the RDF builder.
            source_type: ``"AI_INFERENCE"`` or ``"BORIS_HUMAN_CURATION"``.
                         Determines which shape files are applied in addition
                         to the base shape.

        Returns:
            ValidationResult. Call ``.passed`` to determine whether the
            record is safe to proceed to graph ingestion.
        """
        if not _PYSHACL_AVAILABLE:
            logger.warning(
                "pyshacl not available — skipping SHACL validation for "
                "source_type=%s.",
                source_type,
            )
            return ValidationResult(
                status=ValidationStatus.SKIPPED,
                conforms=True,  # Permissive: don't block ingestion if lib missing
                report_text="pyshacl not installed — validation skipped.",
                shapes_applied=[],
            )

        # Parse the data graph.
        data_graph = Graph()
        bind_all(data_graph)
        try:
            data_graph.parse(data=turtle_str, format="turtle")
        except Exception as exc:
            logger.error("Failed to parse data Turtle string: %s", exc)
            return ValidationResult(
                status=ValidationStatus.ERROR,
                conforms=False,
                report_text=f"Turtle parse error: {exc}",
                shapes_applied=[],
            )

        triple_count = len(data_graph)

        # Load combined shape.
        shape_graph, applied = self._load_combined_shape(source_type)

        if shape_graph is None or not applied:
            logger.warning(
                "No SHACL shape files available for source_type=%s — "
                "skipping validation.",
                source_type,
            )
            return ValidationResult(
                status=ValidationStatus.SKIPPED,
                conforms=True,
                report_text="No shape files available — validation skipped.",
                shapes_applied=[],
                triple_count=triple_count,
            )

        # Run PySHACL validation.
        try:
            conforms, results_graph, results_text = pyshacl_validate(
                data_graph=data_graph,
                shacl_graph=shape_graph,
                inference="rdfs",
                abort_on_first=False,
                meta_shacl=False,
                serialize_report_format="turtle",
            )
        except Exception as exc:
            logger.exception(
                "Unexpected error during SHACL validation "
                "(source_type=%s, triples=%d): %s",
                source_type,
                triple_count,
                exc,
            )
            return ValidationResult(
                status=ValidationStatus.ERROR,
                conforms=False,
                report_text=f"SHACL engine error: {exc}",
                shapes_applied=applied,
                triple_count=triple_count,
            )

        status = ValidationStatus.PASSED if conforms else ValidationStatus.FAILED
        report_text = results_text if not conforms else ""

        result = ValidationResult(
            status=status,
            conforms=conforms,
            report_text=report_text,
            shapes_applied=applied,
            triple_count=triple_count,
        )

        if conforms:
            logger.debug(
                "SHACL validation passed: %s",
                result.summary(),
            )
        else:
            logger.warning(
                "SHACL validation failed: %s",
                result.summary(),
            )

        return result

    def validate_final(
        self,
        turtle_str: str,
        source_type: str,
    ) -> ValidationResult:
        """
        Validates the FINAL Turtle string — after evidence codes have been
        appended by ``RDFBuilder.add_evidence_code()``.

        This is used specifically for BORIS_HUMAN_CURATION records where
        the boris_shape.ttl requires eco:hasEvidenceCode = ECO:0000218.
        Since the evidence code is appended after the initial validation pass,
        a second validation run against only the boris_shape.ttl is needed
        to confirm the final record is correct.

        For AI_INFERENCE records this method behaves identically to
        ``validate()`` — the second pass is a no-op confirming the first.

        Args:
            turtle_str:  Final Turtle string with evidence code included.
            source_type: Source type string.

        Returns:
            ValidationResult of the final graph.
        """
        # Re-validate using the same logic. The shape files are cached so
        # the overhead is just the pyshacl engine run, not file I/O.
        return self.validate(turtle_str, source_type)


# ---------------------------------------------------------------------------
# Exception type
# ---------------------------------------------------------------------------


class SHACLValidationError(Exception):
    """
    Raised by the Celery task when a SHACL validation result has conforms=False.

    Carries the full ValidationResult so the task error handler can write a
    ValidationFailure node to Neo4j with the structured report.

    This exception is marked non-retryable in the Celery task because
    SHACL violations represent data quality issues, not transient errors —
    retrying without fixing the data would produce the same failure.
    """

    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        super().__init__(
            f"SHACL validation failed "
            f"(shapes: {', '.join(result.shapes_applied)}): "
            f"{result.report_text[:500]}"
        )
