#!/usr/bin/env python3
"""
Epigraph — scripts/init_neo4j_schema.py

Bootstraps a fresh Neo4j instance for Epigraph use. This script must be
run once after the Neo4j container starts for the first time, and again
after any factory reset of the database. It is idempotent — running it
against an already-initialised instance is safe and will report which
steps were skipped rather than failing.

Steps performed:
  1. Connectivity check — verifies Neo4j is reachable before attempting
     any write operations. Retries with exponential backoff to handle the
     common case where the container is still starting.

  2. Uniqueness constraint — creates a uniqueness constraint on Resource.uri,
     which Neosemantics (n10s) requires before it will import any RDF data.
     Without this constraint, n10s.graphconfig.init() will raise an error
     and all subsequent RDF imports will fail.

  3. n10s graph configuration — calls n10s.graphconfig.init() with the
     settings required for Epigraph's multi-ontology namespace environment:
       handleVocabUris: "SHORTEN"  — shortens namespace URIs to PREFIX__term
       handleRDFTypes:  "LABELS"   — creates Neo4j node labels from rdf:type
       keepLangTag:     true       — preserves @lang tags on string literals
       handleMultival:  "ARRAY"    — stores multi-valued properties as arrays

  4. Namespace prefix registration — registers all ontology namespace prefixes
     used in the Epigraph RDF pipeline so n10s produces clean, readable
     node labels and relationship types rather than full URI fragments.

  5. Observation index — creates a composite index on SOSA__Observation nodes
     covering resultTime and scientificName, which are the two most common
     filter dimensions in Cypher queries from the dashboard and export scripts.

  6. Validation failure index — creates an index on ValidationFailure nodes
     to support efficient dashboard queries for the active learning review panel.

  7. Schema report — prints a summary of all constraints and indexes in the
     database after initialization so the operator can verify the state.

Usage:
    # Standard run (reads from environment variables):
    python scripts/init_neo4j_schema.py

    # Override connection details:
    python scripts/init_neo4j_schema.py \\
        --uri bolt://localhost:7687 \\
        --user neo4j \\
        --password yourpassword

    # Dry run — prints all Cypher that would be executed without running it:
    python scripts/init_neo4j_schema.py --dry-run

    # Reset n10s config (WARNING: clears existing graph configuration):
    python scripts/init_neo4j_schema.py --reset-n10s

Exit codes:
    0   Initialization complete (or already initialized, nothing to do).
    1   Connectivity failure — Neo4j unreachable after all retries.
    2   Initialization failure — Neo4j reachable but a Cypher step failed.

Environment variables:
    NEO4J_URI       Bolt URI for the Neo4j instance (default: bolt://localhost:7687)
    NEO4J_USER      Neo4j username (default: neo4j)
    NEO4J_PASSWORD  Neo4j password (required — no default)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Neo4j driver import — graceful error if not installed
# ---------------------------------------------------------------------------
try:
    from neo4j import GraphDatabase, exceptions as neo4j_exceptions
except ImportError:
    print(
        "\n[ERROR] The 'neo4j' Python package is not installed.\n"
        "        Install it with:  pip install neo4j\n"
        "        Or run from inside the Docker container where it is pre-installed.\n"
    )
    sys.exit(2)


# ---------------------------------------------------------------------------
# Namespace registry
# All prefixes registered here must match semantic/namespaces.py exactly.
# n10s uses these to shorten URIs into PREFIX__localname format.
# ---------------------------------------------------------------------------

NAMESPACE_PREFIXES: list[tuple[str, str]] = [
    # Core W3C standards
    ("sosa",   "http://www.w3.org/ns/sosa/"),
    ("ssn",    "http://www.w3.org/ns/ssn/"),
    ("prov",   "http://www.w3.org/ns/prov#"),
    ("skos",   "http://www.w3.org/2004/02/skos/core#"),
    ("sh",     "http://www.w3.org/ns/shacl#"),
    ("xsd",    "http://www.w3.org/2001/XMLSchema#"),
    ("rdf",    "http://www.w3.org/1999/02/22-rdf-syntax-ns#"),
    ("rdfs",   "http://www.w3.org/2000/01/rdf-schema#"),
    ("owl",    "http://www.w3.org/2002/07/owl#"),
    # Biodiversity standards
    ("dwc",    "http://rs.tdwg.org/dwc/terms/"),
    ("dwciri", "http://rs.tdwg.org/dwc/iri/"),
    # OBO Foundry ontologies
    ("nbo",    "http://purl.obolibrary.org/obo/NBO_"),
    ("mcab",   "http://purl.obolibrary.org/obo/MCAB_"),
    ("envo",   "http://purl.obolibrary.org/obo/ENVO_"),
    ("uberon", "http://purl.obolibrary.org/obo/UBERON_"),
    ("eco",    "http://purl.obolibrary.org/obo/ECO_"),
    ("pco",    "http://purl.obolibrary.org/obo/PCO_"),
    ("oba",    "http://purl.obolibrary.org/obo/OBA_"),
    # Geospatial
    ("geo",    "http://www.opengis.net/ont/geosparql#"),
    ("geof",   "http://www.opengis.net/def/function/geosparql/"),
    # Earth/climate
    ("sweet",  "http://sweetontology.net/"),
    # Epigraph local namespace
    ("ex",     "http://Epigraph.org/data/"),
]

# ---------------------------------------------------------------------------
# n10s graph configuration
# ---------------------------------------------------------------------------

N10S_CONFIG: dict[str, Any] = {
    "handleVocabUris": "SHORTEN",   # Shorten URIs to PREFIX__localname
    "handleRDFTypes":  "LABELS",    # rdf:type → Neo4j node label
    "keepLangTag":     True,        # Preserve @lang on string literals
    "handleMultival":  "ARRAY",     # Multi-valued properties → arrays
    "multivalPropList": [],         # Apply ARRAY handling to all properties
    "keepCustomDataTypes": True,    # Preserve custom XSD datatypes
    "applyNeo4jNaming": False,      # Keep RDF naming conventions intact
}

# ---------------------------------------------------------------------------
# Cypher statements
# ---------------------------------------------------------------------------

# Required by n10s before graphconfig.init() can run.
CONSTRAINT_RESOURCE_URI = (
    "CREATE CONSTRAINT n10s_unique_uri IF NOT EXISTS "
    "FOR (r:Resource) REQUIRE r.uri IS UNIQUE"
)

# Additional uniqueness constraint for Epigraph observation nodes.
CONSTRAINT_OBSERVATION_URI = (
    "CREATE CONSTRAINT Epigraph_obs_uri IF NOT EXISTS "
    "FOR (o:SOSA__Observation) REQUIRE o.uri IS UNIQUE"
)

# Composite index supporting dashboard and export Cypher queries.
# Covers the two most common filter dimensions: timestamp and taxon.
INDEX_OBSERVATION_TIME_TAXON = (
    "CREATE INDEX Epigraph_obs_time_taxon IF NOT EXISTS "
    "FOR (o:SOSA__Observation) "
    "ON (o.sosa__resultTime, o.DWC__scientificName)"
)

# Index for active-learning review panel queries.
INDEX_VALIDATION_FAILURE = (
    "CREATE INDEX Epigraph_validation_failure IF NOT EXISTS "
    "FOR (v:Epigraph__ValidationFailure) "
    "ON (v.timestamp)"
)

# Index for model provenance queries (identifying all records from a given model).
INDEX_MODEL_PROVENANCE = (
    "CREATE INDEX Epigraph_model_provenance IF NOT EXISTS "
    "FOR (r:Resource) "
    "ON (r.uri)"
)

# Verify that n10s is available (plugin loaded).
CHECK_N10S_AVAILABLE = (
    "CALL n10s.graphconfig.show() YIELD param, value "
    "RETURN param, value LIMIT 1"
)

# Initialize n10s graph configuration.
INIT_N10S_CONFIG = "CALL n10s.graphconfig.init($config)"

# Reset n10s config (used with --reset-n10s flag).
RESET_N10S_CONFIG = "CALL n10s.graphconfig.reset()"

# Register a single namespace prefix.
ADD_NAMESPACE_PREFIX = (
    "CALL n10s.nsprefixes.add($prefix, $uri)"
)

# Retrieve all registered prefixes (for reporting).
LIST_NAMESPACE_PREFIXES = (
    "CALL n10s.nsprefixes.list() YIELD prefix, namespace "
    "RETURN prefix, namespace ORDER BY prefix"
)

# Schema report queries.
LIST_CONSTRAINTS = (
    "SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties "
    "RETURN name, type, entityType, labelsOrTypes, properties "
    "ORDER BY name"
)

LIST_INDEXES = (
    "SHOW INDEXES YIELD name, type, state, labelsOrTypes, properties "
    "WHERE type <> 'LOOKUP' "
    "RETURN name, type, state, labelsOrTypes, properties "
    "ORDER BY name"
)


# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

@dataclass
class InitResult:
    steps_run: int = 0
    steps_skipped: int = 0
    steps_failed: int = 0
    messages: list[str] = field(default_factory=list)

    def ok(self, msg: str) -> None:
        self.steps_run += 1
        self.messages.append(f"  [OK]      {msg}")
        print(f"  [OK]      {msg}")

    def skip(self, msg: str) -> None:
        self.steps_skipped += 1
        self.messages.append(f"  [SKIP]    {msg}")
        print(f"  [SKIP]    {msg}")

    def fail(self, msg: str) -> None:
        self.steps_failed += 1
        self.messages.append(f"  [FAIL]    {msg}")
        print(f"  [FAIL]    {msg}")

    @property
    def success(self) -> bool:
        return self.steps_failed == 0


# ---------------------------------------------------------------------------
# Connectivity check with retry
# ---------------------------------------------------------------------------

def wait_for_neo4j(
    driver,
    max_retries: int = 10,
    base_delay: float = 2.0,
) -> bool:
    """
    Attempts to open a session and run a trivial query, retrying with
    exponential backoff. Returns True if Neo4j becomes reachable within
    the retry window, False otherwise.
    """
    for attempt in range(1, max_retries + 1):
        try:
            with driver.session() as session:
                session.run("RETURN 1").consume()
            return True
        except Exception as exc:
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"  [WAIT]    Neo4j not ready (attempt {attempt}/{max_retries}): "
                f"{type(exc).__name__}. Retrying in {delay:.0f}s..."
            )
            if attempt < max_retries:
                time.sleep(delay)

    return False


# ---------------------------------------------------------------------------
# Initialization steps
# ---------------------------------------------------------------------------

def run_constraint(session, cypher: str, name: str, dry_run: bool, result: InitResult) -> None:
    if dry_run:
        result.skip(f"[DRY RUN] Would execute: {cypher}")
        return
    try:
        session.run(cypher).consume()
        result.ok(f"Constraint applied: {name}")
    except neo4j_exceptions.ClientError as exc:
        # ConstraintAlreadyExists is not an error in idempotent mode.
        if "already exists" in str(exc).lower() or "equivalent" in str(exc).lower():
            result.skip(f"Constraint already exists: {name}")
        else:
            result.fail(f"Constraint failed ({name}): {exc}")


def run_index(session, cypher: str, name: str, dry_run: bool, result: InitResult) -> None:
    if dry_run:
        result.skip(f"[DRY RUN] Would execute: {cypher}")
        return
    try:
        session.run(cypher).consume()
        result.ok(f"Index applied: {name}")
    except neo4j_exceptions.ClientError as exc:
        if "already exists" in str(exc).lower() or "equivalent" in str(exc).lower():
            result.skip(f"Index already exists: {name}")
        else:
            result.fail(f"Index failed ({name}): {exc}")


def check_n10s_available(session) -> bool:
    """Returns True if the n10s plugin is loaded and callable."""
    try:
        session.run(CHECK_N10S_AVAILABLE).consume()
        return True
    except Exception:
        return False


def n10s_is_configured(session) -> bool:
    """Returns True if n10s has already been configured (graphconfig exists)."""
    try:
        records = session.run(
            "CALL n10s.graphconfig.show() YIELD param RETURN count(param) AS c"
        ).single()
        return records and records["c"] > 0
    except Exception:
        return False


def init_n10s(session, config: dict, dry_run: bool, result: InitResult) -> None:
    if dry_run:
        result.skip(f"[DRY RUN] Would call n10s.graphconfig.init({config})")
        return
    try:
        session.run(INIT_N10S_CONFIG, config=config).consume()
        result.ok("n10s graph configuration initialized.")
    except neo4j_exceptions.ClientError as exc:
        if "already exists" in str(exc).lower() or "configuration" in str(exc).lower():
            result.skip("n10s already configured — skipping init.")
        else:
            result.fail(f"n10s graphconfig.init() failed: {exc}")


def reset_n10s(session, dry_run: bool, result: InitResult) -> None:
    if dry_run:
        result.skip("[DRY RUN] Would call n10s.graphconfig.reset()")
        return
    try:
        session.run(RESET_N10S_CONFIG).consume()
        result.ok("n10s graph configuration reset.")
    except Exception as exc:
        result.fail(f"n10s graphconfig.reset() failed: {exc}")


def register_namespaces(
    session,
    prefixes: list[tuple[str, str]],
    dry_run: bool,
    result: InitResult,
) -> None:
    """Registers all namespace prefixes with n10s, skipping already-registered ones."""
    # Fetch currently registered prefixes to avoid duplicate errors.
    existing: set[str] = set()
    try:
        records = session.run(LIST_NAMESPACE_PREFIXES).data()
        existing = {r["prefix"] for r in records}
    except Exception:
        pass  # If we can't list, attempt all registrations and let n10s handle duplicates.

    registered = 0
    skipped = 0

    for prefix, uri in prefixes:
        if prefix in existing:
            skipped += 1
            continue
        if dry_run:
            print(f"          [DRY RUN] Would register: {prefix} → {uri}")
            registered += 1
            continue
        try:
            session.run(ADD_NAMESPACE_PREFIX, prefix=prefix, uri=uri).consume()
            registered += 1
        except neo4j_exceptions.ClientError as exc:
            if "already" in str(exc).lower():
                skipped += 1
            else:
                result.fail(f"Failed to register prefix '{prefix}': {exc}")

    result.ok(
        f"Namespace prefixes: {registered} registered, {skipped} already present."
    )


# ---------------------------------------------------------------------------
# Schema report
# ---------------------------------------------------------------------------

def print_schema_report(session) -> None:
    print("\n  ── Constraints ──────────────────────────────────────────")
    try:
        constraints = session.run(LIST_CONSTRAINTS).data()
        if constraints:
            for c in constraints:
                labels = ", ".join(c.get("labelsOrTypes") or [])
                props = ", ".join(c.get("properties") or [])
                print(f"    {c['name']:<40}  {labels}({props})")
        else:
            print("    (none)")
    except Exception as exc:
        print(f"    Could not retrieve constraints: {exc}")

    print("\n  ── Indexes ──────────────────────────────────────────────")
    try:
        indexes = session.run(LIST_INDEXES).data()
        if indexes:
            for idx in indexes:
                labels = ", ".join(idx.get("labelsOrTypes") or [])
                props = ", ".join(idx.get("properties") or [])
                state = idx.get("state", "?")
                print(f"    {idx['name']:<40}  [{state}]  {labels}({props})")
        else:
            print("    (none)")
    except Exception as exc:
        print(f"    Could not retrieve indexes: {exc}")

    print("\n  ── Namespace Prefixes ───────────────────────────────────")
    try:
        prefixes = session.run(LIST_NAMESPACE_PREFIXES).data()
        if prefixes:
            for p in prefixes:
                print(f"    {p['prefix']:<12}  {p['namespace']}")
        else:
            print("    (none registered)")
    except Exception as exc:
        print(f"    Could not retrieve namespace prefixes: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Bootstrap a Neo4j instance for Epigraph. "
            "Creates constraints, indexes, n10s configuration, and namespace "
            "prefix registrations. Idempotent — safe to run multiple times."
        )
    )
    parser.add_argument(
        "--uri",
        default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        help="Bolt URI for Neo4j (default: $NEO4J_URI or bolt://localhost:7687)",
    )
    parser.add_argument(
        "--user",
        default=os.environ.get("NEO4J_USER", "neo4j"),
        help="Neo4j username (default: $NEO4J_USER or neo4j)",
    )
    parser.add_argument(
        "--password",
        default=os.environ.get("NEO4J_PASSWORD", ""),
        help="Neo4j password (default: $NEO4J_PASSWORD)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all Cypher that would be executed without running it.",
    )
    parser.add_argument(
        "--reset-n10s",
        action="store_true",
        help=(
            "Reset existing n10s graph configuration before re-initializing. "
            "WARNING: This clears existing namespace prefix registrations. "
            "Use only when deliberately reconfiguring a deployed instance."
        ),
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip all initialization steps and print the current schema state only.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=10,
        help="Maximum connectivity retry attempts (default: 10).",
    )
    args = parser.parse_args()

    if not args.password and not args.dry_run:
        print(
            "\n[ERROR] NEO4J_PASSWORD is not set.\n"
            "        Provide it via the --password argument or the "
            "NEO4J_PASSWORD environment variable.\n"
        )
        sys.exit(1)

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║       Epigraph — Neo4j Schema Initialization           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"\n  Target  : {args.uri}")
    print(f"  User    : {args.user}")
    print(f"  Dry run : {args.dry_run}")
    print(f"  Reset   : {args.reset_n10s}")

    # ---- Connect ----
    driver = GraphDatabase.driver(
        args.uri,
        auth=(args.user, args.password),
    )

    print("\n  ── Connectivity ─────────────────────────────────────────")
    if not wait_for_neo4j(driver, max_retries=args.retries):
        print(
            f"\n  [ERROR] Neo4j at '{args.uri}' did not become reachable after "
            f"{args.retries} attempts. Check that the container is running and "
            "that the bolt port (7687) is accessible.\n"
        )
        driver.close()
        sys.exit(1)

    print("  [OK]      Neo4j is reachable.")

    if args.report_only:
        print("\n  ── Schema Report ────────────────────────────────────────")
        with driver.session() as session:
            print_schema_report(session)
        driver.close()
        print()
        sys.exit(0)

    result = InitResult()

    with driver.session() as session:

        # ---- Constraints ----
        print("\n  ── Constraints ──────────────────────────────────────────")
        run_constraint(
            session, CONSTRAINT_RESOURCE_URI,
            "n10s_unique_uri (Resource.uri)", args.dry_run, result,
        )
        run_constraint(
            session, CONSTRAINT_OBSERVATION_URI,
            "Epigraph_obs_uri (SOSA__Observation.uri)", args.dry_run, result,
        )

        # ---- n10s plugin check ----
        print("\n  ── Neosemantics (n10s) ──────────────────────────────────")
        if not check_n10s_available(session):
            result.fail(
                "n10s plugin is not available. Ensure the Neo4j container was "
                "started with NEO4J_PLUGINS=[\"neosemantics\"] and that the plugin "
                "has finished downloading (check container logs)."
            )
        else:
            print("  [OK]      n10s plugin is loaded.")

            if args.reset_n10s:
                reset_n10s(session, args.dry_run, result)

            if n10s_is_configured(session) and not args.reset_n10s:
                result.skip(
                    "n10s already configured. Use --reset-n10s to reconfigure."
                )
            else:
                init_n10s(session, N10S_CONFIG, args.dry_run, result)

            # ---- Namespace prefixes ----
            print("\n  ── Namespace Prefixes ───────────────────────────────────")
            register_namespaces(session, NAMESPACE_PREFIXES, args.dry_run, result)

        # ---- Indexes ----
        print("\n  ── Indexes ──────────────────────────────────────────────")
        run_index(
            session, INDEX_OBSERVATION_TIME_TAXON,
            "Epigraph_obs_time_taxon", args.dry_run, result,
        )
        run_index(
            session, INDEX_VALIDATION_FAILURE,
            "Epigraph_validation_failure", args.dry_run, result,
        )
        run_index(
            session, INDEX_MODEL_PROVENANCE,
            "Epigraph_model_provenance", args.dry_run, result,
        )

        # ---- Schema report ----
        if not args.dry_run:
            print("\n  ── Post-Init Schema State ───────────────────────────────")
            print_schema_report(session)

    driver.close()

    # ---- Summary ----
    print(f"\n{'═' * 60}")
    print(f"  SUMMARY")
    print(f"{'═' * 60}")
    print(f"  Steps run     : {result.steps_run}")
    print(f"  Steps skipped : {result.steps_skipped}")
    print(f"  Steps failed  : {result.steps_failed}")

    if result.success:
        print(
            "\n  ✓ Neo4j schema initialization complete. "
            "The graph database is ready to accept Epigraph RDF imports.\n"
        )
        sys.exit(0)
    else:
        print(
            f"\n  ✗ {result.steps_failed} step(s) failed. "
            "Review the output above before ingesting data.\n"
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
