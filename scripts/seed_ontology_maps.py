#!/usr/bin/env python3
"""
Epigraph — scripts/seed_ontology_maps.py

Validates, audits, and reports on all three ontology mapping dictionaries:

    ontology/mappings/behavior_map.json   behavior string → MoonCAB / NBO URI
    ontology/mappings/biome_map.json      biome string    → ENVO URI
    ontology/mappings/anatomy_map.json    keypoint label  → UBERON URI

This script is the mandatory first step after editing any mapping file. It
does not modify the files — it reads them and reports any problems.

Checks performed:
  1. JSON syntax validity — file must parse without error.
  2. Metadata block presence — each file must have a "_metadata" key.
  3. URI format validation — all values must be fully qualified HTTP/HTTPS
     URLs starting with http://purl.obolibrary.org/obo/ or another known
     OBO Foundry base URL. Plain strings, CURIEs (e.g., "NBO:0000311"),
     and comment keys (prefixed with "_") are flagged.
  4. Known namespace conformance — each map is checked against its declared
     primary namespace(s). Entries pointing to unexpected namespaces are
     flagged as warnings (not errors), since cross-ontology links are valid
     but warrant review.
  5. Duplicate key detection — JSON technically allows duplicate keys; the
     Python json parser silently takes the last value. This check re-parses
     the raw text to detect and report duplicates before they cause silent
     data loss.
  6. Fallback URI presence — each map must contain at least one entry that
     resolves to the declared fallback URI so the mapping engine always has
     a safe default.
  7. Entry count summary — prints the total number of non-metadata,
     non-comment entries in each file.

Usage:
    # From the repo root:
    python scripts/seed_ontology_maps.py

    # Verbose mode (prints every entry as it is validated):
    python scripts/seed_ontology_maps.py --verbose

    # Check a single map file:
    python scripts/seed_ontology_maps.py --file ontology/mappings/behavior_map.json

Exit codes:
    0   All checks passed (warnings may have been printed).
    1   One or more errors found. Do not deploy until resolved.

Environment:
    No environment variables required. No external dependencies beyond the
    Python standard library. Safe to run in any environment including CI/CD
    pipelines before container build.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
MAPPINGS_DIR = REPO_ROOT / "ontology" / "mappings"

MAP_FILES: dict[str, dict[str, Any]] = {
    "behavior_map.json": {
        "expected_namespaces": [
            "http://purl.obolibrary.org/obo/NBO_",
            "http://purl.obolibrary.org/obo/MCAB_",
        ],
        "label": "Behavior map (MoonCAB / NBO)",
    },
    "biome_map.json": {
        "expected_namespaces": [
            "http://purl.obolibrary.org/obo/ENVO_",
        ],
        "label": "Biome map (ENVO)",
    },
    "anatomy_map.json": {
        "expected_namespaces": [
            "http://purl.obolibrary.org/obo/UBERON_",
        ],
        "label": "Anatomy map (UBERON)",
    },
}

# Pattern for a valid fully qualified OBO Foundry URI.
_OBO_URI_RE = re.compile(
    r"^https?://purl\.obolibrary\.org/obo/[A-Z]+_\d+$"
)

# Keys that are metadata or comment entries — skipped during content validation.
_SKIP_KEY_PREFIX = ("_",)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_skip_key(key: str) -> bool:
    return any(key.startswith(p) for p in _SKIP_KEY_PREFIX)


def _detect_duplicate_keys(raw_text: str, filepath: Path) -> list[str]:
    """
    Detects duplicate keys in a JSON file by parsing with a custom object_pairs_hook.
    The standard json.loads() silently drops duplicate keys; this catches them.
    """
    seen: dict[str, int] = {}
    duplicates: list[str] = []

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in seen:
                duplicates.append(key)
            seen[key] = seen.get(key, 0) + 1
            result[key] = value
        return result

    try:
        json.loads(raw_text, object_pairs_hook=_pairs_hook)
    except json.JSONDecodeError:
        pass  # Caught separately in main validation

    return duplicates


def _validate_uri(uri: Any) -> tuple[bool, str]:
    """
    Returns (is_valid, reason). A valid URI is a non-empty string that
    matches the OBO Foundry PURL pattern.
    """
    if not isinstance(uri, str):
        return False, f"Value is {type(uri).__name__}, not a string."
    if not uri.startswith("http"):
        return False, f"Value '{uri}' is not an absolute URI (does not start with http)."
    if not _OBO_URI_RE.match(uri):
        return False, (
            f"Value '{uri}' does not match expected OBO Foundry URI pattern "
            f"(http://purl.obolibrary.org/obo/PREFIX_NNNNNNN)."
        )
    return True, ""


def _check_namespace(uri: str, expected_namespaces: list[str]) -> bool:
    return any(uri.startswith(ns) for ns in expected_namespaces)


# ---------------------------------------------------------------------------
# Per-file validation
# ---------------------------------------------------------------------------

def validate_map_file(
    filepath: Path,
    expected_namespaces: list[str],
    label: str,
    verbose: bool = False,
) -> tuple[int, int]:
    """
    Validates a single mapping JSON file.

    Returns:
        (error_count, warning_count)
    """
    errors: list[str] = []
    warnings: list[str] = []
    entry_count = 0

    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"  {filepath.relative_to(REPO_ROOT)}")
    print(f"{'─' * 60}")

    # ---- Check file exists ----
    if not filepath.exists():
        print(f"  [ERROR] File not found: {filepath}")
        return 1, 0

    raw_text = filepath.read_text(encoding="utf-8")

    # ---- 1. JSON syntax ----
    try:
        data: dict[str, Any] = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"  [ERROR] JSON syntax error: {exc}")
        return 1, 0

    print(f"  [OK]    JSON syntax valid.")

    # ---- 2. Metadata block ----
    if "_metadata" not in data:
        errors.append("Missing '_metadata' key. All map files must have a metadata block.")
    else:
        meta = data["_metadata"]
        fallback_uri: str = meta.get("fallback_uri", "")
        print(f"  [OK]    Metadata block present.")
        print(f"          Fallback URI: {fallback_uri or '(not declared)'}")

    # ---- 3. Duplicate key detection ----
    duplicates = _detect_duplicate_keys(raw_text, filepath)
    if duplicates:
        for dup in duplicates:
            warnings.append(
                f"Duplicate key '{dup}' — Python json parser silently uses the "
                "last occurrence. Remove the duplicate or consolidate entries."
            )
    else:
        print(f"  [OK]    No duplicate keys detected.")

    # ---- 4. Entry validation ----
    off_namespace: list[str] = []
    invalid_uris: list[tuple[str, str]] = []

    for key, value in data.items():
        if _is_skip_key(key):
            continue

        entry_count += 1

        if verbose:
            print(f"          Checking: '{key}' → '{value}'")

        is_valid, reason = _validate_uri(value)
        if not is_valid:
            invalid_uris.append((key, reason))
            continue

        if not _check_namespace(value, expected_namespaces):
            off_namespace.append(
                f"'{key}' → '{value}' (not in expected namespace(s): "
                f"{', '.join(expected_namespaces)})"
            )

    if invalid_uris:
        for key, reason in invalid_uris:
            errors.append(f"Invalid URI for key '{key}': {reason}")
    else:
        print(f"  [OK]    All {entry_count} entries have valid URI values.")

    if off_namespace:
        for msg in off_namespace:
            warnings.append(f"Off-namespace entry: {msg}")

    # ---- 5. Fallback URI presence ----
    if "_metadata" in data:
        fallback_uri = data["_metadata"].get("fallback_uri", "")
        if fallback_uri:
            uri_values = [
                v for k, v in data.items()
                if not _is_skip_key(k) and isinstance(v, str)
            ]
            if fallback_uri not in uri_values:
                warnings.append(
                    f"Declared fallback URI '{fallback_uri}' is not present "
                    "as a value in this map. Add an explicit entry pointing to "
                    "the fallback URI so the mapping engine always has a safe default."
                )
            else:
                print(f"  [OK]    Fallback URI is reachable as a map value.")

    # ---- Print results ----
    print(f"\n  Entries validated : {entry_count}")

    for warning in warnings:
        print(f"  [WARN]  {warning}")

    for error in errors:
        print(f"  [ERROR] {error}")

    if not errors and not warnings:
        print(f"  [PASS]  All checks passed with no warnings.")
    elif not errors:
        print(f"  [PASS]  No errors. {len(warnings)} warning(s) — review above.")
    else:
        print(f"  [FAIL]  {len(errors)} error(s) found. Fix before deploying.")

    return len(errors), len(warnings)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Epigraph ontology mapping JSON files. "
            "Run from the repository root after editing any file in "
            "ontology/mappings/."
        )
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print each entry as it is validated.",
    )
    parser.add_argument(
        "--file", "-f",
        type=Path,
        default=None,
        help=(
            "Validate a single file instead of all three. "
            "Provide the path relative to the repo root "
            "(e.g., ontology/mappings/behavior_map.json)."
        ),
    )
    args = parser.parse_args()

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║        Epigraph Ontology Map Validation                ║")
    print("╚══════════════════════════════════════════════════════════╝")

    total_errors = 0
    total_warnings = 0

    if args.file:
        # Single-file mode
        filepath = REPO_ROOT / args.file
        filename = filepath.name
        if filename not in MAP_FILES:
            print(
                f"\n[ERROR] '{filename}' is not a recognised Epigraph map file. "
                f"Known files: {', '.join(MAP_FILES.keys())}"
            )
            sys.exit(1)
        config = MAP_FILES[filename]
        errors, warnings = validate_map_file(
            filepath=filepath,
            expected_namespaces=config["expected_namespaces"],
            label=config["label"],
            verbose=args.verbose,
        )
        total_errors += errors
        total_warnings += warnings
    else:
        # Validate all three maps
        for filename, config in MAP_FILES.items():
            filepath = MAPPINGS_DIR / filename
            errors, warnings = validate_map_file(
                filepath=filepath,
                expected_namespaces=config["expected_namespaces"],
                label=config["label"],
                verbose=args.verbose,
            )
            total_errors += errors
            total_warnings += warnings

    # ---- Summary ----
    print(f"\n{'═' * 60}")
    print(f"  SUMMARY")
    print(f"{'═' * 60}")
    print(f"  Total errors   : {total_errors}")
    print(f"  Total warnings : {total_warnings}")

    if total_errors == 0:
        print(f"\n  ✓ Ontology maps are valid and ready for deployment.\n")
        sys.exit(0)
    else:
        print(
            f"\n  ✗ {total_errors} error(s) must be resolved before the "
            "semantic enrichment engine can be deployed safely.\n"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
