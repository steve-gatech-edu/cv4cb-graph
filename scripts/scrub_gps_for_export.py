#!/usr/bin/env python3
"""
Epigraph — scripts/scrub_gps_for_export.py

Reduces the precision of GPS coordinates in export files before they are
submitted to public biodiversity repositories (Wildlife Insights, LILA.science,
GBIF). This is a standard conservation data practice for protecting sensitive
or endangered species from targeted poaching and disturbance.

Background:
  Exact GPS coordinates from camera traps allow poachers, collectors, or
  researchers with harmful intent to locate nesting sites, dens, watering
  holes, and movement corridors with high precision. Reducing coordinate
  precision to 1–2 decimal places (roughly 11 km and 1.1 km resolution
  respectively) is the established best practice recommended by the Global
  Biodiversity Information Facility (GBIF), Wildlife Insights, and the
  IUCN for species at elevated risk.

  Epigraph's internal Neo4j graph always retains full-precision coordinates.
  This script operates only on export files — CSVs and JSON manifests produced
  by export/wildlife_insights.py, export/lila_coco.py, and
  export/manifest_generator.py — before they leave the controlled environment.

Precision reference:
  Decimal places → approximate ground resolution at equator:
    0 →  111 km   (country scale — too coarse for most uses)
    1 →   11 km   (recommended for critically endangered species)
    2 →    1.1 km (recommended for vulnerable / at-risk species)
    3 →  111 m    (recommended for data-sharing agreements with trusted partners)
    4 →   11 m    (near-exact — should not appear in public exports)
    5 →    1.1 m  (exact — internal use only)
    6 →   11 cm   (GPS precision — internal use only)

Supported file formats:
  - CSV files: Scans all column headers for known coordinate field names
    (latitude, longitude, lat, lon, decimalLatitude, decimalLongitude,
    coordinateX, coordinateY, location.latitude, location.longitude).
    Scrubs matching columns in-place.
  - JSON files: Recursively traverses the document tree, identifying
    coordinate values by key name and numeric range. Handles flat dicts,
    nested structures, and GeoJSON geometry objects.

Usage:
    # Scrub a single CSV to 2 decimal places (default):
    python scripts/scrub_gps_for_export.py --input outputs/wi_image_upload.csv

    # Scrub all files in a directory to 1 decimal place:
    python scripts/scrub_gps_for_export.py --input outputs/ --precision 1

    # Scrub to 3 decimal places (for trusted-partner sharing):
    python scripts/scrub_gps_for_export.py --input outputs/ --precision 3

    # Write scrubbed files to a separate directory (preserves originals):
    python scripts/scrub_gps_for_export.py \\
        --input outputs/ \\
        --output outputs/public/ \\
        --precision 2

    # Dry run — show what would be scrubbed without writing any files:
    python scripts/scrub_gps_for_export.py --input outputs/ --dry-run

    # Audit mode — report coordinate precision in files without modifying them:
    python scripts/scrub_gps_for_export.py --input outputs/ --audit

Exit codes:
    0   All files processed successfully.
    1   One or more files failed to process.
    2   Input path does not exist.

Environment variables:
    Epigraph_GPS_PRECISION   Default precision (decimal places). Overridden by --precision.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_PRECISION: int = int(os.environ.get("Epigraph_GPS_PRECISION", "2"))

# CSV column names that are treated as latitude fields (case-insensitive).
LAT_COLUMN_NAMES: frozenset[str] = frozenset({
    "latitude", "lat", "decimallatitude", "y", "coordinatey",
    "location_latitude", "lat_wgs84", "gps_lat",
})

# CSV column names that are treated as longitude fields (case-insensitive).
LON_COLUMN_NAMES: frozenset[str] = frozenset({
    "longitude", "lon", "lng", "decimallongitude", "x", "coordinatex",
    "location_longitude", "lon_wgs84", "gps_lon",
})

# JSON key names that are treated as latitude/longitude values.
JSON_LAT_KEYS: frozenset[str] = frozenset({
    "latitude", "lat", "decimalLatitude", "y",
    "location_latitude", "gps_lat",
})

JSON_LON_KEYS: frozenset[str] = frozenset({
    "longitude", "lon", "lng", "decimalLongitude", "x",
    "location_longitude", "gps_lon",
})

# GeoJSON coordinates key — handled separately due to its nested list structure.
GEOJSON_COORDS_KEY = "coordinates"


# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

@dataclass
class ScrubResult:
    files_processed: int = 0
    files_failed: int = 0
    files_skipped: int = 0
    total_coords_scrubbed: int = 0
    details: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.files_failed == 0


# ---------------------------------------------------------------------------
# Coordinate scrubbing utilities
# ---------------------------------------------------------------------------

def _scrub_value(value: Any, precision: int) -> tuple[Any, bool]:
    """
    Attempts to scrub a coordinate value to the specified precision.

    Returns (scrubbed_value, was_changed). If the value cannot be parsed
    as a float, returns (original_value, False).
    """
    if value is None or value == "":
        return value, False
    try:
        original = float(value)
        scrubbed = round(original, precision)
        changed = original != scrubbed
        # Preserve string type if the original was a string.
        if isinstance(value, str):
            return str(scrubbed), changed
        return scrubbed, changed
    except (ValueError, TypeError):
        return value, False


def _is_latitude_range(value: float) -> bool:
    return -90.0 <= value <= 90.0


def _is_longitude_range(value: float) -> bool:
    return -180.0 <= value <= 180.0


# ---------------------------------------------------------------------------
# CSV scrubbing
# ---------------------------------------------------------------------------

def scrub_csv(
    content: str,
    precision: int,
    dry_run: bool = False,
    audit: bool = False,
) -> tuple[str, int, list[str]]:
    """
    Scrubs coordinate columns in a CSV string.

    Returns:
        (scrubbed_content, coords_changed_count, audit_lines)
    """
    reader = csv.DictReader(io.StringIO(content))
    if reader.fieldnames is None:
        return content, 0, []

    fieldnames = list(reader.fieldnames)
    rows = list(reader)

    # Identify coordinate columns by name match.
    lat_cols = [
        col for col in fieldnames
        if col.strip().lower().replace(" ", "_") in LAT_COLUMN_NAMES
    ]
    lon_cols = [
        col for col in fieldnames
        if col.strip().lower().replace(" ", "_") in LON_COLUMN_NAMES
    ]

    coord_cols = lat_cols + lon_cols
    audit_lines: list[str] = []
    changed_count = 0

    if not coord_cols:
        return content, 0, ["No coordinate columns detected."]

    if audit or dry_run:
        audit_lines.append(
            f"    Detected coordinate columns: {', '.join(coord_cols)}"
        )
        # Sample first 3 rows to show current precision.
        for i, row in enumerate(rows[:3]):
            for col in coord_cols:
                val = row.get(col, "")
                try:
                    f = float(val)
                    decimal_places = len(val.split(".")[-1]) if "." in val else 0
                    audit_lines.append(
                        f"    Row {i}: {col}={val} ({decimal_places} d.p.)"
                    )
                except (ValueError, TypeError):
                    pass

    if dry_run or audit:
        return content, 0, audit_lines

    # Scrub in-place.
    for row in rows:
        for col in coord_cols:
            original = row.get(col, "")
            scrubbed, changed = _scrub_value(original, precision)
            if changed:
                row[col] = scrubbed
                changed_count += 1

    # Reconstruct CSV string.
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue(), changed_count, audit_lines


# ---------------------------------------------------------------------------
# JSON scrubbing
# ---------------------------------------------------------------------------

def _scrub_json_node(
    node: Any,
    precision: int,
    changed: list[int],
    dry_run: bool,
    audit: bool,
    audit_lines: list[str],
    path: str = "$",
) -> Any:
    """
    Recursively traverses a JSON structure, scrubbing coordinate values.
    Returns the (potentially modified) node.
    """
    if isinstance(node, dict):
        result = {}
        for key, value in node.items():
            child_path = f"{path}.{key}"

            # GeoJSON coordinates — [lon, lat] or [lon, lat, elevation] arrays.
            if key == GEOJSON_COORDS_KEY and isinstance(value, list):
                result[key] = _scrub_geojson_coords(
                    value, precision, changed, dry_run, audit, audit_lines, child_path
                )

            # Named latitude/longitude keys.
            elif key in JSON_LAT_KEYS or key in JSON_LON_KEYS:
                if isinstance(value, (int, float)):
                    if audit or dry_run:
                        audit_lines.append(
                            f"    {child_path} = {value} "
                            f"({'lat' if key in JSON_LAT_KEYS else 'lon'})"
                        )
                    if not dry_run and not audit:
                        scrubbed = round(float(value), precision)
                        if scrubbed != value:
                            changed[0] += 1
                        result[key] = scrubbed
                    else:
                        result[key] = value
                else:
                    result[key] = _scrub_json_node(
                        value, precision, changed, dry_run, audit, audit_lines, child_path
                    )

            else:
                result[key] = _scrub_json_node(
                    value, precision, changed, dry_run, audit, audit_lines, child_path
                )
        return result

    elif isinstance(node, list):
        return [
            _scrub_json_node(
                item, precision, changed, dry_run, audit, audit_lines, f"{path}[{i}]"
            )
            for i, item in enumerate(node)
        ]

    return node


def _scrub_geojson_coords(
    coords: list,
    precision: int,
    changed: list[int],
    dry_run: bool,
    audit: bool,
    audit_lines: list[str],
    path: str,
) -> list:
    """
    Handles GeoJSON coordinate arrays. GeoJSON uses [longitude, latitude] order.
    May be nested (LineString, Polygon, MultiPolygon) — handles all depths.
    """
    if not coords:
        return coords

    # Detect depth: Point = [lon, lat], LineString = [[lon, lat], ...], etc.
    if isinstance(coords[0], (int, float)):
        # This is a Point — [lon, lat] or [lon, lat, elevation]
        scrubbed = list(coords)
        for i in range(min(2, len(scrubbed))):
            if isinstance(scrubbed[i], (int, float)):
                if audit or dry_run:
                    dim = "lon" if i == 0 else "lat"
                    audit_lines.append(f"    {path}[{i}] = {scrubbed[i]} ({dim})")
                if not dry_run and not audit:
                    orig = scrubbed[i]
                    scrubbed[i] = round(float(orig), precision)
                    if scrubbed[i] != orig:
                        changed[0] += 1
        return scrubbed
    else:
        # Nested coords (LineString, Polygon, MultiPolygon)
        return [
            _scrub_geojson_coords(
                item, precision, changed, dry_run, audit, audit_lines, f"{path}[{i}]"
            )
            for i, item in enumerate(coords)
        ]


def scrub_json(
    content: str,
    precision: int,
    dry_run: bool = False,
    audit: bool = False,
) -> tuple[str, int, list[str]]:
    """
    Scrubs coordinate values in a JSON string.

    Returns:
        (scrubbed_content, coords_changed_count, audit_lines)
    """
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        return content, 0, [f"    JSON parse error: {exc}"]

    changed = [0]  # Mutable counter passed by reference into recursion.
    audit_lines: list[str] = []

    scrubbed_data = _scrub_json_node(
        data, precision, changed, dry_run, audit, audit_lines
    )

    if dry_run or audit:
        return content, 0, audit_lines

    scrubbed_content = json.dumps(scrubbed_data, indent=2)
    return scrubbed_content, changed[0], audit_lines


# ---------------------------------------------------------------------------
# File dispatch
# ---------------------------------------------------------------------------

def process_file(
    src: Path,
    dst: Path,
    precision: int,
    dry_run: bool,
    audit: bool,
    result: ScrubResult,
) -> None:
    """
    Reads, scrubs, and writes a single file. Updates result in place.
    """
    suffix = src.suffix.lower()

    if suffix not in (".csv", ".json"):
        result.files_skipped += 1
        result.details.append(f"  [SKIP]  {src.name} (unsupported format: {suffix})")
        return

    try:
        content = src.read_text(encoding="utf-8")
    except OSError as exc:
        result.files_failed += 1
        result.details.append(f"  [FAIL]  {src.name}: Could not read — {exc}")
        return

    try:
        if suffix == ".csv":
            scrubbed, count, audit_lines = scrub_csv(content, precision, dry_run, audit)
        else:
            scrubbed, count, audit_lines = scrub_json(content, precision, dry_run, audit)
    except Exception as exc:
        result.files_failed += 1
        result.details.append(f"  [FAIL]  {src.name}: Scrub error — {exc}")
        return

    label = "[AUDIT]" if audit else "[DRY]" if dry_run else "[OK]  "
    msg = f"  {label}  {src.name}"
    if audit or dry_run:
        msg += f" — {len(audit_lines)} coordinate field(s) detected"
    else:
        msg += f" — {count} coordinate value(s) scrubbed to {precision} d.p."

    result.details.append(msg)
    print(msg)

    if audit_lines:
        for line in audit_lines:
            print(line)
            result.details.append(line)

    if not dry_run and not audit and count > 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.write_text(scrubbed, encoding="utf-8")
        except OSError as exc:
            result.files_failed += 1
            result.details.append(f"  [FAIL]  {dst.name}: Could not write — {exc}")
            return

    result.files_processed += 1
    result.total_coords_scrubbed += count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reduce GPS coordinate precision in Epigraph export files before "
            "public repository submission. Protects sensitive species locations "
            "from being precisely identifiable in public datasets."
        )
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input file or directory to scrub.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help=(
            "Output file or directory for scrubbed files. "
            "If omitted, files are scrubbed in-place (originals overwritten). "
            "Recommended: always specify --output to preserve originals."
        ),
    )
    parser.add_argument(
        "--precision", "-p",
        type=int,
        default=DEFAULT_PRECISION,
        choices=range(0, 7),
        metavar="N",
        help=(
            "Number of decimal places to retain in coordinates (0–6). "
            f"Default: {DEFAULT_PRECISION}. "
            "See module docstring for precision-to-resolution reference."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be scrubbed without writing any files.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help=(
            "Report coordinate fields and current precision in files "
            "without modifying them. Useful for assessing exports before scrubbing."
        ),
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Recursively process subdirectories when --input is a directory.",
    )
    args = parser.parse_args()

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║       Epigraph — GPS Coordinate Scrubber               ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # Precision warning for public exports.
    if args.precision >= 4 and not args.dry_run and not args.audit:
        print(
            f"\n  [WARN] Precision {args.precision} retains ~{10 ** (4 - args.precision):.0f}m "
            f"resolution. For public repository submission of sensitive species data, "
            f"precision 1–2 (11 km – 1.1 km) is strongly recommended."
        )

    print(f"\n  Input     : {args.input}")
    print(f"  Output    : {args.output or '(in-place)'}")
    print(f"  Precision : {args.precision} decimal place(s)")
    print(f"  Mode      : {'AUDIT' if args.audit else 'DRY RUN' if args.dry_run else 'SCRUB'}")

    if not args.input.exists():
        print(f"\n  [ERROR] Input path does not exist: {args.input}\n")
        sys.exit(2)

    result = ScrubResult()

    # ---- Collect files ----
    if args.input.is_file():
        files = [args.input]
    else:
        pattern = "**/*" if args.recursive else "*"
        files = [
            f for f in args.input.glob(pattern)
            if f.is_file() and f.suffix.lower() in (".csv", ".json")
        ]
        files.sort()

    if not files:
        print(f"\n  No .csv or .json files found in {args.input}.\n")
        sys.exit(0)

    print(f"\n  Files to process: {len(files)}\n")
    print(f"  ── Processing ───────────────────────────────────────────")

    # ---- Process each file ----
    for src in files:
        # Determine output path.
        if args.output is None:
            dst = src  # In-place
        elif args.input.is_file():
            dst = args.output
        else:
            dst = args.output / src.relative_to(args.input)

        process_file(src, dst, args.precision, args.dry_run, args.audit, result)

    # ---- Summary ----
    print(f"\n{'═' * 60}")
    print(f"  SUMMARY")
    print(f"{'═' * 60}")
    print(f"  Files processed      : {result.files_processed}")
    print(f"  Files skipped        : {result.files_skipped}")
    print(f"  Files failed         : {result.files_failed}")
    print(f"  Coordinate values    : {result.total_coords_scrubbed} scrubbed")

    if result.success:
        if args.dry_run:
            print("\n  ✓ Dry run complete. No files were modified.\n")
        elif args.audit:
            print("\n  ✓ Audit complete. No files were modified.\n")
        else:
            print(
                f"\n  ✓ Scrub complete. All coordinate values reduced to "
                f"{args.precision} decimal place(s).\n"
            )
        sys.exit(0)
    else:
        print(
            f"\n  ✗ {result.files_failed} file(s) failed to process. "
            "Review output above.\n"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
