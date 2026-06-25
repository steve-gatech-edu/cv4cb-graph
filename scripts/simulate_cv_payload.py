#!/usr/bin/env python3
"""
Epigraph — scripts/simulate_cv_payload.py

Generates realistic synthetic observation payloads and submits them to the
Epigraph API gateway to verify that the full ingestion pipeline is working
end-to-end from API receipt through Celery task dispatch.

This script is the primary tool for:
  - Smoke-testing a fresh deployment after docker compose up
  - Validating that schema changes in api/models/ accept expected payload shapes
  - Generating representative graph data for dashboard development and demo
  - Benchmarking API throughput and queue depth under simulated load

Simulated payload types:
  1. AI_INFERENCE with full keypoint array and MoSeq syllable data
     Represents a complete DeepLabCut + Keypoint-MoSeq frame output.
     Includes one keypoint with likelihood below the active learning
     threshold (0.78) to exercise the ECO:0000204 code path.

  2. AI_INFERENCE with passing keypoints only
     All keypoints above threshold — exercises the clean ECO:0008025 path.

  3. AI_INFERENCE minimal (presence-only, no behavioral label)
     No behavior_label, no keypoints, no MoSeq data. Verifies that the
     minimum viable observation (species + location + timestamp) is accepted.

  4. BORIS_HUMAN_CURATION
     Simulates a BORIS ethogram export record. No keypoints. Exercises the
     ECO:0000218 code path and the BORIS_HUMAN_CURATION source_type branch.

  5. Batch submission (configurable count)
     Generates N observations and submits them via POST /v1/observations/batch
     to verify batch ingestion throughput and partial-failure handling.

  6. Invalid payload (deliberate schema violation)
     Submits a payload with a missing required field and an invalid source_type
     to verify that the API returns 422 with structured error detail.

Usage:
    # Run all scenarios against local dev stack:
    python scripts/simulate_cv_payload.py

    # Run a specific scenario:
    python scripts/simulate_cv_payload.py --scenario full_pose
    python scripts/simulate_cv_payload.py --scenario boris
    python scripts/simulate_cv_payload.py --scenario batch --count 50
    python scripts/simulate_cv_payload.py --scenario invalid

    # Target a different environment:
    python scripts/simulate_cv_payload.py --url https://api.Epigraph.org

    # Print payloads without submitting them (dry run):
    python scripts/simulate_cv_payload.py --dry-run

    # Stream continuous observations at a fixed rate (for load testing):
    python scripts/simulate_cv_payload.py --scenario stream --rate 10 --duration 30

    # Pretty-print one payload and exit:
    python scripts/simulate_cv_payload.py --scenario full_pose --print-only

Exit codes:
    0   All submitted requests received expected status codes.
    1   One or more requests received unexpected status codes.

Environment variables:
    Epigraph_API_URL    Base URL of the gateway (default: http://localhost:8000)
    Epigraph_API_KEY    API key for authentication (default: ev_live_dev_key)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# http.client used instead of requests/httpx to avoid external dependencies.
# This script must run in any environment including CI runners and field
# laptops that may only have the Python standard library available.
# ---------------------------------------------------------------------------
import http.client
import urllib.parse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_URL = os.environ.get("Epigraph_API_URL", "http://localhost:8000")
DEFAULT_KEY = os.environ.get("Epigraph_API_KEY", "ev_live_dev_key")

# SA-FARI dataset bounding box (approximate, Tanzania/Serengeti region)
# Used to generate realistic coordinate variation across simulated cameras.
_LAT_RANGE = (-3.5, -1.5)
_LON_RANGE = (33.5, 35.5)

# Camera trap identifiers for the simulated SA-FARI deployment
_SENSOR_IDS = [
    "sa_fari_cam_01", "sa_fari_cam_02", "sa_fari_cam_03",
    "sa_fari_cam_04", "sa_fari_cam_05", "sa_fari_cam_corridor_a",
    "sa_fari_cam_corridor_b", "sa_fari_cam_waterhole",
]

# Behavioral labels drawn from the behavior_map.json vocabulary
_BEHAVIOR_LABELS = [
    "rooting", "foraging", "head raised", "locomotion",
    "resting", "alert posture", "running", "feeding",
    "sniffing", "social interaction", "vigilant",
]

# MoSeq syllable IDs confirmed in the SA-FARI Sus scrofa reference run
_MOSEQ_SYLLABLES = [4, 7, 8, 12, 15, 19, 23, 31, 42, 55]

# DeepLabCut landmark names matching the SuperAnimal-Quadruped Sus scrofa config
_KEYPOINT_NAMES = [
    "snout", "left_ear", "right_ear", "left_eye", "right_eye",
    "neck", "back_mid", "tail_base", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_forepaw", "right_forepaw",
    "left_hip", "right_hip", "left_hindpaw", "right_hindpaw",
]

# Model identifiers used in provenance records
_AI_MODELS = [
    "yolov11x_sus_scrofa_v2",
    "superanimal_quadruped_sus_scrofa_v1",
    "megadetector_v5_finetuned",
]


# ---------------------------------------------------------------------------
# Payload generators
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _random_coords() -> list[float]:
    lat = round(random.uniform(*_LAT_RANGE), 6)
    lon = round(random.uniform(*_LON_RANGE), 6)
    return [lat, lon]


def _random_keypoints(
    include_low_confidence: bool = False,
    n: int = 6,
) -> list[dict[str, Any]]:
    """
    Generates a random subset of keypoints. If include_low_confidence is True,
    one keypoint will have likelihood < 0.85 to trigger active learning flagging.
    """
    names = random.sample(_KEYPOINT_NAMES, min(n, len(_KEYPOINT_NAMES)))
    keypoints = []
    for i, name in enumerate(names):
        if include_low_confidence and i == len(names) - 1:
            likelihood = round(random.uniform(0.50, 0.84), 3)
        else:
            likelihood = round(random.uniform(0.85, 0.99), 3)
        keypoints.append({
            "name": name,
            "coords": [
                round(random.uniform(50.0, 1870.0), 2),
                round(random.uniform(50.0, 1030.0), 2),
            ],
            "likelihood": likelihood,
        })
    return keypoints


def payload_full_pose(sensor_id: str | None = None) -> dict[str, Any]:
    """
    Full DeepLabCut + MoSeq + behavioral label observation.
    Includes one low-confidence keypoint to exercise ECO:0000204 path.
    """
    syllable = random.choice(_MOSEQ_SYLLABLES)
    return {
        "sensor_id": sensor_id or random.choice(_SENSOR_IDS),
        "timestamp": _now_iso(),
        "taxon": "Sus scrofa",
        "coordinates": _random_coords(),
        "behavior_label": random.choice(_BEHAVIOR_LABELS),
        "confidence": round(random.uniform(0.82, 0.99), 3),
        "model_name": random.choice(_AI_MODELS),
        "source_type": "AI_INFERENCE",
        "keypoints": _random_keypoints(include_low_confidence=True, n=8),
        "moseq_syllable_id": syllable,
        "moseq_duration_frames": random.randint(4, 45),
    }


def payload_clean_pose(sensor_id: str | None = None) -> dict[str, Any]:
    """
    Full pose data with all keypoints above confidence threshold.
    Exercises the clean ECO:0008025 path.
    """
    syllable = random.choice(_MOSEQ_SYLLABLES)
    return {
        "sensor_id": sensor_id or random.choice(_SENSOR_IDS),
        "timestamp": _now_iso(),
        "taxon": "Sus scrofa",
        "coordinates": _random_coords(),
        "behavior_label": random.choice(_BEHAVIOR_LABELS),
        "confidence": round(random.uniform(0.88, 0.99), 3),
        "model_name": random.choice(_AI_MODELS),
        "source_type": "AI_INFERENCE",
        "keypoints": _random_keypoints(include_low_confidence=False, n=6),
        "moseq_syllable_id": syllable,
        "moseq_duration_frames": random.randint(4, 45),
    }


def payload_minimal(sensor_id: str | None = None) -> dict[str, Any]:
    """
    Minimum viable observation — presence and location only.
    No behavior_label, no keypoints, no MoSeq data.
    """
    return {
        "sensor_id": sensor_id or random.choice(_SENSOR_IDS),
        "timestamp": _now_iso(),
        "taxon": "Sus scrofa",
        "coordinates": _random_coords(),
        "confidence": round(random.uniform(0.70, 0.95), 3),
        "model_name": "megadetector_v5_finetuned",
        "source_type": "AI_INFERENCE",
    }


def payload_boris(sensor_id: str | None = None) -> dict[str, Any]:
    """
    BORIS human curation record. Exercises ECO:0000218 path.
    confidence=1.0 (ground truth), no keypoints or MoSeq data.
    """
    return {
        "sensor_id": sensor_id or "sa_fari_cam_boris_session_01",
        "timestamp": _now_iso(),
        "taxon": "Sus scrofa",
        "coordinates": _random_coords(),
        "behavior_label": random.choice(_BEHAVIOR_LABELS),
        "confidence": 1.0,
        "model_name": "human_boris_ethogram_export_v3",
        "source_type": "BORIS_HUMAN_CURATION",
    }


def payload_invalid() -> dict[str, Any]:
    """
    Deliberately invalid payload for 422 verification.
    Missing required field 'sensor_id', invalid source_type value.
    """
    return {
        # sensor_id intentionally omitted
        "timestamp": _now_iso(),
        "taxon": "Sus scrofa",
        "coordinates": [-2.15, 34.68],
        "confidence": 0.88,
        "model_name": "test_model",
        "source_type": "NOT_A_VALID_SOURCE_TYPE",  # invalid enum value
    }


SCENARIO_GENERATORS = {
    "full_pose":   payload_full_pose,
    "clean_pose":  payload_clean_pose,
    "minimal":     payload_minimal,
    "boris":       payload_boris,
}


# ---------------------------------------------------------------------------
# HTTP client (stdlib only)
# ---------------------------------------------------------------------------

def _parse_url(url: str) -> tuple[str, int, str, bool]:
    """Returns (host, port, base_path, use_ssl)."""
    parsed = urllib.parse.urlparse(url)
    use_ssl = parsed.scheme == "https"
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if use_ssl else 8000)
    base_path = parsed.path.rstrip("/")
    return host, port, base_path, use_ssl


def _make_connection(host: str, port: int, use_ssl: bool):
    if use_ssl:
        return http.client.HTTPSConnection(host, port, timeout=15)
    return http.client.HTTPConnection(host, port, timeout=15)


def post_json(
    url: str,
    path: str,
    payload: Any,
    api_key: str,
) -> tuple[int, dict[str, Any]]:
    """
    Posts a JSON payload to the given path. Returns (status_code, response_body).
    """
    host, port, base_path, use_ssl = _parse_url(url)
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Epigraph-Key": api_key,
        "Content-Length": str(len(body)),
    }
    conn = _make_connection(host, port, use_ssl)
    try:
        conn.request("POST", base_path + path, body=body, headers=headers)
        response = conn.getresponse()
        status = response.status
        try:
            body_str = response.read().decode("utf-8")
            resp_body = json.loads(body_str) if body_str else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            resp_body = {"raw": body_str}
        return status, resp_body
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Scenario runners
# ---------------------------------------------------------------------------

def _print_payload(label: str, payload: Any) -> None:
    print(f"\n  Payload ({label}):")
    for line in json.dumps(payload, indent=4).splitlines():
        print(f"    {line}")


def _print_response(status: int, body: dict, expected: int) -> bool:
    icon = "✓" if status == expected else "✗"
    print(f"  {icon} Response: HTTP {status} (expected {expected})")
    if status != expected or body:
        for line in json.dumps(body, indent=4).splitlines():
            print(f"    {line}")
    return status == expected


def run_single_scenario(
    scenario: str,
    url: str,
    api_key: str,
    dry_run: bool,
    print_only: bool,
    verbose: bool,
) -> bool:
    """Runs a single named scenario. Returns True on success."""
    print(f"\n{'─' * 60}")
    print(f"  Scenario: {scenario}")
    print(f"{'─' * 60}")

    generator = SCENARIO_GENERATORS[scenario]
    payload = generator()

    if print_only or verbose:
        _print_payload(scenario, payload)

    if print_only or dry_run:
        print("  [DRY RUN] Payload printed. Not submitted.")
        return True

    status, body = post_json(url, "/v1/observation/log", payload, api_key)
    return _print_response(status, body, expected=202)


def run_invalid_scenario(
    url: str,
    api_key: str,
    dry_run: bool,
    verbose: bool,
) -> bool:
    """Submits a deliberately invalid payload and expects 422."""
    print(f"\n{'─' * 60}")
    print(f"  Scenario: invalid (expects 422 Unprocessable Entity)")
    print(f"{'─' * 60}")

    payload = payload_invalid()
    if verbose:
        _print_payload("invalid", payload)

    if dry_run:
        print("  [DRY RUN] Invalid payload printed. Not submitted.")
        return True

    status, body = post_json(url, "/v1/observation/log", payload, api_key)
    ok = _print_response(status, body, expected=422)
    if ok:
        print("  ✓ API correctly rejected the invalid payload with 422.")
    else:
        print(
            f"  ✗ Expected 422 but got {status}. "
            "Check that schema validation is active."
        )
    return ok


def run_batch_scenario(
    url: str,
    api_key: str,
    count: int,
    dry_run: bool,
    verbose: bool,
) -> bool:
    """Generates a batch of mixed observations and submits via /v1/observations/batch."""
    print(f"\n{'─' * 60}")
    print(f"  Scenario: batch ({count} observations)")
    print(f"{'─' * 60}")

    generators = list(SCENARIO_GENERATORS.values())
    batch = [random.choice(generators)() for _ in range(count)]

    # Inject one invalid record at a random position to test partial-failure handling.
    bad_idx = random.randint(0, count - 1)
    batch[bad_idx] = payload_invalid()
    print(f"  Injected 1 invalid record at batch index {bad_idx} to test partial rejection.")

    if verbose:
        print(f"\n  First payload in batch:")
        _print_payload("batch[0]", batch[0])

    if dry_run:
        print(f"  [DRY RUN] Batch of {count} payloads generated. Not submitted.")
        return True

    print(f"\n  Submitting batch of {count} observations...")
    t0 = time.perf_counter()
    status, body = post_json(url, "/v1/observations/batch", batch, api_key)
    elapsed = time.perf_counter() - t0

    ok = _print_response(status, body, expected=202)

    if ok and isinstance(body, dict):
        accepted = body.get("accepted", "?")
        rejected = body.get("rejected", "?")
        print(f"\n  Accepted : {accepted}")
        print(f"  Rejected : {rejected}")
        print(f"  Duration : {elapsed * 1000:.1f} ms")
        if isinstance(accepted, int) and isinstance(rejected, int):
            rate = accepted / elapsed if elapsed > 0 else 0
            print(f"  Rate     : {rate:.0f} obs/s")

        errors = body.get("errors", [])
        if errors:
            print(f"\n  Rejection details:")
            for err in errors[:3]:  # Show first 3 only
                print(f"    Index {err.get('index')}: {err.get('detail', [{}])[0].get('msg', '?')}")
            if len(errors) > 3:
                print(f"    ... and {len(errors) - 3} more.")

    return ok


def run_stream_scenario(
    url: str,
    api_key: str,
    rate: float,
    duration: int,
    dry_run: bool,
) -> bool:
    """
    Streams observations at a fixed rate (obs/sec) for a given duration (seconds).
    Useful for load testing the gateway and observing Celery queue depth.
    """
    print(f"\n{'─' * 60}")
    print(f"  Scenario: stream ({rate} obs/s for {duration}s)")
    print(f"{'─' * 60}")

    if dry_run:
        print(f"  [DRY RUN] Would stream {rate * duration:.0f} observations over {duration}s.")
        return True

    interval = 1.0 / rate
    target_count = math.ceil(rate * duration)
    sent = 0
    errors = 0
    t_start = time.perf_counter()
    generators = list(SCENARIO_GENERATORS.values())

    print(f"  Streaming {target_count} observations. Press Ctrl+C to stop early.\n")

    try:
        for i in range(target_count):
            loop_start = time.perf_counter()

            payload = random.choice(generators)()
            try:
                status, _ = post_json(url, "/v1/observation/log", payload, api_key)
                if status == 202:
                    sent += 1
                else:
                    errors += 1
            except Exception as exc:
                errors += 1
                if errors <= 3:
                    print(f"  [ERROR] Request failed: {exc}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

            if (i + 1) % max(1, target_count // 10) == 0:
                total_elapsed = time.perf_counter() - t_start
                actual_rate = sent / total_elapsed if total_elapsed > 0 else 0
                print(
                    f"  Progress: {i + 1}/{target_count}  "
                    f"sent={sent}  errors={errors}  "
                    f"rate={actual_rate:.1f} obs/s"
                )
    except KeyboardInterrupt:
        print("\n  Stream interrupted by user.")

    total_elapsed = time.perf_counter() - t_start
    actual_rate = sent / total_elapsed if total_elapsed > 0 else 0
    print(f"\n  Stream complete.")
    print(f"  Sent    : {sent}")
    print(f"  Errors  : {errors}")
    print(f"  Elapsed : {total_elapsed:.1f}s")
    print(f"  Rate    : {actual_rate:.1f} obs/s")
    return errors == 0


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def check_gateway_health(url: str) -> bool:
    """Checks /health before running scenarios. Returns True if healthy."""
    host, port, base_path, use_ssl = _parse_url(url)
    conn = _make_connection(host, port, use_ssl)
    try:
        conn.request("GET", base_path + "/health", headers={})
        response = conn.getresponse()
        body = json.loads(response.read().decode("utf-8"))
        if response.status == 200 and body.get("status") == "ok":
            print(
                f"  [OK]  Gateway healthy — "
                f"{body.get('service')} v{body.get('version')}"
            )
            return True
        print(
            f"  [WARN] Gateway /health returned {response.status}: {body}"
        )
        return False
    except Exception as exc:
        print(
            f"  [ERROR] Could not reach gateway at {url}: {exc}\n"
            f"          Is the stack running? Try: docker compose up"
        )
        return False
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and submit synthetic CV observation payloads to the "
            "Epigraph API gateway for end-to-end pipeline testing."
        )
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"Gateway base URL (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=DEFAULT_KEY,
        help="API key for X-Epigraph-Key header",
    )
    parser.add_argument(
        "--scenario",
        choices=["full_pose", "clean_pose", "minimal", "boris",
                 "invalid", "batch", "stream", "all"],
        default="all",
        help="Which scenario to run (default: all)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of observations for the batch scenario (default: 20)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=5.0,
        help="Observations per second for the stream scenario (default: 5.0)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=10,
        help="Duration in seconds for the stream scenario (default: 10)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and print payloads without submitting.",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Print one payload per scenario and exit immediately.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print payloads alongside response status.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible payload generation.",
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║       Epigraph — CV Pipeline Payload Simulator         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"\n  Target   : {args.url}")
    print(f"  Scenario : {args.scenario}")
    print(f"  Dry run  : {args.dry_run}")

    # ---- Health check ----
    print(f"\n  ── Gateway Health ───────────────────────────────────────")
    if not args.dry_run and not args.print_only:
        if not check_gateway_health(args.url):
            print(
                "\n  Gateway is not reachable. "
                "Run with --dry-run to generate payloads without submitting.\n"
            )
            sys.exit(1)
    else:
        print("  [SKIP] Health check skipped in dry-run / print-only mode.")

    all_passed = True

    # ---- Run selected scenario(s) ----
    single_scenarios = ["full_pose", "clean_pose", "minimal", "boris"]

    if args.scenario in single_scenarios:
        ok = run_single_scenario(
            args.scenario, args.url, args.api_key,
            args.dry_run, args.print_only, args.verbose,
        )
        all_passed = all_passed and ok

    elif args.scenario == "invalid":
        ok = run_invalid_scenario(
            args.url, args.api_key, args.dry_run, args.verbose,
        )
        all_passed = all_passed and ok

    elif args.scenario == "batch":
        ok = run_batch_scenario(
            args.url, args.api_key, args.count, args.dry_run, args.verbose,
        )
        all_passed = all_passed and ok

    elif args.scenario == "stream":
        ok = run_stream_scenario(
            args.url, args.api_key, args.rate, args.duration, args.dry_run,
        )
        all_passed = all_passed and ok

    elif args.scenario == "all":
        # Run all single scenarios
        for scenario in single_scenarios:
            ok = run_single_scenario(
                scenario, args.url, args.api_key,
                args.dry_run, args.print_only, args.verbose,
            )
            all_passed = all_passed and ok

        # Invalid payload
        ok = run_invalid_scenario(
            args.url, args.api_key, args.dry_run, args.verbose,
        )
        all_passed = all_passed and ok

        # Batch
        ok = run_batch_scenario(
            args.url, args.api_key, args.count, args.dry_run, args.verbose,
        )
        all_passed = all_passed and ok

    # ---- Summary ----
    print(f"\n{'═' * 60}")
    if all_passed:
        print("  ✓ All scenarios passed.\n")
        sys.exit(0)
    else:
        print("  ✗ One or more scenarios failed. Review output above.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
