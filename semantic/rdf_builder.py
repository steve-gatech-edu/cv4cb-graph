"""
Epigraph — semantic/rdf_builder.py

Constructs an in-memory rdflib.Graph from an enriched observation payload,
serializes it to Turtle, and appends the ECO evidence code triple that
completes the semantic record.

This module implements Steps 3 and 5 of the semantic enrichment pipeline
as documented in docs/data_flow.md. Step 4 (SHACL validation) is handled
separately in shacl_validator.py and sits between the two calls to this
module — build_graph() first, then validate, then add_evidence_code().

RDF structure produced:

    Each observation becomes a sosa:Observation node connected to:

    ┌──────────────────────────────────────────────────────────────────┐
    │  ex:obs_{uuid}                                                   │
    │    a sosa:Observation                                            │
    │    sosa:madeBySensor     ex:{sensor_id}                         │
    │    sosa:resultTime       "YYYY-MM-DDTHH:MM:SS+00:00"^^xsd:dateTime│
    │    sosa:observedProperty <behavior_uri>  (MoonCAB / NBO)        │
    │    dwc:scientificName    "Sus scrofa"^^xsd:string               │
    │    prov:wasAttributedTo  ex:{model_name}                        │
    │    ex:confidenceScore    0.942^^xsd:float                       │
    │    ex:sourceType         "AI_INFERENCE"^^xsd:string             │
    │    geo:hasGeometry       ex:geo_{uuid}                          │
    │    ex:occursInBiome      <envo_uri>  (if biome present)         │
    │    ex:moseqSyllableId    12^^xsd:integer  (if MoSeq present)    │
    │    ex:moseqDurationFrames 18^^xsd:integer (if MoSeq present)    │
    │    ex:hasKeypoint        ex:kp_{uuid}_0, ex:kp_{uuid}_1, ...   │
    │    eco:hasEvidenceCode   eco:ECO_XXXXXXX  (added in step 5)     │
    │    ex:requiresActiveLearningReview  true  (if flagged)          │
    └──────────────────────────────────────────────────────────────────┘

    Geometry node:
    ┌──────────────────────────────────────────────────────────────────┐
    │  ex:geo_{uuid}                                                   │
    │    a geo:Geometry                                               │
    │    geo:asWKT "POINT(lon lat)"^^geo:wktLiteral                   │
    └──────────────────────────────────────────────────────────────────┘

    Keypoint nodes (one per landmark):
    ┌──────────────────────────────────────────────────────────────────┐
    │  ex:kp_{obs_uuid}_{index}                                        │
    │    a ex:Keypoint                                                 │
    │    ex:anatomyTerm   <uberon_uri>                                │
    │    ex:keypointName  "snout"^^xsd:string                         │
    │    ex:pixelX        312.4^^xsd:float                            │
    │    ex:pixelY        508.1^^xsd:float                            │
    │    ex:keypointLikelihood  0.97^^xsd:float                       │
    └──────────────────────────────────────────────────────────────────┘

WKT coordinate order:
    GeoSPARQL WKT uses POINT(longitude latitude) order, which is the
    opposite of the API's [latitude, longitude] input convention. The
    conversion is applied here: POINT({lon} {lat}).

URI minting:
    All local URIs use uuid4 hex fragments to guarantee global uniqueness
    across concurrent workers. The observation URI prefix ``obs_`` and
    geometry prefix ``geo_`` are stable across the codebase.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from semantic.mapping_engine import EnrichmentResult
from semantic.namespaces import (
    DWC,
    ECO,
    EX,
    GEO,
    PROV,
    SOSA,
    ECO_CODES,
    bind_all,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# WKT serialisation
# ---------------------------------------------------------------------------


def _coords_to_wkt(lat: float, lon: float) -> str:
    """
    Serialises a WGS84 coordinate pair to GeoSPARQL WKT Point notation.
    GeoSPARQL mandates POINT(longitude latitude) order.

    Args:
        lat: Latitude in decimal degrees (-90 to +90).
        lon: Longitude in decimal degrees (-180 to +180).

    Returns:
        WKT string, e.g. ``"POINT(34.6821 -2.1543)"``.
    """
    return f"POINT({lon} {lat})"


# ---------------------------------------------------------------------------
# Timestamp normalisation
# ---------------------------------------------------------------------------


def _normalise_timestamp(raw: str) -> str:
    """
    Ensures a timestamp string is UTC-aware ISO-8601 suitable for an
    xsd:dateTime literal. The API layer already normalises timestamps,
    but this provides a defensive second pass inside the worker.

    Args:
        raw: ISO-8601 string, possibly with 'Z' suffix or offset.

    Returns:
        UTC ISO-8601 string with '+00:00' offset suffix.
    """
    normalised = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalised)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        logger.warning(
            "Could not parse timestamp '%s' — using as-is in xsd:dateTime.", raw
        )
        return raw


# ---------------------------------------------------------------------------
# URI minting helpers
# ---------------------------------------------------------------------------


def _mint_uri(prefix: str) -> URIRef:
    """Mints a new globally unique URI under the EX namespace."""
    return EX[f"{prefix}_{uuid.uuid4().hex[:12]}"]


def _sensor_uri(sensor_id: str) -> URIRef:
    """
    Constructs the sosa:Sensor URI for a given sensor_id.
    Sensor URIs are deterministic (same sensor_id → same URI) so that
    Neosemantics merges repeated references to the same sensor node.
    """
    safe_id = sensor_id.replace(" ", "_").replace("/", "_")
    return EX[f"sensor_{safe_id}"]


def _model_uri(model_name: str) -> URIRef:
    """
    Constructs the prov:SoftwareAgent URI for a given model_name.
    Deterministic — same model_name → same URI for provenance merging.
    """
    safe_name = model_name.replace(" ", "_").replace("/", "_")
    return EX[f"model_{safe_name}"]


# ---------------------------------------------------------------------------
# RDF builder
# ---------------------------------------------------------------------------


class RDFBuilder:
    """
    Constructs a validated, serialized RDF Turtle string from an enriched
    observation payload.

    Typical usage inside a Celery task::

        builder = RDFBuilder()

        # Step 3: Build the graph (without evidence code).
        turtle = builder.build_graph(payload, enrichment)

        # Step 4: SHACL validation (external — see shacl_validator.py).
        # ...

        # Step 5: Append the evidence code and produce the final string.
        final_turtle = builder.add_evidence_code(
            turtle,
            obs_uri_str=turtle_obs_uri,
            source_type=payload["source_type"],
            active_learning_flagged=enrichment.active_learning.flagged,
        )

    The builder is stateless and safe to reuse across multiple observations
    within the same worker process.
    """

    def build_graph(
        self,
        payload: dict[str, Any],
        enrichment: EnrichmentResult,
    ) -> tuple[str, str]:
        """
        Constructs the core RDF graph for an observation and serializes it
        to Turtle. Does NOT include the ECO evidence code triple — that is
        appended separately after SHACL validation in ``add_evidence_code()``.

        Args:
            payload:    Validated observation dict from the Celery task queue.
            enrichment: EnrichmentResult from the mapping engine.

        Returns:
            Tuple of (turtle_string, obs_uri_string).
            The obs_uri_string is the full URI of the observation node,
            needed by ``add_evidence_code()`` to append the ECO triple.

        Raises:
            ValueError: If required payload fields are missing or malformed.
            KeyError:   If coordinates field is missing from the payload.
        """
        g = Graph()
        bind_all(g)

        # ---- Observation URI ----
        obs_uri = _mint_uri("obs")

        # ---- Sensor URI ----
        sensor_id = payload.get("sensor_id", "unknown_sensor")
        sensor_uri = _sensor_uri(sensor_id)

        # ---- Model URI ----
        model_name = payload.get("model_name", "unknown_model")
        model_uri = _model_uri(model_name)

        # ---- Core observation triples ----
        g.add((obs_uri, RDF.type, SOSA.Observation))
        g.add((obs_uri, SOSA.madeBySensor, sensor_uri))

        # Sensor node typing
        g.add((sensor_uri, RDF.type, SOSA.Sensor))

        # Timestamp
        raw_ts = payload.get("timestamp", "")
        ts_normalised = _normalise_timestamp(raw_ts)
        g.add((
            obs_uri,
            SOSA.resultTime,
            Literal(ts_normalised, datatype=XSD.dateTime),
        ))

        # Taxonomic identification (Darwin Core)
        taxon = payload.get("taxon", "")
        if taxon:
            g.add((
                obs_uri,
                DWC.scientificName,
                Literal(taxon, datatype=XSD.string),
            ))

        # Behavioral classification (MoonCAB / NBO)
        if enrichment.behavior is not None:
            g.add((
                obs_uri,
                SOSA.observedProperty,
                URIRef(enrichment.behavior.uri),
            ))
            if enrichment.behavior.is_fallback:
                logger.debug(
                    "obs=%s: behavior fell back to unclassified (input='%s')",
                    obs_uri,
                    enrichment.behavior.input_string,
                )

        # ---- Spatial geometry (GeoSPARQL) ----
        coordinates = payload.get("coordinates")
        if coordinates and len(coordinates) == 2:
            lat, lon = float(coordinates[0]), float(coordinates[1])
            geo_uri = _mint_uri("geo")
            wkt = _coords_to_wkt(lat, lon)

            g.add((obs_uri, GEO.hasGeometry, geo_uri))
            g.add((geo_uri, RDF.type, GEO.Geometry))
            g.add((
                geo_uri,
                GEO.asWKT,
                Literal(wkt, datatype=GEO.wktLiteral),
            ))
        else:
            logger.warning("obs=%s: missing or malformed coordinates field.", obs_uri)

        # ---- Biome context (ENVO) ----
        if enrichment.biome is not None:
            g.add((
                obs_uri,
                EX.occursInBiome,
                URIRef(enrichment.biome.uri),
            ))

        # ---- Provenance (PROV-O) ----
        g.add((obs_uri, PROV.wasAttributedTo, model_uri))
        g.add((model_uri, RDF.type, PROV.SoftwareAgent))

        confidence = payload.get("confidence")
        if confidence is not None:
            g.add((
                obs_uri,
                EX.confidenceScore,
                Literal(float(confidence), datatype=XSD.float),
            ))

        # Source type annotation
        source_type = payload.get("source_type", "")
        if source_type:
            g.add((
                obs_uri,
                EX.sourceType,
                Literal(source_type, datatype=XSD.string),
            ))

        # ---- Keypoint nodes (UBERON anatomy) ----
        if enrichment.keypoints:
            raw_keypoints = payload.get("keypoints") or []
            kp_lookup: dict[str, dict[str, Any]] = {
                kp.get("name", ""): kp for kp in raw_keypoints
            }

            for idx, (kp_name, anatomy_term) in enumerate(enrichment.keypoints):
                kp_uri = EX[f"kp_{obs_uri.split('_')[-1]}_{idx}"]
                raw_kp = kp_lookup.get(kp_name, {})

                g.add((obs_uri, EX.hasKeypoint, kp_uri))
                g.add((kp_uri, RDF.type, EX.Keypoint))
                g.add((
                    kp_uri,
                    EX.keypointName,
                    Literal(kp_name, datatype=XSD.string),
                ))
                g.add((
                    kp_uri,
                    EX.anatomyTerm,
                    URIRef(anatomy_term.uri),
                ))

                coords = raw_kp.get("coords")
                if coords and len(coords) == 2:
                    g.add((
                        kp_uri,
                        EX.pixelX,
                        Literal(float(coords[0]), datatype=XSD.float),
                    ))
                    g.add((
                        kp_uri,
                        EX.pixelY,
                        Literal(float(coords[1]), datatype=XSD.float),
                    ))

                likelihood = raw_kp.get("likelihood")
                if likelihood is not None:
                    g.add((
                        kp_uri,
                        EX.keypointLikelihood,
                        Literal(float(likelihood), datatype=XSD.float),
                    ))

        # ---- Keypoint-MoSeq syllable data ----
        moseq_id = payload.get("moseq_syllable_id")
        moseq_dur = payload.get("moseq_duration_frames")

        if moseq_id is not None:
            g.add((
                obs_uri,
                EX.moseqSyllableId,
                Literal(int(moseq_id), datatype=XSD.integer),
            ))
        if moseq_dur is not None:
            g.add((
                obs_uri,
                EX.moseqDurationFrames,
                Literal(int(moseq_dur), datatype=XSD.integer),
            ))

        # ---- Active learning flag ----
        if enrichment.active_learning.flagged:
            g.add((
                obs_uri,
                EX.requiresActiveLearningReview,
                Literal(True, datatype=XSD.boolean),
            ))
            # Record the minimum likelihood for dashboard display.
            if enrichment.active_learning.min_likelihood is not None:
                g.add((
                    obs_uri,
                    EX.minKeypointLikelihood,
                    Literal(
                        enrichment.active_learning.min_likelihood,
                        datatype=XSD.float,
                    ),
                ))

        # ---- Serialize ----
        turtle_str = g.serialize(format="turtle")

        logger.debug(
            "Built RDF graph for obs=%s: %d triples, sensor=%s, taxon=%s",
            obs_uri,
            len(g),
            sensor_id,
            taxon,
        )

        return turtle_str, str(obs_uri)

    def add_evidence_code(
        self,
        turtle_str: str,
        obs_uri_str: str,
        source_type: str,
        active_learning_flagged: bool,
    ) -> str:
        """
        Appends the ECO evidence code triple to an existing Turtle string.

        This is called after SHACL validation (Step 5) so the evidence code
        is part of the final committed record but was not present during the
        structural validation check.

        Evidence code assignment logic:

            BORIS_HUMAN_CURATION
                → eco:ECO_0000218  (manual assertion evidence)

            AI_INFERENCE + active_learning_flagged
                → eco:ECO_0000204  (ML curation threshold warning)

            AI_INFERENCE + all keypoints passing
                → eco:ECO_0008025  (computer vision image analysis evidence)

        Args:
            turtle_str:              The Turtle string from ``build_graph()``,
                                     as returned by SHACL validation on success.
            obs_uri_str:             The full URI string of the observation node
                                     (e.g., ``"http://Epigraph.org/data/obs_f38a7c29019b"``).
            source_type:             ``"AI_INFERENCE"`` or ``"BORIS_HUMAN_CURATION"``.
            active_learning_flagged: True if any keypoint fell below threshold.

        Returns:
            Final Turtle string with the evidence code triple appended.
        """
        # Select evidence code.
        if source_type == "BORIS_HUMAN_CURATION":
            evidence_code = ECO_CODES.MANUAL_ASSERTION
        elif active_learning_flagged:
            evidence_code = ECO_CODES.ML_THRESHOLD_WARNING
        else:
            evidence_code = ECO_CODES.COMPUTER_VISION

        # Parse the existing graph, add the triple, re-serialize.
        # Parsing ensures the evidence triple uses the same namespace bindings
        # and is not just appended as a raw string (which could break on
        # graphs that use prefix declarations the appended triple depends on).
        g = Graph()
        bind_all(g)
        g.parse(data=turtle_str, format="turtle")

        obs_uri = URIRef(obs_uri_str)
        g.add((obs_uri, ECO.hasEvidenceCode, evidence_code))

        final_turtle = g.serialize(format="turtle")

        logger.debug(
            "Evidence code %s applied to obs=%s (source=%s, al_flag=%s)",
            evidence_code,
            obs_uri_str,
            source_type,
            active_learning_flagged,
        )

        return final_turtle

    def build_validation_failure_graph(
        self,
        payload: dict[str, Any],
        error_report: str,
    ) -> str:
        """
        Constructs a minimal RDF record for a SHACL validation failure.

        This graph is written to Neo4j as an ``Epigraph__ValidationFailure``
        node so the dashboard's active learning panel can surface failed
        records for human review and resubmission.

        Args:
            payload:      The raw observation dict that failed validation.
            error_report: The SHACL violation report text.

        Returns:
            Turtle string for the failure record.
        """
        g = Graph()
        bind_all(g)

        failure_uri = _mint_uri("failure")

        g.add((failure_uri, RDF.type, EX.ValidationFailure))
        g.add((
            failure_uri,
            EX.failureTimestamp,
            Literal(
                datetime.now(timezone.utc).isoformat(),
                datatype=XSD.dateTime,
            ),
        ))

        sensor_id = payload.get("sensor_id", "")
        if sensor_id:
            g.add((
                failure_uri,
                EX.sensorId,
                Literal(sensor_id, datatype=XSD.string),
            ))

        taxon = payload.get("taxon", "")
        if taxon:
            g.add((
                failure_uri,
                DWC.scientificName,
                Literal(taxon, datatype=XSD.string),
            ))

        source_type = payload.get("source_type", "")
        if source_type:
            g.add((
                failure_uri,
                EX.sourceType,
                Literal(source_type, datatype=XSD.string),
            ))

        # Truncate error report to 4000 chars to stay within Neo4j
        # property size limits and keep the graph manageable.
        truncated_report = error_report[:4000]
        g.add((
            failure_uri,
            EX.validationErrorReport,
            Literal(truncated_report, datatype=XSD.string),
        ))

        return g.serialize(format="turtle")
