"""
Epigraph — semantic/namespaces.py

Single source of truth for all RDF namespace declarations used across the
Epigraph semantic pipeline.

Import the ``NS`` bundle object for convenient attribute access, or import
individual namespace objects for use with rdflib Namespace term construction.

Usage:

    from semantic.namespaces import NS, SOSA, DWC, ECO, GEO, EX

    # Via bundle:
    obs_type = NS.SOSA.Observation
    sensor_type = NS.SOSA.Sensor

    # Via individual import:
    obs_uri = SOSA["Observation"]
    geo_node = GEO["Geometry"]
    eco_code = ECO["ECO_0008025"]

    # Bind all namespaces to an rdflib Graph at once:
    from semantic.namespaces import bind_all
    g = Graph()
    bind_all(g)

Namespace consistency:
    These declarations must match the prefix registrations in
    scripts/init_neo4j_schema.py (NAMESPACE_PREFIXES list) exactly.
    When Neosemantics shortens a URI to PREFIX__localname format,
    it uses the same prefix strings registered there. Mismatches
    between the rdflib prefixes here and the n10s-registered prefixes
    will produce inconsistent node label naming in the graph.

Adding a namespace:
    1. Add a module-level Namespace constant below.
    2. Add it to the _ALL_NAMESPACES dict.
    3. Add it as an attribute of the NamespaceBundle class.
    4. Add the corresponding entry to NAMESPACE_PREFIXES in
       scripts/init_neo4j_schema.py.
    5. Run scripts/seed_ontology_maps.py to confirm no downstream
       map files are affected.
"""

from __future__ import annotations

from rdflib import Graph, Namespace
from rdflib.namespace import OWL, RDF, RDFS, XSD

# ---------------------------------------------------------------------------
# W3C core standards
# ---------------------------------------------------------------------------

SOSA = Namespace("http://www.w3.org/ns/sosa/")
SSN = Namespace("http://www.w3.org/ns/ssn/")
PROV = Namespace("http://www.w3.org/ns/prov#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
SH = Namespace("http://www.w3.org/ns/shacl#")

# ---------------------------------------------------------------------------
# Biodiversity standards
# ---------------------------------------------------------------------------

DWC = Namespace("http://rs.tdwg.org/dwc/terms/")
DWCIRI = Namespace("http://rs.tdwg.org/dwc/iri/")

# ---------------------------------------------------------------------------
# OBO Foundry ontologies
# ---------------------------------------------------------------------------

# Behavioral ontologies
MCAB = Namespace("http://purl.obolibrary.org/obo/MCAB_")
NBO = Namespace("http://purl.obolibrary.org/obo/NBO_")

# Anatomy and traits
UBERON = Namespace("http://purl.obolibrary.org/obo/UBERON_")
OBA = Namespace("http://purl.obolibrary.org/obo/OBA_")

# Environmental and ecological
ENVO = Namespace("http://purl.obolibrary.org/obo/ENVO_")
PCO = Namespace("http://purl.obolibrary.org/obo/PCO_")

# Evidence and provenance
ECO = Namespace("http://purl.obolibrary.org/obo/ECO_")

# ---------------------------------------------------------------------------
# Geospatial
# ---------------------------------------------------------------------------

GEO = Namespace("http://www.opengis.net/ont/geosparql#")
GEOF = Namespace("http://www.opengis.net/def/function/geosparql/")

# ---------------------------------------------------------------------------
# Earth and climate
# ---------------------------------------------------------------------------

SWEET = Namespace("http://sweetontology.net/")

# ---------------------------------------------------------------------------
# Epigraph local data namespace
# All observation, geometry, sensor, and agent URIs are minted here.
# Use EX["local_id"] to construct URIs for local entities.
# ---------------------------------------------------------------------------

EX = Namespace("http://Epigraph.org/data/")

# ---------------------------------------------------------------------------
# Well-known ECO evidence code URIs
# Defined as constants here so the rdf_builder and any future consumers
# can reference them without hardcoding URI strings.
# ---------------------------------------------------------------------------


class EcoEvidenceCodes:
    """
    Evidence and Conclusion Ontology (ECO) codes used by Epigraph.

    These are rdflib URIRef objects constructed from the ECO namespace.
    They are intentionally defined as class attributes so consuming code
    can do:

        from semantic.namespaces import ECO_CODES
        g.add((obs_uri, ECO.hasEvidenceCode, ECO_CODES.COMPUTER_VISION))
    """

    # Computer vision image analysis evidence
    # Applied to AI_INFERENCE observations where all keypoints pass threshold.
    COMPUTER_VISION = ECO["ECO_0008025"]

    # Machine learning curation threshold warning evidence
    # Applied to AI_INFERENCE observations where any keypoint likelihood
    # falls below the configured KEYPOINT_CONFIDENCE_THRESHOLD.
    ML_THRESHOLD_WARNING = ECO["ECO_0000204"]

    # Manual assertion evidence
    # Applied to BORIS_HUMAN_CURATION observations.
    MANUAL_ASSERTION = ECO["ECO_0000218"]

    # Automated combinatorial evidence
    # Applied to AI_INFERENCE observations with no keypoint data.
    AUTOMATED_COMBINATORIAL = ECO["ECO_0000203"]

    # Computational model evidence
    # Applied to GDS-predicted links written back to the graph.
    COMPUTATIONAL_MODEL = ECO["ECO_0000322"]


ECO_CODES = EcoEvidenceCodes()

# ---------------------------------------------------------------------------
# Well-known fallback URIs
# Used by the mapping engine when no vocabulary match is found.
# ---------------------------------------------------------------------------


class FallbackURIs:
    """
    Fallback ontology URIs applied when the fuzzy resolver finds no match
    above the WRatio threshold. These match the fallback_uri declared in
    the JSON mapping files and are used as literal URIRef objects in triples.
    """

    # Unclassified behavior (MoonCAB placeholder)
    BEHAVIOR = MCAB["0000000"]

    # General habitat (ENVO fallback)
    BIOME = ENVO["00000428"]

    # General anatomical entity (UBERON fallback)
    ANATOMY = UBERON["0001062"]


FALLBACKS = FallbackURIs()

# ---------------------------------------------------------------------------
# Namespace prefix → Namespace object mapping
# Used by bind_all() to register all prefixes on an rdflib Graph.
# Must stay in sync with NAMESPACE_PREFIXES in scripts/init_neo4j_schema.py.
# ---------------------------------------------------------------------------

_ALL_NAMESPACES: dict[str, Namespace] = {
    "sosa":   SOSA,
    "ssn":    SSN,
    "prov":   PROV,
    "skos":   SKOS,
    "sh":     SH,
    "xsd":    XSD,
    "rdf":    RDF,
    "rdfs":   RDFS,
    "owl":    OWL,
    "dwc":    DWC,
    "dwciri": DWCIRI,
    "mcab":   MCAB,
    "nbo":    NBO,
    "uberon": UBERON,
    "oba":    OBA,
    "envo":   ENVO,
    "pco":    PCO,
    "eco":    ECO,
    "geo":    GEO,
    "geof":   GEOF,
    "sweet":  SWEET,
    "ex":     EX,
}


def bind_all(graph: Graph) -> None:
    """
    Binds all Epigraph namespace prefixes to an rdflib Graph.

    Call this after constructing a new Graph to ensure that serialized
    Turtle output uses short prefixes rather than full URIs. This makes
    the Turtle strings more readable in logs, audits, and peer-review
    data manifests.

    Args:
        graph: The rdflib.Graph instance to bind namespaces to.

    Example:
        from rdflib import Graph
        from semantic.namespaces import bind_all

        g = Graph()
        bind_all(g)
        # g.serialize(format="turtle") will now use short prefixes.
    """
    for prefix, namespace in _ALL_NAMESPACES.items():
        graph.bind(prefix, namespace, override=True)


# ---------------------------------------------------------------------------
# Convenience bundle — access all namespaces via a single import
# ---------------------------------------------------------------------------


class NamespaceBundle:
    """
    Attribute-access bundle providing all Epigraph namespace objects
    under a single import name.

    Usage:
        from semantic.namespaces import NS

        obs_class   = NS.SOSA.Observation
        sensor_cls  = NS.SOSA.Sensor
        eco_code    = NS.ECO["ECO_0008025"]
        local_uri   = NS.EX["obs_abc123"]
    """

    # W3C core
    SOSA   = SOSA
    SSN    = SSN
    PROV   = PROV
    SKOS   = SKOS
    SH     = SH
    XSD    = XSD
    RDF    = RDF
    RDFS   = RDFS
    OWL    = OWL

    # Biodiversity
    DWC    = DWC
    DWCIRI = DWCIRI

    # OBO Foundry
    MCAB   = MCAB
    NBO    = NBO
    UBERON = UBERON
    OBA    = OBA
    ENVO   = ENVO
    PCO    = PCO
    ECO    = ECO

    # Geospatial
    GEO    = GEO
    GEOF   = GEOF

    # Climate
    SWEET  = SWEET

    # Local
    EX     = EX

    # Pre-built constant collections
    ECO_CODES = ECO_CODES
    FALLBACKS  = FALLBACKS


NS = NamespaceBundle()
