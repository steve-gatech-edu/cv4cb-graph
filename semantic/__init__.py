"""
Epigraph — semantic/ package

The semantic enrichment engine. This package is the intellectual core of
Epigraph. It receives raw, validated observation payloads from the Celery
worker layer and transforms them into structured, ontologically grounded
RDF knowledge graph triples that are ready for storage and cross-study query.

The enrichment pipeline executes five steps in strict order:

    1. Fuzzy behavior resolution   mapping_engine.py
       Free-text behavioral labels → OBO Foundry URIs (MoonCAB / NBO)

    2. Active learning evaluation  mapping_engine.py
       DeepLabCut keypoint likelihoods → ECO evidence tier decision

    3. RDF graph construction      rdf_builder.py
       Enriched payload dict → in-memory rdflib.Graph → Turtle string

    4. SHACL validation            shacl_validator.py
       Turtle string → PySHACL constraint check → pass or structured error

    5. Evidence code assignment    rdf_builder.py (called with evidence tier)
       source_type + active_learning_flag → ECO:XXXXXXX triple appended

All namespace declarations are centralized in namespaces.py. Import from
there rather than redeclaring namespace objects in individual modules.

Public API (import these from consuming modules):

    from semantic.namespaces import NS
    from semantic.mapping_engine import MappingEngine, EnrichmentResult
    from semantic.rdf_builder import RDFBuilder
    from semantic.shacl_validator import SHACLValidator, ValidationResult
"""

__version__ = "1.0.0"
