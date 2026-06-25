"""
Epigraph — integrations/ecoscope/exporter.py

Queries the Neo4j knowledge graph and returns data structures compatible
with the Ecoscope wildlife movement analysis library.

About Ecoscope:
    Ecoscope (https://github.com/wildlife-dynamics/ecoscope) is an open-source
    Python library for wildlife movement analysis built on GeoPandas, Shapely,
    and MovingPandas. It provides:
      - Relocations:  A GeoDataFrame of GPS fix points for one or more animals,
                      used as the base data structure for all analysis.
      - Trajectory:   A GeoDataFrame of LineString segments between relocations,
                      with speed, heading, and step-length columns computed.
      - Home range estimation (MCP, KDE)
      - Environmental covariate extraction (NDVI, land cover, etc.)

    Epigraph observations mapped to Ecoscope Relocations allow analysts to:
      - Calculate movement metrics (speed, tortuosity, step length) per behavioral state
      - Estimate home range boundaries per behavior class or evidence tier
      - Correlate behavioral shifts with ENVO biome boundaries
      - Produce diurnal (day/night) and seasonal behavioral frequency charts

    Ecoscope documentation: https://ecoscope.readthedocs.io/

Integration approach:
    The EcoscopeExporter queries Neo4j directly via Neo4jClient and returns
    either raw pandas DataFrames (when GeoPandas/Ecoscope are not installed)
    or fully typed Ecoscope Relocations GeoDataFrames when they are available.

    The exporter uses graceful degradation — if Ecoscope or GeoPandas are not
    installed, it returns a plain dict-list that can still be used for basic
    analysis or fed into a downstream Ecoscope instance.

    Ecoscope Relocations require:
      - geometry column:  Shapely Point geometries (lon, lat), CRS EPSG:4326
      - groupby_col:      Column for grouping (typically individual ID or taxon)
      - time column:      Timezone-aware datetime64 column named 'time'

WKT coordinate order:
    Epigraph stores geometry as POINT(longitude latitude) (GeoSPARQL order).
    Ecoscope expects Point(longitude, latitude) (same order). The exporter
    parses WKT correctly without coordinate swapping.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

try:
    import geopandas as gpd
    from shapely.geometry import Point
    _GEOPANDAS_AVAILABLE = True
except ImportError:
    _GEOPANDAS_AVAILABLE = False

try:
    import ecoscope  # noqa: F401
    _ECOSCOPE_AVAILABLE = True
except ImportError:
    _ECOSCOPE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Cypher queries
# ---------------------------------------------------------------------------

_QUERY_RELOCATIONS = """
MATCH (obs:SOSA__Observation)
OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(behavior:Resource)
OPTIONAL MATCH (obs)-[:GEO__hasGeometry]->(geo:Resource)
OPTIONAL MATCH (obs)-[:ECO__hasEvidenceCode]->(evidence:Resource)
OPTIONAL MATCH (obs)-[:PROV__wasAttributedTo]->(agent:Resource)
OPTIONAL MATCH (obs)-[:EX__occursInBiome]->(biome:Resource)
OPTIONAL MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs)
WHERE ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
  AND ($sensor_id IS NULL OR sensor.uri ENDS WITH $sensor_id)
  AND ($since IS NULL OR obs.sosa__resultTime >= $since)
  AND ($until IS NULL OR obs.sosa__resultTime <= $until)
  AND ($source_type IS NULL OR obs.EX__sourceType = $source_type)
RETURN
    obs.uri                        AS obs_uri,
    obs.DWC__scientificName        AS taxon,
    obs.sosa__resultTime           AS timestamp,
    obs.EX__sourceType             AS source_type,
    obs.EX__confidenceScore        AS confidence,
    obs.EX__moseqSyllableId        AS moseq_syllable_id,
    obs.EX__requiresActiveLearningReview AS active_learning_flagged,
    geo.geo__asWKT                 AS wkt,
    behavior.uri                   AS behavior_uri,
    biome.uri                      AS biome_uri,
    evidence.uri                   AS evidence_code,
    agent.uri                      AS model_uri,
    sensor.uri                     AS sensor_uri
ORDER BY obs.sosa__resultTime ASC
LIMIT $limit
"""

_QUERY_BEHAVIORAL_EVENTS = """
MATCH (ev:Epigraph__BehavioralEvent)-[:EX__macroBehaviorConcept]->(behavior:Resource)
WHERE ($taxon IS NULL OR ev.taxon = $taxon)
RETURN
    ev.uri                          AS event_uri,
    ev.taxon                        AS taxon,
    ev.startTime                    AS start_time,
    ev.endTime                      AS end_time,
    ev.durationSeconds              AS duration_seconds,
    ev.totalSyllableComponentsCount AS syllable_count,
    behavior.uri                    AS behavior_uri
ORDER BY ev.startTime ASC
LIMIT $limit
"""

# ---------------------------------------------------------------------------
# WKT parsing helper
# ---------------------------------------------------------------------------

_WKT_POINT_RE = re.compile(
    r"POINT\s*\(\s*([+-]?\d+\.?\d*)\s+([+-]?\d+\.?\d*)\s*\)",
    re.IGNORECASE,
)


def _parse_wkt_point(wkt: str | None) -> tuple[float, float] | None:
    """
    Parses a GeoSPARQL WKT POINT string to (longitude, latitude).
    Returns None if the string is None or unparseable.
    """
    if not wkt:
        return None
    match = _WKT_POINT_RE.match(wkt.strip())
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


class EcoscopeExporter:
    """
    Queries the Epigraph Neo4j graph and returns data in formats compatible
    with the Ecoscope wildlife movement analysis library.

    Args:
        neo4j_client: An initialised Neo4jClient instance. If None, creates
                      a new client using environment variables.

    Example::

        exporter = EcoscopeExporter()

        # Get a GeoPandas GeoDataFrame of all Sus scrofa relocations
        gdf = exporter.get_relocations(taxon="Sus scrofa", limit=5000)

        # Pass directly to Ecoscope Trajectory computation
        if _ECOSCOPE_AVAILABLE:
            trajectories = ecoscope.base.Trajectory.from_relocations(gdf)

        # Get macro-behavioral event summary
        events_df = exporter.get_behavioral_events(taxon="Sus scrofa")
    """

    def __init__(self, neo4j_client=None) -> None:
        if neo4j_client is not None:
            self._client = neo4j_client
        else:
            from graph.neo4j_client import Neo4jClient
            self._client = Neo4jClient()

    def get_relocations(
        self,
        taxon: str | None = None,
        sensor_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        source_type: str | None = None,
        limit: int = 10_000,
    ):
        """
        Returns observation relocations as a GeoPandas GeoDataFrame or
        plain list of dicts (if GeoPandas is not installed).

        The returned GeoDataFrame is structured to match Ecoscope's
        Relocations expectations:
          - geometry column:  Shapely Point(lon, lat), CRS EPSG:4326
          - time column:      timezone-aware datetime64[ns, UTC]
          - groupby_col:      'taxon' (use for per-species analysis)

        Args:
            taxon:       Filter to a specific scientific name.
            sensor_id:   Filter to a specific sensor (partial URI match).
            since:       ISO-8601 start of time range filter.
            until:       ISO-8601 end of time range filter.
            source_type: Filter to 'AI_INFERENCE' or 'BORIS_HUMAN_CURATION'.
            limit:       Maximum number of records to return.

        Returns:
            GeoPandas GeoDataFrame if geopandas is installed, else list of dicts.
            Records with no geometry are excluded.
        """
        try:
            with self._client._read_session() as session:
                records = session.run(
                    _QUERY_RELOCATIONS,
                    taxon=taxon,
                    sensor_id=sensor_id,
                    since=since,
                    until=until,
                    source_type=source_type,
                    limit=limit,
                ).data()
        except Exception as exc:
            logger.error("get_relocations query failed: %s", exc)
            return [] if not _GEOPANDAS_AVAILABLE else gpd.GeoDataFrame()

        if not records:
            logger.info("get_relocations: no records found for taxon=%s", taxon)
            return [] if not _GEOPANDAS_AVAILABLE else gpd.GeoDataFrame()

        # Filter out records with no geometry
        parsed: list[dict[str, Any]] = []
        skipped = 0
        for rec in records:
            coords = _parse_wkt_point(rec.get("wkt"))
            if coords is None:
                skipped += 1
                continue
            lon, lat = coords
            row: dict[str, Any] = {
                "obs_uri":              rec.get("obs_uri", ""),
                "taxon":                rec.get("taxon", ""),
                "timestamp":            rec.get("timestamp", ""),
                "source_type":          rec.get("source_type", ""),
                "confidence":           rec.get("confidence"),
                "moseq_syllable_id":    rec.get("moseq_syllable_id"),
                "active_learning":      rec.get("active_learning_flagged", False),
                "behavior_uri":         rec.get("behavior_uri", ""),
                "biome_uri":            rec.get("biome_uri", ""),
                "evidence_code":        rec.get("evidence_code", ""),
                "model_uri":            rec.get("model_uri", ""),
                "sensor_uri":           rec.get("sensor_uri", ""),
                "longitude":            lon,
                "latitude":             lat,
            }
            # Derive short labels for dashboard use
            if row["behavior_uri"]:
                row["behavior_label"] = row["behavior_uri"].split("_")[-1]
            if row["model_uri"]:
                row["model_name"] = row["model_uri"].split("/")[-1]
            parsed.append(row)

        if skipped:
            logger.warning(
                "get_relocations: skipped %d records with no geometry.", skipped
            )

        if not _GEOPANDAS_AVAILABLE or not _PANDAS_AVAILABLE:
            logger.warning(
                "geopandas/pandas not installed — returning list of dicts. "
                "Install with: pip install geopandas ecoscope"
            )
            return parsed

        # Build GeoDataFrame
        import pandas as pd
        import geopandas as gpd
        from shapely.geometry import Point

        df = pd.DataFrame(parsed)

        # Parse timestamps to timezone-aware UTC datetime
        df["time"] = pd.to_datetime(
            df["timestamp"], utc=True, errors="coerce"
        )
        df = df.dropna(subset=["time"])

        geometries = [
            Point(row["longitude"], row["latitude"])
            for _, row in df.iterrows()
        ]

        gdf = gpd.GeoDataFrame(df, geometry=geometries, crs="EPSG:4326")

        logger.info(
            "get_relocations: returned %d records for taxon=%s", len(gdf), taxon
        )
        return gdf

    def get_behavioral_events(
        self,
        taxon: str | None = None,
        limit: int = 1_000,
    ):
        """
        Returns macro-behavioral event records as a pandas DataFrame.

        These are the Epigraph__BehavioralEvent nodes materialized by the
        syllable clustering pipeline (cluster_syllables.cypher). Each row
        represents a continuous behavioral sequence rather than a single frame.

        Args:
            taxon:  Filter to a specific scientific name.
            limit:  Maximum number of records to return.

        Returns:
            pandas DataFrame if pandas is installed, else list of dicts.
        """
        try:
            with self._client._read_session() as session:
                records = session.run(
                    _QUERY_BEHAVIORAL_EVENTS,
                    taxon=taxon,
                    limit=limit,
                ).data()
        except Exception as exc:
            logger.error("get_behavioral_events query failed: %s", exc)
            return []

        if not _PANDAS_AVAILABLE:
            return records

        import pandas as pd
        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
        df["end_time"] = pd.to_datetime(df["end_time"], utc=True, errors="coerce")

        # Derive short behavior label from URI
        if "behavior_uri" in df.columns:
            df["behavior_label"] = df["behavior_uri"].apply(
                lambda u: u.split("_")[-1] if isinstance(u, str) and u else ""
            )

        logger.info(
            "get_behavioral_events: returned %d events for taxon=%s",
            len(df), taxon,
        )
        return df

    def get_syllable_distribution(
        self,
        taxon: str | None = None,
        limit: int = 10_000,
    ) -> dict[int, int]:
        """
        Returns a frequency count of MoSeq syllable IDs for dashboard charting.

        Args:
            taxon:  Filter to a specific scientific name.
            limit:  Maximum observations to count over.

        Returns:
            Dict mapping syllable_id (int) → occurrence_count (int),
            sorted descending by count.
        """
        query = """
        MATCH (obs:SOSA__Observation)
        WHERE obs.EX__moseqSyllableId IS NOT NULL
          AND ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
        RETURN obs.EX__moseqSyllableId AS syllable_id, count(*) AS count
        ORDER BY count DESC
        LIMIT $limit
        """
        try:
            with self._client._read_session() as session:
                records = session.run(query, taxon=taxon, limit=limit).data()
        except Exception as exc:
            logger.error("get_syllable_distribution query failed: %s", exc)
            return {}

        return {
            int(r["syllable_id"]): int(r["count"])
            for r in records
            if r.get("syllable_id") is not None
        }

    def get_summary_metrics(self, taxon: str | None = None) -> dict[str, Any]:
        """
        Returns a summary metrics dict for the dashboard KPI panel.

        Args:
            taxon: Filter to a specific scientific name.

        Returns:
            Dict with keys: total_observations, mean_confidence,
            active_learning_count, boris_count, unique_behaviors,
            unique_sensors, earliest_observation, latest_observation.
        """
        query = """
        MATCH (obs:SOSA__Observation)
        WHERE ($taxon IS NULL OR obs.DWC__scientificName = $taxon)
        OPTIONAL MATCH (obs)-[:SOSA__observedProperty]->(b:Resource)
        OPTIONAL MATCH (sensor:Resource)<-[:SOSA__madeBySensor]-(obs)
        RETURN
            count(obs)                                                   AS total_obs,
            avg(obs.EX__confidenceScore)                                 AS mean_confidence,
            sum(CASE WHEN obs.EX__requiresActiveLearningReview = true
                THEN 1 ELSE 0 END)                                       AS al_count,
            sum(CASE WHEN obs.EX__sourceType = 'BORIS_HUMAN_CURATION'
                THEN 1 ELSE 0 END)                                       AS boris_count,
            count(DISTINCT b.uri)                                        AS unique_behaviors,
            count(DISTINCT sensor.uri)                                   AS unique_sensors,
            min(obs.sosa__resultTime)                                    AS earliest,
            max(obs.sosa__resultTime)                                    AS latest
        """
        try:
            with self._client._read_session() as session:
                record = session.run(query, taxon=taxon).single()
        except Exception as exc:
            logger.error("get_summary_metrics query failed: %s", exc)
            return {}

        if not record:
            return {}

        return {
            "total_observations":   record.get("total_obs", 0),
            "mean_confidence":      round(float(record.get("mean_confidence") or 0.0), 4),
            "active_learning_count": record.get("al_count", 0),
            "boris_count":          record.get("boris_count", 0),
            "unique_behaviors":     record.get("unique_behaviors", 0),
            "unique_sensors":       record.get("unique_sensors", 0),
            "earliest_observation": record.get("earliest"),
            "latest_observation":   record.get("latest"),
        }
