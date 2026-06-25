"""
Epigraph — dashboard/components/map_view.py

Folium-based interactive map component for the Epigraph dashboard.

Renders observation pins colored by behavioral classification confidence
and active learning status, with Ecoscope trajectory polylines computed
from chronologically ordered relocations per sensor.

Pin color coding:
    🔴 Red      Confidence < threshold OR active_learning = True
                Requires human review — surfaced in the AL review panel
    🟡 Yellow   Confidence 0.70–0.84 (borderline, not flagged for review)
    🟢 Green    Confidence ≥ 0.85, no active learning flag — clean record
    🔵 Blue     BORIS_HUMAN_CURATION records (human ground truth)

Trajectory lines:
    When the GeoDataFrame contains ≥ 2 sequential relocations per sensor,
    Ecoscope computes movement trajectories (LineString geometries with speed
    and heading columns). These are rendered as blue polylines on the map with
    speed shown in the hover tooltip.

    Trajectory computation requires the 'ecoscope' and 'movingpandas' packages.
    If unavailable, the map renders pins only without trajectory lines.

Popup content:
    Each pin popup includes: taxon, timestamp, behavior URI, behavioral concept
    short label, model confidence, ECO evidence code, MoSeq syllable ID, and
    the observation URI for cross-referencing with the graph.

Usage:
    from dashboard.components.map_view import render_map
    render_map(gdf, confidence_threshold=0.85)
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    import streamlit as st
    _ST = True
except ImportError:
    _ST = False

try:
    import folium
    from folium import plugins as folium_plugins
    _FOLIUM = True
except ImportError:
    _FOLIUM = False

try:
    from streamlit_folium import st_folium
    _ST_FOLIUM = True
except ImportError:
    _ST_FOLIUM = False

try:
    import pandas as pd
    import geopandas as gpd
    _GEO = True
except ImportError:
    _GEO = False

try:
    import ecoscope
    _ECOSCOPE = True
except ImportError:
    _ECOSCOPE = False

# ---------------------------------------------------------------------------
# Pin color logic
# ---------------------------------------------------------------------------

_CONFIDENCE_THRESHOLD = 0.85


def _pin_color(row: Any, threshold: float = _CONFIDENCE_THRESHOLD) -> str:
    """
    Determines Folium CircleMarker color from observation properties.

    Priority order:
        1. BORIS human curation → blue
        2. Active learning flag → red
        3. Confidence < threshold → red
        4. Confidence 0.70–0.84 → orange
        5. Confidence ≥ threshold, no flag → green
    """
    source_type = getattr(row, "source_type", "") or ""
    if source_type == "BORIS_HUMAN_CURATION":
        return "#2196F3"  # Blue

    active_learning = getattr(row, "active_learning", False)
    confidence = getattr(row, "confidence", None)

    if active_learning:
        return "#F44336"  # Red

    if confidence is not None:
        try:
            conf_float = float(confidence)
            if conf_float < threshold:
                return "#F44336"  # Red
            if conf_float < 0.85:
                return "#FF9800"  # Orange
        except (TypeError, ValueError):
            pass

    return "#4CAF50"  # Green


def _popup_html(row: Any) -> str:
    """Constructs the HTML popup content for a map pin."""
    obs_uri = getattr(row, "obs_uri", "") or ""
    taxon = getattr(row, "taxon", "") or "Unknown"
    timestamp = getattr(row, "timestamp", "") or ""
    behavior_uri = getattr(row, "behavior_uri", "") or ""
    behavior_label = getattr(row, "behavior_label", behavior_uri.split("_")[-1] if behavior_uri else "")
    confidence = getattr(row, "confidence", None)
    conf_str = f"{float(confidence):.3f}" if confidence is not None else "—"
    evidence = getattr(row, "evidence_code", "") or ""
    evidence_short = evidence.split("ECO_")[-1] if "ECO_" in evidence else evidence
    moseq = getattr(row, "moseq_syllable_id", None)
    source_type = getattr(row, "source_type", "") or ""
    al_flag = getattr(row, "active_learning", False)

    rows = [
        ("Species",     taxon),
        ("Timestamp",   timestamp[:19].replace("T", " ") if timestamp else "—"),
        ("Behavior",    behavior_label or "—"),
        ("Confidence",  conf_str),
        ("ECO Code",    evidence_short or "—"),
        ("Source",      source_type.replace("_", " ").title()),
    ]
    if moseq is not None:
        rows.append(("MoSeq State", str(moseq)))
    if al_flag:
        rows.append(("⚠️ Review", "Active learning flagged"))

    table_rows = "\n".join(
        f"<tr><td style='color:#888;padding-right:8px;'>{k}</td>"
        f"<td><b>{v}</b></td></tr>"
        for k, v in rows
    )

    obs_id = obs_uri.split("/")[-1] if obs_uri else ""
    return f"""
    <div style='font-family:sans-serif;font-size:13px;min-width:220px;'>
        <b style='font-size:14px;'>{taxon}</b><br/>
        <table style='margin-top:6px;border-collapse:collapse;'>
            {table_rows}
        </table>
        <div style='margin-top:6px;font-size:11px;color:#aaa;word-break:break-all;'>
            {obs_id}
        </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Trajectory computation
# ---------------------------------------------------------------------------


def _compute_trajectories(gdf):
    """
    Attempts to compute Ecoscope Trajectory objects from a Relocations GDF.
    Returns the trajectory GDF or None if computation fails.
    """
    if not _ECOSCOPE or not _GEO:
        return None

    try:
        if len(gdf) < 2:
            return None

        # Ecoscope requires a 'time' column (timezone-aware datetime64)
        if "time" not in gdf.columns:
            if "timestamp" in gdf.columns:
                import pandas as pd
                gdf = gdf.copy()
                gdf["time"] = pd.to_datetime(gdf["timestamp"], utc=True, errors="coerce")
            else:
                return None

        gdf = gdf.dropna(subset=["time"])
        if len(gdf) < 2:
            return None

        trajectories = ecoscope.base.Trajectory.from_relocations(gdf)
        return trajectories

    except Exception as exc:
        logger.debug("Trajectory computation failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------


def render_map(
    gdf,
    confidence_threshold: float = _CONFIDENCE_THRESHOLD,
    title: str = "🗺️ Observation Map",
    height: int = 550,
    show_trajectories: bool = True,
    filter_active_learning_only: bool = False,
) -> None:
    """
    Renders the interactive Folium observation map in Streamlit.

    Args:
        gdf:                      GeoPandas GeoDataFrame from load_relocations().
                                  Also accepts a list of dicts (fallback when
                                  GeoPandas is not installed).
        confidence_threshold:     Threshold below which pins are colored red.
        title:                    Section heading string.
        height:                   Map height in pixels.
        show_trajectories:        Whether to compute and render trajectory lines.
        filter_active_learning_only: If True, render only flagged pins.
    """
    if not _ST:
        return

    st.subheader(title)

    # ---- Guard: no data ----
    if gdf is None or (hasattr(gdf, "__len__") and len(gdf) == 0):
        st.info(
            "No observation records with spatial data found. "
            "Submit observations with coordinates to populate the map."
        )
        return

    if not _FOLIUM or not _ST_FOLIUM:
        st.warning(
            "Folium and streamlit-folium are required for map rendering. "
            "Install with: `pip install folium streamlit-folium`"
        )
        return

    # ---- Convert list of dicts fallback to GDF-like structure ----
    if isinstance(gdf, list):
        if not _GEO:
            st.warning("GeoPandas not installed — map rendering requires GeoPandas.")
            return
        try:
            import pandas as pd
            from shapely.geometry import Point
            df = pd.DataFrame(gdf)
            gdf = gpd.GeoDataFrame(
                df,
                geometry=[Point(r.get("longitude", 0), r.get("latitude", 0)) for r in gdf],
                crs="EPSG:4326",
            )
            gdf["time"] = pd.to_datetime(gdf.get("timestamp", pd.Series()), utc=True, errors="coerce")
        except Exception as exc:
            st.error(f"Could not convert data to map format: {exc}")
            return

    # ---- Optional active learning filter ----
    display_gdf = gdf
    if filter_active_learning_only and "active_learning" in gdf.columns:
        display_gdf = gdf[gdf["active_learning"] == True]
        if len(display_gdf) == 0:
            st.success("✓ No active learning flags in the current filter selection.")
            return

    # ---- Map center ----
    try:
        center_lat = float(display_gdf.geometry.y.mean())
        center_lon = float(display_gdf.geometry.x.mean())
    except Exception:
        center_lat, center_lon = 0.0, 0.0

    # ---- Build Folium map ----
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles="CartoDB positron",
    )

    # ---- Trajectory lines ----
    if show_trajectories and _ECOSCOPE:
        trajectories = _compute_trajectories(display_gdf)
        if trajectories is not None and len(trajectories) > 0:
            try:
                for _, traj_row in trajectories.iterrows():
                    coords = [(pt[1], pt[0]) for pt in traj_row.geometry.coords]
                    speed_kmh = float(traj_row.get("speed", 0) or 0) * 3.6
                    folium.PolyLine(
                        locations=coords,
                        color="#1565C0",
                        weight=2,
                        opacity=0.6,
                        tooltip=f"Speed: {speed_kmh:.1f} km/h",
                    ).add_to(m)
                st.caption(f"📍 {len(trajectories):,} trajectory segments rendered.")
            except Exception as exc:
                logger.debug("Trajectory rendering failed: %s", exc)

    # ---- Observation pins ----
    pin_counts = {"green": 0, "orange": 0, "red": 0, "blue": 0}
    color_map = {"#4CAF50": "green", "#FF9800": "orange",
                 "#F44336": "red",  "#2196F3": "blue"}

    for _, row in display_gdf.iterrows():
        try:
            lat = float(row.geometry.y)
            lon = float(row.geometry.x)
            if lat == 0.0 and lon == 0.0:
                continue
        except Exception:
            continue

        color = _pin_color(row, threshold=confidence_threshold)
        pin_counts[color_map.get(color, "green")] += 1

        popup = folium.Popup(
            folium.IFrame(html=_popup_html(row), width=260, height=200),
            max_width=280,
        )

        folium.CircleMarker(
            location=[lat, lon],
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            weight=1.5,
            popup=popup,
        ).add_to(m)

    # ---- Render in Streamlit ----
    st_folium(m, width=None, height=height, returned_objects=[])

    # ---- Pin legend and counts ----
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.caption(f"🟢 High confidence: **{pin_counts['green']:,}**")
    with col2:
        st.caption(f"🟡 Borderline: **{pin_counts['orange']:,}**")
    with col3:
        st.caption(f"🔴 Review required: **{pin_counts['red']:,}**")
    with col4:
        st.caption(f"🔵 Human-curated: **{pin_counts['blue']:,}**")

    total_pins = sum(pin_counts.values())
    st.caption(f"Displaying **{total_pins:,}** of **{len(gdf):,}** observations.")
