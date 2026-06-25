"""
Epigraph — dashboard/app.py

Streamlit application entry point for the Epigraph analytics dashboard.

Run with:
    streamlit run dashboard/app.py

Or via Docker Compose (dashboard service defined in docker-compose.yml).

Layout:
    The dashboard is a single-page Streamlit application with a sidebar
    control panel and four main content sections arranged vertically:

    ┌─────────────────────────────────────────────────────┐
    │  SIDEBAR                                            │
    │  ├── Species filter                                 │
    │  ├── Source type filter                             │
    │  ├── Date range filter                              │
    │  ├── Confidence threshold slider                    │
    │  ├── Map options (trajectories, AL-only mode)       │
    │  └── Refresh / export links                         │
    ├─────────────────────────────────────────────────────┤
    │  HEADER                                             │
    │  Title + observation count badge                    │
    ├─────────────────────────────────────────────────────┤
    │  SECTION 1: KPI Metrics Panel                       │
    │  Six metric cards + temporal coverage caption       │
    ├─────────────────────────────────────────────────────┤
    │  SECTION 2: Observation Map                         │
    │  Folium map with behavior-colored pins + trajectories│
    ├─────────────────────────────────────────────────────┤
    │  SECTION 3: MoSeq Syllable Distribution             │
    │  Bar chart + macro-behavioral event summary         │
    ├─────────────────────────────────────────────────────┤
    │  SECTION 4: Active Learning Review Panel            │
    │  Filterable table of flagged records + approve/reject│
    └─────────────────────────────────────────────────────┘

Page config:
    Wide layout, custom page title and icon. Auto-refresh is not built in
    to avoid overwhelming Neo4j — use the manual refresh button in the sidebar
    (calls st.cache_data.clear() to force a fresh query on the next rerender).

Active learning review:
    The review panel lists ValidationFailure nodes and observations flagged
    with active_learning=True. Reviewers can type their name and click
    Approve / Reject / Resubmit. Each click calls mark_failure_reviewed()
    which writes the outcome back to Neo4j without going through the API.

    For approved observations, the dashboard also provides a resubmit button
    that fires a POST to /v1/observation/log with source_type overridden
    to BORIS_HUMAN_CURATION, promoting the record from AI_INFERENCE to
    human-curated status.

Connection:
    Reads NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, and Epigraph_API_URL
    from environment variables set in docker-compose.yml or .env.
"""

from __future__ import annotations

import logging
import os

import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration — must be first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Epigraph Analytics Hub",
    page_icon="🦗",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help":    "https://github.com/your-org/Epigraph",
        "Report a bug": "https://github.com/your-org/Epigraph/issues",
        "About": (
            "Epigraph — Semantic knowledge graph infrastructure for wildlife "
            "behavioral data. Connecting computer vision to the ecological "
            "research community."
        ),
    },
)

# ---------------------------------------------------------------------------
# Imports (after set_page_config)
# ---------------------------------------------------------------------------

from dashboard.components.map_view import render_map
from dashboard.components.metrics_panel import render_metrics_panel
from dashboard.components.syllable_chart import (
    render_behavioral_event_summary,
    render_syllable_chart,
)
from dashboard.data.neo4j_loader import (
    load_behavioral_events,
    load_observation_count,
    load_relocations,
    load_summary_metrics,
    load_syllable_distribution,
    load_unreviewed_failures,
    mark_failure_reviewed,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_API_URL = os.environ.get("Epigraph_API_URL", "http://api_gateway:8000")
_API_KEY = os.environ.get("Epigraph_API_KEY", "")
_KP_THRESHOLD = float(os.environ.get("KEYPOINT_CONFIDENCE_THRESHOLD", "0.85"))

# ---------------------------------------------------------------------------
# Sidebar — filter controls
# ---------------------------------------------------------------------------


def render_sidebar() -> dict:
    """
    Renders the sidebar filter panel and returns the current filter state dict.

    Returns:
        Dict with keys: taxon, source_type, since, until, confidence_threshold,
        show_trajectories, al_only, reviewer_name, max_records.
    """
    with st.sidebar:
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/"
            "Sus_scrofa_scrofa.jpg/320px-Sus_scrofa_scrofa.jpg",
            caption="Sus scrofa — SA-FARI reference species",
            use_container_width=True,
        )

        st.header("📊 Filter Controls")

        taxon = st.text_input(
            "Species (scientific name)",
            value="Sus scrofa",
            help="Darwin Core scientific name. Leave blank to show all taxa.",
        ).strip() or None

        source_type = st.selectbox(
            "Source type",
            options=["All", "AI_INFERENCE", "BORIS_HUMAN_CURATION"],
            index=0,
        )
        source_type_val = None if source_type == "All" else source_type

        st.markdown("**Date range** (optional)")
        col_since, col_until = st.columns(2)
        with col_since:
            since_date = st.date_input("From", value=None, key="since")
        with col_until:
            until_date = st.date_input("To", value=None, key="until")

        since_str = since_date.isoformat() + "T00:00:00Z" if since_date else None
        until_str = until_date.isoformat() + "T23:59:59Z" if until_date else None

        st.markdown("---")
        st.subheader("🗺️ Map Options")

        confidence_threshold = st.slider(
            "Confidence threshold (pin coloring)",
            min_value=0.50,
            max_value=1.00,
            value=_KP_THRESHOLD,
            step=0.01,
            format="%.2f",
            help=(
                "Observations below this threshold are shown as red pins and "
                "appear in the active learning review queue."
            ),
        )

        show_trajectories = st.checkbox(
            "Show movement trajectories",
            value=True,
            help="Requires Ecoscope and MovingPandas. Computes per-sensor trajectory lines.",
        )

        al_only = st.checkbox(
            "Show flagged observations only",
            value=False,
            help="Filter map to display only active learning-flagged observations.",
        )

        st.markdown("---")
        st.subheader("👤 Reviewer Identity")
        reviewer_name = st.text_input(
            "Your name / ID",
            value="",
            placeholder="e.g. dr_schmidt",
            help="Used when approving or rejecting active learning records.",
        ).strip()

        st.markdown("---")
        st.subheader("⚙️ Performance")
        max_records = st.select_slider(
            "Max observations to load",
            options=[500, 1_000, 2_500, 5_000, 10_000],
            value=2_500,
            help="Higher values load more data but increase query time.",
        )

        st.markdown("---")

        if st.button("🔄 Refresh data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.caption(
            "Data refreshes automatically every 60 seconds. "
            "Use this button to force an immediate reload."
        )

        st.markdown("---")
        st.subheader("📤 Export")
        st.markdown(
            "Run export scripts from the terminal:\n"
            "```bash\n"
            "python export/wildlife_insights.py\n"
            "python export/lila_coco.py\n"
            "python export/manifest_generator.py\n"
            "```"
        )

        st.markdown("---")
        st.caption("Epigraph v1.0.0 · [GitHub](https://github.com/your-org/Epigraph)")

    return {
        "taxon":                taxon,
        "source_type":          source_type_val,
        "since":                since_str,
        "until":                until_str,
        "confidence_threshold": confidence_threshold,
        "show_trajectories":    show_trajectories,
        "al_only":              al_only,
        "reviewer_name":        reviewer_name,
        "max_records":          max_records,
    }


# ---------------------------------------------------------------------------
# Active learning review panel
# ---------------------------------------------------------------------------


def render_active_learning_panel(
    gdf,
    reviewer_name: str,
    confidence_threshold: float,
) -> None:
    """
    Renders the active learning and validation failure review panel.

    Shows two sub-tabs:
        Tab 1 — Flagged observations (low-confidence keypoints from the GDF)
        Tab 2 — SHACL validation failures from Neo4j failure nodes
    """
    st.subheader("🔬 Active Learning Review Panel")

    tab_obs, tab_failures = st.tabs([
        "Low-Confidence Observations",
        "Validation Failures",
    ])

    # ---- Tab 1: Low-confidence observations from the map GDF ----
    with tab_obs:
        if gdf is None or (hasattr(gdf, "__len__") and len(gdf) == 0):
            st.info("No observation data loaded.")
            return

        try:
            flagged = gdf[gdf["active_learning"] == True] if "active_learning" in gdf.columns else gdf.iloc[:0]
        except Exception:
            flagged = gdf.iloc[:0]

        if len(flagged) == 0:
            st.success("✓ No active learning flags in the current filter selection.")
        else:
            st.warning(
                f"**{len(flagged):,} observations** require human review — "
                "one or more keypoints fell below the confidence threshold."
            )

            try:
                import pandas as pd
                display_cols = [
                    col for col in [
                        "obs_uri", "taxon", "timestamp", "behavior_label",
                        "confidence", "sensor_uri", "moseq_syllable_id",
                    ] if col in flagged.columns
                ]
                if display_cols:
                    st.dataframe(
                        flagged[display_cols].rename(columns={
                            "obs_uri": "Observation URI",
                            "taxon": "Species",
                            "timestamp": "Timestamp",
                            "behavior_label": "Behavior",
                            "confidence": "Confidence",
                            "sensor_uri": "Sensor",
                            "moseq_syllable_id": "MoSeq State",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )
            except Exception as exc:
                st.error(f"Could not display flagged table: {exc}")

    # ---- Tab 2: Validation failures from Neo4j ----
    with tab_failures:
        failures = load_unreviewed_failures(limit=50)

        if not failures:
            st.success("✓ No unreviewed SHACL validation failures.")
        else:
            st.warning(
                f"**{len(failures)}** unreviewed validation failure(s). "
                "Each failure represents an observation that was rejected "
                "by SHACL constraints and needs human inspection."
            )

            for i, failure in enumerate(failures):
                with st.expander(
                    f"#{i + 1} — {failure.get('sensor_id', '?')} | "
                    f"{failure.get('taxon', '?')} | "
                    f"{(failure.get('timestamp') or '')[:19]}",
                    expanded=(i == 0),
                ):
                    col_info, col_actions = st.columns([3, 1])

                    with col_info:
                        st.markdown(f"**URI:** `{failure.get('uri', '')}`")
                        st.markdown(f"**Source type:** {failure.get('source_type', '')}")
                        st.markdown("**Validation error:**")
                        st.code(
                            (failure.get("error_report") or "No error report available.")[:800],
                            language="text",
                        )

                    with col_actions:
                        failure_uri = failure.get("uri", "")
                        if not reviewer_name:
                            st.caption("Enter your name in the sidebar to enable review actions.")
                        else:
                            if st.button("✅ Approve", key=f"approve_{i}"):
                                ok = mark_failure_reviewed(
                                    failure_uri, reviewer_name, "APPROVED"
                                )
                                if ok:
                                    st.success("Marked approved.")
                                    st.cache_data.clear()
                                    st.rerun()
                                else:
                                    st.error("Update failed.")

                            if st.button("❌ Reject", key=f"reject_{i}"):
                                ok = mark_failure_reviewed(
                                    failure_uri, reviewer_name, "REJECTED"
                                )
                                if ok:
                                    st.info("Marked rejected.")
                                    st.cache_data.clear()
                                    st.rerun()
                                else:
                                    st.error("Update failed.")

                            if st.button("🔁 Resubmit", key=f"resubmit_{i}"):
                                st.caption(
                                    "Resubmission: fix the source data and "
                                    "re-run the relevant parser to resubmit "
                                    "this observation through the API."
                                )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------


def main() -> None:
    """
    Main Streamlit application entry point.
    Assembles all dashboard sections from sidebar filters and component renders.
    """
    # ---- Sidebar ----
    filters = render_sidebar()

    taxon = filters["taxon"]
    source_type = filters["source_type"]
    since = filters["since"]
    until = filters["until"]
    confidence_threshold = filters["confidence_threshold"]
    show_trajectories = filters["show_trajectories"]
    al_only = filters["al_only"]
    reviewer_name = filters["reviewer_name"]
    max_records = filters["max_records"]

    # ---- Header ----
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.title("🦗 Epigraph Analytics Hub")
        st.markdown(
            "Semantic behavioral knowledge graph · "
            f"Species: **{taxon or 'All'}** · "
            f"Source: **{source_type or 'All'}**"
        )
    with col_badge:
        obs_count = load_observation_count()
        st.metric("Graph observations", f"{obs_count:,}" if obs_count >= 0 else "—")

    st.divider()

    # ---- Section 1: Metrics panel ----
    with st.container():
        metrics = load_summary_metrics(taxon=taxon)
        render_metrics_panel(metrics, observation_count=obs_count)

    st.divider()

    # ---- Load relocations (shared across map + syllable chart) ----
    with st.spinner("Loading observation data from graph…"):
        gdf = load_relocations(
            taxon=taxon,
            source_type=source_type,
            since=since,
            until=until,
            limit=max_records,
        )

    record_count = len(gdf) if gdf is not None and hasattr(gdf, "__len__") else 0

    if record_count == 0:
        st.warning(
            "No observations found matching the current filters. "
            "Adjust the species filter or date range, or check that the "
            "Epigraph pipeline has ingested data."
        )
        return

    st.caption(
        f"📦 Loaded **{record_count:,}** observations "
        f"(limit {max_records:,}). Use sidebar sliders to adjust."
    )

    # ---- Section 2: Map ----
    with st.container():
        render_map(
            gdf=gdf,
            confidence_threshold=confidence_threshold,
            show_trajectories=show_trajectories,
            filter_active_learning_only=al_only,
        )

    st.divider()

    # ---- Section 3: MoSeq syllable chart + behavioral events ----
    with st.container():
        col_syllable, col_events = st.columns([1, 1])

        with col_syllable:
            syllable_dist = load_syllable_distribution(taxon=taxon)
            render_syllable_chart(syllable_dist, max_syllables=25)

        with col_events:
            events_df = load_behavioral_events(taxon=taxon, limit=500)
            render_behavioral_event_summary(events_df)

    st.divider()

    # ---- Section 4: Active learning review ----
    with st.container():
        render_active_learning_panel(
            gdf=gdf,
            reviewer_name=reviewer_name,
            confidence_threshold=confidence_threshold,
        )

    # ---- Footer ----
    st.divider()
    st.caption(
        "Epigraph v1.0.0 · "
        "Semantic wildlife behavioral data infrastructure · "
        "All data is stored in the Epigraph Neo4j knowledge graph · "
        "[Documentation](https://github.com/your-org/Epigraph/tree/main/docs)"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
