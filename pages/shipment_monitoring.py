"""
AtmoSync - Page 2: Shipment Monitoring
Shipment Intelligence & Tracking: Detailed manifest exploration, live telemetry charts, and PyDeck GIS routing.
Features comprehensive search, multi-factor filtering, route mapping, and shipment-specific sensor telemetry.

All data is generated dynamically from the SQLite database.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from database.database import load_tables_batch
from utils.helpers import render_kpi_card, format_currency, format_quantity, get_status_badge, sanitize_error_message
from utils.charts import (
    create_bar_chart, create_line_chart, create_pydeck_route_map,
    create_donut_chart, create_scatter_plot, THEME_LAYOUT
)
from modules.risk_engine import calculate_shipment_risk
from modules.analytics import (
    compute_shipment_cost_and_duration_breakdown,
    compute_shipment_performance_analytics,
    enrich_shipments_operational_view,
    filter_shipments,
)
from config.settings import PERSISTENT_DISCLAIMER, COLORS, DATASET_LABEL


def render():
    st.markdown(
        '<div class="disclaimer-banner"><strong>Demonstration Telemetry:</strong> '
        + PERSISTENT_DISCLAIMER
        + "</div>",
        unsafe_allow_html=True,
    )
    st.title("Shipment Intelligence & Tracking")
    st.caption(
        f"Active Freight In-Transit Visibility, Thermal Exposure & Dynamic Route Tracking • {DATASET_LABEL}"
    )

    # ------------------------------------------------------------------
    # Load Tables from Database
    # ------------------------------------------------------------------
    try:
        tables = load_tables_batch(["shipments", "commodities", "markets", "sensor_readings"])
        shipments_df = tables["shipments"]
        commodities_df = tables["commodities"]
        markets_df = tables["markets"]
        sensor_df = tables["sensor_readings"]
    except Exception as e:
        st.error(sanitize_error_message(e, "Failed to load database tables"))
        return

    if shipments_df.empty:
        st.warning("No shipment records available. Please generate synthetic data in Reports.")
        return

    # ------------------------------------------------------------------
    # Data Enrichment, Delay Detection, Sensor Summaries & Spoilage Risk
    # ------------------------------------------------------------------
    risk_df = calculate_shipment_risk(shipments_df, commodities_df, sensor_df)
    display_df = enrich_shipments_operational_view(
        shipments_df, commodities_df, markets_df, sensor_df, risk_df=risk_df
    )

    # ------------------------------------------------------------------
    # Summary KPIs
    # ------------------------------------------------------------------
    active_count = int(display_df["shipment_status"].isin(["In Transit", "At Risk", "Delayed"]).sum())
    delivered_count = int((display_df["shipment_status"] == "Delivered").sum())
    delayed_count = int((display_df["shipment_status"] == "Delayed").sum())
    at_risk_count = int((display_df["shipment_status"] == "At Risk").sum())
    avg_dist = float(display_df["distance_km"].mean()) if not display_df.empty else 0.0
    total_qty = float(display_df["quantity_kg"].sum()) if not display_df.empty else 0.0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(render_kpi_card("Active Shipments", f"{active_count:,}", "On highway", icon="🚚"), unsafe_allow_html=True)
    with c2:
        st.markdown(render_kpi_card("Delivered", f"{delivered_count:,}", "Completed runs", icon="✅"), unsafe_allow_html=True)
    with c3:
        st.markdown(render_kpi_card("Delayed", f"{delayed_count:,}", "Behind schedule", delta=f"{delayed_count} shipments", delta_color="negative" if delayed_count > 0 else "positive", icon="⏳"), unsafe_allow_html=True)
    with c4:
        st.markdown(render_kpi_card("At-Risk Containers", f"{at_risk_count:,}", "Thermal stress", delta=f"{at_risk_count} consignments", delta_color="negative" if at_risk_count > 0 else "positive", icon="🚨"), unsafe_allow_html=True)
    with c5:
        st.markdown(render_kpi_card("Avg Distance", f"{avg_dist:.0f} km", "Corridor average", icon="📏"), unsafe_allow_html=True)
    with c6:
        st.markdown(render_kpi_card("Total Freight", format_quantity(total_qty), "Total hauled", icon="⚖️"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Alert Box for Delayed, Overdue, and High-Spoilage-Risk Shipments
    # ------------------------------------------------------------------
    critical_consignments = display_df[
        display_df["shipment_status"].isin(["At Risk", "Delayed"])
        | display_df["risk_level"].isin(["Critical", "High"])
        | (display_df["delay_days"] > 0)
    ].sort_values("risk_score", ascending=False)
    if not critical_consignments.empty:
        high_spoil_cnt = int(critical_consignments["risk_level"].isin(["Critical", "High"]).sum())
        overdue_cnt = int((critical_consignments["delay_days"] > 0).sum())
        with st.expander(
            f"⚠️ Action Required: {len(critical_consignments):,} Delayed / High-Risk Consignments "
            f"({high_spoil_cnt} High Spoilage Risk • {overdue_cnt} Schedule Overdue)",
            expanded=False,
        ):
            st.markdown(
                f"The following {len(critical_consignments):,} simulated shipments are flagged as **Delayed**, **Schedule Overdue**, "
                "or **High/Critical Spoilage Risk** based on project-defined telemetry and date rules."
            )
            st.dataframe(
                critical_consignments[[
                    "shipment_id", "container_id", "commodity", "source_market",
                    "destination_market", "shipment_status", "schedule_status",
                    "risk_level", "risk_score", "sensor_condition_summary",
                    "estimated_remaining_shelf_life", "departure_date"
                ]].rename(columns={
                    "shipment_id": "Shipment ID",
                    "container_id": "Container ID",
                    "commodity": "Commodity",
                    "source_market": "Origin",
                    "destination_market": "Destination",
                    "shipment_status": "Status",
                    "schedule_status": "Schedule",
                    "risk_level": "Risk Tier",
                    "risk_score": "Risk Score",
                    "sensor_condition_summary": "Sensor Condition",
                    "estimated_remaining_shelf_life": "Shelf Life (Days)",
                    "departure_date": "Departure"
                }),
                width="stretch",
                height=210
            )

    # ------------------------------------------------------------------
    # Search & Multi-Factor Filters
    # ------------------------------------------------------------------
    st.markdown("### 🔍 Search & Filter Shipments")
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.8, 1.2, 1.0, 1.0])

    with f_col1:
        search_query = st.text_input(
            "Search Shipments",
            placeholder="Search by Shipment ID, Container ID, or Commodity Name...",
            key="shipment_search_query"
        )

    with f_col2:
        all_commodities = ["All"] + sorted(display_df["commodity"].dropna().unique().tolist())
        selected_commodity = st.selectbox("Commodity", all_commodities, index=0, key="shipment_comm_filter")

    with f_col3:
        all_statuses = ["All"] + sorted(display_df["shipment_status"].dropna().unique().tolist())
        status_filter = st.selectbox("Status", all_statuses, index=0, key="shipment_status_filter")

    with f_col4:
        all_risks = ["All", "Critical", "High", "Moderate", "Low"]
        risk_filter = st.selectbox("Risk Level", all_risks, index=0, key="shipment_risk_filter")

    # Date range, market corridor & sorting controls
    min_dep = display_df["departure_date_dt"].min()
    max_dep = display_df["departure_date_dt"].max()
    m_c1, m_c2, m_c3 = st.columns(3)
    with m_c1:
        all_origins = ["All"] + sorted(display_df["source_market"].dropna().unique().tolist())
        source_filter = st.selectbox("Source Market", all_origins, index=0, key="shipment_source_filter")
    with m_c2:
        all_dests = ["All"] + sorted(display_df["destination_market"].dropna().unique().tolist())
        destination_filter = st.selectbox("Destination Market", all_dests, index=0, key="shipment_dest_filter")
    with m_c3:
        all_schedules = ["All"] + sorted(display_df["schedule_status"].dropna().unique().tolist())
        schedule_filter = st.selectbox("Schedule Status", all_schedules, index=0, key="shipment_schedule_filter")

    s_c1, s_c2, s_c3 = st.columns([1.5, 1.3, 1.2])
    with s_c1:
        if pd.notna(min_dep) and pd.notna(max_dep):
            shipment_date_range = st.date_input(
                "Departure Date Range",
                value=(min_dep.date(), max_dep.date()),
                min_value=min_dep.date(),
                max_value=max_dep.date(),
                key="shipment_date_filter"
            )
        else:
            shipment_date_range = None
    with s_c2:
        sort_by_label = st.selectbox(
            "Sort Consignments By",
            [
                "Risk Score",
                "Departure Date",
                "Expected Arrival",
                "Distance (km)",
                "Quantity (kg)",
                "Remaining Shelf Life",
            ],
            index=0,
            key="shipment_sort_by",
        )
    with s_c3:
        sort_order = st.selectbox(
            "Sort Order",
            ["Descending (Highest / Newest)", "Ascending (Lowest / Oldest)"],
            index=0,
            key="shipment_sort_order",
        )

    # Apply all filters via centralized helper
    filtered_table = filter_shipments(
        display_df,
        search_query=search_query,
        commodity=selected_commodity,
        status=status_filter,
        risk_level=risk_filter,
        source_market=source_filter,
        destination_market=destination_filter,
        schedule_status=schedule_filter,
        date_range=shipment_date_range,
    )

    invalid_count = int((~display_df["is_record_valid"]).sum()) if "is_record_valid" in display_df.columns else 0
    if invalid_count > 0:
        st.info(
            f"ℹ️ {invalid_count:,} shipment record(s) have incomplete or out-of-range fields "
            "(handled safely with fallback defaults)."
        )

    # ------------------------------------------------------------------
    # Manifest Table Display
    # ------------------------------------------------------------------
    st.subheader(f"📋 Consignment Registry ({len(filtered_table):,} records found)")

    if filtered_table.empty:
        st.warning("⚠️ No shipments match your search and filter criteria. Please broaden your selection.")
        return

    # ------------------------------------------------------------------
    # Filtered Fleet Shipment Performance & Cost Analytics
    # ------------------------------------------------------------------
    perf_metrics = compute_shipment_performance_analytics(filtered_table)
    with st.expander(
        f"📊 Shipment Performance Analytics ({perf_metrics['total_shipments']:,} filtered consignments)",
        expanded=False,
    ):
        st.markdown("Dynamic breakdown of completion rates, planned transit duration, and freight cost-per-ton-km for the active filter scope.")
        pm1, pm2, pm3, pm4, pm5 = st.columns(5)
        with pm1:
            st.metric("Completion Rate", f"{perf_metrics['on_time_rate_pct']}%", "Delivered / Completed")
        with pm2:
            st.metric("Delay Ratio", f"{perf_metrics['delay_rate_pct']}%", "Delayed runs", delta_color="inverse")
        with pm3:
            st.metric("At-Risk Incidence", f"{perf_metrics['at_risk_rate_pct']}%", "Thermal stress", delta_color="inverse")
        with pm4:
            st.metric("Avg Planned Duration", f"{perf_metrics['avg_planned_duration_days']:.1f} days", f"Invalid dates: {perf_metrics['invalid_date_count']}")
        with pm5:
            st.metric("Avg Logistics Cost", f"₹{perf_metrics['avg_cost_per_ton_km']}/ton-km", f"{perf_metrics['total_tonnage_mt']:,.1f} MT")

        p_r1, p_r2 = st.columns(2)
        with p_r1:
            stat_colors = {"In Transit": COLORS["info"], "Delivered": COLORS["success"], "At Risk": COLORS["critical"], "Delayed": COLORS["warning"], "Completed": COLORS["primary"]}
            fig_perf_status = create_donut_chart(filtered_table, "shipment_status", title="Operational Status Distribution", color_map=stat_colors)
            st.plotly_chart(fig_perf_status, width="stretch")
        with p_r2:
            sample_sub = filtered_table.sample(n=min(300, len(filtered_table)), random_state=42) if len(filtered_table) > 0 else filtered_table
            fig_perf_scatter = create_scatter_plot(sample_sub, "distance_km", "transport_cost", color_col="shipment_status", title="Corridor Distance (km) vs. Transport Cost (₹)")
            st.plotly_chart(fig_perf_scatter, width="stretch")

        comm_cost_df = compute_shipment_cost_and_duration_breakdown(filtered_table, group_by="commodity")
        if not comm_cost_df.empty:
            fig_comm_cost = create_bar_chart(
                comm_cost_df.head(10),
                "commodity",
                "avg_transport_cost",
                title="Average Transportation Cost by Commodity (₹)",
            )
            st.plotly_chart(fig_comm_cost, width="stretch")
            st.dataframe(
                comm_cost_df.rename(columns={
                    "commodity": "Commodity",
                    "shipments": "Shipments",
                    "completion_rate_pct": "Completion (%)",
                    "avg_duration_days": "Avg Duration (d)",
                    "avg_distance_km": "Avg Distance (km)",
                    "avg_transport_cost": "Avg Cost (₹)",
                    "total_transport_cost": "Total Cost (₹)",
                    "total_tonnage_mt": "Tonnage (MT)",
                }),
                width="stretch",
                height=210,
            )

    sort_col_map = {
        "Risk Score": "risk_score",
        "Departure Date": "departure_date_dt",
        "Expected Arrival": "expected_arrival_dt",
        "Distance (km)": "distance_km",
        "Quantity (kg)": "quantity_kg",
        "Remaining Shelf Life": "estimated_remaining_shelf_life",
    }
    sort_col = sort_col_map.get(sort_by_label, "risk_score")
    is_asc = sort_order.startswith("Ascending")
    filtered_table = filtered_table.sort_values(by=sort_col, ascending=is_asc, na_position="last")

    # Complete Required Columns per Specification:
    # Shipment ID, Commodity, Source market, Destination market, Shipment date,
    # Quantity, Distance, Transport cost, Shipment status, Schedule, Sensor Condition, Remaining shelf life
    table_view = filtered_table[[
        "shipment_id", "container_id", "commodity", "source_market",
        "destination_market", "departure_date", "expected_arrival_date",
        "quantity_kg", "distance_km", "transport_cost",
        "shipment_status", "schedule_status", "sensor_condition_summary",
        "estimated_remaining_shelf_life", "risk_level", "risk_score"
    ]].copy()

    table_view["quantity_kg"] = table_view["quantity_kg"].apply(lambda q: f"{q:,.0f} kg")
    table_view["distance_km"] = table_view["distance_km"].apply(lambda d: f"{d:.1f} km")
    table_view["transport_cost"] = table_view["transport_cost"].apply(lambda c: f"₹{c:,.2f}")
    table_view["estimated_remaining_shelf_life"] = table_view["estimated_remaining_shelf_life"].apply(lambda s: f"{s:.1f} days")

    table_display = table_view.rename(columns={
        "shipment_id": "Shipment ID",
        "container_id": "Container ID",
        "commodity": "Commodity",
        "source_market": "Source Market",
        "destination_market": "Destination Market",
        "departure_date": "Dispatch Date",
        "expected_arrival_date": "Expected Delivery",
        "quantity_kg": "Quantity",
        "distance_km": "Distance",
        "transport_cost": "Transport Cost",
        "shipment_status": "Shipment Status",
        "schedule_status": "Schedule Status",
        "sensor_condition_summary": "Sensor Condition",
        "estimated_remaining_shelf_life": "Remaining Shelf Life",
        "risk_level": "Risk Level",
        "risk_score": "Risk Score"
    })

    st.dataframe(table_display, width="stretch", height=300)

    # ------------------------------------------------------------------
    # Detailed Shipment Inspection Pane
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🔎 Individual Consignment Telemetry & Route Deep-Dive")

    available_ids = filtered_table["shipment_id"].tolist()
    selected_shipment_id = st.selectbox(
        "Select Shipment to Inspect Detailed Telemetry & Route:",
        options=available_ids,
        index=0,
        key="inspect_selected_shipment"
    )

    if selected_shipment_id:
        ship_row = display_df[display_df["shipment_id"] == selected_shipment_id].iloc[0]
        ship_risk = risk_df[risk_df["shipment_id"] == selected_shipment_id].iloc[0] if not risk_df.empty else None

        # Display Detailed Shipment Metadata
        st.markdown(f"#### Consignment Overview: `{ship_row['shipment_id']}` ({ship_row['commodity']})")
        info_c1, info_c2, info_c3 = st.columns(3)
        with info_c1:
            st.markdown(f"**Shipment ID:** `{ship_row['shipment_id']}`")
            st.markdown(f"**Container ID:** `{ship_row['container_id']}`")
            st.markdown(f"**Commodity:** {ship_row['commodity']}")
            st.markdown(f"**Freight Quantity:** {format_quantity(ship_row['quantity_kg'])}")
        with info_c2:
            st.markdown(
                f"**Source Market:** {ship_row['source_market']} "
                f"({ship_row.get('source_state', 'Unknown')} • {ship_row.get('source_market_type', 'Market')})"
            )
            st.markdown(
                f"**Destination Market:** {ship_row['destination_market']} "
                f"({ship_row.get('destination_state', 'Unknown')} • {ship_row.get('destination_market_type', 'Market')})"
            )
            st.markdown(f"**Corridor Distance:** {ship_row['distance_km']:.1f} km")
            st.markdown(f"**Transportation Cost:** {format_currency(ship_row['transport_cost'])}")
        with info_c3:
            st.markdown(f"**Status:** {get_status_badge(ship_row['shipment_status'])}", unsafe_allow_html=True)
            st.markdown(f"**Schedule:** `{ship_row['schedule_status']}` ({ship_row['expected_transit_days']}d planned)")
            st.markdown(f"**Dispatch / Expected:** {ship_row['departure_date']} &rarr; {ship_row['expected_arrival_date']}")
            st.markdown(f"**Sensor Condition:** `{ship_row['sensor_condition_summary']}`")
            if ship_risk is not None:
                st.markdown(f"**Spoilage Risk:** `{ship_risk['risk_score']} / 100 ({ship_risk['risk_category']})` • Shelf Life: `{ship_risk['estimated_remaining_shelf_life']} days`")
            else:
                st.markdown(f"**Remaining Shelf Life:** `{ship_row.get('estimated_remaining_shelf_life', 7.0):.1f} days`")

        st.markdown("<br>", unsafe_allow_html=True)

        # ------------------------------------------------------------------
        # Geospatial Route Visualization
        # ------------------------------------------------------------------
        st.markdown("#### 🗺️ Geospatial Highway Routing & Nodes")
        mkt_geo = (
            markets_df.set_index("market_id").to_dict(orient="index")
            if markets_df is not None and not markets_df.empty and "market_id" in markets_df.columns
            else {}
        )
        src_geo = mkt_geo.get(ship_row["source_market_id"], {"latitude": 13.0827, "longitude": 80.2707, "market_name": ship_row["source_market"]})
        dst_geo = mkt_geo.get(ship_row["destination_market_id"], {"latitude": 12.9716, "longitude": 77.5946, "market_name": ship_row["destination_market"]})

        src_lat = src_geo.get("latitude")
        src_lon = src_geo.get("longitude")
        dst_lat = dst_geo.get("latitude")
        dst_lon = dst_geo.get("longitude")
        if all(pd.notna(v) for v in (src_lat, src_lon, dst_lat, dst_lon)):
            deck = create_pydeck_route_map(
                source_lat=float(src_lat), source_lon=float(src_lon),
                dest_lat=float(dst_lat), dest_lon=float(dst_lon),
                source_name=str(src_geo.get("market_name", ship_row["source_market"])),
                dest_name=str(dst_geo.get("market_name", ship_row["destination_market"])),
            )
            st.pydeck_chart(deck)
        else:
            st.info("Geospatial route coordinates are unavailable for one or both corridor markets.")

        # ------------------------------------------------------------------
        # Shipment-Specific Sensor Telemetry (Temperature, Humidity, Vibration)
        # ------------------------------------------------------------------
        st.markdown("#### 📈 Reefer Chamber Sensor Telemetry (Simulated Data)")
        st.caption("⚠️ All sensor readings below represent simulated IoT telemetry packets for academic demonstration.")

        ship_sensors = sensor_df[sensor_df["shipment_id"] == selected_shipment_id].sort_values("timestamp")

        if not ship_sensors.empty:
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                fig_t = create_line_chart(
                    ship_sensors, "timestamp", "temperature",
                    title=f"Temperature Profile (°C) – {ship_row['container_id']}",
                    y_title="Temperature (°C)"
                )
                st.plotly_chart(fig_t, width="stretch")

            with tc2:
                fig_h = create_line_chart(
                    ship_sensors, "timestamp", "humidity",
                    title=f"Relative Humidity (%) – {ship_row['container_id']}",
                    y_title="Relative Humidity (%)"
                )
                st.plotly_chart(fig_h, width="stretch")

            with tc3:
                fig_v = create_line_chart(
                    ship_sensors, "timestamp", "vibration",
                    title=f"Vibration Acceleration (g) – {ship_row['container_id']}",
                    y_title="Vibration (g-force)"
                )
                st.plotly_chart(fig_v, width="stretch")

            with st.expander(f"📄 View Raw Sensor Reading Records ({len(ship_sensors)} records)"):
                st.dataframe(
                    ship_sensors[[
                        "sensor_id", "container_id", "timestamp",
                        "temperature", "humidity", "vibration", "sensor_status"
                    ]],
                    width="stretch"
                )
        else:
            st.info(f"No sensor telemetry records found for Shipment `{selected_shipment_id}`.")


if __name__ == "__main__":
    render()
else:
    render()
