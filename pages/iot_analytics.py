"""
AtmoSync - Page 3: IoT Sensor Analytics
Live Container Sensor Intelligence: Streaming telemetry simulation, environmental anomalies,
reefer condition monitoring, and shipment-wise sensor analysis.

All sensor telemetry displayed represents simulated demonstration data, not live hardware.
"""

import time
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from database.database import load_tables_batch
from utils.helpers import render_kpi_card, get_status_badge, sanitize_error_message
from utils.charts import (
    create_line_chart, create_scatter_plot, create_bar_chart,
    create_donut_chart, create_dual_axis_chart
)
from modules.anomaly_detection import run_sensor_anomaly_detection
from modules.risk_engine import calculate_shipment_risk
from modules.analytics import (
    compute_sensor_statistical_summary,
    compute_sensor_spoilage_linkage,
    detect_project_threshold_excursions,
)
from config.settings import PERSISTENT_DISCLAIMER, COLORS, DATASET_LABEL


def render():
    st.markdown(
        '<div class="disclaimer-banner"><strong>Simulated IoT Streaming – Not Connected to Physical Sensors:</strong> '
        + PERSISTENT_DISCLAIMER
        + "</div>",
        unsafe_allow_html=True,
    )
    st.title("Live Container Sensor Intelligence")
    st.caption(
        f"Container Micro-Climate Ingestion, Thermal Dynamics, Vibration Sensors & Telemetry Analysis • {DATASET_LABEL}"
    )

    # ------------------------------------------------------------------
    # Load Tables from Database
    # ------------------------------------------------------------------
    try:
        tables = load_tables_batch(["sensor_readings", "shipments", "commodities"])
        sensor_df = tables["sensor_readings"]
        shipments_df = tables["shipments"]
        commodities_df = tables["commodities"]
    except Exception as e:
        st.error(sanitize_error_message(e, "Failed to load database tables"))
        return

    if sensor_df.empty:
        st.warning("Sensor dataset is empty. Please generate synthetic data in Reports & Data Management.")
        return

    # Merge commodity information into shipments for richer context
    comm_names = dict(zip(commodities_df["commodity_id"], commodities_df["commodity_name"]))
    ship_comm_map = dict(zip(shipments_df["shipment_id"], shipments_df["commodity_id"].map(comm_names)))
    sensor_df["commodity"] = sensor_df["shipment_id"].map(ship_comm_map).fillna("Agricultural Freight")
    sensor_df["timestamp_dt"] = pd.to_datetime(sensor_df["timestamp"], errors="coerce")

    # ------------------------------------------------------------------
    # Machine Learning Anomaly Detection (Isolation Forest)
    # ------------------------------------------------------------------
    sensor_with_ml, anomaly_summary = run_sensor_anomaly_detection(sensor_df)

    # ------------------------------------------------------------------
    # Global Filters: Shipment, Status, and Date Range
    # ------------------------------------------------------------------
    st.markdown("### 🎛️ Telemetry Filters & Shipment Association")
    f1, f2, f3 = st.columns([1.5, 1.2, 1.3])

    with f1:
        all_shipments = ["All Shipments"] + sorted(sensor_df["shipment_id"].dropna().unique().tolist())
        selected_shipment = st.selectbox("Filter by Shipment ID", all_shipments, index=0, key="iot_shipment_filter")

    with f2:
        status_options = ["All Statuses", "Normal", "Warning", "Critical"]
        selected_sensor_status = st.selectbox("Sensor Status Filter", status_options, index=0, key="iot_status_filter")

    with f3:
        min_ts = sensor_df["timestamp_dt"].min()
        max_ts = sensor_df["timestamp_dt"].max()
        if pd.notna(min_ts) and pd.notna(max_ts):
            sensor_date_range = st.date_input(
                "Telemetry Date Range",
                value=(min_ts.date(), max_ts.date()),
                min_value=min_ts.date(),
                max_value=max_ts.date(),
                key="iot_date_range"
            )
        else:
            sensor_date_range = None

    # Apply filters
    filtered_sensors = sensor_with_ml.copy()
    if selected_shipment != "All Shipments":
        filtered_sensors = filtered_sensors[filtered_sensors["shipment_id"] == selected_shipment]

    if selected_sensor_status != "All Statuses":
        filtered_sensors = filtered_sensors[filtered_sensors["sensor_status"] == selected_sensor_status]

    if sensor_date_range and len(sensor_date_range) == 2:
        start_d, end_d = sensor_date_range
        filtered_sensors = filtered_sensors[
            (filtered_sensors["timestamp_dt"].dt.date >= start_d)
            & (filtered_sensors["timestamp_dt"].dt.date <= end_d)
        ]

    # Handle empty filter scenario gracefully
    if filtered_sensors.empty:
        st.warning("⚠️ No sensor telemetry records match your selected filter criteria. Please broaden your selection.")
        return

    # ------------------------------------------------------------------
    # Sensor KPIs (Computed dynamically from filtered records)
    # ------------------------------------------------------------------
    if not filtered_sensors.empty:
        avg_temp = float(filtered_sensors["temperature"].mean())
        max_temp = float(filtered_sensors["temperature"].max())
        avg_hum = float(filtered_sensors["humidity"].mean())
        max_hum = float(filtered_sensors["humidity"].max())
        avg_vibe = float(filtered_sensors["vibration"].mean())
        abnormal_count = int(filtered_sensors["sensor_status"].isin(["Warning", "Critical"]).sum())
        ml_anomalies_count = int((filtered_sensors["ml_anomaly_label"] == "Anomaly").sum())
        active_containers = filtered_sensors["container_id"].nunique()
    else:
        avg_temp, max_temp, avg_hum, max_hum, avg_vibe = 0.0, 0.0, 0.0, 0.0, 0.0
        abnormal_count, ml_anomalies_count, active_containers = 0, 0, 0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown(render_kpi_card("Avg Temp", f"{avg_temp:.1f} °C", "Chamber average", icon="🌡️"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("Max Temp", f"{max_temp:.1f} °C", "Peak thermal exposure", delta=f"{max_temp - avg_temp:+.1f}°C spike" if max_temp > avg_temp else "Stable", delta_color="negative" if max_temp > 25.0 else "positive", icon="🔥"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("Avg Humidity", f"{avg_hum:.1f} %", "RH setpoint", icon="💧"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("Avg Vibration", f"{avg_vibe:.2f} g", "RMS g-force axis", icon="📳"), unsafe_allow_html=True)
    with k5:
        st.markdown(render_kpi_card("Abnormal Readings", f"{abnormal_count:,}", f"{ml_anomalies_count} ML Anomalies", delta=f"{(abnormal_count / max(1, len(filtered_sensors))) * 100:.1f}% breach rate", delta_color="negative" if abnormal_count > 0 else "positive", icon="⚠️"), unsafe_allow_html=True)
    with k6:
        st.markdown(render_kpi_card("Active Reefers", f"{active_containers:,}", "Monitored containers", icon="📡"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Statistical Min / Avg / Max Summary Strip
    stats_sum = compute_sensor_statistical_summary(filtered_sensors)
    with st.expander("📊 Statistical Telemetry Summary (Min / Avg / Max Across Filtered Scope)", expanded=True):
        s_c1, s_c2, s_c3, s_c4 = st.columns(4)
        with s_c1:
            st.metric("Temperature Range (°C)", f"{stats_sum['temp_avg']} °C avg", f"Min: {stats_sum['temp_min']}°C | Max: {stats_sum['temp_max']}°C | σ: {stats_sum['temp_std']}")
        with s_c2:
            st.metric("Humidity Range (% RH)", f"{stats_sum['hum_avg']} % avg", f"Min: {stats_sum['hum_min']}% | Max: {stats_sum['hum_max']}% | σ: {stats_sum['hum_std']}")
        with s_c3:
            st.metric("Vibration Range (g RMS)", f"{stats_sum['vibe_avg']} g avg", f"Min: {stats_sum['vibe_min']}g | Max: {stats_sum['vibe_max']}g | σ: {stats_sum['vibe_std']}")
        with s_c4:
            st.metric("Linked Shipments", f"{stats_sum['unique_shipments']:,}", f"{stats_sum['count']:,} packets • {stats_sum['abnormal_rate_pct']}% abnormal")

    # Project-Defined Threshold Excursions & Alerts (Assumptions, Not Industrial Standards)
    with st.expander("🔍 Project-Defined Threshold Excursion Detector (Analytical Assumptions)", expanded=False):
        st.caption(
            "⚠️ **Project Assumption Notice:** The thresholds below are project-defined analytical assumptions "
            "for demonstration purposes and are **not validated industrial cold-chain safety standards**."
        )
        th_c1, th_c2, th_c3, th_c4 = st.columns(4)
        with th_c1:
            p_max_t = st.number_input("Max Temp (°C)", min_value=5.0, max_value=40.0, value=15.0, step=0.5, key="iot_th_max_t")
        with th_c2:
            p_min_t = st.number_input("Min Temp (°C)", min_value=-10.0, max_value=15.0, value=2.0, step=0.5, key="iot_th_min_t")
        with th_c3:
            p_max_h = st.number_input("Max Humidity (%)", min_value=60.0, max_value=100.0, value=92.0, step=1.0, key="iot_th_max_h")
        with th_c4:
            p_max_v = st.number_input("Max Vibration (g)", min_value=0.5, max_value=5.0, value=2.0, step=0.1, key="iot_th_max_v")

        excursions_df = detect_project_threshold_excursions(
            filtered_sensors, max_temp=p_max_t, min_temp=p_min_t, max_hum=p_max_h, max_vibe=p_max_v
        )
        if excursions_df.empty:
            st.success("🟢 Zero readings exceed the selected project-defined threshold assumptions.")
        else:
            st.warning(f"⚠️ **{len(excursions_df):,} reading(s)** across **{excursions_df['shipment_id'].nunique()} shipment(s)** exceeded the selected project thresholds.")
            st.dataframe(
                excursions_df[[
                    "sensor_id", "shipment_id", "container_id", "timestamp",
                    "temperature", "humidity", "vibration", "excursion_reason"
                ]].head(50).rename(columns={
                    "sensor_id": "Sensor ID",
                    "shipment_id": "Shipment ID",
                    "container_id": "Container ID",
                    "timestamp": "Timestamp",
                    "temperature": "Temp (°C)",
                    "humidity": "Humidity (%)",
                    "vibration": "Vibration (g)",
                    "excursion_reason": "Threshold Breached"
                }),
                width="stretch",
                height=220,
            )

    # ------------------------------------------------------------------
    # Abnormal Readings Alert Callout
    # ------------------------------------------------------------------
    if abnormal_count > 0:
        abnormal_df = filtered_sensors[filtered_sensors["sensor_status"].isin(["Warning", "Critical"])].sort_values("timestamp", ascending=False)
        with st.expander(f"🚨 Abnormal Reading Identification: {abnormal_count} Excursions Flagged", expanded=False):
            st.markdown(
                "The table below isolates sensor packets that exceeded safe temperature or humidity envelopes "
                "or exhibited abnormal vibration spikes. All data is labeled as simulated."
            )
            st.dataframe(
                abnormal_df[[
                    "sensor_id", "shipment_id", "container_id", "commodity",
                    "timestamp", "temperature", "humidity", "vibration",
                    "sensor_status", "ml_anomaly_label"
                ]].rename(columns={
                    "sensor_id": "Sensor ID",
                    "shipment_id": "Shipment ID",
                    "container_id": "Container ID",
                    "commodity": "Cargo Commodity",
                    "timestamp": "Timestamp",
                    "temperature": "Temp (°C)",
                    "humidity": "Humidity (%)",
                    "vibration": "Vibration (g)",
                    "sensor_status": "Threshold Status",
                    "ml_anomaly_label": "ML Flag"
                }),
                width="stretch",
                height=200
            )

    # ------------------------------------------------------------------
    # STREAMING SIMULATION CONTROL PANEL (Controlled Simulation)
    # ------------------------------------------------------------------
    st.subheader("⚡ Live Sensor Telemetry Stream Replay Engine")
    st.caption("ℹ️ Controlled simulation player: Replays stored synthetic sensor packets sequentially to demonstrate real-time ingestion.")

    if "sim_active" not in st.session_state:
        st.session_state.sim_active = False
    if "sim_step" not in st.session_state:
        st.session_state.sim_step = 0
    if "sim_buffer" not in st.session_state:
        st.session_state.sim_buffer = []

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.5, 1.5, 1.2, 1.2])

    with ctrl_col1:
        container_list = sorted(sensor_df["container_id"].dropna().unique().tolist())
        selected_container = st.selectbox("Target Reefer Container:", container_list, index=0, key="sim_container_choice")
    with ctrl_col2:
        update_interval = st.selectbox("Replay Tick Interval:", [1, 2, 3, 5], index=1, format_func=lambda x: f"{x} second{'s' if x > 1 else ''} per cycle", key="sim_speed_choice")

    with ctrl_col3:
        st.write("")
        st.write("")
        if not st.session_state.sim_active:
            if st.button("▶️ Start Stream", width="stretch", type="primary", key="btn_start_sim"):
                st.session_state.sim_active = True
                st.session_state.sim_step = 0
                st.session_state.sim_buffer = []
                st.rerun()
        else:
            if st.button("⏸️ Pause Stream", width="stretch", key="btn_pause_sim"):
                st.session_state.sim_active = False
                st.rerun()

    with ctrl_col4:
        st.write("")
        st.write("")
        if st.button("⏹️ Reset Stream", width="stretch", key="btn_reset_sim"):
            st.session_state.sim_active = False
            st.session_state.sim_step = 0
            st.session_state.sim_buffer = []
            st.rerun()

    container_history = sensor_df[sensor_df["container_id"] == selected_container].sort_values("timestamp").reset_index(drop=True)

    if st.session_state.sim_active:
        st.info(f"🟢 **Live Telemetry Replay Ingestion Active** for Container `{selected_container}`. Ticking every {update_interval}s.")
        step = st.session_state.sim_step
        total_steps = len(container_history)

        if step < total_steps:
            current_reading = container_history.iloc[step].to_dict()
            st.session_state.sim_buffer.append(current_reading)
            st.session_state.sim_step += 1
        else:
            st.success("Replay sequence finished for selected container manifest. Looping back.")
            st.session_state.sim_step = 0

    if st.session_state.sim_buffer:
        latest = st.session_state.sim_buffer[-1]
        badge = get_status_badge(latest["sensor_status"])
        packet_html = (
            f'<div style="background:#FFFFFF; border:2px solid {COLORS["secondary"]}; border-radius:10px; padding:15px; margin-bottom:15px; box-shadow:0 2px 4px rgba(0,0,0,0.05);">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<span style="font-size:1.05rem; font-weight:700; color:{COLORS["primary"]};">'
            f'Telemetry Stream Ingested Packet: <code>{latest["sensor_id"]}</code> (Shipment: <code>{latest["shipment_id"]}</code>)'
            f'</span>{badge}</div>'
            f'<div style="display:flex; gap:35px; margin-top:10px; flex-wrap:wrap;">'
            f'<div><strong>Timestamp:</strong> {latest["timestamp"]}</div>'
            f'<div><strong>Temperature:</strong> <span style="font-size:1.15rem; font-weight:700; color:{COLORS["critical"]};">{latest["temperature"]:.1f} °C</span></div>'
            f'<div><strong>Humidity:</strong> <span style="font-size:1.15rem; font-weight:700; color:{COLORS["secondary"]};">{latest["humidity"]:.1f} %</span></div>'
            f'<div><strong>Vibration:</strong> <span style="font-size:1.15rem; font-weight:700; color:{COLORS["info"]};">{latest["vibration"]:.2f} g</span></div>'
            f'</div></div>'
        )
        st.markdown(packet_html, unsafe_allow_html=True)

        if latest["sensor_status"] in ["Warning", "Critical"]:
            st.error(f"🚨 EXCURSION DETECTED: Reefer {latest['container_id']} logged status '{latest['sensor_status']}' at {latest['timestamp']}.")

        if st.session_state.sim_active and st.session_state.sim_step < len(container_history):
            time.sleep(update_interval)
            st.rerun()

    # ------------------------------------------------------------------
    # Required Visualizations:
    # 1. Temperature Trend Chart
    # 2. Humidity Trend Chart
    # 3. Vibration Trend Chart
    # 4. Temperature vs. Humidity Scatter (ML Anomaly Tags)
    # 5. Sensor Readings by Container
    # 6. Status Breakdown Donut
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📊 Telemetry Trend Visualizations & Multivariate Analysis")

    view_data = (
        pd.DataFrame(st.session_state.sim_buffer)
        if (st.session_state.sim_buffer and len(st.session_state.sim_buffer) > 2)
        else (filtered_sensors.tail(50) if not filtered_sensors.empty else container_history.tail(40))
    )

    # Row 1: Temperature & Humidity Trend Charts
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        fig_temp = create_line_chart(
            view_data, "timestamp", "temperature",
            title=f"1. Temperature Trend Profile (°C)",
            y_title="Temperature (°C)"
        )
        st.plotly_chart(fig_temp, width="stretch")

    with r1_c2:
        fig_hum = create_line_chart(
            view_data, "timestamp", "humidity",
            title=f"2. Relative Humidity Saturation Trend (%)",
            y_title="Relative Humidity (%)"
        )
        st.plotly_chart(fig_hum, width="stretch")

    # Row 2: Vibration Trend Chart & Multivariate Scatter Plot
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        fig_vibe = create_line_chart(
            view_data, "timestamp", "vibration",
            title=f"3. Vibration Trend Accelerometer (g-force)",
            y_title="Vibration (g)"
        )
        st.plotly_chart(fig_vibe, width="stretch")

    with r2_c2:
        scatter_sample = filtered_sensors.sample(n=min(600, len(filtered_sensors)), random_state=42) if not filtered_sensors.empty else pd.DataFrame()
        if not scatter_sample.empty:
            fig_scat = create_scatter_plot(
                scatter_sample, "temperature", "humidity",
                color_col="ml_anomaly_label",
                title="4. Temperature vs. Humidity (Isolation Forest Anomaly Labels)"
            )
            st.plotly_chart(fig_scat, width="stretch")
        else:
            st.info("No data for multivariate scatter plot.")

    # Row 3: Shipment-wise Sensor Analysis & Status Breakdown
    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        # Shipment-wise sensor readings count
        ship_counts = (
            filtered_sensors.groupby("shipment_id")["sensor_id"]
            .count()
            .reset_index()
            .sort_values("sensor_id", ascending=False)
            .head(10)
        )
        fig_ship_bar = create_bar_chart(
            ship_counts, "shipment_id", "sensor_id",
            title="5. Top Shipments by Sensor Telemetry Volume"
        )
        st.plotly_chart(fig_ship_bar, width="stretch")

    with r3_c2:
        stat_colors = {
            "Normal": COLORS["info"],
            "Warning": COLORS["warning"],
            "Critical": COLORS["critical"]
        }
        fig_status_donut = create_donut_chart(
            filtered_sensors if not filtered_sensors.empty else sensor_df,
            "sensor_status",
            title="6. Sensor Status Distribution (Threshold Compliance)",
            color_map=stat_colors
        )
        st.plotly_chart(fig_status_donut, width="stretch")

    # ------------------------------------------------------------------
    # Shipment-Wise Sensor Trend Comparison
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🚚 Shipment-Wise Sensor Trend Comparison")
    st.caption("Compare temperature, humidity, and vibration trajectories across selected shipments.")

    ship_options = sorted(filtered_sensors["shipment_id"].dropna().unique().tolist())
    default_compare = ship_options[:3] if len(ship_options) >= 3 else ship_options
    selected_compare_ships = st.multiselect(
        "Select up to 4 Shipments to Compare:",
        options=ship_options,
        default=default_compare,
        max_selections=4,
        key="iot_compare_shipments",
    )

    if selected_compare_ships:
        comp_df = filtered_sensors[filtered_sensors["shipment_id"].isin(selected_compare_ships)].sort_values("timestamp")
        if not comp_df.empty:
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                fig_comp_t = create_line_chart(
                    comp_df, "timestamp", "temperature", color_col="shipment_id",
                    title="Temperature Trajectory (°C)", y_title="Temperature (°C)"
                )
                st.plotly_chart(fig_comp_t, width="stretch")
            with cc2:
                fig_comp_h = create_line_chart(
                    comp_df, "timestamp", "humidity", color_col="shipment_id",
                    title="Relative Humidity (%)", y_title="Humidity (%)"
                )
                st.plotly_chart(fig_comp_h, width="stretch")
            with cc3:
                fig_comp_v = create_line_chart(
                    comp_df, "timestamp", "vibration", color_col="shipment_id",
                    title="Vibration Acceleration (g)", y_title="Vibration (g)"
                )
                st.plotly_chart(fig_comp_v, width="stretch")
        else:
            st.info("No sensor readings available for the selected shipments.")
    else:
        st.info("Select one or more shipments above to compare environmental trends.")

    # ------------------------------------------------------------------
    # Sensor Telemetry & Spoilage Risk Linkage
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🧪 Sensor Telemetry & Spoilage Risk Linkage")
    st.caption("Connects observed container micro-climate excursions with shipment spoilage risk scores and shelf-life impact.")

    risk_df = calculate_shipment_risk(shipments_df, commodities_df, filtered_sensors)
    linkage_df, linkage_summary = compute_sensor_spoilage_linkage(filtered_sensors, risk_df)

    if not linkage_df.empty:
        lr1, lr2, lr3, lr4 = st.columns(4)
        with lr1:
            st.metric("Shipments Linked", f"{linkage_summary['linked_shipments']:,}", "Telemetry + Risk matched")
        with lr2:
            st.metric(
                "Avg Risk (With Excursions)",
                f"{linkage_summary['avg_risk_with_excursions']:.1f} / 100",
                f"vs {linkage_summary['avg_risk_normal_telemetry']:.1f} normal",
            )
        with lr3:
            st.metric(
                "High/Critical w/ Excursions",
                f"{linkage_summary['high_risk_with_excursions']:,}",
                "Priority cold-chain review",
            )
        with lr4:
            st.metric(
                "Excursion–Risk Correlation",
                f"{linkage_summary['abnormal_risk_correlation']:+.3f}",
                f"Temp corr: {linkage_summary['temp_risk_correlation']:+.3f}",
            )

        lc1, lc2 = st.columns([1.1, 1.3])
        with lc1:
            fig_risk_link = create_scatter_plot(
                linkage_df,
                "abnormal_rate_pct",
                "risk_score",
                color_col="risk_category",
                title="Sensor Excursion Rate (%) vs. Spoilage Risk Score",
            )
            st.plotly_chart(fig_risk_link, width="stretch")
        with lc2:
            link_cols = [
                c for c in (
                    "shipment_id", "commodity_name", "avg_temp", "avg_hum", "max_vibe",
                    "abnormal_rate_pct", "risk_score", "risk_category", "estimated_remaining_shelf_life"
                )
                if c in linkage_df.columns
            ]
            st.dataframe(
                linkage_df[link_cols].head(10).rename(columns={
                    "shipment_id": "Shipment ID",
                    "commodity_name": "Commodity",
                    "avg_temp": "Avg Temp (°C)",
                    "avg_hum": "Avg RH (%)",
                    "max_vibe": "Max Vibe (g)",
                    "abnormal_rate_pct": "Abnormal (%)",
                    "risk_score": "Risk Score",
                    "risk_category": "Risk Tier",
                    "estimated_remaining_shelf_life": "Shelf Life (d)",
                }),
                width="stretch",
                height=310,
            )
    else:
        st.info("Insufficient overlapping shipment and sensor records to compute spoilage-risk linkage.")

    # ------------------------------------------------------------------
    # Shipment-Wise Detailed Sensor Telemetry Manifest
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📑 Raw IoT Telemetry Log & Manifest Inspection")
    st.caption("All records below are synthetic telemetry packets associated with simulated shipments.")

    display_cols = [
        "sensor_id", "shipment_id", "container_id", "commodity",
        "timestamp", "temperature", "humidity", "vibration",
        "sensor_status", "ml_anomaly_label"
    ]
    st.dataframe(
        filtered_sensors[display_cols].rename(columns={
            "sensor_id": "Sensor ID",
            "shipment_id": "Shipment ID",
            "container_id": "Container ID",
            "commodity": "Commodity",
            "timestamp": "Timestamp",
            "temperature": "Temp (°C)",
            "humidity": "Humidity (%)",
            "vibration": "Vibration (g)",
            "sensor_status": "Status",
            "ml_anomaly_label": "Anomaly Flag"
        }),
        width="stretch",
        height=260
    )


if __name__ == "__main__":
    render()
else:
    render()
