"""
AtmoSync - Page 5: Weather Analytics
Micro-Climate & Environmental Intelligence: Reefer micro-climate telemetry, environmental anomaly scoring, and threshold audits.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from database.database import load_tables_batch
from utils.helpers import render_kpi_card, get_status_badge, sanitize_error_message
from utils.charts import (
    create_line_chart, create_scatter_plot, create_bar_chart, 
    create_donut_chart, THEME_LAYOUT
)
from modules.anomaly_detection import run_sensor_anomaly_detection
from modules.risk_engine import calculate_shipment_risk
from modules.analytics import (
    compute_weather_shipment_relationship,
    compute_sensor_statistical_summary,
    detect_project_threshold_excursions,
    evaluate_commodity_storage_conditions,
)
from config.settings import PERSISTENT_DISCLAIMER, COLORS, DATASET_LABEL


def render():
    st.markdown(
        '<div class="disclaimer-banner"><strong>Reefer Micro-Climate Analytics:</strong> '
        + PERSISTENT_DISCLAIMER
        + "</div>",
        unsafe_allow_html=True
    )
    st.title("Micro-Climate & Environmental Intelligence")
    st.caption(
        f"Internal Shipping Container Atmosphere, Thermal Boundaries, Moisture Saturation & Kinetic Shock • {DATASET_LABEL}"
    )

    try:
        tables = load_tables_batch(["sensor_readings", "shipments", "commodities"])
        sensor_df = tables["sensor_readings"]
        shipments_df = tables["shipments"]
        commodities_df = tables["commodities"]
    except Exception as e:
        st.error(sanitize_error_message(e, "Failed to load database tables"))
        return

    if sensor_df.empty:
        st.warning("Sensor dataset is empty. Please populate or initialize synthetic data.")
        return

    # Ensure consistent relational join between sensors, shipments, and commodities
    enriched_sensor = sensor_df.copy()
    if not shipments_df.empty:
        ship_sub = shipments_df[["shipment_id", "commodity_id", "shipment_status"]].drop_duplicates()
        enriched_sensor = enriched_sensor.merge(ship_sub, on="shipment_id", how="left")
    if not commodities_df.empty and "commodity_id" in enriched_sensor.columns:
        comm_sub = commodities_df[["commodity_id", "commodity_name", "category"]].drop_duplicates()
        enriched_sensor = enriched_sensor.merge(comm_sub, on="commodity_id", how="left")

    enriched_sensor["timestamp_dt"] = pd.to_datetime(enriched_sensor["timestamp"], errors="coerce")

    # ------------------------------------------------------------------
    # Interactive Sidebar Filters
    # ------------------------------------------------------------------
    st.sidebar.markdown("### 🌡️ Micro-Climate Telemetry Filters")

    # Date Range Filter
    min_date = enriched_sensor["timestamp_dt"].min()
    max_date = enriched_sensor["timestamp_dt"].max()
    if pd.notna(min_date) and pd.notna(max_date):
        date_range = st.sidebar.date_input(
            "Telemetry Observation Period",
            value=(min_date.date(), max_date.date()),
            min_value=min_date.date(),
            max_value=max_date.date(),
            key="weather_date_range"
        )
    else:
        date_range = None

    # Commodity Category Filter
    if "category" in enriched_sensor.columns:
        cat_options = ["All"] + sorted([c for c in enriched_sensor["category"].dropna().unique().tolist() if c])
        selected_cat = st.sidebar.selectbox("Commodity Category", cat_options, index=0, key="weather_cat_filter")
    else:
        selected_cat = "All"

    # Commodity Filter
    if "commodity_name" in enriched_sensor.columns:
        if selected_cat != "All":
            comms_available = sorted(enriched_sensor[enriched_sensor["category"] == selected_cat]["commodity_name"].dropna().unique().tolist())
        else:
            comms_available = sorted(enriched_sensor["commodity_name"].dropna().unique().tolist())
        comm_options = ["All"] + comms_available
        selected_comm = st.sidebar.selectbox("Commodity Variety", comm_options, index=0, key="weather_comm_filter")
    else:
        selected_comm = "All"

    # Reefer Container Filter
    containers = ["All"] + sorted(enriched_sensor["container_id"].dropna().unique().tolist())
    selected_container = st.sidebar.selectbox("Reefer Container ID", containers, index=0, key="weather_cont_filter")

    # Sensor Status Filter
    statuses = ["All", "Normal", "Warning", "Critical"]
    selected_status = st.sidebar.selectbox("Telemetry Condition Status", statuses, index=0, key="weather_status_filter")

    # Apply Filters
    filtered_sensor = enriched_sensor.copy()
    if date_range and len(date_range) == 2:
        start_d, end_d = date_range
        filtered_sensor = filtered_sensor[
            (filtered_sensor["timestamp_dt"].dt.date >= start_d)
            & (filtered_sensor["timestamp_dt"].dt.date <= end_d)
        ]
    if selected_cat != "All" and "category" in filtered_sensor.columns:
        filtered_sensor = filtered_sensor[filtered_sensor["category"] == selected_cat]
    if selected_comm != "All" and "commodity_name" in filtered_sensor.columns:
        filtered_sensor = filtered_sensor[filtered_sensor["commodity_name"] == selected_comm]
    if selected_container != "All":
        filtered_sensor = filtered_sensor[filtered_sensor["container_id"] == selected_container]
    if selected_status != "All":
        filtered_sensor = filtered_sensor[filtered_sensor["sensor_status"] == selected_status]

    # Handle Empty Data Condition Gracefully
    if filtered_sensor.empty:
        st.warning("⚠️ No environmental telemetry records match the selected filter criteria. Please broaden your selection.")
        return

    # Run ML Anomaly Detection on filtered telemetry
    sensor_ml, ml_summary = run_sensor_anomaly_detection(filtered_sensor)

    # Dynamic KPI Cards computed strictly from filtered data
    avg_temp = float(filtered_sensor["temperature"].mean())
    avg_hum = float(filtered_sensor["humidity"].mean())
    max_temp = float(filtered_sensor["temperature"].max())
    env_alerts = int((filtered_sensor["sensor_status"] != "Normal").sum())
    avg_vibe = float(filtered_sensor["vibration"].mean())

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(render_kpi_card("Avg Temperature", f"{avg_temp:.1f} °C", "Chamber baseline", icon="🌡️"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("Avg Humidity", f"{avg_hum:.1f} %", "Chamber saturation", icon="💧"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("Max Temperature", f"{max_temp:.1f} °C", "Extreme excursion", delta=f"{max_temp - avg_temp:+.1f}°C deviation", delta_color="negative", icon="🔥"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("Environmental Alerts", f"{env_alerts:,}", "Thermal & humidity breaches", delta=f"{env_alerts} occurrences", delta_color="negative", icon="🚨"), unsafe_allow_html=True)
    with k5:
        st.markdown(render_kpi_card("Avg Vibration", f"{avg_vibe:.2f} g", "Chassis kinetic baseline", icon="〰️"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Configurable Environmental Thresholds Expander (Project Assumptions)
    w_stats = compute_sensor_statistical_summary(filtered_sensor)
    with st.expander("⚙️ Configure Parametric Environmental Thresholds & Min/Avg/Max Summary (Project Assumptions)"):
        st.caption(
            "⚠️ **Project Assumption Notice:** Thresholds below are hypothetical project-defined assumptions "
            "for simulation and are **not validated industrial safety standards**."
        )
        ws1, ws2, ws3 = st.columns(3)
        with ws1:
            st.metric("Temperature (Min / Avg / Max)", f"{w_stats['temp_avg']} °C", f"{w_stats['temp_min']}°C to {w_stats['temp_max']}°C")
        with ws2:
            st.metric("Humidity (Min / Avg / Max)", f"{w_stats['hum_avg']} %", f"{w_stats['hum_min']}% to {w_stats['hum_max']}%")
        with ws3:
            st.metric("Vibration (Min / Avg / Max)", f"{w_stats['vibe_avg']} g", f"{w_stats['vibe_min']}g to {w_stats['vibe_max']}g")

        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            warn_temp_thresh = st.slider("Thermal Warning Boundary (°C)", min_value=12.0, max_value=24.0, value=15.0, step=0.5)
        with tc2:
            crit_temp_thresh = st.slider("Thermal Critical Boundary (°C)", min_value=18.0, max_value=32.0, value=22.0, step=0.5)
        with tc3:
            crit_hum_thresh = st.slider("Moisture Critical Boundary (% RH)", min_value=85.0, max_value=99.0, value=95.0, step=1.0)

        w_excursions = detect_project_threshold_excursions(
            filtered_sensor, max_temp=warn_temp_thresh, min_temp=0.0, max_hum=crit_hum_thresh, max_vibe=2.5
        )
        if not w_excursions.empty:
            st.warning(
                f"🚨 {len(w_excursions):,} reading(s) across {w_excursions['shipment_id'].nunique()} shipment(s) "
                f"exceeded Temp > {warn_temp_thresh}°C or Humidity > {crit_hum_thresh}%."
            )
            st.dataframe(
                w_excursions[[
                    "sensor_id", "shipment_id", "container_id", "timestamp",
                    "temperature", "humidity", "vibration", "excursion_reason"
                ]].head(25),
                width="stretch",
                height=180,
            )
        else:
            st.success("🟢 All filtered readings fall within the configured project-assumption boundaries.")

    st.subheader(f"📊 Micro-Climate Analytical Suite ({len(filtered_sensor):,} telemetry points)")

    # 1. Temperature trend
    # 2. Humidity trend
    r1_c1, r1_c2 = st.columns(2)
    sample_series = filtered_sensor.sort_values("timestamp").head(150)
    with r1_c1:
        fig_t = create_line_chart(sample_series, "timestamp", "temperature", title="1. Reefer Internal Temperature Trajectory (°C)", y_title="Temperature (°C)")
        st.plotly_chart(fig_t, width="stretch")

    with r1_c2:
        fig_h = create_line_chart(sample_series, "timestamp", "humidity", title="2. Internal Relative Humidity Saturation (%)", y_title="Humidity (%)")
        st.plotly_chart(fig_h, width="stretch")

    # 3. Temperature versus humidity
    # 4. Vibration analysis
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        scatter_sample = sensor_ml.sample(n=min(1000, len(sensor_ml)), random_state=42) if len(sensor_ml) > 0 else sensor_ml
        fig_scat = create_scatter_plot(scatter_sample, 
                                       "temperature", "humidity", color_col="sensor_status", 
                                       title="3. Temperature vs. Humidity Exposure Profile")
        st.plotly_chart(fig_scat, width="stretch")

    with r2_c2:
        fig_vibe_hist = px.histogram(filtered_sensor, x="vibration", nbins=30, title="4. Vibration Accelerometer Distribution (g RMS)", color_discrete_sequence=[COLORS["primary"]])
        fig_vibe_hist.update_layout(**THEME_LAYOUT)
        st.plotly_chart(fig_vibe_hist, width="stretch")

    # 5. Environmental condition distribution
    # 6. Container-wise environmental comparison
    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        stat_colors = {"Normal": COLORS["info"], "Warning": COLORS["warning"], "Critical": COLORS["critical"]}
        fig_stat = create_donut_chart(filtered_sensor, "sensor_status", title="5. Environmental Condition Classification", color_map=stat_colors)
        st.plotly_chart(fig_stat, width="stretch")

    with r3_c2:
        cont_compare = filtered_sensor.groupby("container_id").agg({"temperature": "mean", "humidity": "mean"}).reset_index().head(12)
        fig_cont = go.Figure()
        fig_cont.add_trace(go.Bar(x=cont_compare["container_id"], y=cont_compare["temperature"], name="Avg Temp (°C)", marker_color=COLORS["critical"]))
        fig_cont.add_trace(go.Bar(x=cont_compare["container_id"], y=cont_compare["humidity"], name="Avg Humidity (%)", marker_color=COLORS["secondary"]))
        fig_cont.update_layout(barmode="group", title="6. Container-Wise Micro-Climate Comparison", **THEME_LAYOUT)
        st.plotly_chart(fig_cont, width="stretch")

    # 7. Daily temperature variation
    # 8. Environmental anomaly analysis (Isolation Forest)
    r4_c1, r4_c2 = st.columns(2)
    with r4_c1:
        sensor_daily = filtered_sensor.copy()
        sensor_daily["date"] = pd.to_datetime(sensor_daily["timestamp"]).dt.strftime("%Y-%m-%d")
        daily_spread = sensor_daily.groupby("date")["temperature"].agg(["min", "mean", "max"]).reset_index().tail(25)
        
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Scatter(x=daily_spread["date"], y=daily_spread["max"], name="Max Recorded", line={"color": COLORS["critical"]}))
        fig_daily.add_trace(go.Scatter(x=daily_spread["date"], y=daily_spread["min"], name="Min Recorded", line={"color": COLORS["info"]}, fill="tonexty", fillcolor="rgba(16, 36, 58, 0.1)"))
        fig_daily.add_trace(go.Scatter(x=daily_spread["date"], y=daily_spread["mean"], name="Mean Temperature", line={"color": COLORS["primary"], "width": 2}))
        fig_daily.update_layout(title="7. Daily Reefer Ambient Range & Spread", **THEME_LAYOUT)
        st.plotly_chart(fig_daily, width="stretch")

    with r4_c2:
        ml_counts = sensor_ml["ml_anomaly_label"].value_counts().reset_index()
        ml_counts.columns = ["label", "count"]
        fig_ml_bar = create_bar_chart(ml_counts, "label", "count", color_col="label", 
                                      color_map={"Normal": COLORS["info"], "Anomaly": COLORS["critical"]},
                                      title="8. Isolation Forest ML Sensor Anomaly Detection Distribution")
        st.plotly_chart(fig_ml_bar, width="stretch")

    # 9. Micro-Climate Telemetry vs. Shipment Transit Conditions
    st.markdown("---")
    st.subheader("🚚 Micro-Climate Telemetry vs. Consignment Shipment Conditions")
    st.caption("Demonstrating the direct correlation between internal reefer atmosphere and fleet shipment health status.")

    weather_rel_df = compute_weather_shipment_relationship(filtered_sensor, shipments_df)
    if not weather_rel_df.empty:
        w_c1, w_c2 = st.columns(2)
        with w_c1:
            fig_rel_temp = go.Figure()
            fig_rel_temp.add_trace(go.Bar(
                x=weather_rel_df["shipment_status"], y=weather_rel_df["avg_temperature"],
                name="Avg Temp (°C)", marker_color=COLORS["primary"]
            ))
            fig_rel_temp.add_trace(go.Bar(
                x=weather_rel_df["shipment_status"], y=weather_rel_df["max_temperature"],
                name="Peak Temp (°C)", marker_color=COLORS["critical"]
            ))
            fig_rel_temp.update_layout(
                barmode="group",
                title="9. Thermal Exposure Profile across Shipment Statuses",
                yaxis_title="Temperature (°C)",
                **THEME_LAYOUT
            )
            st.plotly_chart(fig_rel_temp, width="stretch")

        with w_c2:
            fig_rel_vibe = go.Figure()
            fig_rel_vibe.add_trace(go.Bar(
                x=weather_rel_df["shipment_status"], y=weather_rel_df["avg_vibration"],
                name="Avg Vibration (g)", marker_color=COLORS["info"]
            ))
            fig_rel_vibe.add_trace(go.Bar(
                x=weather_rel_df["shipment_status"], y=weather_rel_df["max_vibration"],
                name="Peak Shock (g)", marker_color=COLORS["warning"]
            ))
            fig_rel_vibe.update_layout(
                barmode="group",
                title="10. Mechanical Vibration Exposure across Shipment Statuses",
                yaxis_title="Vibration Acceleration (g)",
                **THEME_LAYOUT
            )
            st.plotly_chart(fig_rel_vibe, width="stretch")

    # ------------------------------------------------------------------
    # 11. Commodity-Specific Storage Condition Intelligence & Alerts
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🌾 Commodity-Specific Storage Condition Intelligence")
    st.caption(
        "Compares container temperature & humidity telemetry against each commodity's configured "
        "storage envelope and connects breaches with spoilage risk scores."
    )

    risk_df = calculate_shipment_risk(shipments_df, commodities_df, filtered_sensor)
    cond_summary_df, cond_alerts_df = evaluate_commodity_storage_conditions(
        filtered_sensor, shipments_df, commodities_df, risk_df=risk_df
    )

    if not cond_summary_df.empty:
        total_valid_readings = int(cond_summary_df["readings_count"].sum())
        total_breaches = int(len(cond_alerts_df))
        overall_comp = round(((total_valid_readings - total_breaches) / max(1, total_valid_readings)) * 100.0, 1)
        invalid_cnt = int(cond_summary_df["invalid_readings"].sum())

        cs1, cs2, cs3, cs4 = st.columns(4)
        with cs1:
            st.metric("Commodities Audited", f"{len(cond_summary_df):,}")
        with cs2:
            st.metric("Storage Envelope Compliance", f"{overall_comp}%")
        with cs3:
            st.metric("Commodity Limit Breaches", f"{total_breaches:,}")
        with cs4:
            st.metric("Invalid Readings Excluded", f"{invalid_cnt:,}")

        if total_breaches > 0:
            st.warning(
                f"⚠️ **{total_breaches:,} sensor reading(s)** exceeded commodity-specific storage limits "
                f"across **{cond_alerts_df['commodity_name'].nunique()} commodity type(s)**."
            )
        else:
            st.success("🟢 All valid sensor readings are within their commodity-specific storage envelopes.")

        fig_comp = create_bar_chart(
            cond_summary_df.head(12),
            "commodity_name",
            "compliance_rate_pct",
            title="11. Storage Envelope Compliance Rate (%) by Commodity",
        )
        st.plotly_chart(fig_comp, width="stretch")

        st.dataframe(
            cond_summary_df.rename(columns={
                "commodity_name": "Commodity",
                "sensitivity_level": "Sensitivity",
                "safe_temp_range": "Safe Temp",
                "max_humidity_limit": "Max RH (%)",
                "readings_count": "Valid Readings",
                "invalid_readings": "Invalid",
                "avg_temp": "Avg Temp (°C)",
                "avg_humidity": "Avg RH (%)",
                "temp_breach_count": "Temp Breaches",
                "hum_breach_count": "RH Breaches",
                "compliance_rate_pct": "Compliance (%)",
                "avg_risk_score": "Avg Risk Score",
            }),
            width="stretch",
            height=240,
        )

        if not cond_alerts_df.empty:
            with st.expander(f"🚨 View Commodity Storage Limit Breach Alerts ({len(cond_alerts_df):,} records)", expanded=False):
                st.dataframe(
                    cond_alerts_df.head(50).rename(columns={
                        "sensor_id": "Sensor ID",
                        "shipment_id": "Shipment ID",
                        "commodity_name": "Commodity",
                        "timestamp": "Timestamp",
                        "temperature": "Temp (°C)",
                        "safe_temp_range": "Safe Temp",
                        "humidity": "RH (%)",
                        "max_humidity_limit": "Max RH (%)",
                        "breach_reason": "Limit Breach Detail",
                    }),
                    width="stretch",
                    height=220,
                )
    else:
        st.info("No linked commodity and sensor telemetry records available for storage condition analysis.")


if __name__ == "__main__":
    render()
else:
    render()
