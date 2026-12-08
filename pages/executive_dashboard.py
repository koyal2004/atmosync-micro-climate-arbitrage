"""
AtmoSync - Page 1: Executive Dashboard
Executive overview of agricultural supply chain operations, fleet status, and market signals.
Dynamic KPIs, interactive filters, and Plotly visualizations driven by SQLite data.

All values are computed dynamically from database records — nothing is hardcoded.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from database.database import load_tables_batch, execute_query
from utils.helpers import render_kpi_card, format_currency, format_quantity, sanitize_error_message
from utils.charts import (
    create_donut_chart, create_line_chart, create_bar_chart,
    create_dual_axis_chart, create_state_market_map
)
from modules.risk_engine import calculate_shipment_risk, get_risk_summary
from modules.analytics import (
    compute_executive_dashboard_summary,
    compute_shipment_performance_analytics,
    compute_period_comparison,
)
from modules.data_cleaning import (
    get_data_quality_dataframe,
    run_comprehensive_validation,
    validate_cross_table_relationships,
)
from modules.alert_engine import (
    acknowledge_alert,
    enrich_alerts_with_context,
    fetch_active_alerts,
    filter_alerts,
    get_alert_summary,
    resolve_alert,
    sanitize_alerts_dataframe,
)
from config.settings import PERSISTENT_DISCLAIMER, COLORS, DATASET_LABEL


def render():
    # Academic disclaimer banner
    st.markdown(
        '<div class="disclaimer-banner"><strong>Academic Research Mode:</strong> '
        + PERSISTENT_DISCLAIMER
        + "</div>",
        unsafe_allow_html=True,
    )

    st.title("AtmoSync – Executive Overview")
    st.caption(
        f"Agricultural Supply Chain Telemetry & Market Arbitrage Intelligence • {DATASET_LABEL}"
    )

    # ------------------------------------------------------------------
    # Load all tables from database
    # ------------------------------------------------------------------
    try:
        tables = load_tables_batch([
            "shipments", "commodities", "markets",
            "sensor_readings", "market_prices", "arbitrage_opportunities",
        ])
        shipments_df = tables["shipments"]
        commodities_df = tables["commodities"]
        markets_df = tables["markets"]
        sensor_df = tables["sensor_readings"]
        prices_df = tables["market_prices"]
        arb_df = tables["arbitrage_opportunities"]
    except Exception as e:
        st.error(sanitize_error_message(e, "Failed to load data from database"))
        return

    if shipments_df.empty:
        st.warning(
            "Database contains no records. Please generate synthetic data in Reports & Data Management."
        )
        return

    # ------------------------------------------------------------------
    # Interactive Filters – Sidebar
    # ------------------------------------------------------------------
    st.sidebar.markdown("### 🎛️ Executive Filters")

    # Date range filter
    if "departure_date" in shipments_df.columns:
        shipments_df["departure_date_dt"] = pd.to_datetime(
            shipments_df["departure_date"], errors="coerce"
        )
        min_date = shipments_df["departure_date_dt"].min()
        max_date = shipments_df["departure_date_dt"].max()
        if pd.notna(min_date) and pd.notna(max_date):
            date_range = st.sidebar.date_input(
                "Date Range",
                value=(min_date.date(), max_date.date()),
                min_value=min_date.date(),
                max_value=max_date.date(),
                key="exec_date_range",
            )
        else:
            date_range = None
    else:
        date_range = None

    # State filter
    all_states = ["All"] + sorted(markets_df["state"].unique().tolist())
    selected_state = st.sidebar.selectbox("Filter by State", all_states, index=0, key="exec_state")

    # Commodity filter
    comm_names_map = dict(zip(commodities_df["commodity_id"], commodities_df["commodity_name"]))
    all_cats = ["All"] + sorted(commodities_df["category"].unique().tolist())
    selected_cat = st.sidebar.selectbox("Commodity Category", all_cats, index=0, key="exec_cat")

    # Market filter
    all_markets_list = ["All"] + sorted(markets_df["market_name"].unique().tolist())
    selected_market = st.sidebar.selectbox("Market", all_markets_list, index=0, key="exec_market")

    # Shipment status filter
    all_statuses = ["All"] + sorted(shipments_df["shipment_status"].unique().tolist())
    selected_status = st.sidebar.selectbox("Shipment Status", all_statuses, index=0, key="exec_status")

    # ------------------------------------------------------------------
    # Apply Filters
    # ------------------------------------------------------------------
    filtered_ships = shipments_df.copy()

    # Date filter
    if date_range and len(date_range) == 2:
        start_dt, end_dt = date_range
        if "departure_date_dt" in filtered_ships.columns:
            filtered_ships = filtered_ships[
                (filtered_ships["departure_date_dt"].dt.date >= start_dt)
                & (filtered_ships["departure_date_dt"].dt.date <= end_dt)
            ]

    # Status filter
    if selected_status != "All":
        filtered_ships = filtered_ships[filtered_ships["shipment_status"] == selected_status]

    # State filter
    if selected_state != "All":
        valid_mkts = markets_df[markets_df["state"] == selected_state]["market_id"].tolist()
        filtered_ships = filtered_ships[
            filtered_ships["source_market_id"].isin(valid_mkts)
            | filtered_ships["destination_market_id"].isin(valid_mkts)
        ]

    # Commodity category filter
    if selected_cat != "All":
        valid_comms = commodities_df[commodities_df["category"] == selected_cat][
            "commodity_id"
        ].tolist()
        filtered_ships = filtered_ships[filtered_ships["commodity_id"].isin(valid_comms)]

    # Market filter
    if selected_market != "All":
        valid_mkt_ids = markets_df[markets_df["market_name"] == selected_market][
            "market_id"
        ].tolist()
        filtered_ships = filtered_ships[
            filtered_ships["source_market_id"].isin(valid_mkt_ids)
            | filtered_ships["destination_market_id"].isin(valid_mkt_ids)
        ]

    # Filter related prices, sensors, and arbitrage consistently with active filters
    filtered_prices = prices_df.copy()
    if not filtered_prices.empty:
        if selected_cat != "All":
            valid_cat_comms = commodities_df[commodities_df["category"] == selected_cat]["commodity_id"].tolist()
            filtered_prices = filtered_prices[filtered_prices["commodity_id"].isin(valid_cat_comms)]
        if selected_state != "All":
            valid_state_mkts = markets_df[markets_df["state"] == selected_state]["market_id"].tolist()
            filtered_prices = filtered_prices[filtered_prices["market_id"].isin(valid_state_mkts)]
        if selected_market != "All":
            valid_mkt_ids = markets_df[markets_df["market_name"] == selected_market]["market_id"].tolist()
            filtered_prices = filtered_prices[filtered_prices["market_id"].isin(valid_mkt_ids)]

    filtered_sensors = (
        sensor_df[sensor_df["shipment_id"].isin(filtered_ships["shipment_id"])].copy()
        if not sensor_df.empty and not filtered_ships.empty
        else pd.DataFrame()
    )

    filtered_arb = (
        arb_df[arb_df["shipment_id"].isin(filtered_ships["shipment_id"])].copy()
        if not arb_df.empty and not filtered_ships.empty
        else pd.DataFrame()
    )

    risk_df = calculate_shipment_risk(filtered_ships, commodities_df, filtered_sensors) if not filtered_ships.empty else pd.DataFrame()

    # ------------------------------------------------------------------
    # Compute KPIs dynamically from filtered data
    # ------------------------------------------------------------------
    kpis = compute_executive_dashboard_summary(
        filtered_ships, filtered_prices, filtered_sensors, filtered_arb, risk_df, commodities_df
    )
    perf_summary = compute_shipment_performance_analytics(filtered_ships)
    period_comp = compute_period_comparison(filtered_ships, filtered_sensors)

    # ------------------------------------------------------------------
    # KPI Cards – 8 Dynamic KPIs in 4x2 Grid
    # ------------------------------------------------------------------
    st.markdown("#### 📌 Key Performance Indicators")
    st.caption("⚠️ All metrics below are computed dynamically from filtered synthetic demonstration data.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_kpi_card(
                "Total Shipments",
                f"{kpis['total_ships']:,}",
                f"{perf_summary['total_tonnage_mt']:,.1f} MT cargo (filtered)",
                icon="📦",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                "Active Shipments",
                f"{kpis['active_ships']:,}",
                "In Transit, Delayed, At Risk",
                delta=f"{kpis['active_pct']:.1f}% of filtered fleet",
                delta_color="positive",
                icon="🚚",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                "Avg Spoilage Risk",
                f"{kpis['avg_spoilage_risk']:.1f} / 100",
                "Project-defined heuristic score",
                delta="Elevated Stress" if kpis["avg_spoilage_risk"] >= 50 else "Nominal Range",
                delta_color="negative" if kpis["avg_spoilage_risk"] >= 50 else "positive",
                icon="🧪",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card(
                "Potential Arbitrage",
                f"{kpis['potential_arb_count']:,}",
                "Simulated profitable routes",
                delta=f"Peak: {format_currency(kpis['peak_arb_benefit'])}" if kpis["peak_arb_benefit"] > 0 else "No positive leads",
                delta_color="positive" if kpis["potential_arb_count"] > 0 else "normal",
                icon="💡",
            ),
            unsafe_allow_html=True,
        )

    k5, k6, k7, k8 = st.columns(4)
    with k5:
        st.markdown(
            render_kpi_card(
                "Avg Commodity Price",
                f"₹{kpis['avg_commodity_price']:.2f}/kg",
                "Weighted modal rate (filtered)",
                icon="💰",
            ),
            unsafe_allow_html=True,
        )
    with k6:
        st.markdown(
            render_kpi_card(
                "High-Risk Shipments",
                f"{kpis['high_risk_ships']:,}",
                "At Risk / High-Critical tier",
                delta=f"{kpis['high_risk_ships']} require attention",
                delta_color="negative" if kpis["high_risk_ships"] > 0 else "positive",
                icon="⚠️",
            ),
            unsafe_allow_html=True,
        )
    with k7:
        st.markdown(
            render_kpi_card(
                "Total Commodities",
                f"{kpis['total_comms']:,}",
                "Unique varieties in scope",
                icon="🌾",
            ),
            unsafe_allow_html=True,
        )
    with k8:
        st.markdown(
            render_kpi_card(
                "IoT Sensor Readings",
                f"{kpis['total_sensor_readings']:,}",
                f"Avg {kpis['avg_temp']:.1f}°C | {kpis['avg_hum']:.1f}% RH",
                icon="📡",
            ),
            unsafe_allow_html=True,
        )

    with st.expander("ℹ️ KPI Definitions & Calculation Guide (Synthetic Simulation)"):
        st.markdown(
            """
            - **Total & Active Shipments:** Count of filtered consignments and active highway runs (*In Transit*, *Delayed*, *At Risk*).
            - **Avg Spoilage Risk (0–100):** Project-defined heuristic score combining thermal excursion, humidity stress, vibration shock, and commodity sensitivity (not a scientifically validated biochemical model).
            - **Potential Arbitrage:** Simulated rerouting scenarios yielding positive estimated net benefit after deducting detour freight, handling, and quality-loss costs.
            - **Avg Commodity Price:** Mean modal wholesale rate (`₹/kg`) across the selected market/category scope.
            """
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Handle empty filtered results
    # ------------------------------------------------------------------
    if filtered_ships.empty:
        st.warning(
            "⚠️ No shipments match the current filter combination. "
            "Adjust the sidebar filters (Date Range, State, Category, Market, or Status) to view dashboard analytics."
        )
        return

    # ------------------------------------------------------------------
    # Shipment Performance Summary & Time-Based Period Comparison
    # ------------------------------------------------------------------
    st.subheader("📈 Fleet Performance & Time-Based Period Comparison")
    perf_c1, perf_c2, perf_c3, perf_c4 = st.columns(4)
    with perf_c1:
        st.metric("Delivered Completion Rate", f"{perf_summary['on_time_rate_pct']}%", f"Avg Distance: {perf_summary['avg_transit_distance_km']} km")
    with perf_c2:
        st.metric("Delay Incidence Rate", f"{perf_summary['delay_rate_pct']}%", f"Cost: ₹{perf_summary['avg_cost_per_ton_km']}/ton-km")
    with perf_c3:
        if period_comp["has_comparison"]:
            st.metric(
                f"Recent vs. Earlier Shipments",
                f"{period_comp['recent_ships']:,} vs {period_comp['early_ships']:,}",
                f"{period_comp['ship_delta_pct']:+.1f}% since {period_comp['midpoint_date']}"
            )
        else:
            st.metric("Period Comparison", "Single Window", "Expand date range to compare")
    with perf_c4:
        if period_comp["has_comparison"]:
            temp_diff = round(period_comp["recent_avg_temp"] - period_comp["early_avg_temp"], 1)
            st.metric(
                "Thermal Shift (Recent vs Early)",
                f"{period_comp['recent_avg_temp']} °C",
                f"{temp_diff:+.1f} °C vs {period_comp['early_avg_temp']} °C",
                delta_color="inverse" if temp_diff > 0.5 else "normal"
            )
        else:
            st.metric("Avg Reefer Temp", f"{kpis['avg_temp']} °C", f"{kpis['avg_hum']}% RH")

    # High-Risk Shipments Alert Table
    if not risk_df.empty:
        urgent_ships = risk_df[risk_df["risk_category"].isin(["Critical", "High"])].sort_values("risk_score", ascending=False)
        if not urgent_ships.empty:
            with st.expander(f"🚨 High-Risk Shipments Requiring Attention ({len(urgent_ships):,} consignments)", expanded=False):
                st.caption("Consignments scoring >= 50 on the project-defined spoilage risk scale.")
                st.dataframe(
                    urgent_ships[[
                        "shipment_id", "commodity_name", "shipment_status",
                        "average_temperature", "average_humidity", "risk_score",
                        "risk_category", "recommended_action"
                    ]].head(15).rename(columns={
                        "shipment_id": "Shipment ID",
                        "commodity_name": "Commodity",
                        "shipment_status": "Status",
                        "average_temperature": "Avg Temp (°C)",
                        "average_humidity": "Avg Humidity (%)",
                        "risk_score": "Risk Score",
                        "risk_category": "Risk Tier",
                        "recommended_action": "Recommended Action"
                    }),
                    width="stretch",
                    height=220,
                )

    # ------------------------------------------------------------------
    # Row 1: Shipment Status Distribution & Commodity Price Comparison
    # ------------------------------------------------------------------
    st.subheader("📊 Shipment Status & Commodity Pricing")
    r1_col1, r1_col2 = st.columns([1, 1])

    with r1_col1:
        status_colors = {
            "In Transit": COLORS["info"],
            "Delivered": COLORS["success"],
            "Completed": COLORS["primary"],
            "At Risk": COLORS["critical"],
            "Delayed": COLORS["warning"],
        }
        fig_donut = create_donut_chart(
            filtered_ships,
            "shipment_status",
            title="1. Shipment Status Distribution",
            color_map=status_colors,
        )
        st.plotly_chart(fig_donut, width="stretch")

    with r1_col2:
        # Commodity Price Comparison – avg modal price by commodity category (filtered)
        comm_price_merge = filtered_prices.merge(
            commodities_df[["commodity_id", "category"]], on="commodity_id", how="left"
        )
        if not comm_price_merge.empty:
            cat_prices = (
                comm_price_merge.groupby("category")["modal_price"]
                .mean()
                .reset_index()
                .sort_values("modal_price", ascending=False)
            )
            fig_price_comp = create_bar_chart(
                cat_prices,
                "category",
                "modal_price",
                title="2. Commodity Price Comparison (Avg Modal ₹/kg)",
                orientation="v",
            )
            st.plotly_chart(fig_price_comp, width="stretch")
        else:
            st.info("No price data matches the current filters.")

    # ------------------------------------------------------------------
    # Row 2: Temperature & Humidity Trends + Spoilage Risk Distribution
    # ------------------------------------------------------------------
    st.subheader("🌡️ Environmental Telemetry & Spoilage Risk")
    r2_col1, r2_col2 = st.columns([1, 1])

    with r2_col1:
        if not filtered_sensors.empty:
            sensor_daily = filtered_sensors.copy()
            sensor_daily["date"] = pd.to_datetime(sensor_daily["timestamp"]).dt.strftime(
                "%Y-%m-%d"
            )
            daily_telemetry = (
                sensor_daily.groupby("date")
                .agg({"temperature": "mean", "humidity": "mean"})
                .reset_index()
                .sort_values("date")
                .tail(30)
            )
            fig_dual = create_dual_axis_chart(
                daily_telemetry,
                "date",
                "temperature",
                "humidity",
                "Avg Temp (°C)",
                "Avg Humidity (%)",
                "3. Temperature & Humidity Trends (Filtered Scope)",
            )
            st.plotly_chart(fig_dual, width="stretch")
        else:
            st.info("No sensor telemetry matches the current filters.")

    with r2_col2:
        if not risk_df.empty:
            risk_color_map = {
                "Low": COLORS["success"],
                "Moderate": COLORS["info"],
                "High": COLORS["warning"],
                "Critical": COLORS["critical"],
            }
            fig_risk_donut = create_donut_chart(
                risk_df,
                "risk_category",
                title="4. Spoilage Risk Distribution (Project-Defined Tiers)",
                color_map=risk_color_map,
            )
            st.plotly_chart(fig_risk_donut, width="stretch")
        else:
            st.info("No risk data to display for current filters.")

    # ------------------------------------------------------------------
    # Row 3: Market-wise Analytics & State-wise Shipment Visualization
    # ------------------------------------------------------------------
    st.subheader("🏛️ Market Analytics & Geographical Footprint")
    r3_col1, r3_col2 = st.columns([1, 1])

    with r3_col1:
        # Market-wise average price analytics (filtered)
        if not filtered_prices.empty:
            top_mkt_prices = filtered_prices.groupby("market_id")["modal_price"].mean().reset_index()
            top_mkt_prices = top_mkt_prices.merge(
                markets_df[["market_id", "market_name", "state"]], on="market_id", how="left"
            )
            top_10_mkt = top_mkt_prices.sort_values("modal_price", ascending=False).head(10)
            fig_mkt_p = create_bar_chart(
                top_10_mkt,
                "market_name",
                "modal_price",
                color_col="state",
                title="5. Market-wise Average Price Analytics (₹/kg)",
            )
            st.plotly_chart(fig_mkt_p, width="stretch")
        else:
            st.info("No market price data matches the current filters.")

    with r3_col2:
        # State-wise shipment visualization using coordinates
        if not markets_df.empty and "latitude" in markets_df.columns:
            fig_map = create_state_market_map(markets_df)
            st.plotly_chart(fig_map, width="stretch")
        else:
            st.info("No geographic market data available for map visualization.")

    # ------------------------------------------------------------------
    # Row 4: Commodity-Wise Performance & Arbitrage Opportunities
    # ------------------------------------------------------------------
    st.subheader("💡 Commodity-Wise Performance & Arbitrage Intelligence")
    r4_col1, r4_col2 = st.columns([1, 1])

    with r4_col1:
        # Commodity-wise shipped tonnage & avg spoilage risk comparison
        if not risk_df.empty:
            comm_perf = (
                risk_df.groupby("commodity_name")
                .agg({"quantity_kg": "sum", "risk_score": "mean"})
                .reset_index()
                .sort_values("quantity_kg", ascending=False)
                .head(10)
            )
            comm_perf["quantity_MT"] = (comm_perf["quantity_kg"] / 1000.0).round(1)
            comm_perf["risk_score"] = comm_perf["risk_score"].round(1)
            fig_comm_bar = create_bar_chart(
                comm_perf,
                "commodity_name",
                "quantity_MT",
                title="7. Top Commodities by Shipped Volume (Metric Tonnes)",
                orientation="v",
            )
            st.plotly_chart(fig_comm_bar, width="stretch")
        else:
            st.info("No commodity volume data for current filters.")

    with r4_col2:
        # Arbitrage net benefit analysis (filtered)
        if not filtered_arb.empty:
            top_arb_ships = filtered_arb.sort_values("estimated_net_benefit", ascending=False).head(10)
            fig_arb_bar = create_bar_chart(
                top_arb_ships,
                "shipment_id",
                "estimated_net_benefit",
                color_col="recommendation_status",
                title="8. Top Simulated Arbitrage Opportunities by Net Gain (₹)",
            )
            st.plotly_chart(fig_arb_bar, width="stretch")
        else:
            st.info("No arbitrage opportunities match the current shipment filters.")

    # ------------------------------------------------------------------
    # Row 5: Analytical Reports Summary & Quick Export
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📑 Analytical Reports & Export Summary")
    st.caption("Live record availability across all five AtmoSync analytical reports (navigate to Reports and Data Management for full multi-format downloads).")

    rep_summary_df = pd.DataFrame([
        {"Report Domain": "Shipment Summary", "Filtered Records": len(filtered_ships), "Key Highlight": f"{kpis['active_ships']:,} active / {perf_summary['on_time_rate_pct']}% delivered"},
        {"Report Domain": "IoT Sensor Analytics", "Filtered Records": len(filtered_sensors), "Key Highlight": f"Avg {kpis['avg_temp']:.1f}°C | {kpis['avg_hum']:.1f}% RH"},
        {"Report Domain": "Commodity Price Analysis", "Filtered Records": len(filtered_prices), "Key Highlight": f"Avg Modal ₹{kpis['avg_commodity_price']:.2f}/kg"},
        {"Report Domain": "Spoilage Risk Summary", "Filtered Records": len(risk_df), "Key Highlight": f"Avg Risk {kpis['avg_spoilage_risk']:.1f}/100 ({kpis['high_risk_ships']} High/Crit)"},
        {"Report Domain": "Market Arbitrage Opportunities", "Filtered Records": len(filtered_arb), "Key Highlight": f"{kpis['potential_arb_count']:,} profitable leads (Peak {format_currency(kpis['peak_arb_benefit'])})"},
    ])
    rep_c1, rep_c2 = st.columns([2.2, 1.0])
    with rep_c1:
        st.dataframe(rep_summary_df, width="stretch", height=215)
    with rep_c2:
        st.markdown("**Quick Filtered Export**")
        st.caption(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} • Synthetic Data")
        if not risk_df.empty:
            exec_csv = risk_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Executive Risk & Fleet CSV",
                data=exec_csv,
                file_name=f"AtmoSync_Executive_Summary_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                width="stretch",
                key="dl_exec_quick_csv",
            )
        st.info("Open **Reports and Data Management** in the sidebar for Excel (.xlsx), PDF, and ZIP archives.")

    # Operational Alert Center
    try:
        raw_alerts_df = fetch_active_alerts("All")
        all_alerts_df, _ = sanitize_alerts_dataframe(raw_alerts_df)
        alert_sum = get_alert_summary(all_alerts_df)
        with st.expander(
            f"🔔 Operational Alert Center: {alert_sum['total']:,} Total "
            f"({alert_sum['new']:,} New • {alert_sum['acknowledged']:,} Acknowledged • "
            f"{alert_sum['resolved']:,} Resolved | {alert_sum['critical']:,} Critical)",
            expanded=False,
        ):
            if all_alerts_df.empty:
                st.info("No operational alerts recorded.")
            else:
                af1, af2, af3, af4 = st.columns(4)
                with af1:
                    ed_status = st.selectbox("Alert Status", ["All", "New", "Acknowledged", "Resolved"], key="exec_alt_status")
                with af2:
                    ed_sev = st.selectbox("Severity", ["All", "Critical", "Warning"], key="exec_alt_sev")
                with af3:
                    type_opts = ["All"] + sorted(all_alerts_df["alert_type"].dropna().unique().tolist())
                    ed_type = st.selectbox("Alert Type", type_opts, key="exec_alt_type")
                with af4:
                    ship_opts = ["All"] + sorted(all_alerts_df["shipment_id"].dropna().unique().tolist())
                    ed_ship = st.selectbox("Shipment ID", ship_opts, key="exec_alt_ship")

                filtered_exec_alerts = filter_alerts(
                    all_alerts_df,
                    status=ed_status,
                    severity=ed_sev,
                    alert_type=ed_type,
                    shipment_id=ed_ship,
                )
                if filtered_exec_alerts.empty:
                    st.info("No alerts match the selected filters.")
                else:
                    enriched_alerts = enrich_alerts_with_context(
                        filtered_exec_alerts,
                        shipments_df=shipments_df,
                        commodities_df=commodities_df,
                        sensor_df=sensor_df,
                    )
                    disp_cols = [
                        c for c in (
                            "alert_id", "shipment_id", "commodity", "shipment_status",
                            "alert_type", "severity", "status", "telemetry_snapshot",
                            "timestamp", "description"
                        )
                        if c in enriched_alerts.columns
                    ]
                    st.dataframe(
                        enriched_alerts[disp_cols].head(50).rename(columns={
                            "alert_id": "Alert ID",
                            "shipment_id": "Shipment ID",
                            "commodity": "Commodity",
                            "shipment_status": "Shipment Status",
                            "alert_type": "Alert Type",
                            "severity": "Severity",
                            "status": "Status",
                            "telemetry_snapshot": "Sensor Telemetry",
                            "timestamp": "Timestamp",
                            "description": "Description",
                        }),
                        width="stretch",
                        height=230,
                    )
                    actionable = enriched_alerts[enriched_alerts["status"].isin(["New", "Acknowledged"])]
                    if not actionable.empty:
                        ac1, ac2, ac3 = st.columns([2.0, 1.0, 1.0])
                        with ac1:
                            sel_alt_id = st.selectbox(
                                "Manage Active Alert",
                                actionable["alert_id"].tolist(),
                                key="exec_manage_alert_id",
                            )
                        with ac2:
                            st.write("")
                            if st.button("Acknowledge Alert", key="exec_btn_ack", width="stretch"):
                                acknowledge_alert(sel_alt_id)
                                st.rerun()
                        with ac3:
                            st.write("")
                            if st.button("Resolve Alert", key="exec_btn_res", width="stretch"):
                                resolve_alert(sel_alt_id)
                                st.rerun()
    except Exception:
        pass

    # Dataset Quality & Synthetic Provenance Audit Strip
    try:
        audit_datasets = {
            "commodities": commodities_df,
            "markets": markets_df,
            "market_prices": prices_df,
            "shipments": shipments_df,
            "sensor_readings": sensor_df,
            "arbitrage_opportunities": arb_df,
            "alerts": all_alerts_df if "all_alerts_df" in locals() else pd.DataFrame(),
        }
        val_audit = run_comprehensive_validation(audit_datasets)
        rel_audit = validate_cross_table_relationships(audit_datasets)
        with st.expander(
            f"🛡️ Dataset Quality & Synthetic Provenance: "
            f"{val_audit['completeness_pct']}% Completeness • "
            f"{rel_audit['total_violations']} Orphan/FK Violations • "
            f"{val_audit.get('synthetic_pct', 100.0)}% Synthetic",
            expanded=False,
        ):
            dq1, dq2, dq3, dq4 = st.columns(4)
            with dq1:
                st.metric("Audited Records", f"{val_audit['total_records']:,}")
            with dq2:
                st.metric("Completeness", f"{val_audit['completeness_pct']}%")
            with dq3:
                st.metric("Orphan / FK Violations", f"{rel_audit['total_violations']:,}")
            with dq4:
                st.metric("Synthetic Provenance", f"{val_audit.get('synthetic_pct', 100.0)}%")
            st.dataframe(get_data_quality_dataframe(val_audit), width="stretch", height=220)
    except Exception:
        pass

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown(
        '<div class="footer-watermark">'
        "AtmoSync Executive Dashboard • Synthetic Demonstration Data • "
        "All values computed dynamically from database records"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render()
else:
    render()
