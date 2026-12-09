"""
AtmoSync - Advanced Analytics, Performance Metrics & Statistical Insights Engine
Computes dynamic operational insights, shipment performance analytics,
spoilage factor decompositions, and cross-market price spread matrices.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


def generate_automated_insights(
    prices_df: pd.DataFrame,
    shipments_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    arb_df: pd.DataFrame,
    comm_df: pd.DataFrame
) -> List[Dict[str, str]]:
    """
    Computes key data-driven natural language findings directly from the live datasets.
    """
    insights = []

    # 1. Price extremes & volatility
    if not prices_df.empty and not comm_df.empty:
        comm_names = dict(zip(comm_df["commodity_id"], comm_df["commodity_name"]))
        avg_prices = prices_df.groupby("commodity_id")["modal_price"].agg(["mean", "std", "min", "max"])

        if not avg_prices.empty:
            highest_id = avg_prices["mean"].idxmax()
            lowest_id = avg_prices["mean"].idxmin()
            highest_name = comm_names.get(highest_id, highest_id)
            lowest_name = comm_names.get(lowest_id, lowest_id)

            insights.append({
                "type": "Price Leadership",
                "icon": "📈",
                "text": f"Highest average modal price is commanded by {highest_name} at ₹{avg_prices.loc[highest_id, 'mean']:.2f}/kg, while {lowest_name} trades lowest at ₹{avg_prices.loc[lowest_id, 'mean']:.2f}/kg."
            })

            # Volatility
            valid_std = avg_prices[avg_prices["mean"] > 0]
            if not valid_std.empty:
                vol_id = (valid_std["std"] / valid_std["mean"]).idxmax()
                vol_name = comm_names.get(vol_id, vol_id)
                cv_pct = (valid_std.loc[vol_id, "std"] / valid_std.loc[vol_id, "mean"]) * 100.0
                insights.append({
                    "type": "Market Volatility",
                    "icon": "⚡",
                    "text": f"Greatest price dispersion occurs in {vol_name} with coefficient of variation {cv_pct:.1f}%, highlighting prime spatial price arbitrage conditions."
                })

    # 2. Environmental & Spoilage Stress
    if not sensor_df.empty:
        high_temp_count = int((sensor_df["sensor_status"] == "Critical").sum())
        mean_temp = float(sensor_df["temperature"].mean())
        max_temp = float(sensor_df["temperature"].max())
        insights.append({
            "type": "Micro-Climate Observation",
            "icon": "🌡️",
            "text": f"Fleet reefer chambers maintain a baseline average of {mean_temp:.1f}°C with a recorded peak of {max_temp:.1f}°C. {high_temp_count:,} telemetry packets violated critical temperature boundaries."
        })

    # 3. Arbitrage Highlights
    if not arb_df.empty:
        profitable_opps = arb_df[arb_df["is_profitable"] == True] if "is_profitable" in arb_df.columns else arb_df[arb_df["estimated_net_benefit"] > 0]
        if not profitable_opps.empty:
            best_opp = profitable_opps.sort_values("estimated_net_benefit", ascending=False).iloc[0]
            comm_name = best_opp.get("commodity_name", "Perishable Freight")
            alt_mkt = best_opp.get("alternative_market_name", "Alternative Mandi")
            gain_val = float(best_opp.get("estimated_net_benefit", 0.0))
            insights.append({
                "type": "Arbitrage Alpha",
                "icon": "💡",
                "text": f"Optimal rerouting prescription identified for shipment {best_opp.get('shipment_id', 'N/A')} ({comm_name}) diverted to {alt_mkt} with net recovery advantage of ₹{gain_val:,.2f}."
            })

    # 4. Fleet In Transit Status
    if not shipments_df.empty:
        at_risk = int((shipments_df["shipment_status"] == "At Risk").sum())
        in_transit = int((shipments_df["shipment_status"] == "In Transit").sum())
        insights.append({
            "type": "Transit Integrity",
            "icon": "🚚",
            "text": f"Currently {in_transit} shipments in active transit; {at_risk} containers are classified At Risk and prioritized for dynamic cold-chain intervention."
        })

    return insights


def compute_shipment_performance_analytics(shipments_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes fleet-wide shipment performance metrics:
    delivery/completion rate, delay rate, average planned duration,
    average cost per ton-km, and missing/inconsistent date count.
    """
    if shipments_df is None or shipments_df.empty:
        return {
            "total_shipments": 0,
            "on_time_rate_pct": 0.0,
            "delay_rate_pct": 0.0,
            "at_risk_rate_pct": 0.0,
            "avg_cost_per_ton_km": 0.0,
            "avg_transit_distance_km": 0.0,
            "total_tonnage_mt": 0.0,
            "avg_planned_duration_days": 0.0,
            "invalid_date_count": 0,
        }

    df = shipments_df.copy()
    status_s = df["shipment_status"].fillna("Unknown").astype(str) if "shipment_status" in df.columns else pd.Series("Unknown", index=df.index)
    qty_s = pd.to_numeric(df.get("quantity_kg", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    dist_s = pd.to_numeric(df.get("distance_km", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    cost_s = pd.to_numeric(df.get("transport_cost", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)

    total = len(df)
    delivered = int(status_s.isin(["Delivered", "Completed"]).sum())
    delayed = int((status_s == "Delayed").sum())
    at_risk = int((status_s == "At Risk").sum())

    # Safe duration calculation from departure_date -> expected_arrival_date
    dep_dt = pd.to_datetime(df.get("departure_date"), errors="coerce")
    arr_dt = pd.to_datetime(df.get("expected_arrival_date"), errors="coerce")
    valid_pair = dep_dt.notna() & arr_dt.notna() & (arr_dt >= dep_dt)
    invalid_date_count = int((~valid_pair).sum())
    durations = (arr_dt[valid_pair] - dep_dt[valid_pair]).dt.days.astype(float)
    avg_duration = round(float(durations.mean()), 1) if not durations.empty else 0.0

    total_ton_km = ((qty_s / 1000.0) * dist_s).sum()
    total_cost = float(cost_s.sum())
    avg_cost_per_ton_km = round(total_cost / max(1.0, float(total_ton_km)), 2)

    return {
        "total_shipments": total,
        "on_time_rate_pct": round((delivered / max(1, total)) * 100.0, 1),
        "delay_rate_pct": round((delayed / max(1, total)) * 100.0, 1),
        "at_risk_rate_pct": round((at_risk / max(1, total)) * 100.0, 1),
        "avg_cost_per_ton_km": avg_cost_per_ton_km,
        "avg_transit_distance_km": round(float(dist_s.mean()), 1),
        "total_tonnage_mt": round(float(qty_s.sum()) / 1000.0, 1),
        "avg_planned_duration_days": avg_duration,
        "invalid_date_count": invalid_date_count,
    }


def compute_shipment_cost_and_duration_breakdown(
    shipments_df: pd.DataFrame,
    group_by: str = "commodity",
) -> pd.DataFrame:
    """
    Aggregate shipment counts, completion rates, average planned duration (days),
    and transportation cost comparisons by commodity or corridor.
    """
    if shipments_df is None or shipments_df.empty or group_by not in shipments_df.columns:
        return pd.DataFrame()

    df = shipments_df.copy()
    df["_qty_kg"] = pd.to_numeric(df.get("quantity_kg", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    df["_dist_km"] = pd.to_numeric(df.get("distance_km", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    df["_cost"] = pd.to_numeric(df.get("transport_cost", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    df["_is_delivered"] = (
        df["shipment_status"].isin(["Delivered", "Completed"]).astype(int)
        if "shipment_status" in df.columns
        else 0
    )

    dep_dt = pd.to_datetime(df.get("departure_date"), errors="coerce")
    arr_dt = pd.to_datetime(df.get("expected_arrival_date"), errors="coerce")
    valid_dur = dep_dt.notna() & arr_dt.notna() & (arr_dt >= dep_dt)
    df["_duration_days"] = np.where(valid_dur, (arr_dt - dep_dt).dt.days.astype(float), np.nan)

    grouped = df.groupby(group_by, as_index=False).agg(
        shipments=("shipment_id", "count") if "shipment_id" in df.columns else ("_cost", "count"),
        delivered_count=("_is_delivered", "sum"),
        avg_duration_days=("_duration_days", "mean"),
        avg_distance_km=("_dist_km", "mean"),
        avg_transport_cost=("_cost", "mean"),
        total_transport_cost=("_cost", "sum"),
        total_tonnage_mt=("_qty_kg", lambda s: s.sum() / 1000.0),
    )
    grouped["completion_rate_pct"] = (
        (grouped["delivered_count"] / grouped["shipments"].clip(lower=1)) * 100.0
    ).round(1)
    grouped["avg_duration_days"] = grouped["avg_duration_days"].fillna(0.0).round(1)
    grouped["avg_distance_km"] = grouped["avg_distance_km"].round(1)
    grouped["avg_transport_cost"] = grouped["avg_transport_cost"].round(2)
    grouped["total_transport_cost"] = grouped["total_transport_cost"].round(2)
    grouped["total_tonnage_mt"] = grouped["total_tonnage_mt"].round(1)

    return grouped.sort_values("total_transport_cost", ascending=False).reset_index(drop=True)


def compute_spoilage_factor_breakdown(risk_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculates the relative proportional contribution of temperature, humidity,
    and vibration stressors to total calculated risk across consignments.
    """
    if risk_df.empty or "temperature_score" not in risk_df.columns:
        return {
            "temp_contrib_pct": 0.0,
            "hum_contrib_pct": 0.0,
            "vibe_contrib_pct": 0.0,
            "primary_stressor": "None",
            "mean_temp_score": 0.0,
            "mean_hum_score": 0.0,
            "mean_vibe_score": 0.0
        }

    mean_temp = float(risk_df["temperature_score"].mean())
    mean_hum = float(risk_df["humidity_score"].mean())
    mean_vibe = float(risk_df["vibration_score"].mean())
    total_stress = max(0.01, mean_temp + mean_hum + mean_vibe)

    temp_pct = round((mean_temp / total_stress) * 100.0, 1)
    hum_pct = round((mean_hum / total_stress) * 100.0, 1)
    vibe_pct = round((mean_vibe / total_stress) * 100.0, 1)

    if mean_temp >= mean_hum and mean_temp >= mean_vibe:
        primary = "Temperature Excursion"
    elif mean_hum >= mean_vibe:
        primary = "Relative Humidity Condensation"
    else:
        primary = "Mechanical Vibration & Shock"

    return {
        "temp_contrib_pct": temp_pct,
        "hum_contrib_pct": hum_pct,
        "vibe_contrib_pct": vibe_pct,
        "primary_stressor": primary,
        "mean_temp_score": round(mean_temp, 1),
        "mean_hum_score": round(mean_hum, 1),
        "mean_vibe_score": round(mean_vibe, 1)
    }


def compute_weather_shipment_relationship(
    sensor_df: pd.DataFrame,
    shipments_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregates micro-climate environmental telemetry by shipment operational status
    to evaluate the direct correlation between container atmosphere and transit health.
    """
    if sensor_df.empty or shipments_df.empty:
        return pd.DataFrame()

    cols_to_merge = ["shipment_id"]
    if "shipment_status" not in sensor_df.columns:
        cols_to_merge.append("shipment_status")
    if "distance_km" not in sensor_df.columns and "distance_km" in shipments_df.columns:
        cols_to_merge.append("distance_km")

    if len(cols_to_merge) > 1:
        merged = sensor_df.merge(
            shipments_df[cols_to_merge].drop_duplicates(subset=["shipment_id"]),
            on="shipment_id",
            how="inner"
        )
    else:
        merged = sensor_df.dropna(subset=["shipment_status"]).copy()

    if merged.empty:
        return pd.DataFrame()

    agg_df = merged.groupby("shipment_status").agg({
        "temperature": ["mean", "max"],
        "humidity": ["mean", "max"],
        "vibration": ["mean", "max"],
        "sensor_id": "count"
    }).reset_index()

    agg_df.columns = [
        "shipment_status", "avg_temperature", "max_temperature",
        "avg_humidity", "max_humidity", "avg_vibration", "max_vibration", "reading_count"
    ]

    for col in ["avg_temperature", "max_temperature", "avg_humidity", "max_humidity", "avg_vibration", "max_vibration"]:
        agg_df[col] = agg_df[col].round(2)

    return agg_df


def compute_executive_dashboard_summary(
    filtered_ships: pd.DataFrame,
    filtered_prices: pd.DataFrame,
    filtered_sensors: pd.DataFrame,
    filtered_arb: pd.DataFrame,
    risk_df: pd.DataFrame,
    commodities_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compute all Executive Dashboard KPIs dynamically from filtered datasets.
    Zero hardcoded values; handles empty DataFrames gracefully.
    """
    total_ships = int(len(filtered_ships))
    active_ships = (
        int(filtered_ships["shipment_status"].isin(["In Transit", "Delayed", "At Risk"]).sum())
        if not filtered_ships.empty and "shipment_status" in filtered_ships.columns
        else 0
    )
    high_risk_status = (
        int((filtered_ships["shipment_status"] == "At Risk").sum())
        if not filtered_ships.empty and "shipment_status" in filtered_ships.columns
        else 0
    )

    if not risk_df.empty and "risk_category" in risk_df.columns:
        avg_spoilage_risk = round(float(risk_df["risk_score"].mean()), 1)
        high_crit_risk = int(risk_df["risk_category"].isin(["High", "Critical"]).sum())
    else:
        avg_spoilage_risk = 0.0
        high_crit_risk = high_risk_status

    total_comms = (
        int(filtered_ships["commodity_id"].nunique())
        if not filtered_ships.empty and "commodity_id" in filtered_ships.columns
        else (int(commodities_df["commodity_id"].nunique()) if not commodities_df.empty else 0)
    )

    avg_commodity_price = (
        round(float(filtered_prices["modal_price"].mean()), 2)
        if not filtered_prices.empty and "modal_price" in filtered_prices.columns
        else 0.0
    )

    total_sensor_readings = int(len(filtered_sensors))
    avg_temp = (
        round(float(filtered_sensors["temperature"].mean()), 1)
        if not filtered_sensors.empty and "temperature" in filtered_sensors.columns
        else 0.0
    )
    avg_hum = (
        round(float(filtered_sensors["humidity"].mean()), 1)
        if not filtered_sensors.empty and "humidity" in filtered_sensors.columns
        else 0.0
    )

    if not filtered_arb.empty and "estimated_net_benefit" in filtered_arb.columns:
        promising_arb = filtered_arb[filtered_arb["estimated_net_benefit"] > 0]
        potential_arb_count = int(len(promising_arb))
        peak_arb_benefit = round(float(promising_arb["estimated_net_benefit"].max()), 2) if not promising_arb.empty else 0.0
    else:
        potential_arb_count = 0
        peak_arb_benefit = 0.0

    return {
        "total_ships": total_ships,
        "active_ships": active_ships,
        "active_pct": round((active_ships / max(1, total_ships)) * 100.0, 1) if total_ships > 0 else 0.0,
        "total_comms": total_comms,
        "avg_commodity_price": avg_commodity_price,
        "avg_spoilage_risk": avg_spoilage_risk,
        "high_risk_ships": max(high_risk_status, high_crit_risk),
        "total_sensor_readings": total_sensor_readings,
        "avg_temp": avg_temp,
        "avg_hum": avg_hum,
        "potential_arb_count": potential_arb_count,
        "peak_arb_benefit": peak_arb_benefit,
    }


def compute_period_comparison(
    filtered_ships: pd.DataFrame,
    filtered_sensors: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Split the filtered observation window at its midpoint date to compare
    Earlier Half vs. Recent Half performance (shipments, tonnage, avg temperature).
    """
    result = {
        "has_comparison": False,
        "midpoint_date": "",
        "early_ships": 0,
        "recent_ships": 0,
        "ship_delta_pct": 0.0,
        "early_tonnage_mt": 0.0,
        "recent_tonnage_mt": 0.0,
        "early_avg_temp": 0.0,
        "recent_avg_temp": 0.0,
    }
    if filtered_ships.empty or "departure_date" not in filtered_ships.columns:
        return result

    dt = pd.to_datetime(filtered_ships["departure_date"], errors="coerce").dropna()
    if dt.nunique() < 2:
        return result

    min_d, max_d = dt.min(), dt.max()
    midpoint = min_d + (max_d - min_d) / 2

    ship_dates = pd.to_datetime(filtered_ships["departure_date"], errors="coerce")
    early_mask = ship_dates <= midpoint
    recent_mask = ship_dates > midpoint

    early_df = filtered_ships[early_mask]
    recent_df = filtered_ships[recent_mask]

    early_count = len(early_df)
    recent_count = len(recent_df)
    ship_delta = round(((recent_count - early_count) / max(1, early_count)) * 100.0, 1)

    early_mt = round(float(early_df["quantity_kg"].sum()) / 1000.0, 1) if not early_df.empty else 0.0
    recent_mt = round(float(recent_df["quantity_kg"].sum()) / 1000.0, 1) if not recent_df.empty else 0.0

    early_temp = 0.0
    recent_temp = 0.0
    if not filtered_sensors.empty and "timestamp" in filtered_sensors.columns:
        sns_dt = pd.to_datetime(filtered_sensors["timestamp"], errors="coerce")
        sns_mid = sns_dt.min() + (sns_dt.max() - sns_dt.min()) / 2
        e_sns = filtered_sensors[sns_dt <= sns_mid]
        r_sns = filtered_sensors[sns_dt > sns_mid]
        early_temp = round(float(e_sns["temperature"].mean()), 1) if not e_sns.empty else 0.0
        recent_temp = round(float(r_sns["temperature"].mean()), 1) if not r_sns.empty else 0.0

    result.update({
        "has_comparison": True,
        "midpoint_date": midpoint.strftime("%Y-%m-%d"),
        "early_ships": early_count,
        "recent_ships": recent_count,
        "ship_delta_pct": ship_delta,
        "early_tonnage_mt": early_mt,
        "recent_tonnage_mt": recent_mt,
        "early_avg_temp": early_temp,
        "recent_avg_temp": recent_temp,
    })
    return result


def enrich_shipments_operational_view(
    shipments_df: pd.DataFrame,
    commodities_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    risk_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Build an enriched operational DataFrame for Shipment Monitoring:
    - Safely maps commodity, origin market, and destination market names.
    - Computes expected transit duration and schedule delay flags from departure & expected arrival dates.
    - Aggregates per-shipment sensor condition summaries (temperature, humidity, vibration, reading count).
    - Attaches spoilage risk score, risk level, and remaining shelf life safely.
    """
    if shipments_df is None or shipments_df.empty:
        return pd.DataFrame()

    df = shipments_df.copy()

    for text_col, default_val in [
        ("shipment_id", "Unknown"),
        ("container_id", "N/A"),
        ("shipment_status", "Unknown"),
        ("commodity_id", ""),
        ("source_market_id", ""),
        ("destination_market_id", ""),
    ]:
        if text_col not in df.columns:
            df[text_col] = default_val
        else:
            df[text_col] = df[text_col].fillna(default_val).astype(str)

    for num_col in ("quantity_kg", "distance_km", "transport_cost"):
        if num_col not in df.columns:
            df[num_col] = 0.0
        else:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)

    has_markets = markets_df is not None and not markets_df.empty and "market_id" in markets_df.columns
    mkt_names = dict(zip(markets_df["market_id"], markets_df["market_name"])) if has_markets else {}
    mkt_states = (
        dict(zip(markets_df["market_id"], markets_df["state"]))
        if has_markets and "state" in markets_df.columns
        else {}
    )
    mkt_types = (
        dict(zip(markets_df["market_id"], markets_df["market_type"]))
        if has_markets and "market_type" in markets_df.columns
        else {}
    )
    comm_names = (
        dict(zip(commodities_df["commodity_id"], commodities_df["commodity_name"]))
        if commodities_df is not None and not commodities_df.empty and "commodity_id" in commodities_df.columns
        else {}
    )

    df["commodity"] = df["commodity_id"].map(comm_names).fillna("Unknown Commodity")
    df["source_market"] = df["source_market_id"].map(mkt_names).fillna("Unknown Origin")
    df["destination_market"] = df["destination_market_id"].map(mkt_names).fillna("Unknown Destination")
    df["source_state"] = df["source_market_id"].map(mkt_states).fillna("Unknown")
    df["destination_state"] = df["destination_market_id"].map(mkt_states).fillna("Unknown")
    df["source_market_type"] = df["source_market_id"].map(mkt_types).fillna("Market")
    df["destination_market_type"] = df["destination_market_id"].map(mkt_types).fillna("Market")
    df["corridor_label"] = df["source_market"] + " → " + df["destination_market"]

    # Safe date parsing & schedule delay identification
    df["departure_date_dt"] = pd.to_datetime(df.get("departure_date"), errors="coerce")
    df["expected_arrival_dt"] = pd.to_datetime(df.get("expected_arrival_date"), errors="coerce")

    df["expected_transit_days"] = (
        (df["expected_arrival_dt"] - df["departure_date_dt"]).dt.days.fillna(0).clip(lower=0).astype(int)
    )

    if reference_date is None:
        valid_dates = pd.concat([df["departure_date_dt"], df["expected_arrival_dt"]]).dropna()
        ref_dt = valid_dates.max() if not valid_dates.empty else pd.Timestamp.today().normalize()
    else:
        ref_dt = pd.to_datetime(reference_date)

    # Identify overdue active shipments (not Delivered/Completed and expected_arrival < reference_date)
    active_mask = ~df["shipment_status"].isin(["Delivered", "Completed"])
    overdue_days = (ref_dt - df["expected_arrival_dt"]).dt.days.fillna(0).astype(int)
    df["delay_days"] = np.where(active_mask & (overdue_days > 0), overdue_days, 0)

    def _sched_label(row) -> str:
        if row["shipment_status"] in ("Delivered", "Completed"):
            return "Completed"
        if row["delay_days"] > 0:
            return f"Overdue ({int(row['delay_days'])}d)"
        if row["shipment_status"] == "Delayed":
            return "Delayed"
        if pd.isna(row["expected_arrival_dt"]):
            return "Date Missing"
        return "On Schedule"

    df["schedule_status"] = df.apply(_sched_label, axis=1)

    # Aggregate sensor condition summaries per shipment
    if sensor_df is not None and not sensor_df.empty and "shipment_id" in sensor_df.columns:
        sns_agg = sensor_df.groupby("shipment_id").agg(
            avg_temp=("temperature", "mean"),
            avg_hum=("humidity", "mean"),
            avg_vibe=("vibration", "mean"),
            sensor_count=("sensor_id", "count") if "sensor_id" in sensor_df.columns else ("temperature", "count"),
        ).reset_index()
        df = df.merge(sns_agg, on="shipment_id", how="left")
    else:
        df["avg_temp"] = np.nan
        df["avg_hum"] = np.nan
        df["avg_vibe"] = np.nan
        df["sensor_count"] = 0

    df["sensor_count"] = df["sensor_count"].fillna(0).astype(int)

    def _fmt_sensor_cond(row) -> str:
        if row["sensor_count"] == 0 or pd.isna(row["avg_temp"]):
            return "No telemetry"
        return f"{row['avg_temp']:.1f}°C | {row['avg_hum']:.0f}% RH | {row['avg_vibe']:.2f}g ({int(row['sensor_count'])})"

    df["sensor_condition_summary"] = df.apply(_fmt_sensor_cond, axis=1)

    # Attach risk level & score
    if risk_df is not None and not risk_df.empty:
        risk_cat_map = dict(zip(risk_df["shipment_id"], risk_df["risk_category"]))
        risk_score_map = dict(zip(risk_df["shipment_id"], risk_df["risk_score"]))
        shelf_map = dict(zip(risk_df["shipment_id"], risk_df["estimated_remaining_shelf_life"]))
        df["risk_level"] = df["shipment_id"].map(risk_cat_map).fillna("Low")
        df["risk_score"] = df["shipment_id"].map(risk_score_map).fillna(0.0)
        if "estimated_remaining_shelf_life" not in df.columns:
            df["estimated_remaining_shelf_life"] = df["shipment_id"].map(shelf_map).fillna(7.0)
    else:
        df["risk_level"] = "Low"
        df["risk_score"] = 0.0
        if "estimated_remaining_shelf_life" not in df.columns:
            df["estimated_remaining_shelf_life"] = 7.0

    # Flag missing or invalid shipment attributes without dropping rows
    def _quality_note(row) -> str:
        issues: List[str] = []
        if pd.isna(row["departure_date_dt"]) or pd.isna(row["expected_arrival_dt"]):
            issues.append("missing dates")
        elif row["expected_arrival_dt"] < row["departure_date_dt"]:
            issues.append("arrival before departure")
        if row["quantity_kg"] <= 0:
            issues.append("non-positive quantity")
        if row["distance_km"] <= 0:
            issues.append("non-positive distance")
        if row["source_market"] == "Unknown Origin" or row["destination_market"] == "Unknown Destination":
            issues.append("unmapped market")
        return "; ".join(issues) if issues else "Valid"

    df["data_quality_note"] = df.apply(_quality_note, axis=1)
    df["is_record_valid"] = df["data_quality_note"] == "Valid"

    return df


def filter_shipments(
    df: pd.DataFrame,
    search_query: str = "",
    commodity: str = "All",
    status: str = "All",
    risk_level: str = "All",
    source_market: str = "All",
    destination_market: str = "All",
    schedule_status: str = "All",
    date_range: Optional[Any] = None,
) -> pd.DataFrame:
    """Filter an enriched shipments DataFrame by search text, market corridor, status, risk, and dates."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    filtered = df.copy()

    if search_query and str(search_query).strip():
        query = str(search_query).strip().lower()
        search_cols = [
            col for col in (
                "shipment_id",
                "container_id",
                "commodity",
                "source_market",
                "destination_market",
                "source_state",
                "destination_state",
            )
            if col in filtered.columns
        ]
        if search_cols:
            mask = pd.Series(False, index=filtered.index)
            for col in search_cols:
                mask = mask | filtered[col].astype(str).str.lower().str.contains(query, na=False, regex=False)
            filtered = filtered[mask]

    exact_filters = [
        ("commodity", commodity),
        ("shipment_status", status),
        ("risk_level", risk_level),
        ("source_market", source_market),
        ("destination_market", destination_market),
        ("schedule_status", schedule_status),
    ]
    for col, value in exact_filters:
        if value and value != "All" and col in filtered.columns:
            filtered = filtered[filtered[col] == value]

    if date_range and len(date_range) == 2 and "departure_date_dt" in filtered.columns:
        start_d, end_d = date_range
        valid_dt = filtered["departure_date_dt"].notna()
        filtered = filtered[
            valid_dt
            & (filtered["departure_date_dt"].dt.date >= start_d)
            & (filtered["departure_date_dt"].dt.date <= end_d)
        ]

    return filtered


def compute_sensor_statistical_summary(sensor_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute min, avg, max statistics for temperature, humidity, and vibration
    across valid sensor readings. Handles empty or missing-value DataFrames safely.
    """
    if sensor_df is None or sensor_df.empty:
        return {
            "count": 0,
            "unique_shipments": 0,
            "unique_containers": 0,
            "temp_min": 0.0, "temp_avg": 0.0, "temp_max": 0.0, "temp_std": 0.0,
            "hum_min": 0.0, "hum_avg": 0.0, "hum_max": 0.0, "hum_std": 0.0,
            "vibe_min": 0.0, "vibe_avg": 0.0, "vibe_max": 0.0, "vibe_std": 0.0,
            "abnormal_rate_pct": 0.0,
        }

    t = pd.to_numeric(sensor_df.get("temperature", pd.Series(dtype=float)), errors="coerce").dropna()
    h = pd.to_numeric(sensor_df.get("humidity", pd.Series(dtype=float)), errors="coerce").dropna()
    v = pd.to_numeric(sensor_df.get("vibration", pd.Series(dtype=float)), errors="coerce").dropna()

    abnormal_cnt = (
        int(sensor_df["sensor_status"].isin(["Warning", "Critical"]).sum())
        if "sensor_status" in sensor_df.columns
        else 0
    )

    return {
        "count": int(len(sensor_df)),
        "unique_shipments": int(sensor_df["shipment_id"].nunique()) if "shipment_id" in sensor_df.columns else 0,
        "unique_containers": int(sensor_df["container_id"].nunique()) if "container_id" in sensor_df.columns else 0,
        "temp_min": round(float(t.min()), 1) if not t.empty else 0.0,
        "temp_avg": round(float(t.mean()), 1) if not t.empty else 0.0,
        "temp_max": round(float(t.max()), 1) if not t.empty else 0.0,
        "temp_std": round(float(t.std(ddof=0)), 2) if len(t) > 1 else 0.0,
        "hum_min": round(float(h.min()), 1) if not h.empty else 0.0,
        "hum_avg": round(float(h.mean()), 1) if not h.empty else 0.0,
        "hum_max": round(float(h.max()), 1) if not h.empty else 0.0,
        "hum_std": round(float(h.std(ddof=0)), 2) if len(h) > 1 else 0.0,
        "vibe_min": round(float(v.min()), 2) if not v.empty else 0.0,
        "vibe_avg": round(float(v.mean()), 2) if not v.empty else 0.0,
        "vibe_max": round(float(v.max()), 2) if not v.empty else 0.0,
        "vibe_std": round(float(v.std(ddof=0)), 3) if len(v) > 1 else 0.0,
        "abnormal_rate_pct": round((abnormal_cnt / max(1, len(sensor_df))) * 100, 1),
    }


def detect_project_threshold_excursions(
    sensor_df: pd.DataFrame,
    max_temp: float = 15.0,
    min_temp: float = 2.0,
    max_hum: float = 92.0,
    max_vibe: float = 2.0,
) -> pd.DataFrame:
    """
    Identify unusual sensor readings exceeding project-defined assumption thresholds
    (not validated industrial safety standards) and tag each with its shipment_id and reason.
    """
    if sensor_df is None or sensor_df.empty:
        return pd.DataFrame()

    df = sensor_df.copy()
    t = pd.to_numeric(df.get("temperature"), errors="coerce")
    h = pd.to_numeric(df.get("humidity"), errors="coerce")
    v = pd.to_numeric(df.get("vibration"), errors="coerce")

    high_t = t > max_temp
    low_t = t < min_temp
    high_h = h > max_hum
    high_v = v > max_vibe

    any_breach = high_t | low_t | high_h | high_v
    flagged = df[any_breach].copy()
    if flagged.empty:
        return pd.DataFrame()

    reasons = []
    for idx in flagged.index:
        r_parts = []
        if bool(high_t.loc[idx]):
            r_parts.append(f"High Temp (>{max_temp:.1f}°C)")
        if bool(low_t.loc[idx]):
            r_parts.append(f"Low Temp (<{min_temp:.1f}°C)")
        if bool(high_h.loc[idx]):
            r_parts.append(f"High Humidity (>{max_hum:.1f}%)")
        if bool(high_v.loc[idx]):
            r_parts.append(f"High Vibration (>{max_vibe:.1f}g)")
        reasons.append("; ".join(r_parts))

    flagged["excursion_reason"] = reasons
    return flagged


def filter_commodity_prices(
    prices_df: pd.DataFrame,
    category: str = "All",
    commodity_name: str = "All",
    state: str = "All",
    market_name: str = "All",
    date_range: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Filter a merged commodity prices DataFrame by category, commodity, state, market, and date range.
    """
    if prices_df is None or prices_df.empty:
        return pd.DataFrame() if prices_df is None else prices_df.copy()

    filtered = prices_df.copy()
    if category and category != "All" and "category" in filtered.columns:
        filtered = filtered[filtered["category"] == category]
    if commodity_name and commodity_name != "All" and "commodity_name" in filtered.columns:
        filtered = filtered[filtered["commodity_name"] == commodity_name]
    if state and state != "All" and "state" in filtered.columns:
        filtered = filtered[filtered["state"] == state]
    if market_name and market_name != "All" and "market_name" in filtered.columns:
        filtered = filtered[filtered["market_name"] == market_name]

    if date_range and len(date_range) == 2:
        dt_series = (
            filtered["date_dt"]
            if "date_dt" in filtered.columns
            else pd.to_datetime(filtered.get("date"), errors="coerce")
        )
        start_d, end_d = date_range
        valid_dt = dt_series.notna()
        filtered = filtered[
            valid_dt & (dt_series.dt.date >= start_d) & (dt_series.dt.date <= end_d)
        ]

    return filtered


def sanitize_price_records(prices_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Coerce numeric price/volume/index columns and exclude rows with missing or non-positive modal_price.
    Returns (valid_df, excluded_invalid_count).
    """
    if prices_df is None or prices_df.empty:
        return pd.DataFrame() if prices_df is None else prices_df.copy(), 0

    df = prices_df.copy()
    for col in ("minimum_price", "modal_price", "maximum_price", "arrival_quantity", "demand_index", "supply_index"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "modal_price" not in df.columns:
        return pd.DataFrame(), int(len(df))

    valid_mask = df["modal_price"].notna() & (df["modal_price"] > 0)
    excluded_count = int((~valid_mask).sum())
    clean_df = df[valid_mask].copy()

    if not clean_df.empty:
        if "minimum_price" in clean_df.columns:
            clean_df["minimum_price"] = clean_df["minimum_price"].where(
                clean_df["minimum_price"].notna() & (clean_df["minimum_price"] > 0),
                clean_df["modal_price"],
            )
        if "maximum_price" in clean_df.columns:
            clean_df["maximum_price"] = clean_df["maximum_price"].where(
                clean_df["maximum_price"].notna() & (clean_df["maximum_price"] > 0),
                clean_df["modal_price"],
            )
        if "minimum_price" in clean_df.columns and "maximum_price" in clean_df.columns:
            clean_df["minimum_price"] = np.minimum(clean_df["minimum_price"], clean_df["modal_price"])
            clean_df["maximum_price"] = np.maximum(clean_df["maximum_price"], clean_df["modal_price"])

    return clean_df, excluded_count


def compute_commodity_price_intelligence(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-commodity price statistics, variation (CV %), period percentage change,
    and demand/supply balance comparing earliest vs. latest available date averages.
    Safely handles missing, non-numeric, or non-positive prices and single-date slices.
    """
    df, _ = sanitize_price_records(prices_df)
    if df.empty or "commodity_name" not in df.columns:
        return pd.DataFrame()

    df["_date_dt"] = pd.to_datetime(df.get("date"), errors="coerce")

    rows = []
    for comm_name, grp in df.groupby("commodity_name"):
        min_p = float(grp["minimum_price"].min()) if "minimum_price" in grp.columns and grp["minimum_price"].notna().any() else float(grp["modal_price"].min())
        max_p = float(grp["maximum_price"].max()) if "maximum_price" in grp.columns and grp["maximum_price"].notna().any() else float(grp["modal_price"].max())
        avg_p = float(grp["modal_price"].mean())
        std_p = float(grp["modal_price"].std()) if len(grp) > 1 else 0.0
        if pd.isna(std_p):
            std_p = 0.0
        cv_pct = round((std_p / max(0.01, avg_p)) * 100.0, 2)
        arrivals_mt = round(float(grp["arrival_quantity"].fillna(0.0).sum()) / 1000.0, 2) if "arrival_quantity" in grp.columns else 0.0
        cat = str(grp["category"].dropna().iloc[0]) if "category" in grp.columns and not grp["category"].dropna().empty else "Produce"

        avg_demand = float(grp["demand_index"].mean()) if "demand_index" in grp.columns and grp["demand_index"].notna().any() else 100.0
        avg_supply = float(grp["supply_index"].mean()) if "supply_index" in grp.columns and grp["supply_index"].notna().any() else 100.0
        ds_ratio = round(avg_demand / max(1.0, avg_supply), 2)
        if ds_ratio > 1.05:
            balance = "High Demand"
        elif ds_ratio < 0.95:
            balance = "Surplus Supply"
        else:
            balance = "Balanced"

        # Earliest vs. Latest date mean modal price for percentage change
        valid_dated = grp.dropna(subset=["_date_dt"]).sort_values("_date_dt")
        pct_change = 0.0
        if not valid_dated.empty and valid_dated["_date_dt"].nunique() >= 2:
            first_dt = valid_dated["_date_dt"].min()
            last_dt = valid_dated["_date_dt"].max()
            early_mean = float(valid_dated[valid_dated["_date_dt"] == first_dt]["modal_price"].mean())
            late_mean = float(valid_dated[valid_dated["_date_dt"] == last_dt]["modal_price"].mean())
            if early_mean > 0:
                pct_change = round(((late_mean - early_mean) / early_mean) * 100.0, 2)

        if pct_change > 0.5:
            trend = "▲ Increase (Simulated)"
        elif pct_change < -0.5:
            trend = "▼ Decrease (Simulated)"
        else:
            trend = "▬ Stable (Simulated)"

        rows.append({
            "commodity_name": comm_name,
            "category": cat,
            "observations": int(len(grp)),
            "min_price": round(min_p, 2),
            "avg_modal_price": round(avg_p, 2),
            "max_price": round(max_p, 2),
            "price_spread": round(max_p - min_p, 2),
            "std_dev": round(std_p, 2),
            "cv_pct": cv_pct,
            "pct_change": pct_change,
            "trend_direction": trend,
            "arrivals_mt": arrivals_mt,
            "avg_demand_index": round(avg_demand, 1),
            "avg_supply_index": round(avg_supply, 1),
            "demand_supply_ratio": ds_ratio,
            "market_balance": balance,
        })

    return pd.DataFrame(rows).sort_values("avg_modal_price", ascending=False).reset_index(drop=True)


def compute_market_price_comparison(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare minimum, modal, and maximum prices, price spread, arrivals, and demand/supply
    balance across APMC mandis from sanitized price records.
    """
    df, _ = sanitize_price_records(prices_df)
    if df.empty or "market_name" not in df.columns:
        return pd.DataFrame()

    rows = []
    for mkt_name, grp in df.groupby("market_name"):
        state = str(grp["state"].dropna().iloc[0]) if "state" in grp.columns and not grp["state"].dropna().empty else "Unknown"
        min_p = float(grp["minimum_price"].min()) if "minimum_price" in grp.columns and grp["minimum_price"].notna().any() else float(grp["modal_price"].min())
        max_p = float(grp["maximum_price"].max()) if "maximum_price" in grp.columns and grp["maximum_price"].notna().any() else float(grp["modal_price"].max())
        avg_p = float(grp["modal_price"].mean())
        arrivals_mt = round(float(grp["arrival_quantity"].fillna(0.0).sum()) / 1000.0, 2) if "arrival_quantity" in grp.columns else 0.0
        avg_demand = float(grp["demand_index"].mean()) if "demand_index" in grp.columns and grp["demand_index"].notna().any() else 100.0
        avg_supply = float(grp["supply_index"].mean()) if "supply_index" in grp.columns and grp["supply_index"].notna().any() else 100.0
        ds_ratio = round(avg_demand / max(1.0, avg_supply), 2)
        rows.append({
            "market_name": mkt_name,
            "state": state,
            "commodities_traded": int(grp["commodity_name"].nunique()) if "commodity_name" in grp.columns else 0,
            "observations": int(len(grp)),
            "min_price": round(min_p, 2),
            "avg_modal_price": round(avg_p, 2),
            "max_price": round(max_p, 2),
            "price_spread": round(max_p - min_p, 2),
            "arrivals_mt": arrivals_mt,
            "demand_supply_ratio": ds_ratio,
        })

    return pd.DataFrame(rows).sort_values("avg_modal_price", ascending=False).reset_index(drop=True)


def compute_sensor_spoilage_linkage(
    sensor_df: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Aggregate per-shipment sensor metrics (temperature, humidity, vibration, abnormal rate,
    ML anomalies) and join them with spoilage risk evaluation results.
    """
    empty_summary: Dict[str, Any] = {
        "linked_shipments": 0,
        "high_risk_with_excursions": 0,
        "avg_risk_with_excursions": 0.0,
        "avg_risk_normal_telemetry": 0.0,
        "temp_risk_correlation": 0.0,
        "abnormal_risk_correlation": 0.0,
    }
    if sensor_df is None or sensor_df.empty or risk_df is None or risk_df.empty:
        return pd.DataFrame(), empty_summary
    if "shipment_id" not in sensor_df.columns or "shipment_id" not in risk_df.columns:
        return pd.DataFrame(), empty_summary

    s_df = sensor_df.copy()
    for col in ("temperature", "humidity", "vibration"):
        s_df[col] = pd.to_numeric(s_df.get(col), errors="coerce")

    s_df["_is_abnormal"] = (
        s_df["sensor_status"].isin(["Warning", "Critical"]).astype(int)
        if "sensor_status" in s_df.columns
        else 0
    )
    s_df["_is_ml_anomaly"] = (
        (s_df["ml_anomaly_label"] == "Anomaly").astype(int)
        if "ml_anomaly_label" in s_df.columns
        else 0
    )

    agg = s_df.groupby("shipment_id", as_index=False).agg(
        reading_count=("temperature", "count"),
        avg_temp=("temperature", "mean"),
        max_temp=("temperature", "max"),
        avg_hum=("humidity", "mean"),
        avg_vibe=("vibration", "mean"),
        max_vibe=("vibration", "max"),
        abnormal_count=("_is_abnormal", "sum"),
        ml_anomaly_count=("_is_ml_anomaly", "sum"),
    )
    agg["abnormal_rate_pct"] = (
        (agg["abnormal_count"] / agg["reading_count"].clip(lower=1)) * 100.0
    ).round(1)

    risk_cols = [
        c for c in (
            "shipment_id",
            "commodity_name",
            "risk_score",
            "risk_category",
            "estimated_remaining_shelf_life",
            "primary_risk_driver",
        )
        if c in risk_df.columns
    ]
    merged = agg.merge(risk_df[risk_cols].drop_duplicates(subset=["shipment_id"]), on="shipment_id", how="inner")
    if merged.empty:
        return merged, empty_summary

    for col in ("avg_temp", "max_temp", "avg_hum"):
        merged[col] = merged[col].round(1)
    for col in ("avg_vibe", "max_vibe"):
        merged[col] = merged[col].round(2)

    excursion_mask = merged["abnormal_count"] > 0
    high_risk_mask = (
        merged["risk_category"].isin(["Critical", "High"])
        if "risk_category" in merged.columns
        else pd.Series(False, index=merged.index)
    )

    def _safe_corr(a: pd.Series, b: pd.Series) -> float:
        valid = pd.concat([a, b], axis=1).dropna()
        if len(valid) < 2 or valid.iloc[:, 0].std() == 0 or valid.iloc[:, 1].std() == 0:
            return 0.0
        val = valid.iloc[:, 0].corr(valid.iloc[:, 1])
        return round(float(val), 3) if pd.notna(val) else 0.0

    summary = {
        "linked_shipments": int(len(merged)),
        "high_risk_with_excursions": int((high_risk_mask & excursion_mask).sum()),
        "avg_risk_with_excursions": round(float(merged.loc[excursion_mask, "risk_score"].mean()), 1)
        if excursion_mask.any() and "risk_score" in merged.columns else 0.0,
        "avg_risk_normal_telemetry": round(float(merged.loc[~excursion_mask, "risk_score"].mean()), 1)
        if (~excursion_mask).any() and "risk_score" in merged.columns else 0.0,
        "temp_risk_correlation": _safe_corr(merged["avg_temp"], merged["risk_score"])
        if "risk_score" in merged.columns else 0.0,
        "abnormal_risk_correlation": _safe_corr(merged["abnormal_rate_pct"], merged["risk_score"])
        if "risk_score" in merged.columns else 0.0,
    }

    return merged.sort_values("risk_score", ascending=False).reset_index(drop=True), summary


def evaluate_commodity_storage_conditions(
    sensor_df: pd.DataFrame,
    shipments_df: pd.DataFrame,
    commodities_df: pd.DataFrame,
    risk_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare container sensor readings against commodity-specific optimal/safe
    temperature and humidity limits, identify deviations, and link with spoilage risk.
    Returns (commodity_summary_df, excursion_alerts_df).
    """
    if (
        sensor_df is None or sensor_df.empty
        or shipments_df is None or shipments_df.empty
        or commodities_df is None or commodities_df.empty
    ):
        return pd.DataFrame(), pd.DataFrame()

    base_sensor_cols = [
        c for c in ("sensor_id", "shipment_id", "container_id", "timestamp", "temperature", "humidity", "vibration")
        if c in sensor_df.columns
    ]
    if "shipment_id" not in base_sensor_cols:
        return pd.DataFrame(), pd.DataFrame()
    s_df = sensor_df[base_sensor_cols].copy()
    s_df["temperature"] = pd.to_numeric(s_df.get("temperature"), errors="coerce")
    s_df["humidity"] = pd.to_numeric(s_df.get("humidity"), errors="coerce")
    s_df["vibration"] = pd.to_numeric(s_df.get("vibration"), errors="coerce")

    valid_mask = (
        s_df["temperature"].notna()
        & s_df["humidity"].notna()
        & (s_df["temperature"] >= -30.0) & (s_df["temperature"] <= 70.0)
        & (s_df["humidity"] >= 0.0) & (s_df["humidity"] <= 100.0)
    )
    s_df["_is_valid"] = valid_mask

    if "commodity_id" not in s_df.columns:
        ship_comm = shipments_df[["shipment_id", "commodity_id"]].drop_duplicates(subset=["shipment_id"])
        merged = s_df.merge(ship_comm, on="shipment_id", how="inner")
    else:
        merged = s_df.copy()

    comm_cols = [
        c for c in (
            "commodity_id", "commodity_name", "sensitivity_level",
            "optimal_temperature", "minimum_temperature", "maximum_temperature",
            "optimal_humidity", "maximum_humidity",
        )
        if c in commodities_df.columns
    ]
    merged = merged.merge(
        commodities_df[comm_cols].drop_duplicates(subset=["commodity_id"]),
        on="commodity_id",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()

    for col, fallback in (
        ("minimum_temperature", 5.0),
        ("maximum_temperature", 15.0),
        ("optimal_temperature", 10.0),
        ("optimal_humidity", 85.0),
        ("maximum_humidity", 95.0),
    ):
        merged[col] = pd.to_numeric(merged.get(col), errors="coerce").fillna(fallback)

    merged["minimum_temperature"] = np.minimum(merged["minimum_temperature"], merged["maximum_temperature"])
    merged["_temp_breach"] = merged["_is_valid"] & (
        (merged["temperature"] > merged["maximum_temperature"])
        | (merged["temperature"] < merged["minimum_temperature"])
    )
    merged["_hum_breach"] = merged["_is_valid"] & (merged["humidity"] > merged["maximum_humidity"])
    merged["_any_breach"] = merged["_temp_breach"] | merged["_hum_breach"]

    # Risk score linkage per commodity
    risk_by_comm: Dict[str, float] = {}
    if risk_df is not None and not risk_df.empty and "commodity_name" in risk_df.columns and "risk_score" in risk_df.columns:
        risk_by_comm = risk_df.groupby("commodity_name")["risk_score"].mean().round(1).to_dict()

    summary_rows = []
    for comm_name, grp in merged.groupby("commodity_name"):
        valid_grp = grp[grp["_is_valid"]]
        total_cnt = int(len(grp))
        valid_cnt = int(len(valid_grp))
        invalid_cnt = total_cnt - valid_cnt
        t_breaches = int(valid_grp["_temp_breach"].sum()) if valid_cnt > 0 else 0
        h_breaches = int(valid_grp["_hum_breach"].sum()) if valid_cnt > 0 else 0
        any_breaches = int(valid_grp["_any_breach"].sum()) if valid_cnt > 0 else 0
        compliance_pct = round(((valid_cnt - any_breaches) / max(1, valid_cnt)) * 100.0, 1) if valid_cnt > 0 else 0.0

        min_t = float(grp["minimum_temperature"].iloc[0])
        max_t = float(grp["maximum_temperature"].iloc[0])
        max_h = float(grp["maximum_humidity"].iloc[0])
        sens = str(grp["sensitivity_level"].iloc[0]) if "sensitivity_level" in grp.columns else "Moderate"

        summary_rows.append({
            "commodity_name": comm_name,
            "sensitivity_level": sens,
            "safe_temp_range": f"{min_t:.0f}–{max_t:.0f}°C",
            "max_humidity_limit": round(max_h, 0),
            "readings_count": valid_cnt,
            "invalid_readings": invalid_cnt,
            "avg_temp": round(float(valid_grp["temperature"].mean()), 1) if valid_cnt > 0 else 0.0,
            "avg_humidity": round(float(valid_grp["humidity"].mean()), 1) if valid_cnt > 0 else 0.0,
            "temp_breach_count": t_breaches,
            "hum_breach_count": h_breaches,
            "compliance_rate_pct": compliance_pct,
            "avg_risk_score": float(risk_by_comm.get(comm_name, 0.0)),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("compliance_rate_pct", ascending=True).reset_index(drop=True)

    breaches_df = merged[merged["_any_breach"]].copy()
    if breaches_df.empty:
        alerts_df = pd.DataFrame(columns=[
            "sensor_id", "shipment_id", "commodity_name", "timestamp",
            "temperature", "safe_temp_range", "humidity", "max_humidity_limit", "breach_reason",
        ])
    else:
        def _reason(r) -> str:
            parts = []
            if r["_temp_breach"]:
                parts.append(f"Temp {r['temperature']:.1f}°C outside {r['minimum_temperature']:.0f}–{r['maximum_temperature']:.0f}°C")
            if r["_hum_breach"]:
                parts.append(f"RH {r['humidity']:.1f}% > {r['maximum_humidity']:.0f}%")
            return "; ".join(parts)

        breaches_df["safe_temp_range"] = (
            breaches_df["minimum_temperature"].round(0).astype(int).astype(str)
            + "–"
            + breaches_df["maximum_temperature"].round(0).astype(int).astype(str)
            + "°C"
        )
        breaches_df["max_humidity_limit"] = breaches_df["maximum_humidity"].round(0)
        breaches_df["breach_reason"] = breaches_df.apply(_reason, axis=1)
        keep_cols = [
            c for c in (
                "sensor_id", "shipment_id", "commodity_name", "timestamp",
                "temperature", "safe_temp_range", "humidity", "max_humidity_limit", "breach_reason",
            )
            if c in breaches_df.columns
        ]
        alerts_df = breaches_df[keep_cols].reset_index(drop=True)

    return summary_df, alerts_df






