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
    on-time delivery rate, delay rate, average cost per ton-km, and corridor volume.
    """
    if shipments_df.empty:
        return {
            "total_shipments": 0,
            "on_time_rate_pct": 0.0,
            "delay_rate_pct": 0.0,
            "at_risk_rate_pct": 0.0,
            "avg_cost_per_ton_km": 0.0,
            "avg_transit_distance_km": 0.0,
            "total_tonnage_mt": 0.0,
        }

    total = len(shipments_df)
    delivered = int((shipments_df["shipment_status"] == "Delivered").sum())
    delayed = int((shipments_df["shipment_status"] == "Delayed").sum())
    at_risk = int((shipments_df["shipment_status"] == "At Risk").sum())

    total_ton_km = (
        (shipments_df["quantity_kg"] / 1000.0) * shipments_df["distance_km"]
    ).sum()
    total_cost = shipments_df["transport_cost"].sum()
    avg_cost_per_ton_km = round(total_cost / max(1.0, total_ton_km), 2)

    return {
        "total_shipments": total,
        "on_time_rate_pct": round((delivered / max(1, total)) * 100.0, 1),
        "delay_rate_pct": round((delayed / max(1, total)) * 100.0, 1),
        "at_risk_rate_pct": round((at_risk / max(1, total)) * 100.0, 1),
        "avg_cost_per_ton_km": avg_cost_per_ton_km,
        "avg_transit_distance_km": round(float(shipments_df["distance_km"].mean()), 1),
        "total_tonnage_mt": round(float(shipments_df["quantity_kg"].sum()) / 1000.0, 1),
    }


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

