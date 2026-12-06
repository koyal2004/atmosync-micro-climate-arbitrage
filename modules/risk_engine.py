"""
AtmoSync - Spoilage Risk Engine
Calculates transparent, rule-based parametric spoilage risk scores (0–100) based on
temperature exposure, humidity deviation, vibration stress, transit duration,
and commodity-specific sensitivity thresholds.

ACADEMIC DISCLAIMER:
These are project-defined heuristic rules and thresholds for demonstration purposes,
not scientifically validated spoilage prediction standards.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from utils.constants import SENSITIVITY_WEIGHTS, RISK_TIERS


def get_recommended_action(risk_category: str, temp_score: float, hum_score: float, vibe_score: float) -> str:
    """Determine operational recommendation based on risk tier and primary stressor."""
    if risk_category == "Critical":
        if temp_score >= hum_score and temp_score >= vibe_score:
            return "Immediate Dynamic Reroute to nearest mandi; urgent reefer inspection"
        elif hum_score >= vibe_score:
            return "Immediate Reroute; ventilation purge and moisture audit required"
        else:
            return "Emergency Reroute; inspect suspension and shock absorption immediately"
    elif risk_category == "High":
        if temp_score >= hum_score:
            return "Expedite destination corridor; adjust cooling setpoint downwards"
        else:
            return "Expedite transit; inspect container seals and dehumidifier unit"
    elif risk_category == "Moderate":
        return "Continuous telemetry monitoring; prioritize destination bay offloading"
    else:
        return "Maintain standard cold-chain protocol; normal transit schedule"


def calculate_shipment_risk(
    shipments_df: pd.DataFrame,
    commodities_df: pd.DataFrame,
    sensor_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Computes transparent, rule-based environmental exposure and spoilage risk index for every shipment.

    Risk Categories (Project-defined thresholds, not scientifically validated):
    - 0–24: Low
    - 25–49: Moderate
    - 50–74: High
    - 75–100: Critical

    Formula:
    1. Temp Deviation = max(0, avg_temp - max_temp) + max(0, min_temp - avg_temp)
    2. Temp Exposure Score = min(50, (Temp Deviation ^ 1.25) * (duration_days ^ 0.5) * 4.2)
    3. Humidity Deviation = max(0, avg_hum - max_hum)
    4. Humidity Exposure Score = min(25, Humidity Deviation * 1.5)
    5. Vibration Exposure Score = min(15, max(0, (avg_vibe - 1.2) * 4.0))
    6. Sensitivity Multiplier: Low (0.65), Moderate (1.0), High (1.35), Critical (1.70)
    7. Raw Risk Score = (Temp Exposure + Humidity Exposure + Vibration Exposure) * Sensitivity Multiplier
    8. Scaled Final Risk Score = min(100, max(0, Raw Risk Score))
    9. Quality Loss % = (Risk Score / 100) * 35% + (duration_days * 0.8)
    10. Remaining Shelf Life = max(0.1, shelf_life_days - transit_days * (1.0 + Risk Score / 45.0))
    """
    if shipments_df is None or shipments_df.empty:
        return pd.DataFrame()

    # Pre-index commodity metadata safely
    if commodities_df is not None and not commodities_df.empty and "commodity_id" in commodities_df.columns:
        comm_meta = commodities_df.drop_duplicates(subset=["commodity_id"]).set_index("commodity_id").to_dict(orient="index")
    else:
        comm_meta = {}

    # Aggregate sensor readings per shipment safely
    if sensor_df is not None and not sensor_df.empty and "shipment_id" in sensor_df.columns:
        s_clean = sensor_df.copy()
        for col in ("temperature", "humidity", "vibration"):
            s_clean[col] = pd.to_numeric(s_clean.get(col), errors="coerce")
        sensor_agg = s_clean.groupby("shipment_id").agg({
            "temperature": ["mean", "max", "min", "last"],
            "humidity": ["mean", "max", "last"],
            "vibration": ["mean", "max"]
        })
        sensor_agg.columns = [f"{col}_{stat}" for col, stat in sensor_agg.columns]
        sensor_dict = sensor_agg.to_dict(orient="index")
    else:
        sensor_dict = {}

    def _valid_num(val: Any, default: float) -> float:
        try:
            f = float(val)
            return default if pd.isna(f) else f
        except (TypeError, ValueError):
            return default

    results = []

    for _, ship in shipments_df.iterrows():
        s_id = ship.get("shipment_id", "UNKNOWN")
        c_id = ship.get("commodity_id", "")
        meta = comm_meta.get(c_id, {
            "optimal_temperature": 10.0, "minimum_temperature": 5.0, "maximum_temperature": 15.0,
            "optimal_humidity": 85.0, "maximum_humidity": 95.0, "sensitivity_level": "Moderate",
            "commodity_name": "Unknown", "estimated_shelf_life_days": 14
        })

        opt_temp = _valid_num(meta.get("optimal_temperature"), 10.0)
        min_temp = _valid_num(meta.get("minimum_temperature"), 5.0)
        max_temp = _valid_num(meta.get("maximum_temperature"), 15.0)
        if min_temp > max_temp:
            min_temp, max_temp = max_temp, min_temp
        opt_hum = _valid_num(meta.get("optimal_humidity"), 85.0)
        max_hum = _valid_num(meta.get("maximum_humidity"), 95.0)

        # Sensor readings with NaN-safe fallback
        sns = sensor_dict.get(s_id, {})
        has_telemetry = bool(sns) and any(
            pd.notna(sns.get(k)) for k in ("temperature_mean", "humidity_mean", "vibration_mean")
        )
        avg_temp = _valid_num(sns.get("temperature_mean"), opt_temp)
        last_temp = _valid_num(sns.get("temperature_last"), avg_temp)
        avg_hum = _valid_num(sns.get("humidity_mean"), opt_hum)
        last_hum = _valid_num(sns.get("humidity_last"), avg_hum)
        avg_vibe = _valid_num(sns.get("vibration_mean"), 0.8)

        # Transit duration: prefer valid schedule dates, fallback to distance / 420 km/day
        dist_km = max(0.0, _valid_num(ship.get("distance_km"), 0.0))
        dep_dt = pd.to_datetime(ship.get("departure_date"), errors="coerce")
        arr_dt = pd.to_datetime(ship.get("expected_arrival_date"), errors="coerce")
        if pd.notna(dep_dt) and pd.notna(arr_dt) and arr_dt >= dep_dt:
            transit_days = max(1.0, float((arr_dt - dep_dt).days))
        else:
            transit_days = max(1.0, dist_km / 420.0)

        # 1. Temperature Deviation & Exposure (up to 50 pts)
        t_high_dev = max(0.0, avg_temp - max_temp)
        t_low_dev = max(0.0, min_temp - avg_temp)
        total_t_dev = t_high_dev + t_low_dev
        temp_score = min(50.0, (total_t_dev ** 1.25) * (transit_days ** 0.5) * 4.2)

        # 2. Humidity Deviation & Exposure (up to 25 pts)
        h_dev = max(0.0, avg_hum - max_hum)
        hum_score = min(25.0, h_dev * 1.5)

        # 3. Vibration impact & Exposure (up to 15 pts)
        vibe_score = min(15.0, max(0.0, (avg_vibe - 1.2) * 4.0))

        # 4. Sensitivity weighting
        sens = str(meta.get("sensitivity_level", "Moderate") or "Moderate")
        weight = SENSITIVITY_WEIGHTS.get(sens, 1.0)

        # Raw risk calculation (deterministic)
        raw_risk = (temp_score + hum_score + vibe_score) * weight

        # Deterministic elevated floor when shipment status is explicitly flagged At Risk
        ship_status = str(ship.get("shipment_status", "Unknown") or "Unknown")
        if ship_status == "At Risk":
            raw_risk = max(raw_risk, 68.0)

        risk_score = round(float(np.clip(raw_risk, 2.0, 99.0)), 1)

        # Project-defined Tier assignment (0-24 Low, 25-49 Moderate, 50-74 High, 75-100 Critical)
        if risk_score >= 75.0:
            category = "Critical"
        elif risk_score >= 50.0:
            category = "High"
        elif risk_score >= 25.0:
            category = "Moderate"
        else:
            category = "Low"

        # Quality estimation
        init_qual = _valid_num(ship.get("initial_quality_percentage"), 95.0)
        est_loss_pct = round(min(60.0, (risk_score / 100.0) * 35.0 + (transit_days * 0.8)), 1)
        est_curr_qual = round(max(30.0, init_qual - est_loss_pct), 1)

        # Remaining shelf life
        shelf_base = max(1.0, _valid_num(meta.get("estimated_shelf_life_days"), 14.0))
        shelf_consumed = transit_days * (1.0 + (risk_score / 45.0))
        rem_shelf = round(max(0.2, shelf_base - shelf_consumed), 1)

        # Recommended Action & Contributing Factors Summary
        recommended_action = get_recommended_action(category, temp_score, hum_score, vibe_score)
        raw_sum = temp_score + hum_score + vibe_score
        if raw_sum > 0:
            t_pct = round((temp_score / raw_sum) * 100.0)
            h_pct = round((hum_score / raw_sum) * 100.0)
            v_pct = max(0, 100 - t_pct - h_pct)
            if temp_score >= hum_score and temp_score >= vibe_score:
                primary_factor = "Temperature"
            elif hum_score >= vibe_score:
                primary_factor = "Humidity"
            else:
                primary_factor = "Vibration"
            factors_summary = f"Temp {t_pct}% | Hum {h_pct}% | Vibe {v_pct}% (Sens: {sens} {weight:.2f}x)"
        else:
            primary_factor = "Nominal"
            factors_summary = f"Nominal envelope (Sens: {sens} {weight:.2f}x)"

        at_risk_note = " Includes project 'At Risk' status floor (68.0)." if ship_status == "At Risk" else ""
        telemetry_note = "" if has_telemetry else " No sensor telemetry available; baseline commodity envelope assumed."
        risk_explanation = (
            f"Safe envelope {min_temp:.0f}–{max_temp:.0f}°C / ≤{max_hum:.0f}% RH: "
            f"Temp deviation {total_t_dev:.1f}°C over {transit_days:.1f}d -> {temp_score:.1f} pts; "
            f"Humidity excess {h_dev:.1f}% -> {hum_score:.1f} pts; "
            f"Vibration {avg_vibe:.2f}g -> {vibe_score:.1f} pts; "
            f"scaled by {weight:.2f}x ({sens} sensitivity) = {risk_score:.1f}/100 ({category} tier)."
            f"{at_risk_note}{telemetry_note}"
        )

        results.append({
            "shipment_id": s_id,
            "container_id": ship.get("container_id", "N/A"),
            "commodity_id": c_id,
            "commodity_name": str(meta.get("commodity_name", "Unknown")),
            "sensitivity_level": sens,
            "sensitivity_weight": round(weight, 2),
            "safe_temp_range": f"{min_temp:.0f}–{max_temp:.0f}°C",
            "max_humidity_limit": round(max_hum, 0),
            "transit_days": round(transit_days, 1),
            "has_sensor_telemetry": has_telemetry,
            "temp_deviation_c": round(total_t_dev, 2),
            "shipment_status": ship_status,
            "current_temperature": round(last_temp, 1),
            "current_humidity": round(last_hum, 1),
            "average_temperature": round(avg_temp, 1),
            "average_humidity": round(avg_hum, 1),
            "average_vibration": round(avg_vibe, 2),
            "temperature_score": round(temp_score, 1),
            "humidity_score": round(hum_score, 1),
            "vibration_score": round(vibe_score, 1),
            "temperature_exposure": f"{round(temp_score, 1)} pts ({round(avg_temp, 1)}°C)",
            "humidity_exposure": f"{round(hum_score, 1)} pts ({round(avg_hum, 1)}%)",
            "vibration_exposure": f"{round(vibe_score, 1)} pts ({round(avg_vibe, 2)}g)",
            "primary_contributing_factor": primary_factor,
            "contributing_factors_summary": factors_summary,
            "risk_explanation": risk_explanation,
            "risk_score": risk_score,
            "risk_category": category,
            "recommended_action": recommended_action,
            "initial_quality": init_qual,
            "estimated_quality": est_curr_qual,
            "estimated_quality_loss_pct": est_loss_pct,
            "estimated_remaining_shelf_life": rem_shelf,
            "distance_km": dist_km,
            "quantity_kg": _valid_num(ship.get("quantity_kg"), 0.0),
            "source_market_id": ship.get("source_market_id", ""),
            "destination_market_id": ship.get("destination_market_id", ""),
            "departure_date": ship.get("departure_date", ""),
            "expected_arrival_date": ship.get("expected_arrival_date", "")
        })

    return pd.DataFrame(results)


def get_risk_summary(risk_df: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate statistics for KPI cards."""
    if risk_df.empty:
        return {"low": 0, "moderate": 0, "high": 0, "critical": 0, "avg_risk": 0.0, "avg_loss": 0.0, "total": 0}

    counts = risk_df["risk_category"].value_counts().to_dict()
    return {
        "low": counts.get("Low", 0),
        "moderate": counts.get("Moderate", 0),
        "high": counts.get("High", 0),
        "critical": counts.get("Critical", 0),
        "avg_risk": round(float(risk_df["risk_score"].mean()), 1),
        "avg_loss": round(float(risk_df["estimated_quality_loss_pct"].mean()), 1),
        "total": len(risk_df)
    }
