"""
Tests for IoT sensor analytics, anomaly detection resilience, and spoilage-risk linkage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.analytics import (
    compute_sensor_statistical_summary,
    compute_sensor_spoilage_linkage,
    detect_project_threshold_excursions,
    evaluate_commodity_storage_conditions,
)
from modules.anomaly_detection import run_sensor_anomaly_detection


def test_sensor_statistical_summary_and_excursions():
    df = pd.DataFrame([
        {
            "sensor_id": "S1", "shipment_id": "SHP-1", "container_id": "C1",
            "temperature": 10.0, "humidity": 85.0, "vibration": 0.2, "sensor_status": "Normal",
        },
        {
            "sensor_id": "S2", "shipment_id": "SHP-1", "container_id": "C1",
            "temperature": 22.0, "humidity": 95.0, "vibration": 2.4, "sensor_status": "Critical",
        },
        {
            "sensor_id": "S3", "shipment_id": "SHP-2", "container_id": "C2",
            "temperature": 12.0, "humidity": 87.0, "vibration": 0.4, "sensor_status": "Warning",
        },
    ])

    summary = compute_sensor_statistical_summary(df)
    assert summary["count"] == 3
    assert summary["unique_shipments"] == 2
    assert summary["temp_min"] == 10.0
    assert summary["temp_max"] == 22.0
    assert summary["temp_std"] > 0.0
    assert summary["vibe_std"] > 0.0
    assert summary["abnormal_rate_pct"] == 66.7

    excursions = detect_project_threshold_excursions(df, max_temp=15.0, min_temp=2.0, max_hum=92.0, max_vibe=2.0)
    assert excursions["sensor_id"].tolist() == ["S2"]
    assert "High Temp" in excursions["excursion_reason"].iloc[0]

    empty_summary = compute_sensor_statistical_summary(pd.DataFrame())
    assert empty_summary["count"] == 0
    assert empty_summary["abnormal_rate_pct"] == 0.0


def test_anomaly_detection_handles_missing_and_all_nan_columns():
    rng = np.random.default_rng(7)
    normal_df = pd.DataFrame({
        "sensor_id": [f"S-{i}" for i in range(30)],
        "temperature": rng.normal(10.0, 1.0, 30),
        "humidity": rng.normal(85.0, 2.0, 30),
        "vibration": rng.normal(0.25, 0.05, 30),
    })
    normal_df.loc[0, "temperature"] = np.nan
    normal_df.loc[1, "vibration"] = 4.5

    res_df, summary = run_sensor_anomaly_detection(normal_df, contamination=0.1)
    assert len(res_df) == 30
    assert "ml_anomaly_label" in res_df.columns
    assert summary["total_records"] == 30
    assert summary["total_anomalies"] >= 1

    # All-NaN feature column should not crash IsolationForest
    all_nan_df = normal_df.copy()
    all_nan_df["humidity"] = np.nan
    res_nan, summary_nan = run_sensor_anomaly_detection(all_nan_df)
    assert len(res_nan) == 30
    assert summary_nan["status"] == "Trained and Evaluated Successfully"

    # Small dataframe (< 20) returns safe fallback
    small_df, small_sum = run_sensor_anomaly_detection(normal_df.head(5))
    assert len(small_df) == 5
    assert small_sum["status"] == "Insufficient data"


def test_compute_sensor_spoilage_linkage():
    sensors = pd.DataFrame([
        {
            "sensor_id": "S1", "shipment_id": "SHP-1",
            "temperature": 20.0, "humidity": 94.0, "vibration": 1.8,
            "sensor_status": "Critical", "ml_anomaly_label": "Anomaly",
        },
        {
            "sensor_id": "S2", "shipment_id": "SHP-1",
            "temperature": 18.0, "humidity": 90.0, "vibration": 1.2,
            "sensor_status": "Warning", "ml_anomaly_label": "Normal",
        },
        {
            "sensor_id": "S3", "shipment_id": "SHP-2",
            "temperature": 8.0, "humidity": 84.0, "vibration": 0.2,
            "sensor_status": "Normal", "ml_anomaly_label": "Normal",
        },
    ])
    risk = pd.DataFrame([
        {
            "shipment_id": "SHP-1",
            "commodity_name": "Tomato",
            "risk_score": 82.0,
            "risk_category": "Critical",
            "estimated_remaining_shelf_life": 1.8,
        },
        {
            "shipment_id": "SHP-2",
            "commodity_name": "Potato",
            "risk_score": 18.0,
            "risk_category": "Low",
            "estimated_remaining_shelf_life": 9.5,
        },
    ])

    merged, summary = compute_sensor_spoilage_linkage(sensors, risk)
    assert len(merged) == 2
    assert merged.iloc[0]["shipment_id"] == "SHP-1"
    assert merged.iloc[0]["abnormal_rate_pct"] == 100.0
    assert summary["linked_shipments"] == 2
    assert summary["high_risk_with_excursions"] == 1
    assert summary["avg_risk_with_excursions"] == 82.0
    assert summary["avg_risk_normal_telemetry"] == 18.0
    assert -1.0 <= summary["temp_risk_correlation"] <= 1.0
    assert -1.0 <= summary["abnormal_risk_correlation"] <= 1.0

    empty_merged, empty_sum = compute_sensor_spoilage_linkage(pd.DataFrame(), risk)
    assert empty_merged.empty
    assert empty_sum["linked_shipments"] == 0


def test_iot_analytics_page_renders():
    page_path = Path(__file__).resolve().parent.parent / "pages" / "iot_analytics.py"
    at = AppTest.from_file(str(page_path), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1


def test_commodity_storage_condition_intelligence():
    commodities = pd.DataFrame([
        {
            "commodity_id": "C1", "commodity_name": "Tomato", "sensitivity_level": "Critical",
            "optimal_temperature": 10.0, "minimum_temperature": 8.0, "maximum_temperature": 13.0,
            "optimal_humidity": 88.0, "maximum_humidity": 92.0,
        },
        {
            "commodity_id": "C2", "commodity_name": "Onion", "sensitivity_level": "Low",
            "optimal_temperature": 15.0, "minimum_temperature": 10.0, "maximum_temperature": 20.0,
            "optimal_humidity": 70.0, "maximum_humidity": 75.0,
        },
    ])
    shipments = pd.DataFrame([
        {"shipment_id": "SHP-1", "commodity_id": "C1"},
        {"shipment_id": "SHP-2", "commodity_id": "C2"},
    ])
    sensors = pd.DataFrame([
        {"sensor_id": "S1", "shipment_id": "SHP-1", "timestamp": "2026-11-20 10:00", "temperature": 16.5, "humidity": 94.0, "vibration": 0.4},
        {"sensor_id": "S2", "shipment_id": "SHP-1", "timestamp": "2026-11-20 11:00", "temperature": 10.5, "humidity": 88.0, "vibration": 0.2},
        {"sensor_id": "S3", "shipment_id": "SHP-1", "timestamp": "2026-11-20 12:00", "temperature": 150.0, "humidity": "bad", "vibration": 0.2},  # invalid
        {"sensor_id": "S4", "shipment_id": "SHP-2", "timestamp": "2026-11-20 10:00", "temperature": 16.5, "humidity": 72.0, "vibration": 0.3},  # valid for Onion!
    ])
    risk_df = pd.DataFrame([
        {"shipment_id": "SHP-1", "commodity_name": "Tomato", "risk_score": 78.0},
        {"shipment_id": "SHP-2", "commodity_name": "Onion", "risk_score": 12.0},
    ])

    summary_df, alerts_df = evaluate_commodity_storage_conditions(sensors, shipments, commodities, risk_df=risk_df)
    assert len(summary_df) == 2

    tomato = summary_df[summary_df["commodity_name"] == "Tomato"].iloc[0]
    assert tomato["readings_count"] == 2
    assert tomato["invalid_readings"] == 1
    assert tomato["temp_breach_count"] == 1
    assert tomato["hum_breach_count"] == 1
    assert tomato["compliance_rate_pct"] == 50.0
    assert tomato["avg_risk_score"] == 78.0

    onion = summary_df[summary_df["commodity_name"] == "Onion"].iloc[0]
    assert onion["compliance_rate_pct"] == 100.0
    assert onion["temp_breach_count"] == 0

    assert alerts_df["sensor_id"].tolist() == ["S1"]
    assert "Temp 16.5°C outside 8–13°C" in alerts_df["breach_reason"].iloc[0]
    assert "RH 94.0% > 92%" in alerts_df["breach_reason"].iloc[0]

    empty_s, empty_a = evaluate_commodity_storage_conditions(pd.DataFrame(), shipments, commodities)
    assert empty_s.empty and empty_a.empty
