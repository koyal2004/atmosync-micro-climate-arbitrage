"""
Controlled Unit Tests for Spoilage Risk Engine, Market Arbitrage Engine,
Empty/Invalid Inputs, and Environment/Security Configuration (Commit 2).
Uses deterministic in-memory DataFrames and tmp_path fixtures so real project data is untouched.
"""

import os
import pandas as pd
import pytest

from modules.risk_engine import (
    calculate_shipment_risk,
    get_risk_summary,
    get_recommended_action,
)
from modules.arbitrage_engine import (
    evaluate_arbitrage_opportunities,
    filter_arbitrage_opportunities,
    generate_recommendation_matrix,
)
from config.settings import (
    _load_env_file,
    _get_int_env,
    get_runtime_config_summary,
    validate_runtime_config,
)
from utils.helpers import (
    format_currency,
    format_quantity,
    haversine_distance,
    safe_float,
    sanitize_error_message,
)


@pytest.fixture
def controlled_commodities():
    return pd.DataFrame([
        {
            "commodity_id": "COM-LOW",
            "commodity_name": "Onion",
            "category": "Vegetable",
            "base_price_per_kg": 30.0,
            "optimal_temperature": 15.0,
            "minimum_temperature": 10.0,
            "maximum_temperature": 20.0,
            "optimal_humidity": 70.0,
            "maximum_humidity": 75.0,
            "estimated_shelf_life_days": 30,
            "sensitivity_level": "Low",
        },
        {
            "commodity_id": "COM-CRIT",
            "commodity_name": "Tomato",
            "category": "Vegetable",
            "base_price_per_kg": 40.0,
            "optimal_temperature": 10.0,
            "minimum_temperature": 8.0,
            "maximum_temperature": 13.0,
            "optimal_humidity": 88.0,
            "maximum_humidity": 92.0,
            "estimated_shelf_life_days": 10,
            "sensitivity_level": "Critical",
        },
    ])


def test_risk_engine_empty_inputs(controlled_commodities):
    empty_df = pd.DataFrame()
    res = calculate_shipment_risk(empty_df, controlled_commodities, empty_df)
    assert res.empty
    summary = get_risk_summary(res)
    assert summary["total"] == 0
    assert summary["avg_risk"] == 0.0


def test_risk_engine_controlled_low_vs_critical(controlled_commodities):
    shipments = pd.DataFrame([
        {
            "shipment_id": "SHP-NOMINAL",
            "container_id": "CONT-1",
            "commodity_id": "COM-LOW",
            "source_market_id": "MKT-1",
            "destination_market_id": "MKT-2",
            "departure_date": "2026-11-20",
            "expected_arrival_date": "2026-11-22",
            "distance_km": 420.0,
            "quantity_kg": 2000.0,
            "shipment_status": "In Transit",
            "initial_quality_percentage": 98.0,
        },
        {
            "shipment_id": "SHP-SEVERE",
            "container_id": "CONT-2",
            "commodity_id": "COM-CRIT",
            "source_market_id": "MKT-1",
            "destination_market_id": "MKT-2",
            "departure_date": "2026-11-20",
            "expected_arrival_date": "2026-11-24",
            "distance_km": 1260.0,
            "quantity_kg": 2000.0,
            "shipment_status": "At Risk",
            "initial_quality_percentage": 95.0,
        },
        {
            "shipment_id": "SHP-NOSENSOR",
            "container_id": "CONT-3",
            "commodity_id": "COM-LOW",
            "source_market_id": "MKT-1",
            "destination_market_id": "MKT-2",
            "departure_date": "2026-11-20",
            "expected_arrival_date": "2026-11-21",
            "distance_km": 300.0,
            "quantity_kg": 1500.0,
            "shipment_status": "Delivered",
            "initial_quality_percentage": 99.0,
        },
    ])

    sensors = pd.DataFrame([
        {"shipment_id": "SHP-NOMINAL", "temperature": 15.0, "humidity": 70.0, "vibration": 0.5},
        {"shipment_id": "SHP-SEVERE", "temperature": 26.0, "humidity": 98.0, "vibration": 3.5},
    ])

    risk_df = calculate_shipment_risk(shipments, controlled_commodities, sensors)
    assert len(risk_df) == 3

    nom = risk_df[risk_df["shipment_id"] == "SHP-NOMINAL"].iloc[0]
    sev = risk_df[risk_df["shipment_id"] == "SHP-SEVERE"].iloc[0]
    nosns = risk_df[risk_df["shipment_id"] == "SHP-NOSENSOR"].iloc[0]

    assert nom["risk_category"] == "Low"
    assert nom["risk_score"] < 25.0
    assert nom["primary_contributing_factor"] == "Nominal"
    assert sev["risk_category"] in {"High", "Critical"}
    assert sev["risk_score"] >= 70.0
    assert sev["primary_contributing_factor"] == "Temperature"
    assert "Temp " in sev["contributing_factors_summary"]
    assert sev["estimated_quality_loss_pct"] > nom["estimated_quality_loss_pct"]
    assert nosns["risk_category"] == "Low"  # Falls back cleanly when no sensor data exists

    summary = get_risk_summary(risk_df)
    assert summary["total"] == 3
    assert summary["low"] >= 2


def test_risk_category_boundaries_and_explanation_consistency():
    """Verify exact tier boundaries (Low <25, Moderate 25-49.9, High 50-74.9, Critical >=75) and explanation match."""
    comms = pd.DataFrame([{
        "commodity_id": "COM-MOD",
        "commodity_name": "Mango",
        "category": "Fruit",
        "base_price_per_kg": 60.0,
        "optimal_temperature": 12.0,
        "minimum_temperature": 10.0,
        "maximum_temperature": 14.0,
        "optimal_humidity": 85.0,
        "maximum_humidity": 90.0,
        "estimated_shelf_life_days": 14,
        "sensitivity_level": "Moderate",  # weight = 1.0
    }])

    # 4 controlled shipments targeting Low, Moderate, High, Critical tiers
    ships = pd.DataFrame([
        {"shipment_id": "S-LOW", "container_id": "C1", "commodity_id": "COM-MOD", "source_market_id": "M1", "destination_market_id": "M2", "distance_km": 420.0, "quantity_kg": 1000.0, "shipment_status": "In Transit", "initial_quality_percentage": 98.0},
        {"shipment_id": "S-MOD", "container_id": "C2", "commodity_id": "COM-MOD", "source_market_id": "M1", "destination_market_id": "M2", "distance_km": 420.0, "quantity_kg": 1000.0, "shipment_status": "In Transit", "initial_quality_percentage": 98.0},
        {"shipment_id": "S-HIGH", "container_id": "C3", "commodity_id": "COM-MOD", "source_market_id": "M1", "destination_market_id": "M2", "distance_km": 420.0, "quantity_kg": 1000.0, "shipment_status": "In Transit", "initial_quality_percentage": 98.0},
        {"shipment_id": "S-CRIT", "container_id": "C4", "commodity_id": "COM-MOD", "source_market_id": "M1", "destination_market_id": "M2", "distance_km": 1680.0, "quantity_kg": 1000.0, "shipment_status": "In Transit", "initial_quality_percentage": 98.0},
    ])
    sensors = pd.DataFrame([
        {"shipment_id": "S-LOW", "temperature": 12.0, "humidity": 85.0, "vibration": 0.8},     # 0 dev -> Low
        {"shipment_id": "S-MOD", "temperature": 18.0, "humidity": 95.0, "vibration": 2.0},     # ~34 pts -> Moderate
        {"shipment_id": "S-HIGH", "temperature": 21.0, "humidity": 99.0, "vibration": 3.5},    # ~68 pts -> High
        {"shipment_id": "S-CRIT", "temperature": 26.0, "humidity": 100.0, "vibration": 5.0},   # ~80 pts -> Critical
    ])

    rdf = calculate_shipment_risk(ships, comms, sensors).set_index("shipment_id")
    assert rdf.loc["S-LOW", "risk_category"] == "Low" and rdf.loc["S-LOW", "risk_score"] < 25.0
    assert rdf.loc["S-MOD", "risk_category"] == "Moderate" and 25.0 <= rdf.loc["S-MOD", "risk_score"] < 50.0
    assert rdf.loc["S-HIGH", "risk_category"] == "High" and 50.0 <= rdf.loc["S-HIGH", "risk_score"] < 75.0
    assert rdf.loc["S-CRIT", "risk_category"] == "Critical" and rdf.loc["S-CRIT", "risk_score"] >= 75.0

    for sid, row in rdf.iterrows():
        assert f"{row['risk_score']:.1f}/100" in row["risk_explanation"]
        assert f"({row['risk_category']} tier)" in row["risk_explanation"]
        assert f"{row['sensitivity_weight']:.2f}x" in row["risk_explanation"]


def test_recommended_action_tiers():
    assert "Reroute" in get_recommended_action("Critical", 40.0, 5.0, 2.0)
    assert "ventilation" in get_recommended_action("Critical", 5.0, 25.0, 2.0).lower()
    assert "Expedite" in get_recommended_action("High", 30.0, 5.0, 2.0)
    assert "Continuous" in get_recommended_action("Moderate", 10.0, 5.0, 2.0)
    assert "standard" in get_recommended_action("Low", 2.0, 1.0, 0.5).lower()


def test_arbitrage_engine_empty_and_controlled_math(controlled_commodities):
    # Empty inputs return empty DataFrame safely
    assert evaluate_arbitrage_opportunities(
        pd.DataFrame(), controlled_commodities, pd.DataFrame(), pd.DataFrame()
    ).empty

    markets = pd.DataFrame([
        {"market_id": "MKT-SRC", "market_name": "Kolar", "state": "Karnataka", "latitude": 13.13, "longitude": 78.13},
        {"market_id": "MKT-CUR", "market_name": "Chennai", "state": "Tamil Nadu", "latitude": 13.08, "longitude": 80.27},
        {"market_id": "MKT-ALT", "market_name": "Bengaluru", "state": "Karnataka", "latitude": 12.97, "longitude": 77.59},
    ])
    shipments = pd.DataFrame([{
        "shipment_id": "SHP-ARB-1",
        "container_id": "CONT-9",
        "commodity_id": "COM-CRIT",
        "source_market_id": "MKT-SRC",
        "destination_market_id": "MKT-CUR",
        "quantity_kg": 2000.0,
        "shipment_status": "At Risk",
    }])
    prices = pd.DataFrame([
        {"commodity_id": "COM-CRIT", "market_id": "MKT-SRC", "modal_price": 30.0},
        {"commodity_id": "COM-CRIT", "market_id": "MKT-CUR", "modal_price": 35.0},
        {"commodity_id": "COM-CRIT", "market_id": "MKT-ALT", "modal_price": 65.0},
    ])
    risk_df = pd.DataFrame([{"shipment_id": "SHP-ARB-1", "estimated_quality_loss_pct": 5.0}])

    arb_df = evaluate_arbitrage_opportunities(shipments, controlled_commodities, markets, prices, risk_df)
    assert len(arb_df) == 1
    row = arb_df.iloc[0]

    # Exact formula checks (no double counting)
    assert row["gross_price_advantage"] == 30.0  # 65.0 - 35.0
    assert row["gross_advantage"] == 60000.0     # 30.0 * 2000
    assert row["handling_cost"] == 800.0         # 2000 * 0.40
    assert row["estimated_quality_loss_cost"] == 6500.0  # 65.0 * 2000 * 0.05
    expected_net = round(
        row["gross_advantage"] - row["transportation_cost"] - row["handling_cost"] - row["estimated_quality_loss_cost"], 2
    )
    assert row["estimated_net_benefit"] == expected_net
    assert row["net_margin_pct"] == round((expected_net / (65.0 * 2000.0)) * 100.0, 2)
    assert row["source_to_alt_spread"] == 35.0  # 65.0 - 30.0
    assert bool(row["is_profitable"]) is True

    # Negative profit scenario when alt market price is lower than current destination
    neg_prices = pd.DataFrame([
        {"commodity_id": "COM-CRIT", "market_id": "MKT-SRC", "modal_price": 30.0},
        {"commodity_id": "COM-CRIT", "market_id": "MKT-CUR", "modal_price": 60.0},
        {"commodity_id": "COM-CRIT", "market_id": "MKT-ALT", "modal_price": 40.0},
    ])
    neg_arb = evaluate_arbitrage_opportunities(shipments, controlled_commodities, markets, neg_prices, risk_df)
    assert len(neg_arb) == 1
    assert neg_arb.iloc[0]["estimated_net_benefit"] < 0
    assert neg_arb.iloc[0]["net_margin_pct"] < 0
    assert bool(neg_arb.iloc[0]["is_profitable"]) is False
    assert neg_arb.iloc[0]["recommendation_status"] == "Not Recommended"
    assert generate_recommendation_matrix(neg_arb).empty

    rec_df = generate_recommendation_matrix(arb_df)
    assert len(rec_df) == 1
    assert rec_df.iloc[0]["alternative_market_name"] == "Bengaluru"


def test_env_loading_and_error_sanitization(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nTEST_ATMOSYNC_VAR='hello_world'\nTEST_INT_VAR=not_an_int\n", encoding="utf-8")
    monkeypatch.delenv("TEST_ATMOSYNC_VAR", raising=False)
    monkeypatch.delenv("TEST_INT_VAR", raising=False)

    _load_env_file(env_file)
    assert os.environ.get("TEST_ATMOSYNC_VAR") == "hello_world"
    assert _get_int_env("TEST_INT_VAR", 42, 0, 100) == 42

    # Verify clamping
    monkeypatch.setenv("TEST_INT_CLAMP", "999999")
    assert _get_int_env("TEST_INT_CLAMP", 10000, 5000, 10000) == 10000

    # Verify path & secret sanitization
    safe = sanitize_error_message(
        Exception(r"SQLite failed at C:\Users\Admin\db.sqlite token=secret_abc"),
        "Database error"
    )
    assert "C:\\Users\\Admin" not in safe
    assert "secret_abc" not in safe
    assert "<local-path>" in safe
    assert "<redacted>" in safe


def test_risk_engine_determinism_missing_sensors_and_duration(controlled_commodities):
    """Verify deterministic At Risk floor, NaN/None sensor resilience, and date-based duration."""
    shipments = pd.DataFrame([
        {
            "shipment_id": "SHP-ATRISK",
            "container_id": "C-1",
            "commodity_id": "COM-CRIT",
            "source_market_id": "M1",
            "destination_market_id": "M2",
            "departure_date": "2026-11-10",
            "expected_arrival_date": "2026-11-15",  # 5 days duration
            "distance_km": 200.0,
            "quantity_kg": 1000.0,
            "shipment_status": "At Risk",
            "initial_quality_percentage": None,
        },
        {
            "shipment_id": "SHP-NANSNS",
            "container_id": "C-2",
            "commodity_id": "COM-LOW",
            "source_market_id": "M1",
            "destination_market_id": "M2",
            "departure_date": "2026-11-10",
            "expected_arrival_date": "2026-11-11",  # 1 day duration
            "distance_km": None,
            "quantity_kg": 1000.0,
            "shipment_status": "In Transit",
            "initial_quality_percentage": 96.0,
        },
    ])
    sensors = pd.DataFrame([
        {"shipment_id": "SHP-ATRISK", "temperature": 10.0, "humidity": 88.0, "vibration": 0.4},
        {"shipment_id": "SHP-NANSNS", "temperature": float("nan"), "humidity": None, "vibration": "bad"},
    ])

    r1 = calculate_shipment_risk(shipments, controlled_commodities, sensors)
    r2 = calculate_shipment_risk(shipments, controlled_commodities, sensors)
    assert r1["risk_score"].tolist() == r2["risk_score"].tolist()

    at_risk = r1[r1["shipment_id"] == "SHP-ATRISK"].iloc[0]
    assert at_risk["risk_score"] == 68.0
    assert at_risk["transit_days"] == 5.0
    assert at_risk["safe_temp_range"] == "8–13°C"
    assert bool(at_risk["has_sensor_telemetry"]) is True

    nan_sns = r1[r1["shipment_id"] == "SHP-NANSNS"].iloc[0]
    assert pd.notna(nan_sns["risk_score"])
    assert bool(nan_sns["has_sensor_telemetry"]) is False
    assert "No sensor telemetry available" in nan_sns["risk_explanation"]

    # None sensor_df and empty commodities_df should not crash
    r_none = calculate_shipment_risk(shipments.head(1), pd.DataFrame(), None)
    assert len(r_none) == 1
    assert pd.notna(r_none.iloc[0]["risk_score"])


def test_arbitrage_determinism_invalid_prices_explanations_and_filtering(controlled_commodities):
    """Verify deterministic arbitrage math, invalid price/coord resilience, explanations, and filtering."""
    markets = pd.DataFrame([
        {"market_id": "M1", "market_name": "Origin Mandi", "state": "TN", "latitude": 13.08, "longitude": 80.27},
        {"market_id": "M2", "market_name": "Scheduled Mandi", "state": "KA", "latitude": 12.97, "longitude": 77.59},
        {"market_id": "M3", "market_name": "High Price Mandi", "state": "MH", "latitude": 19.07, "longitude": 72.87},
        {"market_id": "M4", "market_name": "Low Price Mandi", "state": "AP", "latitude": float("nan"), "longitude": float("nan")},
    ])
    shipments = pd.DataFrame([
        {
            "shipment_id": "SHP-ARB1", "container_id": "C-1", "commodity_id": "COM-CRIT",
            "source_market_id": "M1", "destination_market_id": "M2",
            "quantity_kg": 2000.0, "shipment_status": "In Transit",
        },
        {
            "shipment_id": "SHP-BADQTY", "container_id": "C-2", "commodity_id": "COM-CRIT",
            "source_market_id": "M1", "destination_market_id": "M2",
            "quantity_kg": -10.0, "shipment_status": "In Transit",
        },
    ])
    prices = pd.DataFrame([
        {"commodity_id": "COM-CRIT", "market_id": "M1", "modal_price": 30.0},
        {"commodity_id": "COM-CRIT", "market_id": "M2", "modal_price": 40.0},
        {"commodity_id": "COM-CRIT", "market_id": "M3", "modal_price": 65.0},
        {"commodity_id": "COM-CRIT", "market_id": "M4", "modal_price": 25.0},
        {"commodity_id": "COM-CRIT", "market_id": "M3", "modal_price": -999.0},  # Invalid price ignored
    ])
    risk_df = pd.DataFrame([{"shipment_id": "SHP-ARB1", "estimated_quality_loss_pct": 2.0}])

    a1 = evaluate_arbitrage_opportunities(shipments, controlled_commodities, markets, prices, risk_df)
    a2 = evaluate_arbitrage_opportunities(shipments, controlled_commodities, markets, prices, risk_df)
    assert a1.equals(a2)
    assert set(a1["shipment_id"]) == {"SHP-ARB1"}
    assert a1["estimated_net_benefit"].notna().all()

    high_row = a1[a1["alternative_market_id"] == "M3"].iloc[0]
    low_row = a1[a1["alternative_market_id"] == "M4"].iloc[0]
    assert bool(high_row["is_profitable"]) is True
    assert high_row["decision_explanation"].startswith("Recommended")
    assert high_row["price_data_source"] == "Observed Mandi Price"
    assert bool(low_row["is_profitable"]) is False
    assert low_row["decision_explanation"].startswith("Rejected")

    only_prof = filter_arbitrage_opportunities(a1, profitability="Only Profitable (Net Benefit > 0)")
    assert only_prof["alternative_market_id"].tolist() == ["M3"]
    only_unprof = filter_arbitrage_opportunities(a1, destination_market="Low Price Mandi", profitability="Unprofitable Only (Net Benefit ≤ 0)")
    assert only_unprof["alternative_market_id"].tolist() == ["M4"]


def test_runtime_config_summary_and_validation(tmp_path):
    """Verify runtime configuration summary and directory validation helpers."""
    # Missing .env file should be handled silently without error
    _load_env_file(tmp_path / "nonexistent.env")

    summary = get_runtime_config_summary()
    assert summary["app_name"] == "AtmoSync"
    assert summary["data_dir_exists"] is True
    assert summary["assets_dir_exists"] is True

    validation = validate_runtime_config()
    assert validation["is_valid"] is True
    assert validation["warnings"] == []


def test_helper_utilities_safe_float_formatting_and_haversine():
    """Verify shared numeric coercion, distance, and formatting helpers."""
    assert safe_float("42.5") == 42.5
    assert safe_float(None, 7.0) == 7.0
    assert safe_float(float("nan"), 3.0) == 3.0
    assert safe_float(float("inf"), 3.0) == 3.0
    assert safe_float(True, 5.0) == 5.0
    assert safe_float("bad", 9.5) == 9.5

    assert haversine_distance(13.0827, 80.2707, 13.0827, 80.2707) == 0.0
    dist_chennai_blr = haversine_distance(13.0827, 80.2707, 12.9716, 77.5946)
    assert 280.0 <= dist_chennai_blr <= 300.0

    assert "₹" in format_currency(12500.0)
    assert "MT" in format_quantity(2500.0)
    assert "kg" in format_quantity(500.0)
