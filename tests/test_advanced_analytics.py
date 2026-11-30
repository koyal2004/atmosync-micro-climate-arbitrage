"""
Unit tests for advanced analytics: shipment performance, weather correlation,
spoilage factor decomposition, and non-overlapping arbitrage financial calculations.
"""

import pytest
import pandas as pd
import numpy as np
from database.database import load_table
from modules.analytics import (
    compute_shipment_performance_analytics,
    compute_spoilage_factor_breakdown,
    compute_weather_shipment_relationship,
    compute_executive_dashboard_summary,
    compute_period_comparison,
    enrich_shipments_operational_view,
    compute_sensor_statistical_summary,
    detect_project_threshold_excursions,
    compute_commodity_price_intelligence,
    generate_automated_insights
)
from modules.risk_engine import calculate_shipment_risk
from modules.arbitrage_engine import evaluate_arbitrage_opportunities


@pytest.fixture
def core_data():
    return {
        "shipments": load_table("shipments"),
        "commodities": load_table("commodities"),
        "markets": load_table("markets"),
        "prices": load_table("market_prices"),
        "sensors": load_table("sensor_readings")
    }


def test_shipment_performance_analytics(core_data):
    ship_df = core_data["shipments"]
    perf = compute_shipment_performance_analytics(ship_df)
    assert perf["total_shipments"] == len(ship_df)
    assert 0.0 <= perf["on_time_rate_pct"] <= 100.0
    assert 0.0 <= perf["delay_rate_pct"] <= 100.0
    assert 0.0 <= perf["at_risk_rate_pct"] <= 100.0
    assert perf["avg_cost_per_ton_km"] >= 0.0
    assert perf["total_tonnage_mt"] > 0.0


def test_spoilage_factor_decomposition(core_data):
    risk_df = calculate_shipment_risk(core_data["shipments"], core_data["commodities"], core_data["sensors"])
    breakdown = compute_spoilage_factor_breakdown(risk_df)
    total_pct = breakdown["temp_contrib_pct"] + breakdown["hum_contrib_pct"] + breakdown["vibe_contrib_pct"]
    assert 99.0 <= total_pct <= 101.0  # Sums to ~100% within rounding
    assert breakdown["primary_stressor"] in [
        "Temperature Excursion", "Relative Humidity Condensation", "Mechanical Vibration & Shock"
    ]


def test_weather_shipment_relationship(core_data):
    rel_df = compute_weather_shipment_relationship(core_data["sensors"], core_data["shipments"])
    assert not rel_df.empty
    assert "shipment_status" in rel_df.columns
    assert "avg_temperature" in rel_df.columns
    assert "avg_vibration" in rel_df.columns
    assert len(rel_df) <= 5  # Status categories


def test_arbitrage_math_integrity_and_no_double_counting(core_data):
    risk_df = calculate_shipment_risk(core_data["shipments"], core_data["commodities"], core_data["sensors"])
    arb_df = evaluate_arbitrage_opportunities(
        core_data["shipments"], core_data["commodities"], core_data["markets"], core_data["prices"], risk_df
    )
    assert not arb_df.empty

    for _, row in arb_df.head(50).iterrows():
        # Verify gross advantage calculation: (P_dst - P_curr) * Q
        expected_gross = round(row["gross_price_advantage"] * row["quantity_kg"], 2)
        assert abs(row["gross_advantage"] - expected_gross) <= 0.05

        # Verify net benefit formula: Gross - Transport - Handling - Quality Loss
        expected_net = round(
            row["gross_advantage"] - row["transportation_cost"] - row["handling_cost"] - row["estimated_quality_loss_cost"], 2
        )
        assert abs(row["estimated_net_benefit"] - expected_net) <= 0.05

        # Verify profitability flag
        assert row["is_profitable"] == (row["estimated_net_benefit"] > 0)

        # Verify no negative transportation or handling costs
        assert row["transportation_cost"] >= 0.0
        assert row["handling_cost"] >= 0.0
        assert row["estimated_quality_loss_cost"] >= 0.0


def test_automated_insights_generation(core_data):
    insights = generate_automated_insights(
        core_data["prices"], core_data["shipments"], core_data["sensors"],
        pd.DataFrame(), core_data["commodities"]
    )
    assert isinstance(insights, list)
    assert len(insights) >= 2
    for ins in insights:
        assert "type" in ins
        assert "text" in ins
        assert len(ins["text"]) > 10


def test_executive_dashboard_summary_and_period_comparison(core_data):
    ships = core_data["shipments"]
    prices = core_data["prices"]
    sensors = core_data["sensors"]
    comms = core_data["commodities"]
    risk_df = calculate_shipment_risk(ships, comms, sensors)
    arb_df = load_table("arbitrage_opportunities")

    kpis = compute_executive_dashboard_summary(ships, prices, sensors, arb_df, risk_df, comms)
    assert kpis["total_ships"] == len(ships)
    assert kpis["avg_commodity_price"] == round(float(prices["modal_price"].mean()), 2)
    assert kpis["avg_spoilage_risk"] == round(float(risk_df["risk_score"].mean()), 1)
    assert kpis["total_sensor_readings"] == len(sensors)

    # Empty dataset handling
    empty_kpis = compute_executive_dashboard_summary(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), comms
    )
    assert empty_kpis["total_ships"] == 0
    assert empty_kpis["active_ships"] == 0
    assert empty_kpis["avg_spoilage_risk"] == 0.0
    assert empty_kpis["potential_arb_count"] == 0

    # Time-based period comparison
    comp = compute_period_comparison(ships, sensors)
    assert comp["has_comparison"] is True
    assert comp["early_ships"] + comp["recent_ships"] == len(ships)
    assert compute_period_comparison(pd.DataFrame(), pd.DataFrame())["has_comparison"] is False


def test_enrich_shipments_operational_view_controlled():
    assert enrich_shipments_operational_view(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    ).empty

    ships = pd.DataFrame([
        {
            "shipment_id": "SHP-1",
            "container_id": "CONT-1",
            "commodity_id": "C-1",
            "source_market_id": "M-1",
            "destination_market_id": "M-2",
            "departure_date": "2026-11-01",
            "expected_arrival_date": "2026-11-05",
            "quantity_kg": 2000.0,
            "transport_cost": 5000.0,
            "distance_km": 300.0,
            "shipment_status": "In Transit",
            "estimated_remaining_shelf_life": 8.0,
        },
        {
            "shipment_id": "SHP-2",
            "container_id": "CONT-2",
            "commodity_id": "C-MISSING",
            "source_market_id": "M-MISSING",
            "destination_market_id": "M-2",
            "departure_date": "invalid-date",
            "expected_arrival_date": "2026-11-10",
            "quantity_kg": 1500.0,
            "transport_cost": 4000.0,
            "distance_km": 250.0,
            "shipment_status": "Delivered",
            "estimated_remaining_shelf_life": 6.0,
        },
    ])
    comms = pd.DataFrame([{"commodity_id": "C-1", "commodity_name": "Tomato"}])
    mkts = pd.DataFrame([
        {"market_id": "M-1", "market_name": "Kolar"},
        {"market_id": "M-2", "market_name": "Chennai"},
    ])
    sensors = pd.DataFrame([
        {"sensor_id": "S1", "shipment_id": "SHP-1", "temperature": 14.0, "humidity": 85.0, "vibration": 1.1},
        {"sensor_id": "S2", "shipment_id": "SHP-1", "temperature": 16.0, "humidity": 87.0, "vibration": 1.3},
    ])
    risk_df = pd.DataFrame([
        {"shipment_id": "SHP-1", "risk_category": "High", "risk_score": 62.5, "estimated_remaining_shelf_life": 5.0},
    ])

    enriched = enrich_shipments_operational_view(
        ships, comms, mkts, sensors, risk_df=risk_df, reference_date=pd.Timestamp("2026-11-08")
    )
    assert len(enriched) == 2

    r1 = enriched[enriched["shipment_id"] == "SHP-1"].iloc[0]
    r2 = enriched[enriched["shipment_id"] == "SHP-2"].iloc[0]

    assert r1["commodity"] == "Tomato"
    assert r1["expected_transit_days"] == 4
    assert r1["delay_days"] == 3  # 2026-11-08 - 2026-11-05
    assert r1["schedule_status"] == "Overdue (3d)"
    assert r1["sensor_count"] == 2
    assert "15.0°C" in r1["sensor_condition_summary"]
    assert r1["risk_level"] == "High"
    assert r1["risk_score"] == 62.5

    # Missing IDs & missing sensor readings handled safely
    assert r2["commodity"] == "Unknown Commodity"
    assert r2["source_market"] == "Unknown Origin"
    assert r2["schedule_status"] == "Completed"
    assert r2["sensor_condition_summary"] == "No telemetry"


def test_sensor_statistical_summary_and_excursions():
    # Empty DataFrames handled safely
    empty_stats = compute_sensor_statistical_summary(pd.DataFrame())
    assert empty_stats["count"] == 0
    assert empty_stats["temp_avg"] == 0.0
    assert detect_project_threshold_excursions(pd.DataFrame()).empty

    sample_sensors = pd.DataFrame([
        {"sensor_id": "S1", "shipment_id": "SHP-1", "container_id": "C1", "timestamp": "2026-11-20 10:00:00", "temperature": 10.0, "humidity": 80.0, "vibration": 0.5, "sensor_status": "Normal"},
        {"sensor_id": "S2", "shipment_id": "SHP-2", "container_id": "C2", "timestamp": "2026-11-20 11:00:00", "temperature": 20.0, "humidity": 95.0, "vibration": 2.5, "sensor_status": "Critical"},
        {"sensor_id": "S3", "shipment_id": "SHP-1", "container_id": "C1", "timestamp": "2026-11-20 12:00:00", "temperature": None, "humidity": 85.0, "vibration": 1.0, "sensor_status": "Normal"},
    ])
    stats = compute_sensor_statistical_summary(sample_sensors)
    assert stats["count"] == 3
    assert stats["unique_shipments"] == 2
    assert stats["temp_min"] == 10.0
    assert stats["temp_avg"] == 15.0  # (10 + 20) / 2 ignoring None
    assert stats["temp_max"] == 20.0
    assert stats["hum_min"] == 80.0
    assert stats["hum_max"] == 95.0
    assert stats["vibe_max"] == 2.5

    excursions = detect_project_threshold_excursions(sample_sensors, max_temp=15.0, min_temp=2.0, max_hum=92.0, max_vibe=2.0)
    assert len(excursions) == 1
    assert excursions.iloc[0]["shipment_id"] == "SHP-2"
    assert "High Temp" in excursions.iloc[0]["excursion_reason"]
    assert "High Humidity" in excursions.iloc[0]["excursion_reason"]
    assert "High Vibration" in excursions.iloc[0]["excursion_reason"]


def test_commodity_price_intelligence_controlled():
    assert compute_commodity_price_intelligence(pd.DataFrame()).empty

    sample_prices = pd.DataFrame([
        {"commodity_name": "Tomato", "category": "Vegetable", "date": "2026-11-01", "minimum_price": 20.0, "modal_price": 25.0, "maximum_price": 30.0, "arrival_quantity": 2000.0},
        {"commodity_name": "Tomato", "category": "Vegetable", "date": "2026-11-10", "minimum_price": 30.0, "modal_price": 35.0, "maximum_price": 40.0, "arrival_quantity": 3000.0},
        {"commodity_name": "Onion", "category": "Vegetable", "date": "2026-11-01", "minimum_price": 40.0, "modal_price": 50.0, "maximum_price": 60.0, "arrival_quantity": 1000.0},
        {"commodity_name": "Onion", "category": "Vegetable", "date": "2026-11-10", "minimum_price": 30.0, "modal_price": 40.0, "maximum_price": 45.0, "arrival_quantity": 1500.0},
        {"commodity_name": "Onion", "category": "Vegetable", "date": "2026-11-12", "minimum_price": None, "modal_price": "invalid", "maximum_price": None, "arrival_quantity": 500.0},
    ])

    intel = compute_commodity_price_intelligence(sample_prices)
    assert len(intel) == 2

    tom = intel[intel["commodity_name"] == "Tomato"].iloc[0]
    oni = intel[intel["commodity_name"] == "Onion"].iloc[0]

    assert tom["min_price"] == 20.0
    assert tom["max_price"] == 40.0
    assert tom["avg_modal_price"] == 30.0
    assert tom["pct_change"] == 40.0  # (35 - 25) / 25 * 100
    assert "Increase" in tom["trend_direction"]
    assert tom["arrivals_mt"] == 5.0

    assert oni["pct_change"] == -20.0  # (40 - 50) / 50 * 100
    assert "Decrease" in oni["trend_direction"]
    assert oni["observations"] == 2  # Invalid modal_price row safely dropped
