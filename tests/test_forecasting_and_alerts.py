"""
Unit tests for Commodity Price Forecasting Engine and Alert Notification Engine (Commit 1).
Uses isolated tmp_path SQLite databases and deterministic fixtures.
"""

import typing
import pandas as pd
import pytest

from database.database import init_db, save_dataframe_to_db
from modules.forecasting import forecast_commodity_price
from modules.alert_engine import (
    fetch_active_alerts,
    get_alert_summary,
    acknowledge_alert,
    resolve_alert,
    trigger_manual_alert,
    validate_alert_payload,
)


def test_forecast_type_hints_and_determinism():
    hints = typing.get_type_hints(forecast_commodity_price)
    assert "return" in hints

    dates = pd.date_range("2026-10-01", periods=15, freq="D").strftime("%Y-%m-%d").tolist()
    df = pd.DataFrame({
        "commodity_id": ["COM-1"] * 15,
        "market_id": ["MKT-1"] * 15,
        "date": dates,
        "modal_price": [40.0 + i * 1.2 for i in range(15)],
    })

    h1, fc1, s1 = forecast_commodity_price(df, "COM-1", market_id="MKT-1", horizon_days=7, seed=42)
    h2, fc2, s2 = forecast_commodity_price(df, "COM-1", market_id="MKT-1", horizon_days=7, seed=42)

    assert len(fc1) == 7
    assert s1["is_sparse_fallback"] is False
    assert s1["trend_direction"] == "Upward"
    assert fc1.equals(fc2)
    assert s1 == s2
    assert (fc1["lower_ci"] <= fc1["forecast_price"]).all()
    assert (fc1["forecast_price"] <= fc1["upper_ci"]).all()


def test_forecast_empty_and_malformed_inputs():
    # Empty DataFrame triggers safe sparse fallback
    h_empty, fc_empty, s_empty = forecast_commodity_price(pd.DataFrame(), "COM-NONE", horizon_days=5)
    assert not h_empty.empty
    assert len(fc_empty) == 5
    assert s_empty["is_sparse_fallback"] is True

    # Malformed dates/prices safely filtered -> sparse fallback
    bad_df = pd.DataFrame({
        "commodity_id": ["COM-1", "COM-1"],
        "market_id": ["MKT-1", "MKT-1"],
        "date": ["not-a-date", "2026-10-01"],
        "modal_price": ["bad", None],
    })
    _, fc_bad, s_bad = forecast_commodity_price(bad_df, "COM-1", horizon_days=5)
    assert len(fc_bad) == 5
    assert s_bad["is_sparse_fallback"] is True


def test_alert_engine_validation_and_lifecycle(tmp_path):
    db_file = tmp_path / "test_alerts.db"
    init_db(force_reset=True, db_path=db_file)

    # Seed parent records so FK on shipments is satisfied
    save_dataframe_to_db(pd.DataFrame([{
        "commodity_id": "C1", "commodity_name": "Tomato", "category": "Vegetable",
        "base_price_per_kg": 35.0, "optimal_temperature": 11.0, "minimum_temperature": 8.0,
        "maximum_temperature": 15.0, "optimal_humidity": 88.0, "maximum_humidity": 92.0,
        "estimated_shelf_life_days": 10, "sensitivity_level": "Critical",
    }]), "commodities", db_path=db_file)
    save_dataframe_to_db(pd.DataFrame([
        {"market_id": "M1", "market_name": "Kolar", "state": "Karnataka", "district": "Kolar", "latitude": 13.1, "longitude": 78.1, "market_type": "Regional APMC", "estimated_daily_capacity": 5000},
        {"market_id": "M2", "market_name": "Chennai", "state": "Tamil Nadu", "district": "Chennai", "latitude": 13.0, "longitude": 80.2, "market_type": "Terminal Mandi", "estimated_daily_capacity": 10000},
    ]), "markets", db_path=db_file)
    save_dataframe_to_db(pd.DataFrame([{
        "shipment_id": "SHP-1", "container_id": "CONT-1", "commodity_id": "C1",
        "source_market_id": "M1", "destination_market_id": "M2",
        "departure_date": "2026-11-20", "expected_arrival_date": "2026-11-22",
        "quantity_kg": 2000.0, "transport_cost": 4000.0, "distance_km": 250.0,
        "shipment_status": "In Transit", "initial_quality_percentage": 96.0,
        "estimated_remaining_shelf_life": 7.0,
    }]), "shipments", db_path=db_file)

    # Validation checks
    with pytest.raises(ValueError):
        validate_alert_payload("", "CONT-1", "High Temperature", "Critical", "Overheat")
    with pytest.raises(ValueError):
        validate_alert_payload("SHP-1", "CONT-1", "Invalid Type", "Critical", "Overheat")
    with pytest.raises(ValueError):
        validate_alert_payload("SHP-1", "CONT-1", "High Temperature", "Severe", "Overheat")

    # Create -> Acknowledge -> Resolve lifecycle
    alt_id = trigger_manual_alert(
        "SHP-1", "CONT-1", "High Temperature", "Critical",
        "Chamber exceeded 18°C", db_path=db_file
    )
    alerts = fetch_active_alerts(db_path=db_file)
    assert len(alerts) == 1
    assert alerts.iloc[0]["status"] == "New"

    acknowledge_alert(alt_id, db_path=db_file)
    assert fetch_active_alerts("Acknowledged", db_path=db_file).shape[0] == 1

    resolve_alert(alt_id, db_path=db_file)
    all_alerts = fetch_active_alerts(db_path=db_file)
    summary = get_alert_summary(all_alerts)
    assert summary == {"total": 1, "new": 0, "acknowledged": 0, "resolved": 1, "critical": 1, "warning": 0}
    assert get_alert_summary(pd.DataFrame())["total"] == 0
