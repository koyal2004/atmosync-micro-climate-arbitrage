"""
Tests for shipment tracking enrichment, filtering, and missing/invalid record resilience.
"""

from datetime import date
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.analytics import enrich_shipments_operational_view, filter_shipments


def _sample_tables():
    markets = pd.DataFrame([
        {
            "market_id": "MKT-01",
            "market_name": "Koyambedu Wholesale Market",
            "state": "Tamil Nadu",
            "market_type": "Terminal Mandi",
        },
        {
            "market_id": "MKT-02",
            "market_name": "KR Market",
            "state": "Karnataka",
            "market_type": "Regional Hub",
        },
    ])
    commodities = pd.DataFrame([
        {"commodity_id": "COM-01", "commodity_name": "Tomato"},
        {"commodity_id": "COM-02", "commodity_name": "Banana"},
    ])
    shipments = pd.DataFrame([
        {
            "shipment_id": "SHP-1001",
            "container_id": "CNT-01",
            "commodity_id": "COM-01",
            "source_market_id": "MKT-01",
            "destination_market_id": "MKT-02",
            "departure_date": "2026-11-20",
            "expected_arrival_date": "2026-11-23",
            "quantity_kg": 1500.0,
            "distance_km": 350.0,
            "transport_cost": 4200.0,
            "shipment_status": "In Transit",
        },
        {
            "shipment_id": "SHP-1002",
            "container_id": None,
            "commodity_id": "COM-99",
            "source_market_id": "MKT-99",
            "destination_market_id": "MKT-02",
            "departure_date": "not-a-date",
            "expected_arrival_date": None,
            "quantity_kg": -100.0,
            "distance_km": 0.0,
            "transport_cost": None,
            "shipment_status": None,
        },
    ])
    sensors = pd.DataFrame([
        {
            "sensor_id": "SNS-1",
            "shipment_id": "SHP-1001",
            "temperature": 11.5,
            "humidity": 84.0,
            "vibration": 0.22,
        }
    ])
    risk = pd.DataFrame([
        {
            "shipment_id": "SHP-1001",
            "risk_category": "High",
            "risk_score": 72.5,
            "estimated_remaining_shelf_life": 3.2,
        }
    ])
    return shipments, commodities, markets, sensors, risk


def test_enrich_shipments_handles_valid_and_invalid_records():
    shipments, commodities, markets, sensors, risk = _sample_tables()

    enriched = enrich_shipments_operational_view(
        shipments,
        commodities,
        markets,
        sensors,
        risk_df=risk,
        reference_date=pd.Timestamp("2026-11-25"),
    )

    assert len(enriched) == 2

    valid_row = enriched[enriched["shipment_id"] == "SHP-1001"].iloc[0]
    assert valid_row["source_market"] == "Koyambedu Wholesale Market"
    assert valid_row["source_state"] == "Tamil Nadu"
    assert valid_row["destination_market"] == "KR Market"
    assert valid_row["destination_state"] == "Karnataka"
    assert valid_row["schedule_status"] == "Overdue (2d)"
    assert valid_row["delay_days"] == 2
    assert bool(valid_row["is_record_valid"]) is True
    assert "11.5°C" in valid_row["sensor_condition_summary"]

    invalid_row = enriched[enriched["shipment_id"] == "SHP-1002"].iloc[0]
    assert invalid_row["container_id"] == "N/A"
    assert invalid_row["shipment_status"] == "Unknown"
    assert invalid_row["commodity"] == "Unknown Commodity"
    assert invalid_row["source_market"] == "Unknown Origin"
    assert invalid_row["sensor_condition_summary"] == "No telemetry"
    assert invalid_row["transport_cost"] == 0.0
    assert bool(invalid_row["is_record_valid"]) is False
    assert "missing dates" in invalid_row["data_quality_note"]
    assert "non-positive quantity" in invalid_row["data_quality_note"]
    assert "unmapped market" in invalid_row["data_quality_note"]

    assert enrich_shipments_operational_view(pd.DataFrame(), commodities, markets, sensors).empty


def test_filter_shipments_corridors_search_and_dates():
    shipments, commodities, markets, sensors, risk = _sample_tables()
    enriched = enrich_shipments_operational_view(
        shipments,
        commodities,
        markets,
        sensors,
        risk_df=risk,
        reference_date=pd.Timestamp("2026-11-25"),
    )

    by_state = filter_shipments(enriched, search_query="tamil nadu")
    assert by_state["shipment_id"].tolist() == ["SHP-1001"]

    by_origin = filter_shipments(enriched, source_market="Koyambedu Wholesale Market")
    assert by_origin["shipment_id"].tolist() == ["SHP-1001"]

    by_dest = filter_shipments(enriched, destination_market="KR Market")
    assert len(by_dest) == 2

    by_schedule = filter_shipments(enriched, schedule_status="Overdue (2d)")
    assert by_schedule["shipment_id"].tolist() == ["SHP-1001"]

    by_date = filter_shipments(enriched, date_range=(date(2026, 11, 19), date(2026, 11, 21)))
    assert by_date["shipment_id"].tolist() == ["SHP-1001"]

    empty_res = filter_shipments(enriched, search_query="NONEXISTENT-999")
    assert empty_res.empty


def test_shipment_monitoring_page_renders():
    page_path = Path(__file__).resolve().parent.parent / "pages" / "shipment_monitoring.py"
    at = AppTest.from_file(str(page_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
