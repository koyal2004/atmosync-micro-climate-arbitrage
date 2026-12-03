"""
Tests for commodity price intelligence, filtering, sanitization, and market comparisons.
"""

from datetime import date
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.analytics import (
    compute_commodity_price_intelligence,
    compute_market_price_comparison,
    filter_commodity_prices,
    sanitize_price_records,
)


def _sample_prices():
    return pd.DataFrame([
        {
            "price_id": "P-1",
            "date": "2026-11-10",
            "commodity_id": "C1",
            "commodity_name": "Tomato",
            "category": "Vegetable",
            "market_id": "M1",
            "market_name": "Koyambedu Market",
            "state": "Tamil Nadu",
            "minimum_price": 25.0,
            "modal_price": 30.0,
            "maximum_price": 35.0,
            "arrival_quantity": 5000.0,
            "demand_index": 120.0,
            "supply_index": 90.0,
        },
        {
            "price_id": "P-2",
            "date": "2026-11-15",
            "commodity_id": "C1",
            "commodity_name": "Tomato",
            "category": "Vegetable",
            "market_id": "M2",
            "market_name": "KR Market",
            "state": "Karnataka",
            "minimum_price": 32.0,
            "modal_price": 36.0,
            "maximum_price": 40.0,
            "arrival_quantity": 3000.0,
            "demand_index": 110.0,
            "supply_index": 100.0,
        },
        {
            "price_id": "P-3",
            "date": "2026-11-12",
            "commodity_id": "C2",
            "commodity_name": "Banana",
            "category": "Fruit",
            "market_id": "M1",
            "market_name": "Koyambedu Market",
            "state": "Tamil Nadu",
            "minimum_price": 40.0,
            "modal_price": 45.0,
            "maximum_price": 50.0,
            "arrival_quantity": 2000.0,
            "demand_index": 85.0,
            "supply_index": 115.0,
        },
        # Invalid records to test sanitization
        {
            "price_id": "P-BAD1",
            "date": "2026-11-14",
            "commodity_id": "C1",
            "commodity_name": "Tomato",
            "category": "Vegetable",
            "market_id": "M1",
            "market_name": "Koyambedu Market",
            "state": "Tamil Nadu",
            "minimum_price": 10.0,
            "modal_price": -5.0,
            "maximum_price": 20.0,
            "arrival_quantity": 100.0,
            "demand_index": 100.0,
            "supply_index": 100.0,
        },
        {
            "price_id": "P-BAD2",
            "date": "2026-11-14",
            "commodity_id": "C2",
            "commodity_name": "Banana",
            "category": "Fruit",
            "market_id": "M2",
            "market_name": "KR Market",
            "state": "Karnataka",
            "minimum_price": None,
            "modal_price": "not-a-number",
            "maximum_price": None,
            "arrival_quantity": 100.0,
            "demand_index": 100.0,
            "supply_index": 100.0,
        },
    ])


def test_filter_commodity_prices_by_market_and_dates():
    df = _sample_prices()

    by_state = filter_commodity_prices(df, state="Karnataka")
    assert set(by_state["price_id"]) == {"P-2", "P-BAD2"}

    by_mkt = filter_commodity_prices(df, category="Vegetable", market_name="Koyambedu Market")
    assert set(by_mkt["price_id"]) == {"P-1", "P-BAD1"}

    by_date = filter_commodity_prices(df, date_range=(date(2026, 11, 14), date(2026, 11, 16)))
    assert set(by_date["price_id"]) == {"P-2", "P-BAD1", "P-BAD2"}

    empty_df = filter_commodity_prices(df, commodity_name="NonExistent")
    assert empty_df.empty


def test_sanitize_and_compute_commodity_price_intelligence():
    df = _sample_prices()
    clean_df, excluded = sanitize_price_records(df)
    assert excluded == 2
    assert len(clean_df) == 3

    intel = compute_commodity_price_intelligence(df)
    assert len(intel) == 2

    tomato = intel[intel["commodity_name"] == "Tomato"].iloc[0]
    assert tomato["observations"] == 2
    assert tomato["min_price"] == 25.0
    assert tomato["avg_modal_price"] == 33.0
    assert tomato["max_price"] == 40.0
    assert tomato["pct_change"] == 20.0
    assert tomato["trend_direction"] == "▲ Increase (Simulated)"
    assert tomato["market_balance"] == "High Demand"

    banana = intel[intel["commodity_name"] == "Banana"].iloc[0]
    assert banana["market_balance"] == "Surplus Supply"

    assert compute_commodity_price_intelligence(pd.DataFrame()).empty


def test_compute_market_price_comparison():
    df = _sample_prices()
    mkt_comp = compute_market_price_comparison(df)
    assert len(mkt_comp) == 2
    assert mkt_comp.iloc[0]["market_name"] == "Koyambedu Market"
    assert mkt_comp.iloc[0]["commodities_traded"] == 2
    assert mkt_comp.iloc[0]["arrivals_mt"] == 7.0
    assert compute_market_price_comparison(pd.DataFrame()).empty


def test_commodity_analytics_page_renders():
    page_path = Path(__file__).resolve().parent.parent / "pages" / "commodity_analytics.py"
    at = AppTest.from_file(str(page_path), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
