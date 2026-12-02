"""
Unit tests for data export pipelines and filtered analytical report generation:
ZIP archives, Excel workbooks (with metadata/disclaimers), PDF reports, and all 5 report types.
"""

import io
import zipfile
from datetime import date
from pathlib import Path
import pytest
import pandas as pd
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from utils.export import (
    create_datasets_zip,
    create_excel_workbook,
    generate_pdf_report,
    build_filtered_report,
    build_unified_reports_bundle,
    build_unified_reports_workbook,
    build_unified_reports_zip,
    export_dataframe_to_csv,
)
from database.database import load_table


@pytest.fixture
def sample_datasets():
    return {
        "commodities": load_table("commodities").head(20),
        "markets": load_table("markets").head(20),
        "shipments": load_table("shipments").head(20),
    }


@pytest.fixture
def full_datasets():
    return {
        "commodities": load_table("commodities"),
        "markets": load_table("markets"),
        "market_prices": load_table("market_prices"),
        "shipments": load_table("shipments"),
        "sensor_readings": load_table("sensor_readings"),
    }


def test_create_datasets_zip(sample_datasets):
    zip_bytes = create_datasets_zip(sample_datasets)
    assert isinstance(zip_bytes, bytes)
    assert len(zip_bytes) > 0

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        file_list = zf.namelist()
        assert "commodities.csv" in file_list
        assert "markets.csv" in file_list
        assert "shipments.csv" in file_list
        assert "README_METADATA.txt" in file_list


def test_create_excel_workbook_with_metadata(sample_datasets):
    excel_bytes = create_excel_workbook(sample_datasets, filter_summary="Test Scope: Fruit")
    assert isinstance(excel_bytes, bytes)
    assert len(excel_bytes) > 0

    wb = load_workbook(io.BytesIO(excel_bytes), read_only=True)
    sheet_names = wb.sheetnames
    assert "Report_Metadata" in sheet_names
    assert "commodities" in sheet_names
    assert "markets" in sheet_names
    assert "shipments" in sheet_names

    meta_rows = list(wb["Report_Metadata"].iter_rows(values_only=True))
    meta_text = " ".join(str(cell) for row in meta_rows for cell in row if cell)
    assert "Test Scope: Fruit" in meta_text
    assert "synthetic" in meta_text.lower()


def test_generate_pdf_report():
    summary_metrics = {
        "total_shipments": 900,
        "active_shipments": 600,
        "at_risk_shipments": 45,
        "total_markets": 350,
        "avg_temp": 12.4,
        "avg_hum": 84.5,
        "total_arbitrage": 350,
        "max_benefit": 45000.0,
        "filter_scope": "Full Database Scope",
    }
    risk_summary = {
        "low": 700,
        "moderate": 150,
        "high": 40,
        "critical": 10,
        "avg_risk": 13.5,
        "avg_loss": 8.2,
    }
    quality_summary = {
        "completeness_pct": 100.0,
        "total_records": 9536,
        "foreign_key_violations": 0,
        "duplicate_counts": 0,
    }
    sample_arb = pd.DataFrame([{
        "shipment_id": "SHP-001",
        "commodity_name": "Tomato",
        "source_market_name": "Kolar",
        "alternative_market_name": "Azadpur",
        "gross_price_advantage": 12.5,
        "estimated_net_benefit": 7900.0,
    }])

    pdf_bytes = generate_pdf_report(
        summary_metrics, risk_summary, sample_arb, quality_summary
    )
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF")


@pytest.mark.parametrize("rep_type,cat_filter", [
    ("Shipment Summary", "In Transit"),
    ("IoT Sensor Analytics", "Critical"),
    ("Commodity Price Analysis", "Fruit"),
    ("Spoilage Risk Summary", "Low"),
    ("Market Arbitrage Opportunities", "Profitable Only"),
])
def test_build_filtered_reports_all_types(full_datasets, rep_type, cat_filter):
    df, summary, scope = build_filtered_report(rep_type, full_datasets, category_filter=cat_filter)
    assert isinstance(df, pd.DataFrame)
    assert isinstance(summary, dict)
    assert rep_type in scope
    assert not df.empty

    if rep_type == "Shipment Summary":
        assert (df["shipment_status"] == "In Transit").all()
    elif rep_type == "IoT Sensor Analytics":
        assert (df["sensor_status"] == "Critical").all()
    elif rep_type == "Commodity Price Analysis":
        assert (df["category"] == "Fruit").all()
    elif rep_type == "Spoilage Risk Summary":
        assert (df["risk_category"] == "Low").all()
    elif rep_type == "Market Arbitrage Opportunities":
        assert (df["estimated_net_benefit"] > 0).all()


def test_build_filtered_report_empty_date_range(full_datasets):
    # Future date range with 0 matching records should return empty DataFrame cleanly
    df, summary, scope = build_filtered_report(
        "Shipment Summary",
        full_datasets,
        date_range=(date(2099, 1, 1), date(2099, 1, 5)),
        category_filter="All",
    )
    assert df.empty
    assert summary["Records"] == 0


def test_unified_reports_workbook_and_zip(full_datasets):
    overview_df, report_dfs, scope = build_unified_reports_bundle(full_datasets)
    assert len(overview_df) == 5
    assert set(report_dfs.keys()) == {
        "Shipment Summary",
        "IoT Sensor Analytics",
        "Commodity Price Analysis",
        "Spoilage Risk Summary",
        "Market Arbitrage Opportunities",
    }

    # Verify unified Excel workbook
    xlsx_bytes = build_unified_reports_workbook(full_datasets)
    wb = load_workbook(io.BytesIO(xlsx_bytes), read_only=True)
    assert "Report_Metadata" in wb.sheetnames
    assert "Reports_Overview" in wb.sheetnames
    assert "Shipment Summary" in wb.sheetnames

    # Verify unified ZIP archive
    zip_bytes = build_unified_reports_zip(full_datasets)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert "00_reports_overview.csv" in names
        assert "01_shipment_summary.csv" in names
        assert "05_market_arbitrage_opportunities.csv" in names
        assert "README_METADATA.txt" in names

    # Empty future date range handled gracefully without errors
    empty_xlsx = build_unified_reports_workbook(
        full_datasets, date_range=(date(2099, 1, 1), date(2099, 1, 5))
    )
    assert len(empty_xlsx) > 0


def test_export_dataframe_to_csv_and_empty_resilience():
    df = pd.DataFrame([{"Commodity": "Tomato", "Price (₹/kg)": 42.5}])
    csv_bom = export_dataframe_to_csv(df)
    assert csv_bom.startswith(b"\xef\xbb\xbf")
    assert "Tomato" in csv_bom.decode("utf-8-sig")

    csv_no_bom = export_dataframe_to_csv(df, include_bom=False)
    assert not csv_no_bom.startswith(b"\xef\xbb\xbf")

    empty_csv = export_dataframe_to_csv(pd.DataFrame(), empty_notice="Nothing here")
    assert "Nothing here" in empty_csv.decode("utf-8-sig")

    none_csv = export_dataframe_to_csv(None, empty_notice="Missing dataset")
    assert "Missing dataset" in none_csv.decode("utf-8-sig")

    # ZIP archive handles None and empty DataFrames cleanly
    zip_bytes = create_datasets_zip({"empty_tbl": pd.DataFrame(), "none_tbl": None})
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert "empty_tbl.csv" in zf.namelist()
        assert "none_tbl.csv" in zf.namelist()
        assert "contains no records" in zf.read("empty_tbl.csv").decode("utf-8")


def test_build_filtered_report_handles_empty_and_malformed_datasets():
    empty_datasets = {
        "commodities": pd.DataFrame(),
        "markets": pd.DataFrame(),
        "shipments": pd.DataFrame(),
        "sensor_readings": pd.DataFrame(),
        "market_prices": pd.DataFrame(),
    }
    for rep_type in (
        "Shipment Summary",
        "IoT Sensor Analytics",
        "Commodity Price Analysis",
        "Spoilage Risk Summary",
        "Market Arbitrage Opportunities",
    ):
        df, summary, _ = build_filtered_report(rep_type, empty_datasets)
        assert df.empty
        assert isinstance(summary, dict)

    # Malformed numeric strings in shipments should not raise
    malformed = {
        **empty_datasets,
        "shipments": pd.DataFrame([{
            "shipment_id": "SHP-X",
            "container_id": "C-1",
            "commodity_id": "COM-1",
            "source_market_id": "M-1",
            "destination_market_id": "M-2",
            "departure_date": "2026-11-20",
            "expected_arrival_date": "2026-11-22",
            "quantity_kg": "bad-num",
            "distance_km": "120.45",
            "transport_cost": None,
            "shipment_status": "In Transit",
        }]),
    }
    ship_df, ship_sum, _ = build_filtered_report("Shipment Summary", malformed)
    assert len(ship_df) == 1
    assert ship_sum["Records"] == 1
    assert ship_sum["Total Freight (kg)"] == 0.0
    assert ship_sum["Avg Distance (km)"] == 120.4


def test_reports_page_renders():
    page_path = Path(__file__).resolve().parent.parent / "pages" / "reports.py"
    at = AppTest.from_file(str(page_path), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
