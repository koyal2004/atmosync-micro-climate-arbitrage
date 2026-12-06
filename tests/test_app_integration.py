"""
End-to-End Streamlit App Integration Tests (Commit 3):
Verifies app.py and all 8 page modules render without exceptions or st.error,
and validates interactive filter state updates.
"""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


PAGE_FILES = [
    "app.py",
    "pages/executive_dashboard.py",
    "pages/shipment_monitoring.py",
    "pages/iot_analytics.py",
    "pages/commodity_analytics.py",
    "pages/weather_analytics.py",
    "pages/spoilage_risk.py",
    "pages/market_arbitrage.py",
    "pages/reports.py",
]


@pytest.mark.parametrize("page_path", PAGE_FILES)
def test_page_renders_without_errors(page_path):
    """Verify every page module executes cleanly in Streamlit AppTest without exceptions."""
    at = AppTest.from_file(str(PROJECT_ROOT / page_path), default_timeout=30)
    at.run()
    assert not at.exception, f"Unhandled exception in {page_path}: {[e.value for e in at.exception]}"
    assert not at.error, f"Unexpected st.error in {page_path}: {[e.value for e in at.error]}"


def test_executive_dashboard_filter_interaction():
    """Verify filtering on Executive Dashboard updates KPIs cleanly without errors."""
    at = AppTest.from_file(str(PROJECT_ROOT / "pages/executive_dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception
    # Select 'At Risk' shipment status if available in selectbox
    for sb in at.sidebar.selectbox:
        if "Status" in sb.label and "At Risk" in sb.options:
            sb.set_value("At Risk").run()
            break
    assert not at.exception
    assert not at.error


def test_reports_page_report_type_switching():
    """Verify switching report types on Reports & Data Management works cleanly."""
    at = AppTest.from_file(str(PROJECT_ROOT / "pages/reports.py"), default_timeout=30)
    at.run()
    assert not at.exception
    for sb in at.selectbox:
        if sb.label == "Select Analytical Report:":
            sb.set_value("Spoilage Risk Summary").run()
            break
    assert not at.exception
    assert not at.error


def test_reports_page_vectorized_search_and_app_sidebar_alerts():
    """Verify vectorized table search in Reports and sidebar alert filtering in app.py."""
    at_rep = AppTest.from_file(str(PROJECT_ROOT / "pages/reports.py"), default_timeout=30)
    at_rep.run()
    for ti in at_rep.text_input:
        if "Search" in ti.label:
            ti.set_value("Tomato").run()
            break
    assert not at_rep.exception
    assert not at_rep.error

    at_app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at_app.run()
    for sb in at_app.sidebar.selectbox:
        if sb.label == "Severity" and "Critical" in sb.options:
            sb.set_value("Critical").run()
            break
    assert not at_app.exception
    assert not at_app.error


def test_navigation_pages_and_ast_syntax():
    """Verify all configured navigation pages exist and all Python modules pass AST syntax checks."""
    import ast

    for rel_path in PAGE_FILES:
        assert (PROJECT_ROOT / rel_path).is_file(), f"Missing page module: {rel_path}"

    py_files = [PROJECT_ROOT / "app.py"]
    for folder in ("config", "database", "modules", "pages", "utils"):
        py_files.extend((PROJECT_ROOT / folder).glob("*.py"))

    assert len(py_files) >= 15
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))


def test_database_to_dashboard_pipeline_consistency():
    """Verify end-to-end SQLite -> Risk/Arbitrage -> Executive Dashboard KPI consistency."""
    from database.database import get_record_counts, load_tables_batch
    from modules.analytics import compute_executive_dashboard_summary
    from modules.arbitrage_engine import evaluate_arbitrage_opportunities
    from modules.risk_engine import calculate_shipment_risk

    counts = get_record_counts()
    tables = load_tables_batch([
        "shipments", "commodities", "markets", "sensor_readings", "market_prices"
    ])
    assert len(tables["shipments"]) == counts["shipments"]
    assert len(tables["commodities"]) == counts["commodities"]

    risk_df = calculate_shipment_risk(tables["shipments"], tables["commodities"], tables["sensor_readings"])
    arb_df = evaluate_arbitrage_opportunities(
        tables["shipments"], tables["commodities"], tables["markets"], tables["market_prices"], risk_df
    )
    summary = compute_executive_dashboard_summary(
        tables["shipments"],
        tables["market_prices"],
        tables["sensor_readings"],
        arb_df,
        risk_df,
        tables["commodities"],
    )
    assert summary["total_ships"] == counts["shipments"]
    assert 0.0 <= summary["avg_spoilage_risk"] <= 100.0


def test_shipment_commodity_iot_interactive_workflows():
    """Verify interactive filter transitions on Shipment, Commodity, and IoT pages."""
    at_ship = AppTest.from_file(str(PROJECT_ROOT / "pages/shipment_monitoring.py"), default_timeout=30)
    at_ship.run()
    for sb in at_ship.selectbox:
        if sb.label == "Status" and "In Transit" in sb.options:
            sb.set_value("In Transit").run()
            break
    assert not at_ship.exception
    assert not at_ship.error

    at_comm = AppTest.from_file(str(PROJECT_ROOT / "pages/commodity_analytics.py"), default_timeout=30)
    at_comm.run()
    for sb in at_comm.sidebar.selectbox:
        if sb.label == "Filter Category" and "Vegetable" in sb.options:
            sb.set_value("Vegetable").run()
            break
    assert not at_comm.exception
    assert not at_comm.error

    at_iot = AppTest.from_file(str(PROJECT_ROOT / "pages/iot_analytics.py"), default_timeout=30)
    at_iot.run()
    for sb in at_iot.selectbox:
        if sb.label == "Sensor Status Filter" and "Normal" in sb.options:
            sb.set_value("Normal").run()
            break
    assert not at_iot.exception
    assert not at_iot.error
