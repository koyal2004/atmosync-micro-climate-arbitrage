"""
AtmoSync - Data Cleaning, Quality Assurance & Preprocessing Suite
Audits referential integrity, schema constraints, range violations,
null values, duplicate keys, categorical validation, temporal/date logic,
and provides robust sanitization and preprocessing across all agricultural datasets.
"""

import io
import logging
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from database.database import TABLE_SCHEMAS

logger = logging.getLogger("atmosync.data_cleaning")


def _safe_numeric_series(series: pd.Series, default: float) -> pd.Series:
    """Coerce values to numeric safely, filling unparseable strings or NaNs with default."""
    return pd.to_numeric(series, errors="coerce").fillna(default)

# Categorical domain standards
COMMODITY_CATEGORIES = {"Fruit", "Vegetable"}
SENSITIVITY_LEVELS = {"Low", "Moderate", "High", "Critical"}
MARKET_TYPES = {"Terminal Mandi", "Regional APMC", "Primary Mandi", "Wholesale Hub"}
SHIPMENT_STATUSES = {"In Transit", "Delivered", "Delayed", "At Risk", "Completed"}
SENSOR_STATUSES = {"Normal", "Warning", "Critical"}
ALERT_SEVERITIES = {"Warning", "Critical"}
ALERT_STATUSES = {"New", "Acknowledged", "Resolved"}


def clean_dataset(
    table_name: str,
    df: pd.DataFrame,
    reference_data: Optional[Dict[str, pd.DataFrame]] = None
) -> pd.DataFrame:
    """
    Preprocess, validate, and clean a single dataset table.
    Enforces non-null primary keys, removes duplicate IDs, corrects range anomalies,
    sanitizes categorical values, verifies temporal date ordering, and applies synthetic provenance labels.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy()

    # 1. Deduplicate by primary key & drop null keys
    pk_map = {
        "commodities": "commodity_id",
        "markets": "market_id",
        "market_prices": "price_id",
        "shipments": "shipment_id",
        "sensor_readings": "sensor_id",
        "arbitrage_opportunities": "opportunity_id",
        "alerts": "alert_id"
    }
    pk = pk_map.get(table_name)
    if pk and pk in cleaned.columns:
        cleaned = cleaned.dropna(subset=[pk])
        cleaned = cleaned.drop_duplicates(subset=[pk], keep="first")

    # 2. Table-specific domain rules, numeric constraints, and date validations
    if table_name == "commodities":
        # Missing value imputation
        if "commodity_name" in cleaned.columns:
            cleaned["commodity_name"] = cleaned["commodity_name"].fillna("Agricultural Produce")
        if "category" in cleaned.columns:
            cleaned["category"] = cleaned["category"].apply(
                lambda c: c if c in COMMODITY_CATEGORIES else "Vegetable"
            )
        if "sensitivity_level" in cleaned.columns:
            cleaned["sensitivity_level"] = cleaned["sensitivity_level"].apply(
                lambda s: s if s in SENSITIVITY_LEVELS else "Moderate"
            )

        if "base_price_per_kg" in cleaned.columns:
            cleaned["base_price_per_kg"] = _safe_numeric_series(cleaned["base_price_per_kg"], 30.0).clip(lower=1.0)
        if "optimal_temperature" in cleaned.columns:
            cleaned["optimal_temperature"] = _safe_numeric_series(cleaned["optimal_temperature"], 10.0).clip(-10.0, 45.0)
        if "minimum_temperature" in cleaned.columns:
            cleaned["minimum_temperature"] = _safe_numeric_series(cleaned["minimum_temperature"], 5.0).clip(-15.0, 40.0)
        if "maximum_temperature" in cleaned.columns:
            cleaned["maximum_temperature"] = _safe_numeric_series(cleaned["maximum_temperature"], 15.0).clip(-5.0, 50.0)

        # Enforce min <= optimal <= max
        if all(c in cleaned.columns for c in ["minimum_temperature", "optimal_temperature", "maximum_temperature"]):
            cleaned["minimum_temperature"] = np.minimum(cleaned["minimum_temperature"], cleaned["optimal_temperature"])
            cleaned["maximum_temperature"] = np.maximum(cleaned["maximum_temperature"], cleaned["optimal_temperature"])

        if "optimal_humidity" in cleaned.columns:
            cleaned["optimal_humidity"] = _safe_numeric_series(cleaned["optimal_humidity"], 85.0).clip(10.0, 99.0)
        if "maximum_humidity" in cleaned.columns:
            cleaned["maximum_humidity"] = _safe_numeric_series(cleaned["maximum_humidity"], 95.0).clip(10.0, 100.0)
        if "optimal_humidity" in cleaned.columns and "maximum_humidity" in cleaned.columns:
            cleaned["maximum_humidity"] = np.maximum(cleaned["maximum_humidity"], cleaned["optimal_humidity"]).clip(10.0, 100.0)

        if "estimated_shelf_life_days" in cleaned.columns:
            cleaned["estimated_shelf_life_days"] = _safe_numeric_series(cleaned["estimated_shelf_life_days"], 14.0).clip(lower=1.0).astype(int)

    elif table_name == "markets":
        if "market_name" in cleaned.columns:
            cleaned["market_name"] = cleaned["market_name"].fillna("APMC Market")
        if "state" in cleaned.columns:
            cleaned["state"] = cleaned["state"].fillna("Maharashtra")
        if "district" in cleaned.columns:
            cleaned["district"] = cleaned["district"].fillna("Central District")
        if "market_type" in cleaned.columns:
            cleaned["market_type"] = cleaned["market_type"].apply(
                lambda m: m if m in MARKET_TYPES else "Regional APMC"
            )
        if "latitude" in cleaned.columns:
            cleaned["latitude"] = _safe_numeric_series(cleaned["latitude"], 19.0760).clip(-90.0, 90.0)
        if "longitude" in cleaned.columns:
            cleaned["longitude"] = _safe_numeric_series(cleaned["longitude"], 72.8777).clip(-180.0, 180.0)
        if "estimated_daily_capacity" in cleaned.columns:
            cleaned["estimated_daily_capacity"] = _safe_numeric_series(cleaned["estimated_daily_capacity"], 5000.0).clip(lower=100.0).astype(int)

    elif table_name == "market_prices":
        if "modal_price" in cleaned.columns:
            cleaned["modal_price"] = _safe_numeric_series(cleaned["modal_price"], 40.0).clip(lower=1.0)
        if "minimum_price" in cleaned.columns:
            cleaned["minimum_price"] = _safe_numeric_series(cleaned["minimum_price"], 35.0).clip(lower=0.5)
        if "maximum_price" in cleaned.columns:
            cleaned["maximum_price"] = _safe_numeric_series(cleaned["maximum_price"], 45.0).clip(lower=1.0)

        # Strict invariant: minimum_price <= modal_price <= maximum_price
        if all(c in cleaned.columns for c in ["minimum_price", "modal_price", "maximum_price"]):
            cleaned["minimum_price"] = np.minimum(cleaned["minimum_price"], cleaned["modal_price"])
            cleaned["maximum_price"] = np.maximum(cleaned["maximum_price"], cleaned["modal_price"])
            mask_equal = cleaned["minimum_price"] >= cleaned["maximum_price"]
            cleaned.loc[mask_equal, "maximum_price"] = cleaned.loc[mask_equal, "minimum_price"] + 1.0

        if "arrival_quantity" in cleaned.columns:
            cleaned["arrival_quantity"] = _safe_numeric_series(cleaned["arrival_quantity"], 1000.0).clip(lower=0.0)
        if "demand_index" in cleaned.columns:
            cleaned["demand_index"] = _safe_numeric_series(cleaned["demand_index"], 100.0).clip(10.0, 300.0)
        if "supply_index" in cleaned.columns:
            cleaned["supply_index"] = _safe_numeric_series(cleaned["supply_index"], 100.0).clip(10.0, 300.0)

        # Date validation: ensure parseable ISO dates
        if "date" in cleaned.columns:
            cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("2026-10-01")

        if reference_data:
            comm_ids = set(reference_data.get("commodities", pd.DataFrame()).get("commodity_id", []))
            mkt_ids = set(reference_data.get("markets", pd.DataFrame()).get("market_id", []))
            if comm_ids and "commodity_id" in cleaned.columns:
                cleaned = cleaned[cleaned["commodity_id"].isin(comm_ids)]
            if mkt_ids and "market_id" in cleaned.columns:
                cleaned = cleaned[cleaned["market_id"].isin(mkt_ids)]

    elif table_name == "shipments":
        if "shipment_status" in cleaned.columns:
            cleaned["shipment_status"] = cleaned["shipment_status"].apply(
                lambda s: s if s in SHIPMENT_STATUSES else "In Transit"
            )
        if "quantity_kg" in cleaned.columns:
            cleaned["quantity_kg"] = _safe_numeric_series(cleaned["quantity_kg"], 1500.0).clip(lower=100.0)
        if "distance_km" in cleaned.columns:
            cleaned["distance_km"] = _safe_numeric_series(cleaned["distance_km"], 250.0).clip(lower=10.0)
        if "transport_cost" in cleaned.columns:
            cleaned["transport_cost"] = _safe_numeric_series(cleaned["transport_cost"], 3000.0).clip(lower=500.0)
        if "initial_quality_percentage" in cleaned.columns:
            cleaned["initial_quality_percentage"] = _safe_numeric_series(cleaned["initial_quality_percentage"], 95.0).clip(50.0, 100.0)
        if "estimated_remaining_shelf_life" in cleaned.columns:
            cleaned["estimated_remaining_shelf_life"] = _safe_numeric_series(cleaned["estimated_remaining_shelf_life"], 10.0).clip(lower=0.1)

        # Date parsing and temporal consistency: departure_date <= expected_arrival_date
        if "departure_date" in cleaned.columns and "expected_arrival_date" in cleaned.columns:
            dep_dt = pd.to_datetime(cleaned["departure_date"], errors="coerce")
            arr_dt = pd.to_datetime(cleaned["expected_arrival_date"], errors="coerce")

            cleaned["departure_date"] = dep_dt.dt.strftime("%Y-%m-%d").fillna("2026-10-01")
            arr_fixed = np.maximum(dep_dt + pd.Timedelta(days=1), arr_dt)
            cleaned["expected_arrival_date"] = arr_fixed.dt.strftime("%Y-%m-%d").fillna("2026-10-05")

        if reference_data:
            comm_ids = set(reference_data.get("commodities", pd.DataFrame()).get("commodity_id", []))
            mkt_ids = set(reference_data.get("markets", pd.DataFrame()).get("market_id", []))
            if comm_ids and "commodity_id" in cleaned.columns:
                cleaned = cleaned[cleaned["commodity_id"].isin(comm_ids)]
            if mkt_ids and "source_market_id" in cleaned.columns and "destination_market_id" in cleaned.columns:
                cleaned = cleaned[
                    cleaned["source_market_id"].isin(mkt_ids) &
                    cleaned["destination_market_id"].isin(mkt_ids)
                ]

    elif table_name == "sensor_readings":
        if "sensor_status" in cleaned.columns:
            cleaned["sensor_status"] = cleaned["sensor_status"].apply(
                lambda s: s if s in SENSOR_STATUSES else "Normal"
            )
        if "temperature" in cleaned.columns:
            cleaned["temperature"] = _safe_numeric_series(cleaned["temperature"], 12.0).clip(-30.0, 70.0)
        if "humidity" in cleaned.columns:
            cleaned["humidity"] = _safe_numeric_series(cleaned["humidity"], 85.0).clip(0.0, 100.0)
        if "vibration" in cleaned.columns:
            cleaned["vibration"] = _safe_numeric_series(cleaned["vibration"], 0.8).clip(0.0, 10.0)

        # Timestamp format verification
        if "timestamp" in cleaned.columns:
            ts_dt = pd.to_datetime(cleaned["timestamp"], errors="coerce")
            cleaned["timestamp"] = ts_dt.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("2026-10-01 00:00:00")

        if reference_data:
            ship_ids = set(reference_data.get("shipments", pd.DataFrame()).get("shipment_id", []))
            if ship_ids and "shipment_id" in cleaned.columns:
                cleaned = cleaned[cleaned["shipment_id"].isin(ship_ids)]

    elif table_name == "arbitrage_opportunities":
        if "quantity_kg" in cleaned.columns:
            cleaned["quantity_kg"] = _safe_numeric_series(cleaned["quantity_kg"], 1500.0).clip(lower=1.0)
        if "transportation_cost" in cleaned.columns:
            cleaned["transportation_cost"] = _safe_numeric_series(cleaned["transportation_cost"], 2000.0).clip(lower=0.0)
        if "handling_cost" in cleaned.columns:
            cleaned["handling_cost"] = _safe_numeric_series(cleaned["handling_cost"], 600.0).clip(lower=0.0)
        if "estimated_quality_loss" in cleaned.columns:
            cleaned["estimated_quality_loss"] = _safe_numeric_series(cleaned["estimated_quality_loss"], 0.05).clip(0.0, 1.0)

        # Recompute financial invariants
        if all(c in cleaned.columns for c in ["destination_market_price", "source_market_price", "quantity_kg"]):
            cleaned["gross_price_advantage"] = (
                (cleaned["destination_market_price"] - cleaned["source_market_price"]) * cleaned["quantity_kg"]
            ).round(2)

        if all(c in cleaned.columns for c in [
            "gross_price_advantage", "transportation_cost", "handling_cost",
            "destination_market_price", "quantity_kg", "estimated_quality_loss"
        ]):
            q_loss_val = (cleaned["destination_market_price"] * cleaned["quantity_kg"] * cleaned["estimated_quality_loss"])
            cleaned["estimated_net_benefit"] = (
                cleaned["gross_price_advantage"] - cleaned["transportation_cost"] - cleaned["handling_cost"] - q_loss_val
            ).round(2)

        if "recommendation_status" in cleaned.columns:
            if "estimated_net_benefit" in cleaned.columns:
                cleaned["recommendation_status"] = np.where(
                    cleaned["estimated_net_benefit"] > 0, "Recommended", "Not Recommended"
                )

        if reference_data:
            ship_ids = set(reference_data.get("shipments", pd.DataFrame()).get("shipment_id", []))
            if ship_ids and "shipment_id" in cleaned.columns:
                cleaned = cleaned[cleaned["shipment_id"].isin(ship_ids)]

    elif table_name == "alerts":
        if "severity" in cleaned.columns:
            cleaned["severity"] = cleaned["severity"].apply(
                lambda s: s if s in ALERT_SEVERITIES else "Warning"
            )
        if "status" in cleaned.columns:
            cleaned["status"] = cleaned["status"].apply(
                lambda s: s if s in ALERT_STATUSES else "New"
            )
        if "description" in cleaned.columns:
            cleaned["description"] = cleaned["description"].fillna("System notification alert")

        # Timestamp verification
        if "timestamp" in cleaned.columns:
            ts_dt = pd.to_datetime(cleaned["timestamp"], errors="coerce")
            cleaned["timestamp"] = ts_dt.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("2026-10-01 00:00:00")

        if reference_data:
            ship_ids = set(reference_data.get("shipments", pd.DataFrame()).get("shipment_id", []))
            if ship_ids and "shipment_id" in cleaned.columns:
                cleaned = cleaned[cleaned["shipment_id"].isin(ship_ids)]

    # Provenance metadata
    cleaned["is_synthetic"] = 1

    return cleaned.reset_index(drop=True)


def clean_and_preprocess_all(datasets: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Clean and preprocess all generated datasets in dependency order to ensure
    100% referential integrity, schema constraints, and valid domain boundaries.
    Returns cleaned datasets and validation audit report.
    """
    cleaned_datasets = {}

    # 1. Clean independent tables
    cleaned_datasets["commodities"] = clean_dataset("commodities", datasets.get("commodities", pd.DataFrame()))
    cleaned_datasets["markets"] = clean_dataset("markets", datasets.get("markets", pd.DataFrame()))

    # 2. Clean dependent tables
    cleaned_datasets["market_prices"] = clean_dataset(
        "market_prices", datasets.get("market_prices", pd.DataFrame()), reference_data=cleaned_datasets
    )
    cleaned_datasets["shipments"] = clean_dataset(
        "shipments", datasets.get("shipments", pd.DataFrame()), reference_data=cleaned_datasets
    )
    cleaned_datasets["sensor_readings"] = clean_dataset(
        "sensor_readings", datasets.get("sensor_readings", pd.DataFrame()), reference_data=cleaned_datasets
    )
    cleaned_datasets["arbitrage_opportunities"] = clean_dataset(
        "arbitrage_opportunities", datasets.get("arbitrage_opportunities", pd.DataFrame()), reference_data=cleaned_datasets
    )
    cleaned_datasets["alerts"] = clean_dataset(
        "alerts", datasets.get("alerts", pd.DataFrame()), reference_data=cleaned_datasets
    )

    # 3. Run comprehensive audit on cleaned data
    audit_report = run_comprehensive_validation(cleaned_datasets)

    return cleaned_datasets, audit_report


def validate_and_sanitize_dataframe(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Convenience helper to validate and sanitize an individual DataFrame."""
    return clean_dataset(table_name, df)


def validate_cross_table_relationships(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """
    Explicitly checks relationships across shipments, sensors, markets, and commodity records.
    Returns status and violation counts for each relationship.
    """
    comm_df = datasets.get("commodities", pd.DataFrame())
    mkt_df = datasets.get("markets", pd.DataFrame())
    ship_df = datasets.get("shipments", pd.DataFrame())
    sensor_df = datasets.get("sensor_readings", pd.DataFrame())
    price_df = datasets.get("market_prices", pd.DataFrame())
    arb_df = datasets.get("arbitrage_opportunities", pd.DataFrame())
    alerts_df = datasets.get("alerts", pd.DataFrame())

    valid_comms = set(comm_df["commodity_id"]) if not comm_df.empty else set()
    valid_mkts = set(mkt_df["market_id"]) if not mkt_df.empty else set()
    valid_ships = set(ship_df["shipment_id"]) if not ship_df.empty else set()

    report = {
        "shipment_commodity": 0,
        "shipment_source_market": 0,
        "shipment_destination_market": 0,
        "sensor_shipment": 0,
        "sensor_container_alignment": 0,
        "price_commodity": 0,
        "price_market": 0,
        "arbitrage_shipment": 0,
        "alert_shipment": 0,
        "all_valid": True,
        "total_violations": 0
    }

    if not ship_df.empty:
        if valid_comms:
            report["shipment_commodity"] = int((~ship_df["commodity_id"].isin(valid_comms)).sum())
        if valid_mkts:
            report["shipment_source_market"] = int((~ship_df["source_market_id"].isin(valid_mkts)).sum())
            report["shipment_destination_market"] = int((~ship_df["destination_market_id"].isin(valid_mkts)).sum())

    if not sensor_df.empty and valid_ships:
        report["sensor_shipment"] = int((~sensor_df["shipment_id"].isin(valid_ships)).sum())
        # Check container alignment if both have container_id
        if not ship_df.empty and "container_id" in sensor_df.columns and "container_id" in ship_df.columns:
            ship_cont_map = dict(zip(ship_df["shipment_id"], ship_df["container_id"]))
            expected_cont = sensor_df["shipment_id"].map(ship_cont_map)
            mismatch = (sensor_df["container_id"] != expected_cont) & expected_cont.notna()
            report["sensor_container_alignment"] = int(mismatch.sum())

    if not price_df.empty:
        if valid_comms:
            report["price_commodity"] = int((~price_df["commodity_id"].isin(valid_comms)).sum())
        if valid_mkts:
            report["price_market"] = int((~price_df["market_id"].isin(valid_mkts)).sum())

    if not arb_df.empty and valid_ships:
        report["arbitrage_shipment"] = int((~arb_df["shipment_id"].isin(valid_ships)).sum())

    if not alerts_df.empty and valid_ships:
        report["alert_shipment"] = int((~alerts_df["shipment_id"].isin(valid_ships)).sum())

    report["total_violations"] = sum(v for k, v in report.items() if k not in ["all_valid", "total_violations"])
    report["all_valid"] = (report["total_violations"] == 0)
    return report


def identify_orphan_records(datasets: Dict[str, pd.DataFrame], limit: int = 50) -> pd.DataFrame:
    """
    Identify specific orphan or mismatched relational records across shipments,
    market_prices, sensor_readings, arbitrage_opportunities, and alerts.
    """
    comm_df = datasets.get("commodities", pd.DataFrame())
    mkt_df = datasets.get("markets", pd.DataFrame())
    ship_df = datasets.get("shipments", pd.DataFrame())
    sensor_df = datasets.get("sensor_readings", pd.DataFrame())
    price_df = datasets.get("market_prices", pd.DataFrame())
    arb_df = datasets.get("arbitrage_opportunities", pd.DataFrame())
    alerts_df = datasets.get("alerts", pd.DataFrame())

    valid_comms = set(comm_df["commodity_id"]) if not comm_df.empty and "commodity_id" in comm_df.columns else set()
    valid_mkts = set(mkt_df["market_id"]) if not mkt_df.empty and "market_id" in mkt_df.columns else set()
    valid_ships = set(ship_df["shipment_id"]) if not ship_df.empty and "shipment_id" in ship_df.columns else set()

    orphans: List[Dict[str, str]] = []

    def _collect(df: pd.DataFrame, tbl: str, pk_col: str, fk_col: str, valid_set: set, rel_label: str):
        if df.empty or pk_col not in df.columns or fk_col not in df.columns or not valid_set:
            return
        bad = df[~df[fk_col].isin(valid_set)]
        for _, row in bad.head(limit).iterrows():
            orphans.append({
                "table": tbl,
                "record_id": str(row.get(pk_col, "UNKNOWN")),
                "relationship": rel_label,
                "missing_reference": str(row.get(fk_col, "NULL")),
            })

    _collect(ship_df, "shipments", "shipment_id", "commodity_id", valid_comms, "shipments.commodity_id -> commodities")
    _collect(ship_df, "shipments", "shipment_id", "source_market_id", valid_mkts, "shipments.source_market_id -> markets")
    _collect(ship_df, "shipments", "shipment_id", "destination_market_id", valid_mkts, "shipments.destination_market_id -> markets")
    _collect(sensor_df, "sensor_readings", "sensor_id", "shipment_id", valid_ships, "sensor_readings.shipment_id -> shipments")
    _collect(price_df, "market_prices", "price_id", "commodity_id", valid_comms, "market_prices.commodity_id -> commodities")
    _collect(price_df, "market_prices", "price_id", "market_id", valid_mkts, "market_prices.market_id -> markets")
    _collect(arb_df, "arbitrage_opportunities", "opportunity_id", "shipment_id", valid_ships, "arbitrage.shipment_id -> shipments")
    _collect(alerts_df, "alerts", "alert_id", "shipment_id", valid_ships, "alerts.shipment_id -> shipments")

    if not orphans:
        return pd.DataFrame(columns=["table", "record_id", "relationship", "missing_reference"])
    return pd.DataFrame(orphans[:limit])


def run_comprehensive_validation(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """
    Validates all tables across foreign keys, null checks, duplicates,
    numeric validity, temporal ordering, and domain ranges.
    Returns a structured audit report dictionary.
    """
    comm_df = datasets.get("commodities", pd.DataFrame())
    mkt_df = datasets.get("markets", pd.DataFrame())
    price_df = datasets.get("market_prices", pd.DataFrame())
    ship_df = datasets.get("shipments", pd.DataFrame())
    sensor_df = datasets.get("sensor_readings", pd.DataFrame())
    arb_df = datasets.get("arbitrage_opportunities", pd.DataFrame())
    alerts_df = datasets.get("alerts", pd.DataFrame())

    results = {
        "is_valid": True,
        "table_summaries": {},
        "foreign_key_violations": 0,
        "null_value_counts": 0,
        "duplicate_counts": 0,
        "range_violations": 0,
        "date_violations": 0,
        "categorical_violations": 0,
        "details": []
    }

    # Helper: Check duplicates, nulls, and synthetic provenance
    total_synthetic = 0
    for name, df in datasets.items():
        if df is None or df.empty:
            continue
        null_count = int(df.isnull().sum().sum())
        pk_col = df.columns[0]
        dup_count = int(df.duplicated(subset=[pk_col]).sum())
        synth_count = (
            int((pd.to_numeric(df["is_synthetic"], errors="coerce").fillna(0) == 1).sum())
            if "is_synthetic" in df.columns
            else len(df)
        )
        total_synthetic += synth_count

        results["null_value_counts"] += null_count
        results["duplicate_counts"] += dup_count

        results["table_summaries"][name] = {
            "record_count": len(df),
            "columns": list(df.columns),
            "null_cells": null_count,
            "duplicate_pks": dup_count,
            "synthetic_records": synth_count,
        }

    # Categorical Checks
    if not comm_df.empty and "sensitivity_level" in comm_df.columns:
        inv_sens = (~comm_df["sensitivity_level"].isin(SENSITIVITY_LEVELS)).sum()
        if inv_sens > 0:
            results["categorical_violations"] += int(inv_sens)
            results["details"].append(f"Commodities have {inv_sens} invalid sensitivity levels.")

    if not ship_df.empty and "shipment_status" in ship_df.columns:
        inv_stat = (~ship_df["shipment_status"].isin(SHIPMENT_STATUSES)).sum()
        if inv_stat > 0:
            results["categorical_violations"] += int(inv_stat)
            results["details"].append(f"Shipments have {inv_stat} invalid shipment statuses.")

    if not sensor_df.empty and "sensor_status" in sensor_df.columns:
        inv_sns_stat = (~sensor_df["sensor_status"].isin(SENSOR_STATUSES)).sum()
        if inv_sns_stat > 0:
            results["categorical_violations"] += int(inv_sns_stat)
            results["details"].append(f"Sensors have {inv_sns_stat} invalid sensor statuses.")

    # Cross-table relationship audit
    rel_report = validate_cross_table_relationships(datasets)
    results["foreign_key_violations"] += rel_report["total_violations"]

    # Price consistency: min <= modal <= max
    if not price_df.empty and all(c in price_df.columns for c in ["minimum_price", "modal_price", "maximum_price"]):
        price_inv = (price_df["minimum_price"] > price_df["modal_price"]) | (price_df["modal_price"] > price_df["maximum_price"])
        inv_count = int(price_inv.sum())
        if inv_count > 0:
            results["range_violations"] += inv_count
            results["details"].append(f"{inv_count} price records violate min <= modal <= max constraint.")

        # Date validation
        invalid_dates = pd.to_datetime(price_df["date"], errors="coerce").isnull().sum()
        if invalid_dates > 0:
            results["date_violations"] += int(invalid_dates)
            results["details"].append(f"Market prices have {invalid_dates} unparseable date records.")

    # Shipment range & dates
    if not ship_df.empty:
        if "quantity_kg" in ship_df.columns:
            inv_qty = (ship_df["quantity_kg"] <= 0).sum()
            if inv_qty > 0:
                results["range_violations"] += int(inv_qty)
                results["details"].append(f"{inv_qty} shipments have non-positive quantities.")

        # Temporal ordering check: departure_date <= expected_arrival_date
        if "departure_date" in ship_df.columns and "expected_arrival_date" in ship_df.columns:
            dep = pd.to_datetime(ship_df["departure_date"], errors="coerce")
            arr = pd.to_datetime(ship_df["expected_arrival_date"], errors="coerce")
            date_inversions = int((dep > arr).sum())
            invalid_dep_arr = int(dep.isnull().sum() + arr.isnull().sum())
            if date_inversions > 0 or invalid_dep_arr > 0:
                results["date_violations"] += int(date_inversions + invalid_dep_arr)
                results["details"].append(f"Shipments have {date_inversions} date inversion(s) and {invalid_dep_arr} invalid date string(s).")

    # Sensor temperature & humidity ranges
    if not sensor_df.empty:
        if "temperature" in sensor_df.columns and "humidity" in sensor_df.columns:
            extreme_temp = ((sensor_df["temperature"] < -30) | (sensor_df["temperature"] > 70)).sum()
            extreme_hum = ((sensor_df["humidity"] < 0) | (sensor_df["humidity"] > 100)).sum()
            if extreme_temp > 0 or extreme_hum > 0:
                results["range_violations"] += int(extreme_temp + extreme_hum)
                results["details"].append(f"Sensors have extreme readings: {extreme_temp} temp / {extreme_hum} humidity.")

        if "timestamp" in sensor_df.columns:
            invalid_ts = pd.to_datetime(sensor_df["timestamp"], errors="coerce").isnull().sum()
            if invalid_ts > 0:
                results["date_violations"] += int(invalid_ts)
                results["details"].append(f"Sensors have {invalid_ts} unparseable timestamps.")

    total_issues = (
        results["foreign_key_violations"] +
        results["null_value_counts"] +
        results["duplicate_counts"] +
        results["range_violations"] +
        results["date_violations"] +
        results["categorical_violations"]
    )
    results["is_valid"] = (total_issues == 0)
    results["total_records"] = sum(s["record_count"] for s in results["table_summaries"].values())
    results["synthetic_records"] = total_synthetic
    results["synthetic_pct"] = (
        round((total_synthetic / max(1, results["total_records"])) * 100.0, 1)
        if results["total_records"] > 0
        else 100.0
    )
    results["completeness_pct"] = (
        100.0 if total_issues == 0
        else round(max(0.0, 100.0 - (total_issues / max(1, results["total_records"])) * 100), 2)
    )

    return results


def get_data_quality_dataframe(report: Dict[str, Any]) -> pd.DataFrame:
    """Format validation summary as a displayable DataFrame with synthetic provenance."""
    rows = []
    for table_name, summary in report.get("table_summaries", {}).items():
        rec_cnt = max(1, summary["record_count"])
        synth_cnt = summary.get("synthetic_records", summary["record_count"])
        synth_pct = round((synth_cnt / rec_cnt) * 100.0, 1)
        rows.append({
            "Dataset Table": table_name.replace("_", " ").title(),
            "Total Records": f"{summary['record_count']:,}",
            "Attributes (Cols)": len(summary["columns"]),
            "Missing Values": summary["null_cells"],
            "Duplicate PKs": summary["duplicate_pks"],
            "Synthetic Provenance": f"Synthetic ({synth_pct:.0f}%)",
            "Integrity Status": "PASS" if (summary["null_cells"] == 0 and summary["duplicate_pks"] == 0) else "FAIL"
        })
    return pd.DataFrame(rows)


def validate_uploaded_csv(
    file_source: Union[bytes, io.BytesIO, Any],
    target_table: str,
    reference_data: Optional[Dict[str, pd.DataFrame]] = None
) -> Dict[str, Any]:
    """
    Validates an uploaded CSV file before processing or importing into SQLite.
    Handles empty files, malformed CSV syntax, missing columns, invalid values,
    duplicate primary keys, and foreign-key inconsistencies.
    """
    result: Dict[str, Any] = {
        "is_valid": False,
        "df": pd.DataFrame(),
        "errors": [],
        "warnings": [],
        "summary": {
            "raw_rows": 0,
            "clean_rows": 0,
            "dropped_rows": 0,
            "missing_columns": [],
            "extra_columns": [],
            "existing_key_conflicts": 0,
            "new_records": 0,
        }
    }

    if target_table not in TABLE_SCHEMAS:
        result["errors"].append(f"Unsupported target table '{target_table}'.")
        return result

    file_name = getattr(file_source, "name", None)
    if file_name and not str(file_name).lower().endswith(".csv"):
        result["errors"].append(
            f"Unsupported file format '{file_name}'. Please upload a .csv file."
        )
        return result

    schema = TABLE_SCHEMAS[target_table]
    required_cols = schema["required_cols"]
    pk_col = schema["pk"]

    # 1. Read raw bytes safely
    try:
        if isinstance(file_source, bytes):
            raw_bytes = file_source
        elif hasattr(file_source, "getvalue"):
            raw_bytes = file_source.getvalue()
        elif hasattr(file_source, "read"):
            raw_bytes = file_source.read()
            if hasattr(file_source, "seek"):
                file_source.seek(0)
        else:
            result["errors"].append("Unsupported file input object.")
            return result

        if not raw_bytes or len(raw_bytes.strip()) == 0:
            result["errors"].append("Uploaded CSV file is empty (0 bytes).")
            return result
    except Exception as e:
        result["errors"].append(f"Failed to read uploaded file: {e}")
        return result

    # 2. Parse CSV safely
    try:
        raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8")
    except UnicodeDecodeError:
        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
            result["warnings"].append("File decoded using latin-1 fallback encoding.")
        except Exception as e:
            result["errors"].append(f"Invalid file encoding or unreadable CSV format: {e}")
            return result
    except pd.errors.EmptyDataError:
        result["errors"].append("Uploaded CSV contains no columns or data.")
        return result
    except pd.errors.ParserError as e:
        result["errors"].append(f"Malformed CSV syntax: {e}")
        return result
    except Exception as e:
        result["errors"].append(f"Unexpected error parsing CSV: {e}")
        return result

    if raw_df.empty:
        result["errors"].append("Uploaded CSV contains column headers but zero data rows.")
        return result

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    # Normalize case/space variations (e.g. "Commodity ID" -> "commodity_id")
    allowed_schema_cols = set(required_cols) | {"is_synthetic"}
    normalized_map = {}
    for col in raw_df.columns:
        cand = col.lower().replace(" ", "_").replace("-", "_")
        if col not in allowed_schema_cols and cand in allowed_schema_cols:
            normalized_map[col] = cand
    if normalized_map:
        raw_df = raw_df.rename(columns=normalized_map)
        result["warnings"].append(
            f"Normalized column header(s): {', '.join(f'{k} -> {v}' for k, v in normalized_map.items())}."
        )

    result["summary"]["raw_rows"] = len(raw_df)

    # 3. Check required & extra columns
    missing_cols = [c for c in required_cols if c not in raw_df.columns]
    if missing_cols:
        result["summary"]["missing_columns"] = missing_cols
        result["errors"].append(
            f"Missing required column(s) for '{target_table}': {', '.join(missing_cols)}"
        )
        return result

    extra_cols = [c for c in raw_df.columns if c not in allowed_schema_cols]
    if extra_cols:
        result["summary"]["extra_columns"] = extra_cols
        result["warnings"].append(
            f"Ignored {len(extra_cols)} unrecognized column(s): {', '.join(extra_cols)}"
        )

    # 4. Check null or duplicate primary keys before cleaning
    null_pks = int(raw_df[pk_col].isnull().sum())
    dup_pks = int(raw_df.dropna(subset=[pk_col]).duplicated(subset=[pk_col]).sum())
    null_cells = int(raw_df[required_cols].isnull().sum().sum())

    if null_pks > 0:
        result["warnings"].append(f"Removed {null_pks} row(s) with missing primary key '{pk_col}'.")
    if dup_pks > 0:
        result["warnings"].append(f"Removed {dup_pks} duplicate record(s) sharing '{pk_col}'.")
    if null_cells > null_pks:
        result["warnings"].append(f"Imputed {null_cells - null_pks} missing attribute cell(s) with domain defaults.")

    # 5. Run sanitization & cleaning
    cleaned_df = clean_dataset(target_table, raw_df, reference_data=reference_data)
    result["summary"]["clean_rows"] = len(cleaned_df)
    result["summary"]["dropped_rows"] = len(raw_df) - len(cleaned_df)

    if cleaned_df.empty:
        result["errors"].append(
            "No valid records remained after primary-key, date, and foreign-key validation."
        )
        return result

    if result["summary"]["dropped_rows"] > (null_pks + dup_pks):
        fk_dropped = result["summary"]["dropped_rows"] - (null_pks + dup_pks)
        result["warnings"].append(
            f"Filtered out {fk_dropped} record(s) due to unmatched foreign key references."
        )

    if reference_data and target_table in reference_data and not reference_data[target_table].empty:
        existing_df = reference_data[target_table]
        if pk_col in existing_df.columns:
            existing_pks = set(existing_df[pk_col].astype(str))
            conflicts = int(cleaned_df[pk_col].astype(str).isin(existing_pks).sum())
            result["summary"]["existing_key_conflicts"] = conflicts
            result["summary"]["new_records"] = int(len(cleaned_df) - conflicts)
        else:
            result["summary"]["new_records"] = int(len(cleaned_df))
    else:
        result["summary"]["new_records"] = int(len(cleaned_df))

    result["is_valid"] = True
    result["df"] = cleaned_df
    return result


def build_csv_template(target_table: str) -> bytes:
    """Return a UTF-8 CSV header template for a supported AtmoSync table."""
    if target_table not in TABLE_SCHEMAS:
        raise ValueError(f"Unsupported table '{target_table}'.")
    cols = TABLE_SCHEMAS[target_table]["required_cols"]
    return pd.DataFrame(columns=cols).to_csv(index=False).encode("utf-8")

