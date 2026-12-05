"""
AtmoSync - Alert Notification Engine
Processes sensor events and supply chain anomalies into actionable alerts.
Supports New, Acknowledged, and Resolved state transitions with input validation.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import uuid
import pandas as pd

from database.database import get_alerts, update_alert_status, insert_alert

ALERT_TYPES = [
    "High Temperature",
    "High Humidity",
    "Abnormal Vibration",
    "High Spoilage Risk",
    "Shipment Delay",
    "Potential Arbitrage Opportunity",
]

VALID_SEVERITIES = {"Warning", "Critical"}
VALID_ALERT_STATUSES = {"New", "Acknowledged", "Resolved"}


def sanitize_alerts_dataframe(alerts_df: Optional[pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    """
    Remove invalid/duplicate alert records and normalize missing categorical fields.
    Returns (clean_df, removed_count).
    """
    if alerts_df is None or alerts_df.empty:
        return pd.DataFrame() if alerts_df is None else alerts_df.copy(), 0

    df = alerts_df.copy()
    initial_len = len(df)

    if "alert_id" not in df.columns or "shipment_id" not in df.columns:
        return pd.DataFrame(), initial_len

    df = df[
        df["alert_id"].notna()
        & (df["alert_id"].astype(str).str.strip() != "")
        & df["shipment_id"].notna()
        & (df["shipment_id"].astype(str).str.strip() != "")
    ].copy()

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", ascending=False, na_position="last")
    df = df.drop_duplicates(subset=["alert_id"], keep="first").reset_index(drop=True)

    if not df.empty:
        df["container_id"] = df["container_id"].fillna("N/A").astype(str) if "container_id" in df.columns else "N/A"
        df["severity"] = (
            df["severity"].where(df["severity"].isin(VALID_SEVERITIES), "Warning")
            if "severity" in df.columns
            else "Warning"
        )
        df["status"] = (
            df["status"].where(df["status"].isin(VALID_ALERT_STATUSES), "New")
            if "status" in df.columns
            else "New"
        )
        df["alert_type"] = (
            df["alert_type"].fillna("High Temperature").astype(str)
            if "alert_type" in df.columns
            else "High Temperature"
        )
        df["description"] = (
            df["description"].fillna("Operational alert triggered.").astype(str)
            if "description" in df.columns
            else "Operational alert triggered."
        )

    removed = int(initial_len - len(df))
    return df, removed


def filter_alerts(
    alerts_df: Optional[pd.DataFrame],
    status: str = "All",
    severity: str = "All",
    alert_type: str = "All",
    shipment_id: str = "All",
    search_query: str = "",
) -> pd.DataFrame:
    """Filter alerts by status, severity, alert_type, shipment_id, and text search."""
    if alerts_df is None or alerts_df.empty:
        return pd.DataFrame() if alerts_df is None else alerts_df.copy()

    filtered = alerts_df.copy()
    for col, val in (
        ("status", status),
        ("severity", severity),
        ("alert_type", alert_type),
        ("shipment_id", shipment_id),
    ):
        if val and val != "All" and col in filtered.columns:
            filtered = filtered[filtered[col] == val]

    if search_query and str(search_query).strip():
        q = str(search_query).strip().lower()
        search_cols = [
            c for c in ("alert_id", "shipment_id", "container_id", "alert_type", "description")
            if c in filtered.columns
        ]
        if search_cols:
            mask = pd.Series(False, index=filtered.index)
            for c in search_cols:
                mask = mask | filtered[c].astype(str).str.lower().str.contains(q, na=False, regex=False)
            filtered = filtered[mask]

    return filtered


def enrich_alerts_with_context(
    alerts_df: Optional[pd.DataFrame],
    shipments_df: Optional[pd.DataFrame] = None,
    commodities_df: Optional[pd.DataFrame] = None,
    sensor_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach shipment status, commodity name, and aggregated sensor telemetry context to alerts."""
    if alerts_df is None or alerts_df.empty:
        return pd.DataFrame() if alerts_df is None else alerts_df.copy()

    df = alerts_df.copy()

    comm_names = (
        dict(zip(commodities_df["commodity_id"], commodities_df["commodity_name"]))
        if commodities_df is not None and not commodities_df.empty and "commodity_id" in commodities_df.columns
        else {}
    )
    if shipments_df is not None and not shipments_df.empty and "shipment_id" in shipments_df.columns:
        ship_status_map = dict(zip(shipments_df["shipment_id"], shipments_df.get("shipment_status", "Unknown")))
        ship_comm_map = (
            dict(zip(shipments_df["shipment_id"], shipments_df["commodity_id"].map(comm_names)))
            if "commodity_id" in shipments_df.columns
            else {}
        )
        df["shipment_status"] = df["shipment_id"].map(ship_status_map).fillna("Unknown")
        df["commodity"] = df["shipment_id"].map(ship_comm_map).fillna("Unknown Commodity")
    else:
        df["shipment_status"] = "Unknown"
        df["commodity"] = "Unknown Commodity"

    if sensor_df is not None and not sensor_df.empty and "shipment_id" in sensor_df.columns:
        s_copy = sensor_df.copy()
        for col in ("temperature", "humidity", "vibration"):
            s_copy[col] = pd.to_numeric(s_copy.get(col), errors="coerce")
        sns_agg = s_copy.groupby("shipment_id", as_index=False).agg(
            avg_temp=("temperature", "mean"),
            avg_hum=("humidity", "mean"),
            avg_vibe=("vibration", "mean"),
        )
        df = df.merge(sns_agg, on="shipment_id", how="left")
    else:
        df["avg_temp"] = float("nan")
        df["avg_hum"] = float("nan")
        df["avg_vibe"] = float("nan")

    def _fmt_snap(row) -> str:
        if pd.isna(row["avg_temp"]):
            return "No telemetry"
        hum_val = 0.0 if pd.isna(row["avg_hum"]) else row["avg_hum"]
        vibe_val = 0.0 if pd.isna(row["avg_vibe"]) else row["avg_vibe"]
        return f"{row['avg_temp']:.1f}°C | {hum_val:.0f}% RH | {vibe_val:.2f}g"

    df["telemetry_snapshot"] = df.apply(_fmt_snap, axis=1)
    return df


def fetch_active_alerts(status_filter: str = "All", db_path: Optional[Path] = None) -> pd.DataFrame:
    """Retrieve alerts filtered by status."""
    return get_alerts(status_filter, db_path=db_path)


def get_alert_summary(alerts_df: pd.DataFrame) -> Dict[str, int]:
    """Compute operational alert counts across status and severity tiers."""
    if alerts_df is None or alerts_df.empty:
        return {"total": 0, "new": 0, "acknowledged": 0, "resolved": 0, "critical": 0, "warning": 0}

    status_counts = alerts_df["status"].value_counts().to_dict() if "status" in alerts_df.columns else {}
    sev_counts = alerts_df["severity"].value_counts().to_dict() if "severity" in alerts_df.columns else {}
    return {
        "total": int(len(alerts_df)),
        "new": int(status_counts.get("New", 0)),
        "acknowledged": int(status_counts.get("Acknowledged", 0)),
        "resolved": int(status_counts.get("Resolved", 0)),
        "critical": int(sev_counts.get("Critical", 0)),
        "warning": int(sev_counts.get("Warning", 0)),
    }


def acknowledge_alert(alert_id: str, db_path: Optional[Path] = None) -> None:
    """Mark an alert as Acknowledged."""
    update_alert_status(alert_id, "Acknowledged", db_path=db_path)


def resolve_alert(alert_id: str, db_path: Optional[Path] = None) -> None:
    """Mark an alert as Resolved."""
    update_alert_status(alert_id, "Resolved", db_path=db_path)


def validate_alert_payload(
    shipment_id: str,
    container_id: str,
    alert_type: str,
    severity: str,
    description: str,
) -> None:
    """Validate manual alert inputs before database persistence."""
    if not str(shipment_id or "").strip():
        raise ValueError("shipment_id must be a non-empty string.")
    if not str(container_id or "").strip():
        raise ValueError("container_id must be a non-empty string.")
    if alert_type not in ALERT_TYPES:
        raise ValueError(f"Unsupported alert_type '{alert_type}'. Must be one of {ALERT_TYPES}.")
    if severity not in VALID_SEVERITIES:
        raise ValueError(f"Invalid severity '{severity}'. Must be one of {VALID_SEVERITIES}.")
    if not str(description or "").strip():
        raise ValueError("description must be non-empty.")


def trigger_manual_alert(
    shipment_id: str,
    container_id: str,
    alert_type: str,
    severity: str,
    description: str,
    db_path: Optional[Path] = None,
    allow_duplicate: bool = False,
) -> str:
    """Validate and persist a new operational alert in SQLite, returning its alert_id."""
    validate_alert_payload(shipment_id, container_id, alert_type, severity, description)
    clean_ship = shipment_id.strip()

    if not allow_duplicate:
        existing = fetch_active_alerts("All", db_path=db_path)
        if not existing.empty:
            dup = existing[
                (existing["shipment_id"] == clean_ship)
                & (existing["alert_type"] == alert_type)
                & (existing["status"].isin(["New", "Acknowledged"]))
            ]
            if not dup.empty:
                raise ValueError(
                    f"An active '{alert_type}' alert already exists for shipment '{clean_ship}'."
                )

    alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    alert_dict = {
        "alert_id": alert_id,
        "shipment_id": clean_ship,
        "container_id": container_id.strip(),
        "alert_type": alert_type,
        "severity": severity,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "description": description.strip(),
        "status": "New",
    }
    insert_alert(alert_dict, db_path=db_path)
    return alert_id
