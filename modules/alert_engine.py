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
) -> str:
    """Validate and persist a new operational alert in SQLite, returning its alert_id."""
    validate_alert_payload(shipment_id, container_id, alert_type, severity, description)
    alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    alert_dict = {
        "alert_id": alert_id,
        "shipment_id": shipment_id.strip(),
        "container_id": container_id.strip(),
        "alert_type": alert_type,
        "severity": severity,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "description": description.strip(),
        "status": "New",
    }
    insert_alert(alert_dict, db_path=db_path)
    return alert_id
