"""
AtmoSync - Commodity Price Forecasting Engine
Forecasts agricultural prices with confidence intervals using
Holt's Linear Trend Exponential Smoothing and statistical time-series projections.
All outputs are explicitly marked as synthetic demonstration forecasts.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd


def forecast_commodity_price(
    price_df: pd.DataFrame,
    commodity_id: str,
    market_id: Optional[str] = None,
    horizon_days: int = 14,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Generates a deterministic time-series price forecast with upper and lower 95% confidence bands.
    Safely handles empty DataFrames, missing/invalid dates, and sparse series.
    """
    horizon_days = max(1, int(horizon_days))
    rng = np.random.default_rng(seed)

    if price_df is not None and not price_df.empty and "commodity_id" in price_df.columns:
        filtered = price_df[price_df["commodity_id"] == commodity_id].copy()
        if market_id and market_id != "All" and "market_id" in filtered.columns:
            filtered = filtered[filtered["market_id"] == market_id]
        if not filtered.empty:
            filtered["modal_price"] = pd.to_numeric(filtered.get("modal_price"), errors="coerce")
            filtered["date"] = pd.to_datetime(filtered.get("date"), errors="coerce")
            filtered = filtered.dropna(subset=["modal_price", "date"])
    else:
        filtered = pd.DataFrame()

    is_sparse_fallback = False
    if filtered.empty or len(filtered) < 5:
        is_sparse_fallback = True
        dates = pd.date_range(end=datetime(2026, 10, 31), periods=30, freq="D")
        base = 45.0
        trend_arr = np.linspace(0, 5, 30)
        noise = rng.normal(0, 1.5, 30)
        hist_df = pd.DataFrame({
            "date": dates,
            "modal_price": np.round(base + trend_arr + noise, 2),
        }).sort_values("date").reset_index(drop=True)
    else:
        hist_df = filtered.groupby("date")["modal_price"].mean().reset_index()
        hist_df = hist_df.sort_values("date").tail(45).reset_index(drop=True)

    # Holt's Linear Trend Exponential Smoothing
    prices = hist_df["modal_price"].astype(float).values
    n = len(prices)

    alpha = 0.35
    beta = 0.12
    level = float(prices[0])
    trend = float((prices[-1] - prices[0]) / max(1, n))

    for p in prices[1:]:
        last_level = level
        level = alpha * float(p) + (1 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1 - beta) * trend

    residuals = np.diff(prices)
    sigma = float(np.std(residuals)) if len(residuals) > 0 else 2.5
    if np.isnan(sigma) or sigma < 0.5:
        sigma = 2.0

    last_date = pd.to_datetime(hist_df["date"].max())
    future_dates = [last_date + timedelta(days=i) for i in range(1, horizon_days + 1)]

    forecast_values = []
    upper_bounds = []
    lower_bounds = []

    for i in range(1, horizon_days + 1):
        fc_raw = level + i * trend
        fc = max(5.0, float(fc_raw + rng.normal(0, 0.2)))
        z = 1.96  # 95% confidence
        interval = z * sigma * np.sqrt(i)

        fc_val = round(fc, 2)
        up_val = round(fc + interval, 2)
        lo_val = round(max(2.0, fc - interval), 2)
        if lo_val > fc_val:
            lo_val = fc_val

        forecast_values.append(fc_val)
        upper_bounds.append(up_val)
        lower_bounds.append(lo_val)

    fc_df = pd.DataFrame({
        "date": future_dates,
        "forecast_price": forecast_values,
        "upper_ci": upper_bounds,
        "lower_ci": lower_bounds,
    })

    summary = {
        "start_date": future_dates[0].strftime("%Y-%m-%d"),
        "end_date": future_dates[-1].strftime("%Y-%m-%d"),
        "horizon_days": horizon_days,
        "current_modal_price": round(float(prices[-1]), 2),
        "projected_modal_price": forecast_values[-1],
        "projected_change_pct": round(((forecast_values[-1] - prices[-1]) / max(1e-4, float(prices[-1]))) * 100, 2),
        "trend_direction": "Upward" if trend > 0.05 else ("Downward" if trend < -0.05 else "Stable"),
        "is_sparse_fallback": is_sparse_fallback,
    }

    return hist_df, fc_df, summary
