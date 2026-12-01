"""
Unit tests for Plotly & PyDeck chart builders in utils/charts.py (Commit 2).
Verifies populated rendering and graceful empty-DataFrame annotation fallbacks.
"""

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk

from utils.charts import (
    create_donut_chart,
    create_line_chart,
    create_bar_chart,
    create_dual_axis_chart,
    create_scatter_plot,
    create_waterfall_chart,
    create_pydeck_route_map,
    create_state_market_map,
)


def test_charts_handle_empty_dataframes_gracefully():
    empty = pd.DataFrame()
    figs = [
        create_donut_chart(empty, "status", title="Empty Donut"),
        create_line_chart(empty, "x", "y", title="Empty Line"),
        create_bar_chart(empty, "x", "y", title="Empty Bar"),
        create_dual_axis_chart(empty, "x", "y1", "y2", "Y1", "Y2", "Empty Dual"),
        create_scatter_plot(empty, "x", "y", title="Empty Scatter"),
        create_waterfall_chart({}, title="Empty Waterfall"),
        create_state_market_map(empty),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.layout.annotations) >= 1
        assert "No data available" in fig.layout.annotations[0].text


def test_charts_render_with_valid_data():
    df = pd.DataFrame({
        "cat": ["Low", "High", "Low"],
        "x": ["2026-11-01", "2026-11-02", "2026-11-03"],
        "y1": [10.0, 14.0, 12.0],
        "y2": [80.0, 90.0, 85.0],
    })
    assert len(create_donut_chart(df, "cat", title="Donut").data) == 1
    assert len(create_line_chart(df, "x", "y1", title="Line").data) >= 1
    assert len(create_bar_chart(df, "x", "y1", title="Bar").data) >= 1
    assert len(create_dual_axis_chart(df, "x", "y1", "y2", "Temp", "Hum", "Dual").data) == 2
    assert len(create_scatter_plot(df, "y1", "y2", color_col="cat", title="Scatter").data) >= 1
    assert len(create_waterfall_chart({"Gross": 1000, "Cost": -200, "Net": 800}).data) == 1

    mkts = pd.DataFrame([{
        "market_name": "Kolar", "state": "Karnataka",
        "latitude": 13.13, "longitude": 78.13, "estimated_daily_capacity": 5000,
    }])
    assert len(create_state_market_map(mkts).data) >= 1

    deck = create_pydeck_route_map(13.13, 78.13, 13.08, 80.27, "Kolar", "Chennai", 12.97, 77.59, "Bengaluru")
    assert isinstance(deck, pdk.Deck)
    assert len(deck.layers) == 2
