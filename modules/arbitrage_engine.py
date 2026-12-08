"""
AtmoSync - Market Arbitrage & Dynamic Rerouting Engine
Calculates spatial price differentials, transport and handling costs,
quality degradation impact, and net financial arbitrage benefit.

ACADEMIC DISCLAIMER:
All arbitrage opportunities are modeled from synthetic agricultural datasets
for demonstration and decision-support simulation. They do not represent
actual market trading positions or commercial recommendations.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from utils.helpers import haversine_distance


def evaluate_arbitrage_opportunities(
    shipments_df: pd.DataFrame,
    commodities_df: pd.DataFrame,
    markets_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    risk_df: Optional[pd.DataFrame] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Evaluates market arbitrage opportunities across agricultural shipments.

    Transparent Formula Specification:
    1. Gross Price Advantage (₹/kg) = Destination Price - Source/Current Price
    2. Gross Advantage (₹) = Gross Price Advantage * Quantity (kg)
    3. Estimated Quality Loss Cost (₹) = Destination Price * Quantity * Estimated Quality Loss %
    4. Rerouting Logistics Cost (₹) = Detour Distance (km) * ₹22.50/km + Fixed Dispatch ₹850
    5. Terminal Handling Cost (₹) = Quantity (kg) * ₹0.40/kg
    6. Estimated Net Benefit (₹) = Gross Advantage - Transportation Cost - Handling Cost - Quality Loss Cost
       (Costs are non-overlapping and deducted strictly once)
    7. Profitable Opportunity: Estimated Net Benefit > 0
    """
    if (
        shipments_df is None or shipments_df.empty
        or markets_df is None or markets_df.empty
        or prices_df is None or prices_df.empty
    ):
        return pd.DataFrame()

    def _num(val: Any, default: float) -> float:
        try:
            f = float(val)
            return default if pd.isna(f) else f
        except (TypeError, ValueError):
            return default

    # Create market coordinate lookup with NaN-safe defaults
    mkt_lookup = {}
    for _, row in markets_df.iterrows():
        m_id = row.get("market_id")
        if pd.isna(m_id) or not str(m_id).strip():
            continue
        mkt_lookup[str(m_id)] = {
            "name": str(row.get("market_name", "Market") or "Market"),
            "lat": _num(row.get("latitude"), 13.0),
            "lon": _num(row.get("longitude"), 80.0),
            "state": str(row.get("state", "Unknown") or "Unknown"),
        }
    if not mkt_lookup:
        return pd.DataFrame()

    # Sanitize prices and compute average modal price per (commodity_id, market_id)
    valid_prices = prices_df.copy()
    valid_prices["modal_price"] = pd.to_numeric(valid_prices.get("modal_price"), errors="coerce")
    valid_prices = valid_prices[valid_prices["modal_price"].notna() & (valid_prices["modal_price"] > 0)]
    if valid_prices.empty:
        price_lookup: Dict[tuple, float] = {}
    else:
        price_lookup = valid_prices.groupby(["commodity_id", "market_id"])["modal_price"].mean().to_dict()

    # Pre-index commodity metadata safely
    if commodities_df is not None and not commodities_df.empty and "commodity_id" in commodities_df.columns:
        comm_lookup = commodities_df.drop_duplicates(subset=["commodity_id"]).set_index("commodity_id").to_dict(orient="index")
    else:
        comm_lookup = {}

    # Risk lookup for quality loss
    risk_lookup: Dict[str, float] = {}
    if risk_df is not None and not risk_df.empty and "shipment_id" in risk_df.columns:
        risk_lookup = risk_df.drop_duplicates(subset=["shipment_id"]).set_index("shipment_id")["estimated_quality_loss_pct"].to_dict()

    records = []
    market_ids = sorted(mkt_lookup.keys())
    rng = np.random.default_rng(seed)

    opp_id_counter = 1

    # Focus primarily on In Transit, At Risk, and Delayed shipments
    if "shipment_status" in shipments_df.columns:
        active_ships = shipments_df[shipments_df["shipment_status"].isin(["In Transit", "At Risk", "Delayed"])]
    else:
        active_ships = pd.DataFrame()
    if active_ships.empty:
        active_ships = shipments_df.head(60)

    for _, ship in active_ships.iterrows():
        s_id = ship.get("shipment_id", "UNKNOWN")
        c_id = ship.get("commodity_id", "")
        src_id = str(ship.get("source_market_id", ""))
        curr_dst_id = str(ship.get("destination_market_id", ""))
        qty = _num(ship.get("quantity_kg"), 0.0)
        if qty <= 0:
            continue

        c_meta = comm_lookup.get(c_id, {"commodity_name": "Commodity", "base_price_per_kg": 30.0})
        base_price = max(1.0, _num(c_meta.get("base_price_per_kg"), 30.0))

        # Baseline prices
        src_p = round(_num(price_lookup.get((c_id, src_id)), base_price * 0.95), 2)
        curr_dst_p = round(_num(price_lookup.get((c_id, curr_dst_id)), base_price * 1.05), 2)

        curr_dst_info = mkt_lookup.get(curr_dst_id, {"lat": 13.0, "lon": 80.0, "name": "Current Mandi", "state": "Tamil Nadu"})
        src_info = mkt_lookup.get(src_id, {"lat": 13.0, "lon": 80.0, "name": "Origin Mandi", "state": "Tamil Nadu"})

        # Quality loss from risk engine or status
        ship_status = str(ship.get("shipment_status", "Unknown") or "Unknown")
        q_loss_pct = _num(risk_lookup.get(s_id), 8.0 if ship_status == "At Risk" else 2.5)
        q_loss = round(min(0.60, max(0.0, q_loss_pct / 100.0)), 3)

        # Deterministic candidate destination market selection
        if len(market_ids) <= 12:
            candidate_mkts = market_ids
        else:
            candidate_mkts = rng.choice(market_ids, size=12, replace=False).tolist()

        for alt_id in candidate_mkts:
            if alt_id in (src_id, curr_dst_id):
                continue

            alt_info = mkt_lookup.get(alt_id)
            if not alt_info:
                continue

            observed_alt_p = price_lookup.get((c_id, alt_id))
            if observed_alt_p is not None and pd.notna(observed_alt_p) and float(observed_alt_p) > 0:
                alt_p = round(float(observed_alt_p), 2)
                price_source = "Observed Mandi Price"
            else:
                alt_p = round(base_price * 1.05, 2)
                price_source = "Base Price Fallback"

            # Additional detour/rerouting distance from current destination to alternative
            reroute_dist = haversine_distance(curr_dst_info["lat"], curr_dst_info["lon"], alt_info["lat"], alt_info["lon"])
            addl_transport_cost = round(reroute_dist * 22.5 + 850.0, 2)
            addl_handling_cost = round(qty * 0.40, 2)

            # Transparent Calculation Formulas:
            gross_price_adv = round(alt_p - curr_dst_p, 2)
            gross_advantage = round(gross_price_adv * qty, 2)
            quality_loss_cost = round(alt_p * qty * q_loss, 2)

            # Net Benefit = Gross Advantage - Transport Cost - Handling Cost - Quality Loss Cost
            net_benefit = round(gross_advantage - addl_transport_cost - addl_handling_cost - quality_loss_cost, 2)
            alt_gross_revenue = max(1.0, alt_p * qty)
            net_margin_pct = round((net_benefit / alt_gross_revenue) * 100.0, 2)

            is_profitable = bool(net_benefit > 0)
            if net_benefit > 35000:
                rec = "High Opportunity"
            elif net_benefit > 10000:
                rec = "Moderate Opportunity"
            elif net_benefit > 0:
                rec = "Low Opportunity"
            else:
                rec = "Not Recommended"

            total_costs = round(addl_transport_cost + addl_handling_cost + quality_loss_cost, 2)
            if is_profitable:
                decision_explanation = (
                    f"Recommended ({rec}): +₹{gross_price_adv:.2f}/kg spread yields ₹{gross_advantage:,.0f} gross; "
                    f"after ₹{addl_transport_cost:,.0f} transport, ₹{addl_handling_cost:,.0f} handling, "
                    f"and ₹{quality_loss_cost:,.0f} quality loss, net gain is ₹{net_benefit:,.0f} ({net_margin_pct:+.1f}%)."
                )
            elif gross_price_adv <= 0:
                decision_explanation = (
                    f"Rejected: Alternative mandi price (₹{alt_p:.2f}/kg) is not above current destination "
                    f"(₹{curr_dst_p:.2f}/kg), resulting in ₹{net_benefit:,.0f} net loss after ₹{total_costs:,.0f} costs."
                )
            else:
                decision_explanation = (
                    f"Rejected: +₹{gross_price_adv:.2f}/kg spread yields ₹{gross_advantage:,.0f} gross, "
                    f"which does not cover ₹{total_costs:,.0f} combined transport/handling/quality costs (net ₹{net_benefit:,.0f})."
                )

            entry = {
                "opportunity_id": f"ARB-{opp_id_counter:05d}",
                "shipment_id": s_id,
                "container_id": ship.get("container_id", "N/A"),
                "commodity_id": c_id,
                "commodity_name": str(c_meta.get("commodity_name", "Commodity")),
                "shipment_status": ship_status,
                "source_market_id": src_id,
                "source_market_name": src_info["name"],
                "source_state": src_info["state"],
                "destination_market_id": curr_dst_id,
                "current_destination_name": curr_dst_info["name"],
                "alternative_market_id": alt_id,
                "alternative_market_name": alt_info["name"],
                "alternative_state": alt_info["state"],
                "source_market_price": round(src_p, 2),
                "current_market_price": round(curr_dst_p, 2),
                "destination_market_price": round(alt_p, 2),
                "price_data_source": price_source,
                "quantity_kg": qty,
                "estimated_quality_loss": round(q_loss, 3),
                "estimated_quality_loss_cost": quality_loss_cost,
                "transportation_cost": addl_transport_cost,
                "handling_cost": addl_handling_cost,
                "gross_price_advantage": gross_price_adv,
                "source_to_alt_spread": round(alt_p - src_p, 2),
                "gross_advantage": gross_advantage,
                "gross_market_advantage": gross_advantage,
                "estimated_net_benefit": net_benefit,
                "net_margin_pct": net_margin_pct,
                "is_profitable": is_profitable,
                "profitability_label": "Profitable Opportunity" if is_profitable else "Unprofitable",
                "recommendation_status": rec,
                "decision_explanation": decision_explanation,
                "alt_latitude": alt_info["lat"],
                "alt_longitude": alt_info["lon"],
                "curr_latitude": curr_dst_info["lat"],
                "curr_longitude": curr_dst_info["lon"]
            }
            records.append(entry)
            opp_id_counter += 1

    return pd.DataFrame(records)


def filter_arbitrage_opportunities(
    arb_df: Optional[pd.DataFrame],
    commodity: str = "All Commodities",
    source_market: str = "All Sources",
    destination_market: str = "All Destinations",
    profitability: str = "All Opportunities",
) -> pd.DataFrame:
    """Filter evaluated arbitrage opportunities by commodity, markets, and profitability."""
    if arb_df is None or arb_df.empty:
        return pd.DataFrame() if arb_df is None else arb_df.copy()

    filtered = arb_df.copy()
    if commodity and commodity != "All Commodities" and "commodity_name" in filtered.columns:
        filtered = filtered[filtered["commodity_name"] == commodity]
    if source_market and source_market != "All Sources" and "source_market_name" in filtered.columns:
        filtered = filtered[filtered["source_market_name"] == source_market]
    if destination_market and destination_market != "All Destinations" and "alternative_market_name" in filtered.columns:
        filtered = filtered[filtered["alternative_market_name"] == destination_market]
    if profitability == "Only Profitable (Net Benefit > 0)" and "is_profitable" in filtered.columns:
        filtered = filtered[filtered["is_profitable"] == True]
    elif profitability == "Unprofitable Only (Net Benefit ≤ 0)" and "is_profitable" in filtered.columns:
        filtered = filtered[filtered["is_profitable"] == False]
    return filtered


def generate_recommendation_matrix(arb_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ranks alternative markets for at-risk and active shipments and returns top recommendations.
    Only includes positive net-benefit opportunities.
    """
    if arb_df.empty:
        return pd.DataFrame()

    # Filter strictly to positive net benefit opportunities
    profitable = arb_df[arb_df["estimated_net_benefit"] > 0]
    if profitable.empty:
        return pd.DataFrame()

    # For each shipment, find the highest net benefit opportunity
    ranked = profitable.sort_values(["shipment_id", "estimated_net_benefit"], ascending=[True, False])
    best_per_ship = ranked.groupby("shipment_id").first().reset_index()

    reasons = []
    for _, row in best_per_ship.iterrows():
        p_diff = row["gross_price_advantage"]
        net_b = row["estimated_net_benefit"]
        loss_pct = row["estimated_quality_loss"] * 100
        alt_mkt = row["alternative_market_name"]

        if row["shipment_status"] == "At Risk":
            reason = (f"Cargo at thermal risk (est. {loss_pct:.1f}% loss). Rerouting to {alt_mkt} "
                      f"captures +₹{p_diff:.2f}/kg premium, yielding estimated net gain of ₹{net_b:,.0f}.")
        else:
            reason = (f"Market arbitrage indicates {alt_mkt} is trading ₹{p_diff:.2f}/kg higher. "
                      f"Net gain ₹{net_b:,.0f} after ₹{row['transportation_cost']:,.0f} logistics.")
        reasons.append(reason)

    best_per_ship["recommendation_reason"] = reasons
    return best_per_ship.sort_values("estimated_net_benefit", ascending=False)
