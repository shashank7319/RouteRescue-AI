"""tests/test_e2e.py - End-to-End (E2E) Integration Test for RouteRescue AI.

Phase 7: Comprehensive end-to-end integration test validating the entire travel recovery lifecycle:
1. Delayed first journey (Flight delay).
2. Missed connecting transport (Connecting train departure missed).
3. Disruption detection & stranded location identification (Delhi).
4. Multimodal alternative route generation (Flights, Trains, Buses, Cabs from Delhi to Jaipur).
5. Route ranking across balanced, cheapest, and fastest criteria.
6. Refund policy retrieval via local RAG (Chroma vector search).
7. Final complete recovery result and financial expense breakdown.
"""

from __future__ import annotations

import agent
import rag
import tools


def test_end_to_end_travel_recovery_pipeline() -> None:
    """End-to-End integration test covering the complete recovery pipeline."""
    # -----------------------------------------------------------------------
    # Step 1: Initial Planned Itinerary (Ranchi -> Delhi -> Jaipur)
    # -----------------------------------------------------------------------
    original_itinerary = [
        {
            "service_id": "FL-113",
            "operator": "Air India (Simulated)",
            "transport_mode": "Flight",
            "source_city": "Ranchi",
            "destination_city": "Delhi",
            "departure_terminal": "Birsa Munda Airport",
            "arrival_terminal": "Indira Gandhi International Airport T3",
            "departure_datetime": "2026-11-20T09:00:00+05:30",
            "arrival_datetime": "2026-11-20T11:00:00+05:30",
            "price": 5100.0,
            "status": "On Time",
        },
        {
            "service_id": "TR-140",
            "operator": "Indian Railways - Shatabdi (Simulated)",
            "transport_mode": "Train",
            "source_city": "Delhi",
            "destination_city": "Jaipur",
            "departure_terminal": "New Delhi Railway Station",
            "arrival_terminal": "Jaipur Junction",
            "departure_datetime": "2026-11-20T15:30:00+05:30",
            "arrival_datetime": "2026-11-20T20:05:00+05:30",
            "price": 1100.0,
            "status": "On Time",
        },
    ]

    # -----------------------------------------------------------------------
    # Step 2: Delayed First Journey & Connection Feasibility Check
    # -----------------------------------------------------------------------
    # Flight FL-113 suffers a 5-hour delay and actually lands at 16:00:00+05:30
    actual_flight_arrival = "2026-11-20T16:00:00+05:30"
    onward_train_departure = original_itinerary[1]["departure_datetime"]

    connection_check = tools.check_connection(
        actual_arrival_datetime=actual_flight_arrival,
        next_service_departure_datetime=onward_train_departure,
        arrival_terminal=original_itinerary[0]["arrival_terminal"],
        departure_terminal=original_itinerary[1]["departure_terminal"],
        boarding_buffer_minutes=45,
    )
    # The onward train departed at 15:30, but passenger arrived at 16:00
    assert connection_check["is_feasible"] is False
    assert connection_check["available_minutes"] < 0

    # -----------------------------------------------------------------------
    # Step 3: Disruption Detection & Stranded Location Identification
    # -----------------------------------------------------------------------
    disruption = tools.detect_disruption(
        itinerary=original_itinerary,
        actual_arrivals={"FL-113": actual_flight_arrival},
    )
    assert disruption["is_disrupted"] is True
    assert disruption["disruption_type"] == "Missed Connection"
    assert disruption["recovery_location"] == "Delhi"
    assert disruption["first_affected_leg_index"] == 1
    assert any(
        m["missed_service_id"] == "TR-140"
        for m in disruption["missed_connections"]
    )

    # -----------------------------------------------------------------------
    # Step 4: Alternative Route Generation from Recovery Location
    # -----------------------------------------------------------------------
    recovery_routes = tools.recover_remaining_journey(
        itinerary=original_itinerary,
        disruption_info=disruption,
        max_budget=15000.0,
    )
    assert len(recovery_routes) > 0, "Expected feasible replacement routes from Delhi to Jaipur."
    for route in recovery_routes:
        assert route["source_city"] == "Delhi"
        assert route["destination_city"] == "Jaipur"
        assert route["total_price"] <= 15000.0
        # Must depart after earliest feasible recovery departure
        assert str(route["departure_datetime"]) >= str(
            disruption["earliest_feasible_recovery_departure"]
        )

    # -----------------------------------------------------------------------
    # Step 5: Route Ranking across Criteria (Balanced, Cheapest, Fastest)
    # -----------------------------------------------------------------------
    ranked_balanced = tools.rank_routes(
        routes=recovery_routes,
        preference="balanced",
        top_n=3,
    )
    ranked_cheapest = tools.rank_routes(
        routes=recovery_routes,
        preference="cheapest",
        top_n=3,
    )
    ranked_fastest = tools.rank_routes(
        routes=recovery_routes,
        preference="fastest",
        top_n=3,
    )

    assert len(ranked_balanced) <= 3
    assert len(ranked_cheapest) <= 3
    assert len(ranked_fastest) <= 3

    # Cheapest route must have the lowest or equal price compared to all options
    cheapest_price = ranked_cheapest[0]["total_price"]
    for r in ranked_cheapest[1:]:
        assert r["total_price"] >= cheapest_price

    # Fastest route must arrive earlier than or equal to later options
    fastest_arrival = ranked_fastest[0]["arrival_datetime"]
    for r in ranked_fastest[1:]:
        assert str(r["arrival_datetime"]) >= str(fastest_arrival)

    # -----------------------------------------------------------------------
    # Step 6: Refund Policy Retrieval via Vector Store RAG
    # -----------------------------------------------------------------------
    query = "What is the refund rule when connecting train is missed due to carrier delay?"
    policy_evidence = rag.search_refund_policy(
        question=query,
        operator="Indian Railways",
        transport_mode="Train",
        top_k=2,
    )
    assert len(policy_evidence) > 0
    top_policy = policy_evidence[0]
    assert "Indian Railways" in top_policy["operator"]
    assert top_policy["source_url"].startswith("http")
    assert top_policy["similarity_score"] > 0.40

    # -----------------------------------------------------------------------
    # Step 7: Final End-to-End Recovery Pipeline Package
    # -----------------------------------------------------------------------
    full_result = agent.run_full_recovery_pipeline(
        original_itinerary=original_itinerary,
        actual_arrivals={"FL-113": actual_flight_arrival},
        confirmed_refund=1100.0,
        potential_refund=0.0,
        preference="balanced",
    )

    # Validate output structure
    assert "disruption" in full_result
    assert "ranked_routes" in full_result
    assert "financials" in full_result
    assert "policy_evidence" in full_result
    assert "original_cost" in full_result

    # Validate financial calculations
    financials = full_result["financials"]
    assert financials["original_journey_cost"] == 6200.0  # 5100 + 1100
    assert financials["confirmed_refunds"] == 1100.0
    assert financials["potential_refunds"] == 0.0

    best_replacement_price = full_result["ranked_routes"][0]["total_price"]
    assert financials["upfront_amount_required"] == best_replacement_price
    assert financials["net_additional_cost"] == round(
        best_replacement_price - 1100.0, 2
    )

    # Validate policy evidence was auto-attached
    assert len(full_result["policy_evidence"]) > 0
