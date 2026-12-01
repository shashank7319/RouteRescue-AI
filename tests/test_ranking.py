"""tests/test_ranking.py - Automated tests for Phase 4 Route Ranking & Recovery Cost Calculator.

Covers:
- Normal cases (cheapest, fastest, balanced ranking, top 3 truncation, budget filter,
  arrival deadline filter, confirmed refund, potential refund separation).
- Edge cases (identical prices tie-breaking, identical arrivals tie-breaking, all identical routes,
  single route, empty route list, zero refund, partial refund, exact budget boundary, 100% refund).
- Negative cases (negative route price, invalid preference, missing arrival datetime, negative refund,
  refund exceeding eligible ticket value, invalid weights, non-numeric budget).
- Integration test (end-to-end with Phase 3 disruption detection, journey recovery, ranking, and costing).
"""

from pathlib import Path

import pandas as pd
import pytest

from tools import (
    calculate_recovery_cost,
    detect_disruption,
    load_transport_data,
    rank_routes,
    recover_remaining_journey,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def transport_df() -> pd.DataFrame:
    """Load the verified simulated dataset once for test module efficiency."""
    return load_transport_data(Path("data/transport.csv"))


@pytest.fixture
def sample_candidate_routes() -> list[dict]:
    """Sample diverse candidate routes with varied price, arrival, duration, and transfers."""
    return [
        {
            "route_id": "R1_Expensive_Fast",
            "total_price": 6000.0,
            "departure_datetime": "2026-11-20T06:00:00+05:30",
            "arrival_datetime": "2026-11-20T08:15:00+05:30",  # Arrives very early
            "total_duration_minutes": 135,
            "transfers": 0,
            "legs": [{"service_id": "FL-101"}],
        },
        {
            "route_id": "R2_Cheap_Slow",
            "total_price": 1200.0,  # Very cheap
            "departure_datetime": "2026-11-20T07:00:00+05:30",
            "arrival_datetime": "2026-11-20T17:00:00+05:30",  # Arrives late
            "total_duration_minutes": 600,
            "transfers": 1,
            "legs": [{"service_id": "BS-101"}, {"service_id": "BS-102"}],
        },
        {
            "route_id": "R3_Moderate_Balanced",
            "total_price": 2500.0,  # Moderate price
            "departure_datetime": "2026-11-20T06:10:00+05:30",
            "arrival_datetime": "2026-11-20T11:30:00+05:30",  # Moderate arrival
            "total_duration_minutes": 320,
            "transfers": 0,
            "legs": [{"service_id": "TR-101"}],
        },
        {
            "route_id": "R4_High_Price_Late",
            "total_price": 7500.0,
            "departure_datetime": "2026-11-20T14:00:00+05:30",
            "arrival_datetime": "2026-11-20T21:00:00+05:30",
            "total_duration_minutes": 420,
            "transfers": 1,
            "legs": [{"service_id": "CB-101"}, {"service_id": "TR-102"}],
        },
        {
            "route_id": "R5_Budget_Overnight",
            "total_price": 1800.0,
            "departure_datetime": "2026-11-20T22:00:00+05:30",
            "arrival_datetime": "2026-11-21T06:30:00+05:30",
            "total_duration_minutes": 510,
            "transfers": 0,
            "legs": [{"service_id": "TR-105"}],
        },
    ]


# ---------------------------------------------------------------------------
# Normal Cases (1 - 8)
# ---------------------------------------------------------------------------


def test_1_cheapest_option_selected_correctly(sample_candidate_routes: list[dict]):
    """Test 1: Cheapest preference prioritizes minimum total price."""
    ranked = rank_routes(sample_candidate_routes, preference="cheapest")
    assert len(ranked) > 0
    # R2_Cheap_Slow is Rs 1200
    assert ranked[0]["route_id"] == "R2_Cheap_Slow"
    assert ranked[0]["total_price"] == 1200.0
    # Prices must be strictly ascending
    prices = [r["total_price"] for r in ranked]
    assert prices == sorted(prices)


def test_2_fastest_option_selected_correctly(sample_candidate_routes: list[dict]):
    """Test 2: Fastest preference prioritizes earliest arrival at destination."""
    ranked = rank_routes(sample_candidate_routes, preference="fastest")
    assert len(ranked) > 0
    # R1_Expensive_Fast arrives at 08:15 (earliest)
    assert ranked[0]["route_id"] == "R1_Expensive_Fast"
    arrivals = [r["arrival_datetime"] for r in ranked]
    assert arrivals == sorted(arrivals)


def test_3_balanced_scoring_works(sample_candidate_routes: list[dict]):
    """Test 3: Balanced preference calculates composite score combining cost, duration, and transfers."""
    ranked = rank_routes(sample_candidate_routes, preference="balanced")
    assert len(ranked) > 0
    # Every route must have balanced_score and normalized_metrics
    for r in ranked:
        assert "balanced_score" in r
        assert 0.0 <= r["balanced_score"] <= 1.0
        assert "normalized_metrics" in r
        assert "norm_price" in r["normalized_metrics"]
        assert "norm_duration" in r["normalized_metrics"]
        assert "norm_transfers" in r["normalized_metrics"]

    scores = [r["balanced_score"] for r in ranked]
    assert scores == sorted(scores)


def test_4_top_three_recommendations_returned(sample_candidate_routes: list[dict]):
    """Test 4: rank_routes returns top 3 recommendations by default."""
    ranked = rank_routes(sample_candidate_routes, preference="balanced", top_n=3)
    assert len(ranked) == 3


def test_5_routes_beyond_budget_rejected(sample_candidate_routes: list[dict]):
    """Test 5: Hard constraint filters out any route exceeding max_budget."""
    # max_budget = Rs 2000.0 -> Only R2 (1200) and R5 (1800) qualify
    ranked = rank_routes(sample_candidate_routes, preference="cheapest", max_budget=2000.0)
    assert len(ranked) == 2
    for r in ranked:
        assert r["total_price"] <= 2000.0


def test_6_arrival_deadline_respected(sample_candidate_routes: list[dict]):
    """Test 6: Hard constraint filters out routes arriving after arrival_deadline."""
    # Deadline: 2026-11-20 at 12:00:00 -> Only R1 (08:15) and R3 (11:30) qualify
    deadline = "2026-11-20T12:00:00+05:30"
    ranked = rank_routes(
        sample_candidate_routes, preference="fastest", arrival_deadline=deadline
    )
    assert len(ranked) == 2
    for r in ranked:
        assert r["arrival_datetime"] <= pd.to_datetime(deadline)


def test_7_confirmed_refund_calculated_correctly():
    """Test 7: calculate_recovery_cost computes net additional expenses with confirmed refund."""
    cost_report = calculate_recovery_cost(
        original_journey_cost=5000.0,
        replacement_journey_cost=4200.0,
        confirmed_refunds=3000.0,
        potential_refunds=0.0,
    )
    assert cost_report["original_journey_cost"] == 5000.0
    assert cost_report["replacement_journey_cost"] == 4200.0
    assert cost_report["confirmed_refunds"] == 3000.0
    assert cost_report["potential_refunds"] == 0.0
    # Upfront cash required right now to board
    assert cost_report["upfront_amount_required"] == 4200.0
    # Net additional cost after confirmed refund: 4200 - 3000 = 1200
    assert cost_report["net_additional_cost"] == 1200.0
    # Total trip net cost: 5000 + 4200 - 3000 = 6200
    assert cost_report["total_trip_net_cost"] == 6200.0


def test_8_potential_refund_displayed_separately():
    """Test 8: Potential refund is displayed separately and does not reduce confirmed net cost."""
    cost_report = calculate_recovery_cost(
        original_journey_cost=6000.0,
        replacement_journey_cost=5000.0,
        confirmed_refunds=2000.0,
        potential_refunds=2500.0,
    )
    # Confirmed net additional cost considers ONLY confirmed refunds: 5000 - 2000 = 3000
    assert cost_report["net_additional_cost"] == 3000.0
    # Conditional net expense assumes potential refund is eventually won: 5000 - (2000 + 2500) = 500
    assert cost_report["conditional_net_expense"] == 500.0
    # Confirmed and potential values isolated
    assert cost_report["confirmed_refunds"] == 2000.0
    assert cost_report["potential_refunds"] == 2500.0


# ---------------------------------------------------------------------------
# Edge Cases (9 - 17)
# ---------------------------------------------------------------------------


def test_9_two_routes_with_identical_prices():
    """Test 9: In cheapest mode, two routes with identical prices break ties by arrival time."""
    routes = [
        {
            "route_id": "Route_Late",
            "total_price": 2000.0,
            "arrival_datetime": "2026-11-20T16:00:00+05:30",
            "total_duration_minutes": 300,
            "transfers": 0,
        },
        {
            "route_id": "Route_Early",
            "total_price": 2000.0,
            "arrival_datetime": "2026-11-20T12:00:00+05:30",  # Arrives earlier
            "total_duration_minutes": 240,
            "transfers": 0,
        },
    ]
    ranked = rank_routes(routes, preference="cheapest")
    assert ranked[0]["route_id"] == "Route_Early"


def test_10_two_routes_with_identical_arrival_times():
    """Test 10: In fastest mode, two routes arriving at the same time break ties by price."""
    routes = [
        {
            "route_id": "Route_Pricey",
            "total_price": 4500.0,
            "arrival_datetime": "2026-11-20T14:00:00+05:30",
            "total_duration_minutes": 200,
            "transfers": 0,
        },
        {
            "route_id": "Route_Cheaper",
            "total_price": 2200.0,  # Lower price
            "arrival_datetime": "2026-11-20T14:00:00+05:30",
            "total_duration_minutes": 200,
            "transfers": 0,
        },
    ]
    ranked = rank_routes(routes, preference="fastest")
    assert ranked[0]["route_id"] == "Route_Cheaper"


def test_11_all_routes_have_identical_values():
    """Test 11: Avoid division-by-zero when all routes have identical metrics in balanced mode."""
    routes = [
        {
            "route_id": "R_A",
            "total_price": 3000.0,
            "arrival_datetime": "2026-11-20T15:00:00+05:30",
            "total_duration_minutes": 300,
            "transfers": 1,
        },
        {
            "route_id": "R_B",
            "total_price": 3000.0,
            "arrival_datetime": "2026-11-20T15:00:00+05:30",
            "total_duration_minutes": 300,
            "transfers": 1,
        },
    ]
    ranked = rank_routes(routes, preference="balanced")
    assert len(ranked) == 2
    # All normalized metrics should evaluate to 0.0 safely without ZeroDivisionError
    assert ranked[0]["balanced_score"] == 0.0
    assert ranked[1]["balanced_score"] == 0.0


def test_12_only_one_feasible_route():
    """Test 12: Ranking a single feasible route returns a 1-item list."""
    single = [
        {
            "route_id": "Sole_Option",
            "total_price": 3500.0,
            "arrival_datetime": "2026-11-20T18:00:00+05:30",
            "total_duration_minutes": 250,
            "transfers": 0,
        }
    ]
    ranked = rank_routes(single, preference="balanced")
    assert len(ranked) == 1
    assert ranked[0]["route_id"] == "Sole_Option"


def test_13_empty_route_list():
    """Test 13: Empty input route list returns empty list."""
    assert rank_routes([], preference="cheapest") == []
    assert rank_routes([], preference="fastest") == []
    assert rank_routes([], preference="balanced") == []


def test_14_zero_confirmed_refund():
    """Test 14: Zero refund correctly retains replacement cost as full net additional cost."""
    cost_report = calculate_recovery_cost(
        original_journey_cost=4000.0,
        replacement_journey_cost=3500.0,
        confirmed_refunds=0.0,
        potential_refunds=0.0,
    )
    assert cost_report["confirmed_refunds"] == 0.0
    assert cost_report["net_additional_cost"] == 3500.0
    assert cost_report["total_trip_net_cost"] == 7500.0


def test_15_partial_refund():
    """Test 15: Partial refund calculation (e.g. 50% statutory carrier refund)."""
    cost_report = calculate_recovery_cost(
        original_journey_cost=5000.0,
        replacement_journey_cost=4000.0,
        confirmed_refunds=2500.0,  # 50% of 5000
    )
    assert cost_report["confirmed_refunds"] == 2500.0
    assert cost_report["net_additional_cost"] == 1500.0
    assert cost_report["total_trip_net_cost"] == 6500.0


def test_16_budget_exactly_matches_the_ticket_price():
    """Test 16: Route with price equal to max_budget is accepted (boundary test)."""
    routes = [
        {
            "route_id": "Exact_Match",
            "total_price": 3000.0,
            "arrival_datetime": "2026-11-20T12:00:00+05:30",
            "total_duration_minutes": 180,
            "transfers": 0,
        }
    ]
    ranked = rank_routes(routes, preference="cheapest", max_budget=3000.0)
    assert len(ranked) == 1
    assert ranked[0]["route_id"] == "Exact_Match"


def test_17_refund_equals_the_original_eligible_ticket_cost():
    """Test 17: 100% refund of the original eligible ticket."""
    cost_report = calculate_recovery_cost(
        original_journey_cost=5500.0,
        replacement_journey_cost=5200.0,
        confirmed_refunds=5500.0,  # 100% refund
    )
    assert cost_report["confirmed_refunds"] == 5500.0
    # Net additional cost: 5200 - 5500 = -300 (traveler saved Rs 300 net!)
    assert cost_report["net_additional_cost"] == -300.0
    assert cost_report["total_trip_net_cost"] == 5200.0


# ---------------------------------------------------------------------------
# Negative Cases (18 - 24)
# ---------------------------------------------------------------------------


def test_18_negative_route_price():
    """Test 18: Negative route price raises ValueError."""
    bad_routes = [
        {
            "total_price": -150.0,
            "arrival_datetime": "2026-11-20T12:00:00+05:30",
        }
    ]
    with pytest.raises(ValueError, match="negative total_price"):
        rank_routes(bad_routes)


def test_19_invalid_preference(sample_candidate_routes: list[dict]):
    """Test 19: Invalid preference string raises ValueError."""
    with pytest.raises(ValueError, match="Invalid preference"):
        rank_routes(sample_candidate_routes, preference="luxurious")


def test_20_missing_arrival_datetime():
    """Test 20: Missing arrival_datetime in route raises ValueError."""
    bad_routes = [
        {
            "total_price": 2000.0,
            # Missing arrival_datetime!
        }
    ]
    with pytest.raises(ValueError, match="missing 'arrival_datetime'"):
        rank_routes(bad_routes)


def test_21_negative_refund():
    """Test 21: Negative refund amounts raise ValueError."""
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_recovery_cost(
            original_journey_cost=5000.0,
            replacement_journey_cost=4000.0,
            confirmed_refunds=-500.0,
        )

    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_recovery_cost(
            original_journey_cost=5000.0,
            replacement_journey_cost=4000.0,
            potential_refunds=-200.0,
        )


def test_22_refund_exceeding_eligible_ticket_value():
    """Test 22: Total refund exceeding eligible ticket value raises ValueError."""
    with pytest.raises(ValueError, match="cannot exceed eligible ticket value"):
        calculate_recovery_cost(
            original_journey_cost=4000.0,
            replacement_journey_cost=4500.0,
            confirmed_refunds=3000.0,
            potential_refunds=2000.0,  # 3000 + 2000 = 5000 > 4000!
            eligible_ticket_value=4000.0,
        )


def test_23_invalid_scoring_weights(sample_candidate_routes: list[dict]):
    """Test 23: Scoring weights not summing to 1.0 or with negative values raise ValueError."""
    # Sum != 1.0
    bad_weights_sum = {"price": 0.5, "duration": 0.5, "transfers": 0.5}
    with pytest.raises(ValueError, match="Weights must sum to 1.0"):
        rank_routes(sample_candidate_routes, preference="balanced", weights=bad_weights_sum)

    # Negative weight
    bad_weights_neg = {"price": 1.2, "duration": -0.2, "transfers": 0.0}
    with pytest.raises(ValueError, match="cannot be negative"):
        rank_routes(sample_candidate_routes, preference="balanced", weights=bad_weights_neg)


def test_24_non_numeric_budget(sample_candidate_routes: list[dict]):
    """Test 24: Non-numeric max_budget raises ValueError."""
    with pytest.raises(ValueError, match="max_budget must be a valid numeric value"):
        rank_routes(sample_candidate_routes, max_budget="free")


# ---------------------------------------------------------------------------
# Integration & End-to-End Test (25)
# ---------------------------------------------------------------------------


def test_25_integration_with_phase_3_recovery(transport_df: pd.DataFrame):
    """Test 25: End-to-end integration across Disruption Detection -> Recovery -> Ranking -> Cost Calculator."""
    # Passenger was on a 2-leg trip from Ranchi to Jaipur via Delhi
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

    # Step 1: Detect disruption - FL-113 arrives delayed at 14:30, missing TR-140 at 15:30
    actuals = {"FL-113": "2026-11-20T14:30:00+05:30"}
    disruption = detect_disruption(original_itinerary, actual_arrivals=actuals)
    assert disruption["is_disrupted"] is True
    assert disruption["recovery_location"] == "Delhi"

    # Step 2: Recover remaining journey from Delhi to Jaipur
    recovered_options = recover_remaining_journey(
        original_itinerary, disruption_info=disruption, df=transport_df
    )
    assert len(recovered_options) > 0

    # Step 3: Rank recovered options for "cheapest" and "fastest"
    cheapest_ranked = rank_routes(recovered_options, preference="cheapest", top_n=3)
    fastest_ranked = rank_routes(recovered_options, preference="fastest", top_n=3)

    assert len(cheapest_ranked) > 0
    assert len(fastest_ranked) > 0

    best_cheap = cheapest_ranked[0]
    best_fast = fastest_ranked[0]

    # Cheapest option should have price <= fastest option price
    assert best_cheap["total_price"] <= best_fast["total_price"]

    # Step 4: Financial Cost Calculator
    # Sunk cost of original missed ticket (TR-140) = Rs 1100. Original total = 6200.
    # Carrier offers 100% refund for the missed train connection: Rs 1100
    cost_breakdown = calculate_recovery_cost(
        original_journey_cost=6200.0,
        replacement_journey_cost=best_cheap["total_price"],
        confirmed_refunds=1100.0,
        potential_refunds=0.0,
        eligible_ticket_value=1100.0,
    )

    assert cost_breakdown["original_journey_cost"] == 6200.0
    assert cost_breakdown["replacement_journey_cost"] == best_cheap["total_price"]
    assert cost_breakdown["confirmed_refunds"] == 1100.0
    assert (
        cost_breakdown["net_additional_cost"]
        == round(best_cheap["total_price"] - 1100.0, 2)
    )


def test_26_additional_ranking_input_validation(sample_candidate_routes: list[dict]):
    """Test 26: Additional defensive validation in rank_routes."""
    # 1. Non-list routes
    with pytest.raises(TypeError, match="routes must be a list"):
        rank_routes("not a list")  # type: ignore

    # 2. Non-dict elements inside routes list
    with pytest.raises(TypeError, match="Route at index 0 must be a dictionary"):
        rank_routes(["not a dict"])  # type: ignore

    # 3. Missing total_price
    with pytest.raises(ValueError, match="missing 'total_price'"):
        rank_routes([{"arrival_datetime": "2026-11-20T12:00:00+05:30"}])

    # 4. Non-numeric total_price
    with pytest.raises(ValueError, match="invalid total_price"):
        rank_routes([{"total_price": "free", "arrival_datetime": "2026-11-20T12:00:00+05:30"}])

    # 5. Negative max_budget
    with pytest.raises(ValueError, match="max_budget must be strictly positive"):
        rank_routes(sample_candidate_routes, max_budget=-100.0)

    # 6. Non-dict weights
    with pytest.raises(TypeError, match="weights must be a dictionary"):
        rank_routes(sample_candidate_routes, weights="invalid")  # type: ignore

    # 7. Incomplete weights keys
    with pytest.raises(ValueError, match="weights dictionary must contain exactly keys"):
        rank_routes(sample_candidate_routes, weights={"price": 0.5, "duration": 0.5})

    # 8. Non-numeric weight value
    with pytest.raises(ValueError, match="must be a numeric value"):
        rank_routes(
            sample_candidate_routes,
            weights={"price": "heavy", "duration": 0.3, "transfers": 0.3},
        )

    # 9. Arrival occurs before or equal to departure
    with pytest.raises(ValueError, match="arrival must be after departure"):
        rank_routes(
            [
                {
                    "total_price": 1000.0,
                    "departure_datetime": "2026-11-20T15:00:00+05:30",
                    "arrival_datetime": "2026-11-20T14:00:00+05:30",
                }
            ]
        )

    # 10. No routes satisfy filters
    assert (
        rank_routes(
            sample_candidate_routes,
            max_budget=50.0,  # All sample routes cost > Rs 50
        )
        == []
    )


def test_27_additional_cost_calculator_validation():
    """Test 27: Additional defensive input validation in calculate_recovery_cost."""
    # 1. Non-numeric cost parameter
    with pytest.raises(ValueError, match="must be a valid numeric value"):
        calculate_recovery_cost(
            original_journey_cost="expensive",
            replacement_journey_cost=1000.0,
        )

    # 2. Non-numeric eligible_ticket_value
    with pytest.raises(ValueError, match="eligible_ticket_value must be a valid numeric value"):
        calculate_recovery_cost(
            original_journey_cost=2000.0,
            replacement_journey_cost=1500.0,
            eligible_ticket_value="zero",
        )

    # 3. Negative eligible_ticket_value
    with pytest.raises(ValueError, match="eligible_ticket_value cannot be negative"):
        calculate_recovery_cost(
            original_journey_cost=2000.0,
            replacement_journey_cost=1500.0,
            eligible_ticket_value=-500.0,
        )


