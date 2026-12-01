"""tests/test_recovery.py - Automated tests for Phase 3 Disruption Detection & Journey Recovery.

Covers:
- Normal cases (flight delay -> missed train, train delay -> missed bus, bus delay -> missed flight,
  cancelled first leg, cancelled intermediate leg, delay without missed connection, preserved bookings,
  full replacement).
- Edge cases (exact connection boundary, 1 minute too late, multiple disruptions, no replacement,
  destination reached, midnight crossing, intra-city terminal transfer, missing actual arrivals,
  string budget, invalid budget types, non-dataframe).
- Negative cases (invalid itinerary types, broken city chains, missing service_ids, naive actual arrival,
  empty itinerary, >3 legs).
"""

from pathlib import Path

import pandas as pd
import pytest

from tools import (
    check_connection,
    detect_disruption,
    load_transport_data,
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
def base_2leg_itinerary() -> list[dict]:
    """Sample valid 2-leg itinerary: Ranchi -> Delhi (Flight) + Delhi -> Jaipur (Train)."""
    return [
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


@pytest.fixture
def base_3leg_itinerary() -> list[dict]:
    """Sample valid 3-leg itinerary: Ranchi -> Delhi (Flight) + Delhi -> Jaipur (Train) + Jaipur -> Jodhpur (Bus)."""
    return [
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
        {
            "service_id": "BS-169",
            "operator": "IntrCity SmartBus (Simulated)",
            "transport_mode": "Bus",
            "source_city": "Jaipur",
            "destination_city": "Jodhpur",
            "departure_terminal": "Sindhi Camp Bus Stand",
            "arrival_terminal": "Paota Bus Stand",
            "departure_datetime": "2026-11-20T22:30:00+05:30",
            "arrival_datetime": "2026-11-21T04:45:00+05:30",
            "price": 720.0,
            "status": "On Time",
        },
    ]


# ---------------------------------------------------------------------------
# Normal Cases (1 - 8)
# ---------------------------------------------------------------------------


def test_1_flight_delay_causes_missed_train(base_2leg_itinerary: list[dict]):
    """Test 1: Flight delay arriving in Delhi causes passenger to miss departing train."""
    actuals = {"FL-113": "2026-11-20T14:15:00+05:30"}
    disruption = detect_disruption(base_2leg_itinerary, actual_arrivals=actuals)

    assert disruption["is_disrupted"] is True
    assert disruption["disruption_type"] == "Missed Connection"
    assert disruption["recovery_location"] == "Delhi"
    assert disruption["first_affected_leg_index"] == 1
    assert len(disruption["missed_connections"]) == 1
    assert disruption["missed_connections"][0]["missed_service_id"] == "TR-140"


def test_2_train_delay_causes_missed_bus():
    """Test 2: Train delay causes missed onward bus connection."""
    itinerary = [
        {
            "service_id": "TR-139",
            "operator": "Indian Railways - Vande Bharat (Simulated)",
            "transport_mode": "Train",
            "source_city": "Delhi",
            "destination_city": "Jaipur",
            "departure_terminal": "New Delhi Railway Station",
            "arrival_terminal": "Jaipur Junction",
            "departure_datetime": "2026-11-20T06:10:00+05:30",
            "arrival_datetime": "2026-11-20T10:00:00+05:30",
            "price": 1250.0,
            "status": "On Time",
        },
        {
            "service_id": "BS-168",
            "operator": "Zingbus (Simulated)",
            "transport_mode": "Bus",
            "source_city": "Jaipur",
            "destination_city": "Jodhpur",
            "departure_terminal": "Sindhi Camp Bus Stand",
            "arrival_terminal": "Paota Bus Stand",
            "departure_datetime": "2026-11-20T13:00:00+05:30",
            "arrival_datetime": "2026-11-20T19:15:00+05:30",
            "price": 650.0,
            "status": "On Time",
        },
    ]
    actuals = {"TR-139": "2026-11-20T12:15:00+05:30"}
    disruption = detect_disruption(itinerary, actual_arrivals=actuals)

    assert disruption["is_disrupted"] is True
    assert disruption["disruption_type"] == "Missed Connection"
    assert disruption["recovery_location"] == "Jaipur"
    assert disruption["first_affected_leg_index"] == 1


def test_3_bus_delay_causes_missed_flight():
    """Test 3: Bus delay into Delhi causes passenger to miss departing flight."""
    itinerary = [
        {
            "service_id": "BS-166",
            "operator": "Zingbus (Simulated)",
            "transport_mode": "Bus",
            "source_city": "Jaipur",
            "destination_city": "Delhi",
            "departure_terminal": "Sindhi Camp Bus Stand",
            "arrival_terminal": "Kashmere Gate ISBT",
            "departure_datetime": "2026-11-20T07:00:00+05:30",
            "arrival_datetime": "2026-11-20T12:30:00+05:30",
            "price": 650.0,
            "status": "On Time",
        },
        {
            "service_id": "FL-103",
            "operator": "Vistara (Simulated)",
            "transport_mode": "Flight",
            "source_city": "Delhi",
            "destination_city": "Mumbai",
            "departure_terminal": "Indira Gandhi International Airport T3",
            "arrival_terminal": "Chhatrapati Shivaji Maharaj International T2",
            "departure_datetime": "2026-11-20T14:00:00+05:30",
            "arrival_datetime": "2026-11-20T16:15:00+05:30",
            "price": 5900.0,
            "status": "On Time",
        },
    ]
    actuals = {"BS-166": "2026-11-20T13:10:00+05:30"}
    disruption = detect_disruption(itinerary, actual_arrivals=actuals)

    assert disruption["is_disrupted"] is True
    assert disruption["disruption_type"] == "Missed Connection"
    assert disruption["recovery_location"] == "Delhi"


def test_4_cancelled_first_leg(base_2leg_itinerary: list[dict]):
    """Test 4: Cancellation of first leg keeps passenger at origin city."""
    statuses = {"FL-113": "Cancelled"}
    disruption = detect_disruption(base_2leg_itinerary, service_statuses=statuses)

    assert disruption["is_disrupted"] is True
    assert disruption["disruption_type"] == "First Leg Cancelled"
    assert disruption["recovery_location"] == "Ranchi"
    assert disruption["first_affected_leg_index"] == 0
    assert "FL-113" in disruption["cancelled_services"]


def test_5_cancelled_intermediate_leg(base_2leg_itinerary: list[dict]):
    """Test 5: Intermediate leg cancelled after passenger safely reaches transfer hub."""
    statuses = {"TR-140": "Cancelled"}
    disruption = detect_disruption(base_2leg_itinerary, service_statuses=statuses)

    assert disruption["is_disrupted"] is True
    assert disruption["disruption_type"] == "Onward Leg Cancelled"
    assert disruption["recovery_location"] == "Delhi"
    assert disruption["first_affected_leg_index"] == 1
    assert "TR-140" in disruption["cancelled_services"]


def test_6_delayed_journey_without_missed_connection(base_2leg_itinerary: list[dict]):
    """Test 6: Delay occurs on leg 0, but layover is large enough so connection is still made."""
    actuals = {"FL-113": "2026-11-20T11:30:00+05:30"}
    disruption = detect_disruption(base_2leg_itinerary, actual_arrivals=actuals)

    assert disruption["is_disrupted"] is False
    assert disruption["recovery_location"] is None
    assert len(disruption["delayed_services"]) == 1
    assert disruption["delayed_services"][0]["delay_minutes"] == 30

    # Non-disrupted journey requires no recovery
    recovery = recover_remaining_journey(base_2leg_itinerary, disruption_info=disruption)
    assert recovery == []


def test_7_recovery_preserves_last_original_booking(
    base_3leg_itinerary: list[dict], transport_df: pd.DataFrame
):
    """Test 7: 3-leg journey where Leg 1 is missed, but Leg 2 (Jaipur->Jodhpur at 22:30) can be preserved."""
    actuals = {"FL-113": "2026-11-20T14:30:00+05:30"}
    recovered = recover_remaining_journey(
        base_3leg_itinerary, actual_arrivals=actuals, df=transport_df
    )

    assert len(recovered) > 0, "Expected recovery options."
    preserved_options = [r for r in recovered if r["recovery_type"] == "Preserved Booking"]
    assert len(preserved_options) > 0, "Expected preserved booking recovery option for BS-169."

    top_option = preserved_options[0]
    assert top_option["preserved_legs_count"] == 1
    assert "BS-169" in top_option["preserved_service_ids"]
    assert top_option["destination_city"] == "Jodhpur"


def test_8_recovery_replaces_all_remaining_legs(
    base_2leg_itinerary: list[dict], transport_df: pd.DataFrame
):
    """Test 8: Recovery finds full replacement itineraries from recovery location to final destination."""
    actuals = {"FL-113": "2026-11-20T14:30:00+05:30"}
    recovered = recover_remaining_journey(
        base_2leg_itinerary, actual_arrivals=actuals, df=transport_df
    )

    assert len(recovered) > 0, "Expected replacement routes from Delhi to Jaipur."
    for r in recovered:
        assert r["source_city"] == "Delhi"
        assert r["destination_city"] == "Jaipur"
        assert r["recovery_type"] in {"Preserved Booking", "Full Replacement"}


# ---------------------------------------------------------------------------
# Edge Cases (9 - 16)
# ---------------------------------------------------------------------------


def test_9_arrival_exactly_at_minimum_required_connection_time():
    """Test 9: Arrival occurs exactly at minimum required buffer time (slack = 0 -> feasible)."""
    arr = "2026-11-20T10:00:00+05:30"
    dep = "2026-11-20T11:45:00+05:30"  # Exactly 105 minutes gap
    res = check_connection(
        actual_arrival_datetime=arr,
        next_service_departure_datetime=dep,
        arrival_terminal="Terminal A",
        departure_terminal="Terminal B",
    )
    assert res["is_feasible"] is True
    assert res["slack_minutes"] == 0
    assert res["available_minutes"] == 105


def test_10_arrival_one_minute_too_late():
    """Test 10: Arrival occurs 1 minute too late (slack = -1 -> not feasible)."""
    arr = "2026-11-20T10:01:00+05:30"  # 104 minutes gap
    dep = "2026-11-20T11:45:00+05:30"
    res = check_connection(
        actual_arrival_datetime=arr,
        next_service_departure_datetime=dep,
        arrival_terminal="Terminal A",
        departure_terminal="Terminal B",
    )
    assert res["is_feasible"] is False
    assert res["slack_minutes"] == -1
    assert res["available_minutes"] == 104


def test_11_multiple_disrupted_legs(base_3leg_itinerary: list[dict]):
    """Test 11: Multiple disruptions (Leg 0 delayed, Leg 1 cancelled, Leg 2 delayed)."""
    actuals = {
        "FL-113": "2026-11-20T12:00:00+05:30",
        "BS-169": "2026-11-21T06:00:00+05:30",
    }
    statuses = {"TR-140": "Cancelled"}
    disruption = detect_disruption(
        base_3leg_itinerary, actual_arrivals=actuals, service_statuses=statuses
    )

    assert disruption["is_disrupted"] is True
    assert disruption["first_affected_leg_index"] == 1
    assert disruption["recovery_location"] == "Delhi"
    assert "TR-140" in disruption["cancelled_services"]


def test_12_no_replacement_journey_exists(transport_df: pd.DataFrame, tmp_path: Path):
    """Test 12: Disrupted passenger where no replacement exists (budget too low or isolated network) returns empty list."""
    itinerary = [
        {
            "service_id": "FL-138",
            "operator": "SpiceJet (Simulated)",
            "transport_mode": "Flight",
            "source_city": "Jodhpur",
            "destination_city": "Ranchi",
            "departure_terminal": "Jodhpur Airport",
            "arrival_terminal": "Birsa Munda Airport",
            "departure_datetime": "2026-11-20T11:00:00+05:30",
            "arrival_datetime": "2026-11-20T15:30:00+05:30",
            "price": 7500.0,
            "status": "Cancelled",
        }
    ]
    # 1. Budget too low: no replacement routes exist under Rs 200
    recovered_budget = recover_remaining_journey(itinerary, max_budget=200.0, df=transport_df)
    assert recovered_budget == []

    # 2. Isolated network: dataset containing only cancelled service
    isolated_csv = tmp_path / "isolated.csv"
    pd.DataFrame(itinerary).to_csv(isolated_csv, index=False)
    isolated_df = load_transport_data(isolated_csv)
    recovered_isolated = recover_remaining_journey(itinerary, df=isolated_df)
    assert recovered_isolated == []


def test_13_passenger_already_reached_final_destination(base_2leg_itinerary: list[dict]):
    """Test 13: Passenger already at final destination needs no recovery."""
    disruption_info = {
        "is_disrupted": True,
        "first_affected_leg_index": 1,
        "recovery_location": "Jaipur",  # Already at final destination of base_2leg_itinerary
        "earliest_feasible_recovery_departure": "2026-11-20T16:00:00+05:30",
        "cancelled_services": [],
        "delayed_services": [],
        "missed_connections": [],
    }
    recovered = recover_remaining_journey(
        base_2leg_itinerary, disruption_info=disruption_info
    )
    assert recovered == []


def test_14_travel_crosses_midnight():
    """Test 14: Connection calculations correctly span across midnight."""
    arr = "2026-11-20T23:30:00+05:30"
    dep = "2026-11-21T01:30:00+05:30"  # 2 hours (120 minutes) later, next day
    res = check_connection(
        actual_arrival_datetime=arr,
        next_service_departure_datetime=dep,
        arrival_terminal="Same Terminal",
        departure_terminal="Same Terminal",  # Requires 45+15 = 60 min
    )
    assert res["is_feasible"] is True
    assert res["available_minutes"] == 120
    assert res["slack_minutes"] == 60


def test_15_two_terminals_in_same_city():
    """Test 15: Same terminal requires 45 min buffer; different terminal in same city requires 90 min."""
    arr = "2026-11-20T10:00:00+05:30"
    dep = "2026-11-20T11:15:00+05:30"  # 75 min available

    same_term_res = check_connection(
        actual_arrival_datetime=arr,
        next_service_departure_datetime=dep,
        arrival_terminal="Delhi T3",
        departure_terminal="Delhi T3",
    )
    assert same_term_res["is_feasible"] is True
    assert same_term_res["same_terminal"] is True

    diff_term_res = check_connection(
        actual_arrival_datetime=arr,
        next_service_departure_datetime=dep,
        arrival_terminal="Delhi T3",
        departure_terminal="New Delhi Railway Station",
    )
    assert diff_term_res["is_feasible"] is False
    assert diff_term_res["same_terminal"] is False


def test_16_missing_actual_arrival_information(base_2leg_itinerary: list[dict]):
    """Test 16: Omission of actual_arrivals falls back seamlessly to scheduled arrival."""
    disruption = detect_disruption(base_2leg_itinerary)
    assert disruption["is_disrupted"] is False
    assert disruption["delayed_services"] == []


# ---------------------------------------------------------------------------
# Negative Cases (17 - 23) & Advanced Recovery Validations
# ---------------------------------------------------------------------------


def test_17_invalid_original_itinerary_type():
    """Test 17: Non-list itinerary raises ValueError or TypeError."""
    with pytest.raises((ValueError, TypeError)):
        detect_disruption("not-a-list")  # type: ignore

    with pytest.raises((ValueError, TypeError)):
        detect_disruption([1, 2, 3])  # type: ignore


def test_18_incorrect_journey_leg_ordering():
    """Test 18: Discontinuous city chain raises ValueError."""
    bad_itinerary = [
        {
            "service_id": "L1",
            "source_city": "Delhi",
            "destination_city": "Mumbai",
            "departure_terminal": "T1",
            "arrival_terminal": "T2",
            "departure_datetime": "2026-11-20T06:00:00+05:30",
            "arrival_datetime": "2026-11-20T08:00:00+05:30",
        },
        {
            "service_id": "L2",
            "source_city": "Kolkata",  # Broken chain: Leg 0 ended in Mumbai!
            "destination_city": "Ranchi",
            "departure_terminal": "T3",
            "arrival_terminal": "T4",
            "departure_datetime": "2026-11-20T10:00:00+05:30",
            "arrival_datetime": "2026-11-20T12:00:00+05:30",
        },
    ]
    with pytest.raises(ValueError, match="Itinerary continuity broken"):
        detect_disruption(bad_itinerary)


def test_19_missing_service_id():
    """Test 19: Missing service_id in a leg raises ValueError."""
    bad_leg = {
        "source_city": "Delhi",
        "destination_city": "Jaipur",
        "departure_terminal": "T1",
        "arrival_terminal": "T2",
        "departure_datetime": "2026-11-20T06:00:00+05:30",
        "arrival_datetime": "2026-11-20T08:00:00+05:30",
    }
    with pytest.raises(ValueError, match="missing mandatory field: 'service_id'"):
        detect_disruption([bad_leg])


def test_20_unknown_current_location(base_2leg_itinerary: list[dict]):
    """Test 20: Blank city in itinerary raises ValueError."""
    corrupted_itinerary = [
        base_2leg_itinerary[0].copy(),
        base_2leg_itinerary[1].copy(),
    ]
    corrupted_itinerary[0]["destination_city"] = "   "
    with pytest.raises(ValueError, match="missing mandatory field: 'destination_city'"):
        detect_disruption(corrupted_itinerary)


def test_21_invalid_actual_arrival_datetime(base_2leg_itinerary: list[dict]):
    """Test 21: Unparseable or timezone-naive actual arrival raises ValueError."""
    with pytest.raises(ValueError, match="Invalid earliest_departure format"):
        detect_disruption(base_2leg_itinerary, actual_arrivals={"FL-113": "unparseable-date"})

    with pytest.raises(ValueError, match="timezone-naive"):
        detect_disruption(
            base_2leg_itinerary,
            actual_arrivals={"FL-113": "2026-11-20T14:00:00"},
        )


def test_22_empty_itinerary():
    """Test 22: Empty itinerary list raises ValueError."""
    with pytest.raises(ValueError, match="non-empty list"):
        detect_disruption([])

    with pytest.raises(ValueError, match="non-empty list"):
        recover_remaining_journey([])


def test_23_exceeds_maximum_three_legs():
    """Test 23: Itinerary with more than 3 legs is rejected."""
    four_legs = [
        {
            "service_id": f"L{i}",
            "source_city": f"City{i}",
            "destination_city": f"City{i+1}",
            "departure_terminal": "T1",
            "arrival_terminal": "T2",
            "departure_datetime": f"2026-11-20T0{i*2+1}:00:00+05:30",
            "arrival_datetime": f"2026-11-20T0{i*2+2}:00:00+05:30",
        }
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="cannot exceed three legs"):
        detect_disruption(four_legs)


def test_recovery_string_budget_and_invalid_budget(
    base_2leg_itinerary: list[dict], transport_df: pd.DataFrame
):
    """Test recovery handles numeric string budgets and rejects invalid/negative budgets."""
    actuals = {"FL-113": "2026-11-20T14:30:00+05:30"}

    # String budget "5000"
    routes = recover_remaining_journey(
        base_2leg_itinerary, actual_arrivals=actuals, max_budget="5000", df=transport_df
    )
    for r in routes:
        assert r["total_price"] <= 5000.0

    # Non-numeric budget raises ValueError
    with pytest.raises(ValueError, match="max_budget must be a valid numeric value"):
        recover_remaining_journey(
            base_2leg_itinerary, actual_arrivals=actuals, max_budget="free", df=transport_df
        )

    # Negative budget raises ValueError
    with pytest.raises(ValueError, match="max_budget must be strictly positive"):
        recover_remaining_journey(
            base_2leg_itinerary, actual_arrivals=actuals, max_budget=-50, df=transport_df
        )


def test_invalid_boarding_buffer():
    """Test non-numeric or negative boarding buffer in check_connection raises ValueError."""
    with pytest.raises(ValueError, match="boarding_buffer_minutes cannot be negative"):
        check_connection(
            "2026-11-20T10:00:00+05:30",
            "2026-11-20T12:00:00+05:30",
            "T1",
            "T1",
            boarding_buffer_minutes=-10,
        )

    with pytest.raises(ValueError, match="boarding_buffer_minutes must be an integer"):
        check_connection(
            "2026-11-20T10:00:00+05:30",
            "2026-11-20T12:00:00+05:30",
            "T1",
            "T1",
            boarding_buffer_minutes="fifteen",  # type: ignore
        )


def test_recovery_dataframe_validation(base_2leg_itinerary: list[dict]):
    """Test recovery validates df parameter."""
    actuals = {"FL-113": "2026-11-20T14:30:00+05:30"}

    # Not a DataFrame
    with pytest.raises(ValueError, match="df must be a valid pandas DataFrame"):
        recover_remaining_journey(
            base_2leg_itinerary, actual_arrivals=actuals, df="not a df"  # type: ignore
        )

    # Empty DataFrame
    empty_df = pd.DataFrame()
    assert (
        recover_remaining_journey(base_2leg_itinerary, actual_arrivals=actuals, df=empty_df)
        == []
    )
