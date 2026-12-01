"""tests/test_routes.py - Automated tests for Phase 2 Multimodal Route Search Engine.

Covers:
1. A direct route.
2. A valid one-stop route.
3. A route with insufficient transfer time (rejected).
4. A cancelled service (rejected).
5. A journey exceeding the budget (rejected).
6. A route crossing midnight (handled properly).
7. A route where no service exists (empty list returned).
8. Cross-mode connections (Flight + Train, Train + Bus, etc.).
9. Input validation and edge cases (empty strings, same city, negative budget, timezone naive,
   string budgets, bad types, empty dataframe, datetime objects).
"""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from tools import find_connecting_routes, find_direct_routes, load_transport_data

# ---------------------------------------------------------------------------
# Fixture: Loaded Transport Dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def transport_df() -> pd.DataFrame:
    """Load the verified simulated dataset once for test module efficiency."""
    return load_transport_data(Path("data/transport.csv"))


# ---------------------------------------------------------------------------
# Core Required Test Cases
# ---------------------------------------------------------------------------


def test_1_direct_route(transport_df: pd.DataFrame):
    """Test 1: Find valid direct routes between Delhi and Mumbai."""
    routes = find_direct_routes(
        source="Delhi",
        destination="Mumbai",
        earliest_departure="2026-11-20T05:00:00+05:30",
        df=transport_df,
    )
    assert len(routes) > 0, "Expected direct routes between Delhi and Mumbai."
    for r in routes:
        assert r["route_type"] == "Direct"
        assert r["transfers"] == 0
        assert r["source_city"] == "Delhi"
        assert r["destination_city"] == "Mumbai"
        assert len(r["legs"]) == 1
        assert r["legs"][0]["status"] != "Cancelled"
        assert r["arrival_datetime"] > r["departure_datetime"]
        assert r["total_duration_minutes"] > 0
        assert r["total_price"] > 0


def test_2_valid_one_stop_connecting_route(transport_df: pd.DataFrame):
    """Test 2: Find valid one-stop connecting routes between Ranchi and Jaipur."""
    routes = find_connecting_routes(
        source="Ranchi",
        destination="Jaipur",
        earliest_departure="2026-11-20T06:00:00+05:30",
        df=transport_df,
    )
    assert len(routes) > 0, "Expected connecting routes from Ranchi to Jaipur (e.g. via Delhi)."
    for r in routes:
        assert r["route_type"] == "Connecting"
        assert r["transfers"] == 1
        assert r["source_city"] == "Ranchi"
        assert r["destination_city"] == "Jaipur"
        assert len(r["legs"]) == 2

        leg1, leg2 = r["legs"][0], r["legs"][1]
        assert leg1["destination_city"] == leg2["source_city"]
        assert leg1["status"] != "Cancelled"
        assert leg2["status"] != "Cancelled"
        assert leg2["departure_datetime"] > leg1["arrival_datetime"]
        assert r["layover_minutes"] >= 45
        assert r["total_price"] == leg1["price"] + leg2["price"]
        assert r["arrival_datetime"] == leg2["arrival_datetime"]


def test_3_insufficient_transfer_time_rejected(transport_df: pd.DataFrame, tmp_path: Path):
    """Test 3: Reject connections that do not meet the minimum required transfer time."""
    tight_data = [
        {
            "service_id": "TEST-1",
            "operator": "Test Operator",
            "transport_mode": "Flight",
            "source_city": "CityA",
            "destination_city": "CityB",
            "departure_terminal": "Term1",
            "arrival_terminal": "Term1",
            "departure_datetime": "2026-11-20T06:00:00+05:30",
            "arrival_datetime": "2026-11-20T08:00:00+05:30",
            "price": 1000.0,
            "status": "On Time",
        },
        {
            "service_id": "TEST-2",
            "operator": "Test Operator",
            "transport_mode": "Train",
            "source_city": "CityB",
            "destination_city": "CityC",
            "departure_terminal": "Term2",  # Different terminal: requires 90 min
            "arrival_terminal": "Term3",
            "departure_datetime": "2026-11-20T08:20:00+05:30",  # Only 20 minutes layover!
            "arrival_datetime": "2026-11-20T12:00:00+05:30",
            "price": 500.0,
            "status": "On Time",
        },
    ]
    csv_file = tmp_path / "tight.csv"
    pd.DataFrame(tight_data).to_csv(csv_file, index=False)
    custom_df = load_transport_data(csv_file)

    routes = find_connecting_routes(
        source="CityA",
        destination="CityC",
        earliest_departure="2026-11-20T05:00:00+05:30",
        df=custom_df,
    )
    assert len(routes) == 0, "Connection with only 20 min layover must be rejected."


def test_4_cancelled_service_rejected(transport_df: pd.DataFrame):
    """Test 4: Verify that cancelled services are never returned."""
    direct_routes = find_direct_routes(
        source="Delhi",
        destination="Mumbai",
        earliest_departure="2026-11-20T19:00:00+05:30",
        df=transport_df,
    )
    for r in direct_routes:
        for leg in r["legs"]:
            assert leg["service_id"] != "FL-104", "Cancelled service FL-104 must not be in results."
            assert leg["status"] != "Cancelled"

    connecting_routes = find_connecting_routes(
        source="Ranchi",
        destination="Jaipur",
        earliest_departure="2026-11-20T05:00:00+05:30",
        df=transport_df,
    )
    for r in connecting_routes:
        for leg in r["legs"]:
            assert leg["status"] != "Cancelled", "Connecting route must not contain cancelled legs."


def test_5_journey_exceeding_budget_rejected(transport_df: pd.DataFrame):
    """Test 5: Verify that services exceeding maximum budget are excluded."""
    cheap_directs = find_direct_routes(
        source="Delhi",
        destination="Mumbai",
        earliest_departure="2026-11-20T05:00:00+05:30",
        max_budget=1500.0,
        df=transport_df,
    )
    assert len(cheap_directs) > 0, "Expected train options under Rs 1500."
    for r in cheap_directs:
        assert r["total_price"] <= 1500.0
        assert r["legs"][0]["transport_mode"] != "Flight"

    cheap_connecting = find_connecting_routes(
        source="Ranchi",
        destination="Jaipur",
        earliest_departure="2026-11-20T05:00:00+05:30",
        max_budget=2000.0,
        df=transport_df,
    )
    for r in cheap_connecting:
        assert r["total_price"] <= 2000.0


def test_6_route_crossing_midnight_overnight(transport_df: pd.DataFrame):
    """Test 6: Verify overnight journeys crossing midnight calculate correct arrival and duration."""
    routes = find_direct_routes(
        source="Delhi",
        destination="Mumbai",
        earliest_departure="2026-11-20T16:00:00+05:30",
        df=transport_df,
    )
    overnight_routes = [
        r for r in routes if r["arrival_datetime"].date() > r["departure_datetime"].date()
    ]
    assert len(overnight_routes) > 0, "Expected overnight direct routes from Delhi to Mumbai."

    for r in overnight_routes:
        assert r["arrival_datetime"] > r["departure_datetime"]
        assert r["total_duration_minutes"] >= 600


def test_7_no_service_exists(transport_df: pd.DataFrame):
    """Test 7: Isolated route where no valid service exists returns an empty list."""
    direct_routes = find_direct_routes(
        source="Jodhpur",
        destination="Ranchi",
        earliest_departure="2026-11-20T05:00:00+05:30",
        df=transport_df,
    )
    assert direct_routes == [], "Expected empty list when only service is cancelled."


# ---------------------------------------------------------------------------
# Cross-Mode and Advanced Scenario Tests
# ---------------------------------------------------------------------------


def test_cross_mode_combinations_supported(transport_df: pd.DataFrame):
    """Verify connecting routes produce multi-modal combinations (Flight+Train, Train+Bus, etc.)."""
    routes = find_connecting_routes(
        source="Ranchi",
        destination="Jaipur",
        earliest_departure="2026-11-20T05:00:00+05:30",
        df=transport_df,
    )
    mode_combos = {
        (r["legs"][0]["transport_mode"], r["legs"][1]["transport_mode"]) for r in routes
    }
    assert len(mode_combos) > 1, f"Expected multimodal diversity, found combos: {mode_combos}"


def test_custom_transfer_rules(transport_df: pd.DataFrame):
    """Verify that passing custom transfer rules correctly restricts layover time."""
    strict_rules = {"same_terminal_minutes": 300, "different_terminal_minutes": 300}
    strict_routes = find_connecting_routes(
        source="Ranchi",
        destination="Jaipur",
        earliest_departure="2026-11-20T05:00:00+05:30",
        transfer_rules=strict_rules,
        df=transport_df,
    )
    for r in strict_routes:
        assert r["layover_minutes"] >= 300


# ---------------------------------------------------------------------------
# Input Validation & Negative Cases
# ---------------------------------------------------------------------------


def test_empty_or_whitespace_cities(transport_df: pd.DataFrame):
    """Verify empty, non-string, or whitespace city inputs raise ValueError."""
    with pytest.raises(ValueError, match="Source city must be a non-empty string"):
        find_direct_routes("", "Mumbai", "2026-11-20T06:00:00+05:30", df=transport_df)

    with pytest.raises(ValueError, match="Destination city must be a non-empty string"):
        find_connecting_routes("Delhi", "   ", "2026-11-20T06:00:00+05:30", df=transport_df)

    with pytest.raises(ValueError, match="Source city must be a non-empty string"):
        find_direct_routes(True, "Mumbai", "2026-11-20T06:00:00+05:30", df=transport_df)  # type: ignore


def test_same_source_and_destination_city(transport_df: pd.DataFrame):
    """Verify identical source and destination raises ValueError."""
    with pytest.raises(ValueError, match="cannot be identical"):
        find_direct_routes("Delhi", "Delhi", "2026-11-20T06:00:00+05:30", df=transport_df)

    with pytest.raises(ValueError, match="cannot be identical"):
        find_connecting_routes("Mumbai", "mumbai", "2026-11-20T06:00:00+05:30", df=transport_df)


def test_negative_or_zero_budget(transport_df: pd.DataFrame):
    """Verify non-positive budget raises ValueError."""
    with pytest.raises(ValueError, match="max_budget must be strictly positive"):
        find_direct_routes(
            "Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", max_budget=-100, df=transport_df
        )

    with pytest.raises(ValueError, match="max_budget must be strictly positive"):
        find_connecting_routes(
            "Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", max_budget=0, df=transport_df
        )


def test_non_numeric_budget_rejected(transport_df: pd.DataFrame):
    """Verify non-numeric budget string raises ValueError."""
    with pytest.raises(ValueError, match="max_budget must be a valid numeric value"):
        find_direct_routes(
            "Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", max_budget="free", df=transport_df
        )


def test_valid_string_budget_accepted(transport_df: pd.DataFrame):
    """Verify numeric string budget (e.g. '5000') is accepted and converted."""
    routes = find_direct_routes(
        "Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", max_budget="2000", df=transport_df
    )
    for r in routes:
        assert r["total_price"] <= 2000.0


def test_timezone_naive_earliest_departure(transport_df: pd.DataFrame):
    """Verify timezone-naive datetime string raises ValueError."""
    with pytest.raises(ValueError, match="timezone-naive"):
        find_direct_routes(
            "Delhi", "Mumbai", "2026-11-20T06:00:00", df=transport_df  # Missing timezone offset
        )


def test_invalid_type_earliest_departure(transport_df: pd.DataFrame):
    """Verify invalid collection type for earliest_departure raises TypeError or ValueError."""
    with pytest.raises((TypeError, ValueError), match="earliest_departure must be a valid datetime"):
        find_direct_routes("Delhi", "Mumbai", [1, 2, 3], df=transport_df)  # type: ignore

    with pytest.raises(ValueError, match="earliest_departure cannot be None"):
        find_direct_routes("Delhi", "Mumbai", None, df=transport_df)  # type: ignore


def test_datetime_object_earliest_departure(transport_df: pd.DataFrame):
    """Verify Python datetime object with timezone is handled correctly."""
    dt = datetime(2026, 11, 20, 6, 0, tzinfo=UTC)
    routes = find_direct_routes("Delhi", "Mumbai", dt, df=transport_df)
    assert len(routes) > 0


def test_empty_dataframe_returns_empty_list():
    """Verify passing an empty DataFrame returns an empty list without crashing."""
    empty_df = pd.DataFrame()
    assert (
        find_direct_routes("Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", df=empty_df) == []
    )
    assert (
        find_connecting_routes("Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", df=empty_df)
        == []
    )


def test_invalid_dataframe_type():
    """Verify passing non-DataFrame raises ValueError."""
    with pytest.raises(ValueError, match="df must be a valid pandas DataFrame"):
        find_direct_routes(
            "Delhi", "Mumbai", "2026-11-20T06:00:00+05:30", df="not-a-df"  # type: ignore
        )


def test_invalid_max_layover_hours(transport_df: pd.DataFrame):
    """Verify non-positive or non-numeric max_layover_hours raises ValueError."""
    with pytest.raises(ValueError, match="max_layover_hours must be strictly positive"):
        find_connecting_routes(
            "Delhi",
            "Jaipur",
            "2026-11-20T06:00:00+05:30",
            max_layover_hours=-5,
            df=transport_df,
        )


def test_invalid_transfer_rules(transport_df: pd.DataFrame):
    """Verify invalid or non-numeric transfer rule values raise ValueError."""
    with pytest.raises(ValueError, match="Transfer rule .* must have a numeric minute value"):
        find_connecting_routes(
            "Delhi",
            "Jaipur",
            "2026-11-20T06:00:00+05:30",
            transfer_rules={"same_terminal_minutes": "quick"},
            df=transport_df,
        )


def test_no_intermediate_looping(transport_df: pd.DataFrame):
    """Verify connecting routes never visit source or destination as intermediate stop."""
    routes = find_connecting_routes(
        source="Delhi",
        destination="Jaipur",
        earliest_departure="2026-11-20T05:00:00+05:30",
        df=transport_df,
    )
    for r in routes:
        intermediate = r["intermediate_city"].lower()
        assert intermediate != "delhi", "Intermediate city cannot be the source."
        assert intermediate != "jaipur", "Intermediate city cannot be the destination."
