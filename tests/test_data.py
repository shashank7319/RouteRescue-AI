"""tests/test_data.py - Automated tests for RouteRescue AI transport dataset and loader.

Covers:
- Normal cases (valid dataset loading, schema, datetimes, modes)
- Edge cases (empty files, header-only, extra columns, overnight trips)
- Invalid input cases (negative/zero prices, malformed datetimes, naive datetimes,
  arrival before/equal departure, invalid modes, invalid statuses, non-existent files)
- Additional checks (row count, duplicates, field completeness, round-trip persistence)
"""

from pathlib import Path

import pandas as pd
import pytest

from tools import MANDATORY_COLUMNS, VALID_TRANSPORT_MODES, load_transport_data

# ---------------------------------------------------------------------------
# Fixtures & Sample Data Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def default_csv_path() -> Path:
    """Return path to the production simulated transport dataset."""
    return Path("data/transport.csv")


@pytest.fixture
def sample_valid_row() -> dict:
    """Return a single valid transport record as a dictionary."""
    return {
        "service_id": "FL-999",
        "operator": "IndiGo (Simulated)",
        "transport_mode": "Flight",
        "source_city": "Delhi",
        "destination_city": "Mumbai",
        "departure_terminal": "Indira Gandhi International Airport T3",
        "arrival_terminal": "Chhatrapati Shivaji Maharaj International T2",
        "departure_datetime": "2026-11-20T06:00:00+05:30",
        "arrival_datetime": "2026-11-20T08:15:00+05:30",
        "price": 5500.0,
        "status": "On Time",
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    """Helper function to write a list of record dicts to a CSV file."""
    if fieldnames is None:
        fieldnames = MANDATORY_COLUMNS
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, columns=fieldnames)
    return path


# ---------------------------------------------------------------------------
# Normal Cases
# ---------------------------------------------------------------------------


def test_load_valid_transport_data(default_csv_path: Path):
    """Verify that load_transport_data loads the primary dataset without errors."""
    df = load_transport_data(default_csv_path)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_expected_columns_present(default_csv_path: Path):
    """Verify that all mandatory columns are present in the loaded dataset."""
    df = load_transport_data(default_csv_path)
    for col in MANDATORY_COLUMNS:
        assert col in df.columns, f"Mandatory column '{col}' missing from DataFrame."


def test_supported_transport_modes(default_csv_path: Path):
    """Verify all four transport modes are supported and present in dataset."""
    df = load_transport_data(default_csv_path)
    modes_in_data = set(df["transport_mode"].unique())
    assert modes_in_data == VALID_TRANSPORT_MODES, (
        f"Expected all modes {VALID_TRANSPORT_MODES}, got {modes_in_data}"
    )


def test_datetime_parsing_and_timezone_awareness(default_csv_path: Path):
    """Verify departure and arrival datetimes are parsed as timezone-aware pd.Timestamps."""
    df = load_transport_data(default_csv_path)
    for _, row in df.iterrows():
        dep = row["departure_datetime"]
        arr = row["arrival_datetime"]
        assert isinstance(dep, pd.Timestamp)
        assert isinstance(arr, pd.Timestamp)
        assert dep.tzinfo is not None, f"Departure {dep} is missing timezone info."
        assert arr.tzinfo is not None, f"Arrival {arr} is missing timezone info."
        assert arr > dep, f"Arrival {arr} must be strictly after departure {dep}."


def test_expected_mandatory_cities_present(default_csv_path: Path):
    """Verify that all 8 required cities are represented in source or destination."""
    required_cities = {
        "Ranchi",
        "Delhi",
        "Jaipur",
        "Jodhpur",
        "Mumbai",
        "Kolkata",
        "Patna",
        "Lucknow",
    }
    df = load_transport_data(default_csv_path)
    all_cities = set(df["source_city"]).union(set(df["destination_city"]))
    missing = required_cities - all_cities
    assert not missing, f"Dataset is missing required cities: {missing}"


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


def test_empty_csv_file(tmp_path: Path):
    """Verify loading a 0-byte CSV file raises ValueError."""
    empty_file = tmp_path / "empty.csv"
    empty_file.touch()
    with pytest.raises(ValueError, match="is empty"):
        load_transport_data(empty_file)


def test_header_only_csv_file(tmp_path: Path):
    """Verify loading a CSV with headers but no data rows raises ValueError."""
    header_file = tmp_path / "header_only.csv"
    header_file.write_text(",".join(MANDATORY_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains no data rows"):
        load_transport_data(header_file)


def test_missing_required_column(tmp_path: Path, sample_valid_row: dict):
    """Verify omission of any mandatory column raises ValueError."""
    bad_file = tmp_path / "missing_col.csv"
    columns_without_price = [c for c in MANDATORY_COLUMNS if c != "price"]
    write_csv(bad_file, [sample_valid_row], fieldnames=columns_without_price)
    with pytest.raises(ValueError, match="Missing mandatory column"):
        load_transport_data(bad_file)


def test_duplicate_service_ids(tmp_path: Path, sample_valid_row: dict):
    """Verify that duplicate service_id values are rejected."""
    dup_file = tmp_path / "duplicate_ids.csv"
    row1 = sample_valid_row.copy()
    row2 = sample_valid_row.copy()
    row2["destination_city"] = "Jaipur"
    write_csv(dup_file, [row1, row2])
    with pytest.raises(ValueError, match="Duplicate service_id values found"):
        load_transport_data(dup_file)


def test_missing_price(tmp_path: Path, sample_valid_row: dict):
    """Verify missing/null price in a row raises ValueError."""
    file = tmp_path / "missing_price.csv"
    row = sample_valid_row.copy()
    row["price"] = ""
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Invalid non-numeric price|Missing or NaN price"):
        load_transport_data(file)


def test_extra_unnecessary_column(tmp_path: Path, sample_valid_row: dict):
    """Verify that extra unnecessary columns are tolerated without breaking."""
    file = tmp_path / "extra_col.csv"
    row = sample_valid_row.copy()
    row["extra_notes"] = "SIMULATED service extra metadata"
    df = pd.DataFrame([row])
    df.to_csv(file, index=False)

    loaded = load_transport_data(file)
    assert "extra_notes" in loaded.columns
    assert len(loaded) == 1


def test_empty_source_or_destination(tmp_path: Path, sample_valid_row: dict):
    """Verify empty or whitespace-only source or destination is rejected."""
    file = tmp_path / "empty_city.csv"
    row = sample_valid_row.copy()
    row["source_city"] = "   "
    write_csv(file, [row])
    with pytest.raises(ValueError, match="blank or empty string"):
        load_transport_data(file)


def test_same_source_and_destination(tmp_path: Path, sample_valid_row: dict):
    """Verify identical source and destination city raises ValueError."""
    file = tmp_path / "same_city.csv"
    row = sample_valid_row.copy()
    row["source_city"] = "Delhi"
    row["destination_city"] = "Delhi"
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Source city and destination city cannot be identical"):
        load_transport_data(file)


def test_valid_overnight_journey(tmp_path: Path, sample_valid_row: dict):
    """Verify overnight journey departing at 22:30 and arriving at 05:00 next day is valid."""
    file = tmp_path / "overnight.csv"
    row = sample_valid_row.copy()
    row["departure_datetime"] = "2026-11-20T22:30:00+05:30"
    row["arrival_datetime"] = "2026-11-21T05:00:00+05:30"
    write_csv(file, [row])
    loaded = load_transport_data(file)
    assert len(loaded) == 1
    assert loaded.iloc[0]["arrival_datetime"] > loaded.iloc[0]["departure_datetime"]


# ---------------------------------------------------------------------------
# Invalid Input Cases
# ---------------------------------------------------------------------------


def test_negative_price(tmp_path: Path, sample_valid_row: dict):
    """Verify negative price raises ValueError."""
    file = tmp_path / "negative_price.csv"
    row = sample_valid_row.copy()
    row["price"] = -500.0
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Prices must be strictly greater than zero"):
        load_transport_data(file)


def test_zero_price(tmp_path: Path, sample_valid_row: dict):
    """Verify zero price raises ValueError."""
    file = tmp_path / "zero_price.csv"
    row = sample_valid_row.copy()
    row["price"] = 0.0
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Prices must be strictly greater than zero"):
        load_transport_data(file)


def test_invalid_datetime_string(tmp_path: Path, sample_valid_row: dict):
    """Verify completely unparseable datetime string raises ValueError."""
    file = tmp_path / "bad_date.csv"
    row = sample_valid_row.copy()
    row["departure_datetime"] = "not-a-datetime-string"
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Invalid datetime format"):
        load_transport_data(file)


def test_timezone_naive_datetime(tmp_path: Path, sample_valid_row: dict):
    """Verify datetime without timezone offset raises ValueError."""
    file = tmp_path / "naive_date.csv"
    row = sample_valid_row.copy()
    row["departure_datetime"] = "2026-11-20T06:00:00"  # Missing timezone offset
    write_csv(file, [row])
    with pytest.raises(ValueError, match="timezone-naive"):
        load_transport_data(file)


def test_arrival_earlier_than_departure(tmp_path: Path, sample_valid_row: dict):
    """Verify arrival before departure raises ValueError."""
    file = tmp_path / "arr_before_dep.csv"
    row = sample_valid_row.copy()
    row["departure_datetime"] = "2026-11-20T10:00:00+05:30"
    row["arrival_datetime"] = "2026-11-20T08:00:00+05:30"
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Arrival datetime must be strictly after departure datetime"):
        load_transport_data(file)


def test_arrival_equal_to_departure(tmp_path: Path, sample_valid_row: dict):
    """Verify arrival equal to departure raises ValueError."""
    file = tmp_path / "arr_equal_dep.csv"
    row = sample_valid_row.copy()
    row["departure_datetime"] = "2026-11-20T10:00:00+05:30"
    row["arrival_datetime"] = "2026-11-20T10:00:00+05:30"
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Arrival datetime must be strictly after departure datetime"):
        load_transport_data(file)


def test_unsupported_transport_mode(tmp_path: Path, sample_valid_row: dict):
    """Verify unsupported mode (e.g. Ferry or Rocket) raises ValueError."""
    file = tmp_path / "bad_mode.csv"
    row = sample_valid_row.copy()
    row["transport_mode"] = "Rocket"
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Unsupported transport mode"):
        load_transport_data(file)


def test_invalid_service_status(tmp_path: Path, sample_valid_row: dict):
    """Verify invalid status raises ValueError."""
    file = tmp_path / "bad_status.csv"
    row = sample_valid_row.copy()
    row["status"] = "Boarding"
    write_csv(file, [row])
    with pytest.raises(ValueError, match="Invalid service status value"):
        load_transport_data(file)


def test_nonexistent_file():
    """Verify loading a missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="not found"):
        load_transport_data("data/does_not_exist.csv")


# ---------------------------------------------------------------------------
# Additional Dataset Quality & Scenario Checks
# ---------------------------------------------------------------------------


def test_dataset_row_count(default_csv_path: Path):
    """Verify row count is within target range (100 to 150 rows)."""
    df = load_transport_data(default_csv_path)
    count = len(df)
    assert 100 <= count <= 150, f"Row count {count} is outside the target 100-150 range."


def test_no_unintended_duplicate_records(default_csv_path: Path):
    """Verify dataset contains no duplicate records or duplicate service_ids."""
    df = load_transport_data(default_csv_path)
    assert not df["service_id"].duplicated().any(), "Duplicate service_id detected."
    assert not df.duplicated().any(), "Duplicate row detected."


def test_all_mandatory_fields_populated(default_csv_path: Path):
    """Verify all mandatory fields have zero null, zero NaN, and zero blank values."""
    df = load_transport_data(default_csv_path)
    for col in MANDATORY_COLUMNS:
        assert not df[col].isnull().any(), f"Column '{col}' has null values."
        if df[col].dtype == object or isinstance(df[col].iloc[0], str):
            assert not (df[col].astype(str).str.strip() == "").any(), (
                f"Column '{col}' has blank strings."
            )


def test_saved_data_matches_loaded_data(default_csv_path: Path, tmp_path: Path):
    """Verify data persistence round-trip: saved data matches loaded data."""
    original_df = load_transport_data(default_csv_path)
    temp_csv = tmp_path / "roundtrip.csv"

    # Export to CSV (formatting datetimes as ISO strings)
    export_df = original_df.copy()
    export_df["departure_datetime"] = export_df["departure_datetime"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S%z"
    )
    export_df["arrival_datetime"] = export_df["arrival_datetime"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S%z"
    )
    export_df.to_csv(temp_csv, index=False)

    reloaded_df = load_transport_data(temp_csv)

    assert len(reloaded_df) == len(original_df)
    assert list(reloaded_df.columns) == list(original_df.columns)
    assert reloaded_df["service_id"].tolist() == original_df["service_id"].tolist()
    assert (reloaded_df["price"] == original_df["price"]).all()


def test_dataset_scenario_diversity(default_csv_path: Path):
    """Verify the simulated dataset contains direct, connecting, cross-mode, overnight,
    delayed, cancelled, and isolated routes with no alternatives.
    """
    df = load_transport_data(default_csv_path)

    # 1. Status diversity: On Time, Delayed, Cancelled
    statuses = set(df["status"].unique())
    assert {"On Time", "Delayed", "Cancelled"}.issubset(statuses), (
        f"Missing required statuses. Found: {statuses}"
    )

    # 2. Modes diversity: All 4 modes
    modes = set(df["transport_mode"].unique())
    assert {"Flight", "Train", "Bus", "Cab"} == modes

    # 3. Overnight services (arrival day != departure day)
    overnight = df[df["arrival_datetime"].dt.date > df["departure_datetime"].dt.date]
    assert len(overnight) >= 5, f"Expected at least 5 overnight services, found {len(overnight)}."

    # 4. Route with no alternatives: Jodhpur -> Ranchi has only 1 service which is Cancelled
    jdh_rnc = df[(df["source_city"] == "Jodhpur") & (df["destination_city"] == "Ranchi")]
    assert len(jdh_rnc) == 1, "Expected exactly 1 service on isolated Jodhpur->Ranchi route."
    assert jdh_rnc.iloc[0]["status"] == "Cancelled", "Isolated route service should be Cancelled."
