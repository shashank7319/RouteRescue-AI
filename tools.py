"""tools.py - RouteRescue AI Transport Data Loading, Validation, Route Search, Disruption Recovery, and Ranking.

This module provides data loading, schema enforcement, multi-modal route search,
disruption recovery routines, and route ranking with financial cost calculations
covering Flights, Trains, Buses, and Cabs.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

# Mandatory columns required for all transport records
MANDATORY_COLUMNS = [
    "service_id",
    "operator",
    "transport_mode",
    "source_city",
    "destination_city",
    "departure_terminal",
    "arrival_terminal",
    "departure_datetime",
    "arrival_datetime",
    "price",
    "status",
]

# Supported transport modes
VALID_TRANSPORT_MODES = {"Flight", "Train", "Bus", "Cab"}

# Supported service operational statuses
VALID_STATUSES = {"On Time", "Delayed", "Cancelled"}

# Default minimum transfer times (in minutes) for connecting hubs
DEFAULT_TRANSFER_RULES = {
    "same_terminal_minutes": 45,        # e.g., staying at DEL T3 or NDLS
    "different_terminal_minutes": 90,   # e.g., DEL Airport to NDLS Railway Station
}

# Ranking constants
VALID_PREFERENCES = {"cheapest", "fastest", "balanced"}
DEFAULT_RANKING_WEIGHTS = {
    "price": 0.4,
    "duration": 0.4,
    "transfers": 0.2,
}

# Repository-relative default path and memory cache
DEFAULT_TRANSPORT_CSV = Path(__file__).resolve().parent / "data" / "transport.csv"
_CACHED_TRANSPORT_DF: pd.DataFrame | None = None


def load_transport_data(
    filepath: str | Path = "data/transport.csv",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Load and validate the multimodal transport dataset from a CSV file.

    Responsibilities:
    1. Verify file existence and load CSV with Pandas.
    2. Enforce presence of all mandatory columns.
    3. Reject empty datasets.
    4. Validate and parse ISO 8601 timezone-aware datetime values.
    5. Verify service IDs are populated and unique.
    6. Validate supported transport modes (Flight, Train, Bus, Cab).
    7. Validate service statuses (On Time, Delayed, Cancelled).
    8. Enforce positive, non-zero prices.
    9. Ensure valid, non-empty source and destination cities (reject source == destination).
    10. Verify departure and arrival terminals are non-empty.
    11. Verify that arrival occurs strictly after departure.
    12. Return a cleaned, typed DataFrame.

    Args:
        filepath: Path to the transport CSV file (str or Path).
        use_cache: Whether to use cached DataFrame for the default transport CSV.

    Returns:
        pd.DataFrame: Cleaned, validated transport DataFrame with timezone-aware datetimes.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If any validation rule, schema constraint, or data integrity check fails.
    """
    global _CACHED_TRANSPORT_DF
    path = Path(filepath)

    # Fallback to repository-relative path if cwd is different (e.g. cloud deployment)
    if not path.is_file() and (str(filepath) == "data/transport.csv" or str(filepath).endswith("transport.csv")):
        path = DEFAULT_TRANSPORT_CSV

    is_default_file = path.resolve() == DEFAULT_TRANSPORT_CSV.resolve()

    if use_cache and is_default_file and _CACHED_TRANSPORT_DF is not None:
        return _CACHED_TRANSPORT_DF.copy()

    if not path.is_file():
        raise FileNotFoundError(f"Transport dataset file not found at: {path.resolve()}")

    try:
        df = pd.read_csv(path, encoding="utf-8")
    except pd.errors.EmptyDataError:
        raise ValueError(f"The transport dataset CSV file is empty: {path}")
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Malformed CSV file or read failure at {path}: {exc}")

    # 1. Reject empty dataset (header only or 0 rows)
    if df.empty:
        raise ValueError(f"The transport dataset contains no data rows: {path}")

    # 2. Check for missing mandatory columns
    missing_cols = [col for col in MANDATORY_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing mandatory column(s) in transport dataset: {missing_cols}. "
            f"Expected all of: {MANDATORY_COLUMNS}"
        )

    # Work on a copy to avoid SettingWithCopy warnings
    cleaned_df = df.copy()

    # 3. Clean string columns (strip whitespace)
    string_cols = [
        "service_id",
        "operator",
        "transport_mode",
        "source_city",
        "destination_city",
        "departure_terminal",
        "arrival_terminal",
        "status",
    ]
    for col in string_cols:
        if cleaned_df[col].isnull().any():
            raise ValueError(f"Column '{col}' contains null or missing values.")
        # Check for empty string after stripping
        cleaned_df[col] = cleaned_df[col].astype(str).str.strip()
        if (cleaned_df[col] == "").any():
            raise ValueError(f"Column '{col}' contains blank or empty string values.")

    # 4. Validate unique service_id
    duplicate_ids = cleaned_df[cleaned_df["service_id"].duplicated()]["service_id"].tolist()
    if duplicate_ids:
        raise ValueError(f"Duplicate service_id values found: {duplicate_ids}")

    # 5. Validate transport modes
    invalid_modes = set(cleaned_df["transport_mode"]) - VALID_TRANSPORT_MODES
    if invalid_modes:
        raise ValueError(
            f"Unsupported transport mode(s) found: {invalid_modes}. "
            f"Allowed modes are: {sorted(VALID_TRANSPORT_MODES)}"
        )

    # 6. Validate status
    invalid_statuses = set(cleaned_df["status"]) - VALID_STATUSES
    if invalid_statuses:
        raise ValueError(
            f"Invalid service status value(s) found: {invalid_statuses}. "
            f"Allowed statuses are: {sorted(VALID_STATUSES)}"
        )

    # 7. Validate cities: source and destination cannot be identical
    same_city_mask = (
        cleaned_df["source_city"].str.lower() == cleaned_df["destination_city"].str.lower()
    )
    if same_city_mask.any():
        offending_rows = cleaned_df.loc[same_city_mask, ["service_id", "source_city", "destination_city"]]
        raise ValueError(
            f"Source city and destination city cannot be identical. Offending records:\n{offending_rows}"
        )

    # 8. Validate price: numeric and strictly positive (> 0)
    try:
        cleaned_df["price"] = pd.to_numeric(cleaned_df["price"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid non-numeric price found in dataset: {exc}")

    if cleaned_df["price"].isnull().any():
        raise ValueError("Missing or NaN price values detected.")

    if (cleaned_df["price"] <= 0).any():
        invalid_prices = cleaned_df[cleaned_df["price"] <= 0][["service_id", "price"]].to_dict(
            orient="records"
        )
        raise ValueError(f"Prices must be strictly greater than zero. Found: {invalid_prices}")

    # 9. Validate and parse ISO 8601 timezone-aware datetimes
    for dt_col in ["departure_datetime", "arrival_datetime"]:
        parsed_timestamps = []
        for idx, val in cleaned_df[dt_col].items():
            val_str = str(val).strip()
            try:
                ts = pd.to_datetime(val_str)
            except (ValueError, TypeError, pd.errors.OutOfBoundsDatetime) as exc:
                raise ValueError(
                    f"Invalid datetime format '{val_str}' in column '{dt_col}' at index {idx}: {exc}"
                )

            if pd.isna(ts):
                raise ValueError(f"Null or unparseable datetime value in column '{dt_col}' at index {idx}.")

            if ts.tzinfo is None:
                raise ValueError(
                    f"Datetime '{val_str}' in column '{dt_col}' at index {idx} is timezone-naive. "
                    "All datetimes must be ISO 8601 timezone-aware with UTC offset (e.g., +05:30)."
                )

            parsed_timestamps.append(ts)

        cleaned_df[dt_col] = parsed_timestamps

    # 10. Ensure arrival occurs strictly after departure
    invalid_timing = cleaned_df[cleaned_df["arrival_datetime"] <= cleaned_df["departure_datetime"]]
    if not invalid_timing.empty:
        offending = invalid_timing[
            ["service_id", "departure_datetime", "arrival_datetime"]
        ].to_dict(orient="records")
        raise ValueError(
            f"Arrival datetime must be strictly after departure datetime. Offending records: {offending}"
        )

    if is_default_file and use_cache:
        _CACHED_TRANSPORT_DF = cleaned_df.copy()

    return cleaned_df


# ---------------------------------------------------------------------------
# Phase 2: Route Search Engine Utilities
# ---------------------------------------------------------------------------


def _normalize_earliest_departure(earliest_departure: datetime | str | pd.Timestamp) -> pd.Timestamp:
    """Normalize input earliest departure value to a timezone-aware pd.Timestamp.

    Args:
        earliest_departure: Datetime object, ISO 8601 string, or pd.Timestamp.

    Returns:
        pd.Timestamp: Validated timezone-aware timestamp.

    Raises:
        TypeError: If an unsupported collection or boolean type is provided.
        ValueError: If unparseable, None, or timezone-naive.
    """
    if earliest_departure is None:
        raise ValueError("earliest_departure cannot be None.")

    if isinstance(earliest_departure, bool) or not isinstance(
        earliest_departure, (str, datetime, pd.Timestamp)
    ):
        raise TypeError(
            f"earliest_departure must be a valid datetime, ISO string, or Timestamp, got: {type(earliest_departure).__name__}"
        )

    try:
        ts = pd.to_datetime(earliest_departure)
    except (ValueError, TypeError, pd.errors.OutOfBoundsDatetime) as exc:
        raise ValueError(f"Invalid earliest_departure format '{earliest_departure}': {exc}")

    if pd.isna(ts):
        raise ValueError(f"Unparseable earliest_departure value: '{earliest_departure}'")

    if ts.tzinfo is None:
        raise ValueError(
            f"earliest_departure '{earliest_departure}' is timezone-naive. "
            "Please provide a timezone-aware ISO 8601 string or datetime (e.g. +05:30)."
        )

    return ts


def get_minimum_layover_minutes(
    leg1: dict | pd.Series,
    leg2: dict | pd.Series,
    transfer_rules: dict | None = None,
) -> int:
    """Calculate the required minimum transfer/layover time between two legs.

    Checks terminal equality and specific mode-transfer buffers.

    Args:
        leg1: Preceding travel leg (dict or Series).
        leg2: Subsequent travel leg (dict or Series).
        transfer_rules: Optional dictionary of transfer times.

    Returns:
        int: Required minimum transfer minutes.

    Raises:
        ValueError: If transfer_rules values are invalid or negative.
    """
    rules = DEFAULT_TRANSFER_RULES.copy()
    if transfer_rules:
        for k, v in transfer_rules.items():
            try:
                numeric_val = int(v)
            except (ValueError, TypeError):
                raise ValueError(f"Transfer rule '{k}' must have a numeric minute value, got: '{v}'")
            if numeric_val <= 0:
                raise ValueError(f"Transfer rule '{k}' must be strictly positive, got: {numeric_val}")
            rules[k] = numeric_val

    arr_term = str(leg1["arrival_terminal"]).strip().lower()
    dep_term = str(leg2["departure_terminal"]).strip().lower()

    # Same terminal connection
    if arr_term == dep_term:
        return rules.get("same_terminal_minutes", 45)

    # Different terminal connection
    return rules.get("different_terminal_minutes", 90)


def _row_to_leg_dict(row: pd.Series) -> dict:
    """Convert a DataFrame transport row into a standardized leg dictionary."""
    return {
        "service_id": str(row["service_id"]),
        "operator": str(row["operator"]),
        "transport_mode": str(row["transport_mode"]),
        "source_city": str(row["source_city"]),
        "destination_city": str(row["destination_city"]),
        "departure_terminal": str(row["departure_terminal"]),
        "arrival_terminal": str(row["arrival_terminal"]),
        "departure_datetime": row["departure_datetime"],
        "arrival_datetime": row["arrival_datetime"],
        "price": float(row["price"]),
        "status": str(row["status"]),
    }


def find_direct_routes(
    source: str,
    destination: str,
    earliest_departure: datetime | str | pd.Timestamp,
    max_budget: float | None = None,
    df: pd.DataFrame | None = None,
) -> list[dict]:
    """Find feasible direct services across all available transport modes.

    Filtering rules:
    - Matches source and destination city (case-insensitive).
    - Excludes cancelled services.
    - Excludes services departing before earliest_departure.
    - Excludes services exceeding max_budget (if provided).
    - Sorts results by departure time, arrival time, and price.

    Args:
        source: Origin city name.
        destination: Destination city name.
        earliest_departure: Earliest allowed departure time (timezone-aware).
        max_budget: Maximum allowed fare in INR (optional).
        df: Transport DataFrame (optional; loaded from CSV if None).

    Returns:
        list[dict]: List of direct route itineraries.

    Raises:
        ValueError: If cities are invalid, empty, or max_budget is negative/non-numeric.
    """
    if isinstance(source, bool) or not isinstance(source, str) or not source.strip():
        raise ValueError("Source city must be a non-empty string.")
    if isinstance(destination, bool) or not isinstance(destination, str) or not destination.strip():
        raise ValueError("Destination city must be a non-empty string.")

    src_clean = source.strip()
    dst_clean = destination.strip()

    if src_clean.lower() == dst_clean.lower():
        raise ValueError(f"Source and destination city cannot be identical: '{src_clean}'")

    parsed_budget: float | None = None
    if max_budget is not None:
        try:
            parsed_budget = float(max_budget)
        except (ValueError, TypeError):
            raise ValueError(f"max_budget must be a valid numeric value, got: '{max_budget}'")
        if parsed_budget <= 0:
            raise ValueError(f"max_budget must be strictly positive, got: {parsed_budget}")

    min_dep = _normalize_earliest_departure(earliest_departure)

    if df is not None:
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df must be a valid pandas DataFrame.")
        if df.empty:
            return []
    else:
        df = load_transport_data()

    # Pandas boolean filtering
    mask = (
        (df["source_city"].str.lower() == src_clean.lower())
        & (df["destination_city"].str.lower() == dst_clean.lower())
        & (df["status"] != "Cancelled")
        & (df["departure_datetime"] >= min_dep)
    )

    if parsed_budget is not None:
        mask &= df["price"] <= parsed_budget

    direct_matches = df[mask]
    routes: list[dict] = []

    for _, row in direct_matches.iterrows():
        duration_minutes = int(
            (row["arrival_datetime"] - row["departure_datetime"]).total_seconds() / 60
        )
        routes.append(
            {
                "route_type": "Direct",
                "transfers": 0,
                "source_city": row["source_city"],
                "destination_city": row["destination_city"],
                "departure_datetime": row["departure_datetime"],
                "arrival_datetime": row["arrival_datetime"],
                "total_duration_minutes": duration_minutes,
                "total_price": float(row["price"]),
                "legs": [_row_to_leg_dict(row)],
            }
        )

    # Sort chronologically by departure, arrival, then price
    routes.sort(key=lambda r: (r["departure_datetime"], r["arrival_datetime"], r["total_price"]))
    return routes


def find_connecting_routes(
    source: str,
    destination: str,
    earliest_departure: datetime | str | pd.Timestamp,
    max_budget: float | None = None,
    df: pd.DataFrame | None = None,
    transfer_rules: dict | None = None,
    max_layover_hours: float = 24.0,
) -> list[dict]:
    """Find feasible one-stop connecting journeys with two transport legs.

    Combines multi-modal transport legs (e.g. flight + train, train + bus, bus + flight).

    Filtering & Validation Rules:
    - Intermediate city must not be source or destination.
    - Both Leg 1 and Leg 2 must NOT be cancelled.
    - Leg 1 must depart on or after earliest_departure.
    - Leg 2 must depart after Leg 1 arrival + required minimum transfer time.
    - Layover cannot exceed max_layover_hours (default 24h).
    - Total journey price (Leg 1 + Leg 2) must not exceed max_budget (if set).
    - Prevents duplicate itineraries.
    - Calculates total journey cost and final arrival time.

    Args:
        source: Origin city name.
        destination: Final destination city name.
        earliest_departure: Earliest allowed departure time (timezone-aware).
        max_budget: Maximum allowed total fare in INR (optional).
        df: Transport DataFrame (optional; loaded from CSV if None).
        transfer_rules: Dict with transfer time configurations (optional).
        max_layover_hours: Maximum layover duration in hours (default 24.0).

    Returns:
        list[dict]: List of connecting route itineraries sorted by arrival time,
                    total duration, and total price.

    Raises:
        ValueError: If cities are invalid, empty, or max_budget is negative/non-numeric.
    """
    if isinstance(source, bool) or not isinstance(source, str) or not source.strip():
        raise ValueError("Source city must be a non-empty string.")
    if isinstance(destination, bool) or not isinstance(destination, str) or not destination.strip():
        raise ValueError("Destination city must be a non-empty string.")

    src_clean = source.strip()
    dst_clean = destination.strip()

    if src_clean.lower() == dst_clean.lower():
        raise ValueError(f"Source and destination city cannot be identical: '{src_clean}'")

    parsed_budget: float | None = None
    if max_budget is not None:
        try:
            parsed_budget = float(max_budget)
        except (ValueError, TypeError):
            raise ValueError(f"max_budget must be a valid numeric value, got: '{max_budget}'")
        if parsed_budget <= 0:
            raise ValueError(f"max_budget must be strictly positive, got: {parsed_budget}")

    if max_layover_hours is None:
        raise ValueError("max_layover_hours cannot be None.")
    try:
        parsed_max_layover = float(max_layover_hours)
    except (ValueError, TypeError):
        raise ValueError(f"max_layover_hours must be a numeric value, got: '{max_layover_hours}'")
    if parsed_max_layover <= 0:
        raise ValueError(f"max_layover_hours must be strictly positive, got: {parsed_max_layover}")

    min_dep = _normalize_earliest_departure(earliest_departure)

    if df is not None:
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df must be a valid pandas DataFrame.")
        if df.empty:
            return []
    else:
        df = load_transport_data()

    # Leg 1 candidates: departs from source, destination is neither source nor final destination
    mask_leg1 = (
        (df["source_city"].str.lower() == src_clean.lower())
        & (df["destination_city"].str.lower() != src_clean.lower())
        & (df["destination_city"].str.lower() != dst_clean.lower())
        & (df["status"] != "Cancelled")
        & (df["departure_datetime"] >= min_dep)
    )
    if parsed_budget is not None:
        mask_leg1 &= df["price"] < parsed_budget

    candidates_leg1 = df[mask_leg1]

    # Leg 2 candidates: arrives at destination, source is neither source nor final destination
    mask_leg2 = (
        (df["destination_city"].str.lower() == dst_clean.lower())
        & (df["source_city"].str.lower() != src_clean.lower())
        & (df["source_city"].str.lower() != dst_clean.lower())
        & (df["status"] != "Cancelled")
        & (df["departure_datetime"] > min_dep)
    )
    if parsed_budget is not None:
        mask_leg2 &= df["price"] < parsed_budget

    candidates_leg2 = df[mask_leg2]

    # Find common intermediate cities
    leg1_destinations = set(candidates_leg1["destination_city"].str.lower())
    leg2_sources = set(candidates_leg2["source_city"].str.lower())
    common_intermediate_cities = leg1_destinations.intersection(leg2_sources)

    routes: list[dict] = []
    seen_service_pairs: set[tuple[str, str]] = set()

    for intermediate_city in common_intermediate_cities:
        legs1 = candidates_leg1[
            candidates_leg1["destination_city"].str.lower() == intermediate_city
        ]
        legs2 = candidates_leg2[
            candidates_leg2["source_city"].str.lower() == intermediate_city
        ]

        for _, l1 in legs1.iterrows():
            for _, l2 in legs2.iterrows():
                pair_key = (str(l1["service_id"]), str(l2["service_id"]))
                if pair_key in seen_service_pairs:
                    continue

                # 1. Timing check: Leg 2 departs after Leg 1 arrives
                if l2["departure_datetime"] <= l1["arrival_datetime"]:
                    continue

                layover_seconds = (
                    l2["departure_datetime"] - l1["arrival_datetime"]
                ).total_seconds()
                layover_minutes = int(layover_seconds / 60)

                # 2. Minimum layover buffer check
                min_transfer_minutes = get_minimum_layover_minutes(
                    l1, l2, transfer_rules=transfer_rules
                )
                if layover_minutes < min_transfer_minutes:
                    continue

                # 3. Maximum layover buffer check
                if layover_minutes > (parsed_max_layover * 60):
                    continue

                # 4. Budget check
                total_price = float(l1["price"] + l2["price"])
                if parsed_budget is not None and total_price > parsed_budget:
                    continue

                # 5. Total journey duration
                total_duration_minutes = int(
                    (l2["arrival_datetime"] - l1["departure_datetime"]).total_seconds() / 60
                )

                seen_service_pairs.add(pair_key)
                routes.append(
                    {
                        "route_type": "Connecting",
                        "transfers": 1,
                        "source_city": l1["source_city"],
                        "intermediate_city": l1["destination_city"],
                        "destination_city": l2["destination_city"],
                        "departure_datetime": l1["departure_datetime"],
                        "arrival_datetime": l2["arrival_datetime"],
                        "total_duration_minutes": total_duration_minutes,
                        "layover_minutes": layover_minutes,
                        "total_price": total_price,
                        "legs": [_row_to_leg_dict(l1), _row_to_leg_dict(l2)],
                    }
                )

    # Sort connecting routes by final arrival time, total duration, then price
    routes.sort(
        key=lambda r: (r["arrival_datetime"], r["total_duration_minutes"], r["total_price"])
    )
    return routes


# ---------------------------------------------------------------------------
# Phase 3: Missed Connection Detection and Journey Recovery
# ---------------------------------------------------------------------------


def check_connection(
    actual_arrival_datetime: datetime | str | pd.Timestamp,
    next_service_departure_datetime: datetime | str | pd.Timestamp,
    arrival_terminal: str,
    departure_terminal: str,
    boarding_buffer_minutes: int = 15,
    transfer_rules: dict | None = None,
) -> dict:
    """Determine whether a passenger can feasibly make an onward connection.

    Calculates the available gap between actual arrival and onward departure,
    and compares it to the minimum required terminal transfer time plus boarding buffer.

    Args:
        actual_arrival_datetime: Actual or updated arrival time at the connecting hub.
        next_service_departure_datetime: Scheduled departure time of the onward service.
        arrival_terminal: Arrival terminal/station name.
        departure_terminal: Departure terminal/station name.
        boarding_buffer_minutes: Buffer required for gate/platform closure (default 15 min).
        transfer_rules: Optional terminal transfer time lookup dictionary.

    Returns:
        dict: Detailed connection feasibility report including available minutes,
              required transfer minutes, boarding buffer, and slack minutes.

    Raises:
        ValueError: If datetimes are invalid, unparseable, naive, or buffer is negative.
    """
    try:
        boarding_buffer = int(boarding_buffer_minutes)
    except (ValueError, TypeError):
        raise ValueError(
            f"boarding_buffer_minutes must be an integer, got: '{boarding_buffer_minutes}'"
        )
    if boarding_buffer < 0:
        raise ValueError(f"boarding_buffer_minutes cannot be negative: {boarding_buffer}")

    arr_dt = _normalize_earliest_departure(actual_arrival_datetime)
    dep_dt = _normalize_earliest_departure(next_service_departure_datetime)

    arr_term = str(arrival_terminal).strip().lower()
    dep_term = str(departure_terminal).strip().lower()

    rules = DEFAULT_TRANSFER_RULES.copy()
    if transfer_rules:
        for k, v in transfer_rules.items():
            rules[k] = int(v)

    same_terminal = arr_term == dep_term
    transfer_minutes = (
        rules.get("same_terminal_minutes", 45)
        if same_terminal
        else rules.get("different_terminal_minutes", 90)
    )

    total_required_minutes = transfer_minutes + boarding_buffer
    available_minutes = int((dep_dt - arr_dt).total_seconds() / 60)
    slack_minutes = available_minutes - total_required_minutes
    is_feasible = slack_minutes >= 0

    return {
        "is_feasible": is_feasible,
        "available_minutes": available_minutes,
        "required_transfer_minutes": transfer_minutes,
        "boarding_buffer_minutes": boarding_buffer,
        "total_required_minutes": total_required_minutes,
        "slack_minutes": slack_minutes,
        "same_terminal": same_terminal,
    }


def validate_itinerary(itinerary: list[dict]) -> None:
    """Validate schema, continuity, and bounds of an original passenger itinerary.

    Enforces:
    - Must be a non-empty list of dictionaries.
    - Maximum 3 legs per journey.
    - All mandatory fields present and non-empty.
    - Spatial continuity (leg i arrival city == leg i+1 departure city).
    - Temporal order (leg i arrival strictly before leg i+1 departure).

    Args:
        itinerary: List of travel leg dictionaries.

    Raises:
        TypeError: If leg elements are not dictionaries.
        ValueError: If the itinerary violates schema, order, or size rules.
    """
    if not isinstance(itinerary, list) or not itinerary:
        raise ValueError("Itinerary must be a non-empty list of travel legs.")

    if len(itinerary) > 3:
        raise ValueError(
            f"Original itinerary cannot exceed three legs. Provided: {len(itinerary)}"
        )

    required_keys = [
        "service_id",
        "source_city",
        "destination_city",
        "departure_terminal",
        "arrival_terminal",
        "departure_datetime",
        "arrival_datetime",
    ]

    for i, leg in enumerate(itinerary):
        if not isinstance(leg, dict):
            raise TypeError(f"Leg at index {i} must be a dictionary, got: {type(leg).__name__}")

        for k in required_keys:
            if k not in leg or leg[k] is None or (isinstance(leg[k], str) and not leg[k].strip()):
                raise ValueError(f"Leg at index {i} is missing mandatory field: '{k}'")

        # Validate datetime values within leg
        dep_dt = _normalize_earliest_departure(leg["departure_datetime"])
        arr_dt = _normalize_earliest_departure(leg["arrival_datetime"])
        if arr_dt <= dep_dt:
            raise ValueError(
                f"Leg at index {i} arrival '{arr_dt}' must be strictly after departure '{dep_dt}'."
            )

    # Validate multi-leg chain continuity
    for i in range(len(itinerary) - 1):
        curr_dst = str(itinerary[i]["destination_city"]).strip().lower()
        next_src = str(itinerary[i + 1]["source_city"]).strip().lower()
        if curr_dst != next_src:
            raise ValueError(
                f"Itinerary continuity broken between leg {i} destination ('{itinerary[i]['destination_city']}') "
                f"and leg {i + 1} source ('{itinerary[i + 1]['source_city']}')."
            )

        curr_arr = _normalize_earliest_departure(itinerary[i]["arrival_datetime"])
        next_dep = _normalize_earliest_departure(itinerary[i + 1]["departure_datetime"])
        if next_dep <= curr_arr:
            raise ValueError(
                f"Scheduled departure of leg {i + 1} ('{next_dep}') must be after scheduled arrival of leg {i} ('{curr_arr}')."
            )


def detect_disruption(
    itinerary: list[dict],
    actual_arrivals: dict[str, str | datetime | pd.Timestamp] | None = None,
    service_statuses: dict[str, str] | None = None,
    boarding_buffer_minutes: int = 15,
    transfer_rules: dict | None = None,
) -> dict:
    """Identify cancellations, delayed arrivals, and missed onward connections across an itinerary.

    Determines:
    - Whether disruption occurred (`is_disrupted`).
    - Cancelled services list.
    - Delayed services list.
    - Detailed list of missed connections.
    - The first affected journey leg index.
    - The passenger's exact recovery location.
    - Earliest feasible recovery departure datetime.

    Args:
        itinerary: Validated list of up to 3 travel legs.
        actual_arrivals: Optional mapping of service_id to actual arrival timestamp.
        service_statuses: Optional live status mapping of service_id to status string.
        boarding_buffer_minutes: Minutes required before departure for boarding (default 15).
        transfer_rules: Optional dictionary of transfer times.

    Returns:
        dict: Complete disruption diagnosis report.

    Raises:
        ValueError: If itinerary or arrival datetimes are invalid.
    """
    validate_itinerary(itinerary)

    actual_arrivals_map: dict[str, pd.Timestamp] = {}
    if actual_arrivals:
        for s_id, dt_val in actual_arrivals.items():
            actual_arrivals_map[str(s_id)] = _normalize_earliest_departure(dt_val)

    statuses_map: dict[str, str] = {}
    if service_statuses:
        for s_id, st_val in service_statuses.items():
            statuses_map[str(s_id)] = str(st_val).strip()

    cancelled_services: list[str] = []
    delayed_services: list[dict] = []
    missed_connections: list[dict] = []

    # Check for delays and cancellations across all legs
    for i, leg in enumerate(itinerary):
        s_id = str(leg["service_id"])
        status = statuses_map.get(s_id, leg.get("status", "On Time"))
        if status == "Cancelled":
            cancelled_services.append(s_id)

        sched_arr = _normalize_earliest_departure(leg["arrival_datetime"])
        act_arr = actual_arrivals_map.get(s_id, sched_arr)
        if act_arr > sched_arr:
            delay_mins = int((act_arr - sched_arr).total_seconds() / 60)
            delayed_services.append(
                {
                    "service_id": s_id,
                    "scheduled_arrival": sched_arr,
                    "actual_arrival": act_arr,
                    "delay_minutes": delay_mins,
                }
            )

    # Case 1: First leg is cancelled before passenger embarks
    first_id = str(itinerary[0]["service_id"])
    first_status = statuses_map.get(first_id, itinerary[0].get("status", "On Time"))
    if first_status == "Cancelled":
        return {
            "is_disrupted": True,
            "first_affected_leg_index": 0,
            "disruption_type": "First Leg Cancelled",
            "recovery_location": str(itinerary[0]["source_city"]),
            "earliest_feasible_recovery_departure": _normalize_earliest_departure(
                itinerary[0]["departure_datetime"]
            ),
            "cancelled_services": cancelled_services,
            "delayed_services": delayed_services,
            "missed_connections": [],
        }

    # Case 2: Multi-leg connections
    for i in range(len(itinerary) - 1):
        leg_curr = itinerary[i]
        leg_next = itinerary[i + 1]

        curr_id = str(leg_curr["service_id"])
        next_id = str(leg_next["service_id"])

        curr_sched_arr = _normalize_earliest_departure(leg_curr["arrival_datetime"])
        curr_act_arr = actual_arrivals_map.get(curr_id, curr_sched_arr)

        next_status = statuses_map.get(next_id, leg_next.get("status", "On Time"))

        # Intermediate leg cancelled
        if next_status == "Cancelled":
            return {
                "is_disrupted": True,
                "first_affected_leg_index": i + 1,
                "disruption_type": "Onward Leg Cancelled",
                "recovery_location": str(leg_curr["destination_city"]),
                "earliest_feasible_recovery_departure": curr_act_arr,
                "cancelled_services": cancelled_services,
                "delayed_services": delayed_services,
                "missed_connections": [],
            }

        # Check connection timing
        next_dep = _normalize_earliest_departure(leg_next["departure_datetime"])
        conn_check = check_connection(
            actual_arrival_datetime=curr_act_arr,
            next_service_departure_datetime=next_dep,
            arrival_terminal=str(leg_curr["arrival_terminal"]),
            departure_terminal=str(leg_next["departure_terminal"]),
            boarding_buffer_minutes=boarding_buffer_minutes,
            transfer_rules=transfer_rules,
        )

        if not conn_check["is_feasible"]:
            missed_info = {
                "preceding_service_id": curr_id,
                "missed_service_id": next_id,
                "transfer_city": str(leg_curr["destination_city"]),
                "actual_arrival": curr_act_arr,
                "next_departure": next_dep,
                "available_minutes": conn_check["available_minutes"],
                "required_minutes": conn_check["total_required_minutes"],
                "shortfall_minutes": abs(conn_check["slack_minutes"]),
            }
            missed_connections.append(missed_info)

            return {
                "is_disrupted": True,
                "first_affected_leg_index": i + 1,
                "disruption_type": "Missed Connection",
                "recovery_location": str(leg_curr["destination_city"]),
                "earliest_feasible_recovery_departure": curr_act_arr,
                "cancelled_services": cancelled_services,
                "delayed_services": delayed_services,
                "missed_connections": missed_connections,
            }

    # Case 3: No disruption
    return {
        "is_disrupted": False,
        "first_affected_leg_index": None,
        "disruption_type": None,
        "recovery_location": None,
        "earliest_feasible_recovery_departure": None,
        "cancelled_services": cancelled_services,
        "delayed_services": delayed_services,
        "missed_connections": [],
    }


def recover_remaining_journey(
    itinerary: list[dict],
    disruption_info: dict | None = None,
    actual_arrivals: dict[str, str | datetime | pd.Timestamp] | None = None,
    service_statuses: dict[str, str] | None = None,
    max_budget: float | None = None,
    df: pd.DataFrame | None = None,
    transfer_rules: dict | None = None,
    boarding_buffer_minutes: int = 15,
) -> list[dict]:
    """Recover the remaining journey from the passenger's current disruption location.

    Prioritizes preserving subsequent onward original bookings when feasible,
    and also discovers full replacements (direct or one-stop) to the final destination.

    Args:
        itinerary: Original passenger itinerary of up to 3 legs.
        disruption_info: Optional precomputed disruption diagnosis.
        actual_arrivals: Optional actual arrival mapping.
        service_statuses: Optional live status mapping.
        max_budget: Maximum allowed budget for replacement legs.
        df: Transport DataFrame (loaded if None).
        transfer_rules: Optional dictionary of transfer times.
        boarding_buffer_minutes: Minutes required for boarding (default 15).

    Returns:
        list[dict]: Ranked list of recovered itineraries.

    Raises:
        ValueError: If itinerary or parameters are invalid.
    """
    if disruption_info is None:
        disruption_info = detect_disruption(
            itinerary,
            actual_arrivals=actual_arrivals,
            service_statuses=service_statuses,
            boarding_buffer_minutes=boarding_buffer_minutes,
            transfer_rules=transfer_rules,
        )

    # If no disruption detected, no recovery needed
    if not disruption_info["is_disrupted"]:
        return []

    recovery_location = disruption_info["recovery_location"]
    earliest_dep = disruption_info["earliest_feasible_recovery_departure"]
    affected_idx = disruption_info["first_affected_leg_index"]
    final_destination = str(itinerary[-1]["destination_city"])

    # If passenger has already reached the final destination, no recovery needed
    if recovery_location.strip().lower() == final_destination.strip().lower():
        return []

    parsed_budget: float | None = None
    if max_budget is not None:
        try:
            parsed_budget = float(max_budget)
        except (ValueError, TypeError):
            raise ValueError(f"max_budget must be a valid numeric value, got: '{max_budget}'")
        if parsed_budget <= 0:
            raise ValueError(f"max_budget must be strictly positive, got: {parsed_budget}")

    if df is not None:
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df must be a valid pandas DataFrame.")
        if df.empty:
            return []
    else:
        df = load_transport_data()

    recovered_routes: list[dict] = []
    seen_route_signatures: set[tuple[str, ...]] = set()

    # -----------------------------------------------------------------------
    # Strategy 1: Attempt to preserve subsequent original bookings
    # E.g. In a 3-leg journey where leg 1 was disrupted, can we keep leg 2?
    # -----------------------------------------------------------------------
    num_legs = len(itinerary)
    if affected_idx is not None and affected_idx < num_legs - 1:
        # Check every subsequent leg that could potentially be preserved
        for preserve_idx in range(affected_idx + 1, num_legs):
            leg_to_preserve = itinerary[preserve_idx]
            preserve_s_id = str(leg_to_preserve["service_id"])

            # Must not be cancelled
            status_map = service_statuses or {}
            if status_map.get(preserve_s_id, leg_to_preserve.get("status")) == "Cancelled":
                continue

            target_bridge_city = str(leg_to_preserve["source_city"]).strip()
            # If passenger is already at the departure city of the preserved leg
            if recovery_location.strip().lower() == target_bridge_city.lower():
                continue

            preserve_dep = _normalize_earliest_departure(leg_to_preserve["departure_datetime"])

            # Search for replacement options from recovery_location to target_bridge_city
            bridge_options: list[dict] = []

            # Direct bridge
            direct_bridges = find_direct_routes(
                source=recovery_location,
                destination=target_bridge_city,
                earliest_departure=earliest_dep,
                df=df,
            )
            bridge_options.extend(direct_bridges)

            # One-stop connecting bridge
            connecting_bridges = find_connecting_routes(
                source=recovery_location,
                destination=target_bridge_city,
                earliest_departure=earliest_dep,
                transfer_rules=transfer_rules,
                df=df,
            )
            bridge_options.extend(connecting_bridges)

            # Check which bridge options arrive in time to catch the preserved leg
            for bridge in bridge_options:
                last_bridge_leg = bridge["legs"][-1]
                conn = check_connection(
                    actual_arrival_datetime=last_bridge_leg["arrival_datetime"],
                    next_service_departure_datetime=preserve_dep,
                    arrival_terminal=str(last_bridge_leg["arrival_terminal"]),
                    departure_terminal=str(leg_to_preserve["departure_terminal"]),
                    boarding_buffer_minutes=boarding_buffer_minutes,
                    transfer_rules=transfer_rules,
                )

                if conn["is_feasible"]:
                    combined_legs = bridge["legs"] + [leg_to_preserve]
                    sig = tuple(l["service_id"] for l in combined_legs)
                    if sig in seen_route_signatures:
                        continue

                    total_price = bridge["total_price"] + float(leg_to_preserve["price"])
                    if parsed_budget is not None and total_price > parsed_budget:
                        continue

                    total_duration = int(
                        (
                            _normalize_earliest_departure(leg_to_preserve["arrival_datetime"])
                            - combined_legs[0]["departure_datetime"]
                        ).total_seconds()
                        / 60
                    )

                    seen_route_signatures.add(sig)
                    recovered_routes.append(
                        {
                            "recovery_type": "Preserved Booking",
                            "preserved_legs_count": 1,
                            "preserved_service_ids": [preserve_s_id],
                            "transfers": len(combined_legs) - 1,
                            "source_city": recovery_location,
                            "destination_city": final_destination,
                            "departure_datetime": combined_legs[0]["departure_datetime"],
                            "arrival_datetime": _normalize_earliest_departure(
                                leg_to_preserve["arrival_datetime"]
                            ),
                            "total_duration_minutes": total_duration,
                            "total_price": total_price,
                            "legs": combined_legs,
                        }
                    )

    # -----------------------------------------------------------------------
    # Strategy 2: Full replacement from recovery_location to final_destination
    # -----------------------------------------------------------------------
    direct_replacements = find_direct_routes(
        source=recovery_location,
        destination=final_destination,
        earliest_departure=earliest_dep,
        max_budget=parsed_budget,
        df=df,
    )
    for r in direct_replacements:
        sig = tuple(l["service_id"] for l in r["legs"])
        if sig not in seen_route_signatures:
            seen_route_signatures.add(sig)
            r["recovery_type"] = "Full Replacement"
            r["preserved_legs_count"] = 0
            r["preserved_service_ids"] = []
            recovered_routes.append(r)

    connecting_replacements = find_connecting_routes(
        source=recovery_location,
        destination=final_destination,
        earliest_departure=earliest_dep,
        max_budget=parsed_budget,
        df=df,
        transfer_rules=transfer_rules,
    )
    for r in connecting_replacements:
        sig = tuple(l["service_id"] for l in r["legs"])
        if sig not in seen_route_signatures:
            seen_route_signatures.add(sig)
            r["recovery_type"] = "Full Replacement"
            r["preserved_legs_count"] = 0
            r["preserved_service_ids"] = []
            recovered_routes.append(r)

    # Rank recovered routes:
    # 1. Preserved bookings first (-preserved_legs_count)
    # 2. Earliest arrival at final destination
    # 3. Lowest total price
    recovered_routes.sort(
        key=lambda r: (
            -r["preserved_legs_count"],
            r["arrival_datetime"],
            r["total_price"],
        )
    )

    return recovered_routes


# ---------------------------------------------------------------------------
# Phase 4: Route Ranking and Recovery Cost Calculator
# ---------------------------------------------------------------------------


def rank_routes(
    routes: list[dict],
    preference: str = "balanced",
    max_budget: float | None = None,
    arrival_deadline: datetime | str | pd.Timestamp | None = None,
    weights: dict | None = None,
    top_n: int = 3,
) -> list[dict]:
    """Rank feasible recovery routes based on passenger preferences.

    Hard Constraints (Filtering):
    - Rejects routes with total_price > max_budget (if specified).
    - Rejects routes with arrival_datetime > arrival_deadline (if specified).

    Ranking Strategy:
    - 'cheapest': Minimizes total_price.
      Tie-breaker: earliest arrival_datetime, shortest duration, fewest transfers.
    - 'fastest': Minimizes arrival_datetime (earliest arrival at destination).
      Tie-breaker: shortest duration, lowest total_price, fewest transfers.
    - 'balanced': Uses normalized composite score:
      score = w_price * norm_price + w_duration * norm_duration + w_transfers * norm_transfers
      Tie-breaker: total_price, arrival_datetime, duration, transfers.

    Args:
        routes: List of candidate route dictionaries.
        preference: Ranking criterion ('cheapest', 'fastest', or 'balanced').
        max_budget: Maximum allowed budget in INR (optional).
        arrival_deadline: Latest acceptable arrival datetime (optional).
        weights: Custom scoring weights for balanced mode (optional).
        top_n: Number of top recommendations to return (default 3).

    Returns:
        list[dict]: Top ranked route dictionaries.

    Raises:
        TypeError: If routes is not a list or routes contains non-dict elements.
        ValueError: If preference is invalid, routes are malformed, or weights are invalid.
    """
    if not isinstance(routes, list):
        raise TypeError("routes must be a list of dictionaries.")

    if not routes:
        return []

    pref_clean = str(preference).strip().lower()
    if pref_clean not in VALID_PREFERENCES:
        raise ValueError(
            f"Invalid preference '{preference}'. Allowed preferences are: {sorted(VALID_PREFERENCES)}"
        )

    parsed_budget: float | None = None
    if max_budget is not None:
        try:
            parsed_budget = float(max_budget)
        except (ValueError, TypeError):
            raise ValueError(f"max_budget must be a valid numeric value, got: '{max_budget}'")
        if parsed_budget <= 0:
            raise ValueError(f"max_budget must be strictly positive, got: {parsed_budget}")

    parsed_deadline: pd.Timestamp | None = None
    if arrival_deadline is not None:
        parsed_deadline = _normalize_earliest_departure(arrival_deadline)

    active_weights = DEFAULT_RANKING_WEIGHTS.copy()
    if weights is not None:
        if not isinstance(weights, dict):
            raise TypeError("weights must be a dictionary.")
        req_weight_keys = {"price", "duration", "transfers"}
        if set(weights.keys()) != req_weight_keys:
            raise ValueError(
                f"weights dictionary must contain exactly keys {req_weight_keys}, got: {set(weights.keys())}"
            )
        for k, v in weights.items():
            try:
                num_v = float(v)
            except (ValueError, TypeError):
                raise ValueError(f"Weight '{k}' must be a numeric value, got: '{v}'")
            if num_v < 0:
                raise ValueError(f"Weight '{k}' cannot be negative, got: {num_v}")
            active_weights[k] = num_v

        total_weight = sum(active_weights.values())
        if abs(total_weight - 1.0) > 1e-4:
            raise ValueError(f"Weights must sum to 1.0, got: {total_weight}")

    # Validate route structures and mandatory fields
    valid_routes: list[dict] = []
    for i, r in enumerate(routes):
        if not isinstance(r, dict):
            raise TypeError(f"Route at index {i} must be a dictionary, got: {type(r).__name__}")

        if "total_price" not in r or r["total_price"] is None:
            raise ValueError(f"Route at index {i} is missing 'total_price'.")
        try:
            r_price = float(r["total_price"])
        except (ValueError, TypeError):
            raise ValueError(f"Route at index {i} has invalid total_price: {r['total_price']}")
        if r_price < 0:
            raise ValueError(f"Route at index {i} has negative total_price: {r_price}")

        if "arrival_datetime" not in r or r["arrival_datetime"] is None:
            raise ValueError(f"Route at index {i} is missing 'arrival_datetime'.")
        r_arr = _normalize_earliest_departure(r["arrival_datetime"])

        if "departure_datetime" in r and r["departure_datetime"] is not None:
            r_dep = _normalize_earliest_departure(r["departure_datetime"])
            if r_arr <= r_dep:
                raise ValueError(f"Route at index {i} arrival must be after departure.")

        # Hard constraint filtering
        if parsed_budget is not None and r_price > parsed_budget:
            continue
        if parsed_deadline is not None and r_arr > parsed_deadline:
            continue

        route_copy = r.copy()
        route_copy["arrival_datetime"] = r_arr
        route_copy["total_price"] = r_price

        # Ensure duration and transfers are present
        if "total_duration_minutes" not in route_copy or route_copy["total_duration_minutes"] is None:
            if "departure_datetime" in route_copy and route_copy["departure_datetime"] is not None:
                dep = _normalize_earliest_departure(route_copy["departure_datetime"])
                route_copy["total_duration_minutes"] = int((r_arr - dep).total_seconds() / 60)
            else:
                route_copy["total_duration_minutes"] = 0
        else:
            route_copy["total_duration_minutes"] = int(route_copy["total_duration_minutes"])

        if "transfers" not in route_copy or route_copy["transfers"] is None:
            route_copy["transfers"] = max(0, len(route_copy.get("legs", [])) - 1)
        else:
            route_copy["transfers"] = int(route_copy["transfers"])

        valid_routes.append(route_copy)

    if not valid_routes:
        return []

    # Ranking logic
    if pref_clean == "cheapest":
        valid_routes.sort(
            key=lambda r: (
                r["total_price"],
                r["arrival_datetime"],
                r["total_duration_minutes"],
                r["transfers"],
            )
        )
    elif pref_clean == "fastest":
        valid_routes.sort(
            key=lambda r: (
                r["arrival_datetime"],
                r["total_duration_minutes"],
                r["total_price"],
                r["transfers"],
            )
        )
    elif pref_clean == "balanced":
        prices = [r["total_price"] for r in valid_routes]
        durations = [r["total_duration_minutes"] for r in valid_routes]
        transfers = [r["transfers"] for r in valid_routes]

        min_p, max_p = min(prices), max(prices)
        min_d, max_d = min(durations), max(durations)
        min_t, max_t = min(transfers), max(transfers)

        for r in valid_routes:
            norm_p = (r["total_price"] - min_p) / (max_p - min_p) if max_p > min_p else 0.0
            norm_d = (
                (r["total_duration_minutes"] - min_d) / (max_d - min_d)
                if max_d > min_d
                else 0.0
            )
            norm_t = (r["transfers"] - min_t) / (max_t - min_t) if max_t > min_t else 0.0

            score = (
                active_weights["price"] * norm_p
                + active_weights["duration"] * norm_d
                + active_weights["transfers"] * norm_t
            )
            r["balanced_score"] = round(score, 4)
            r["normalized_metrics"] = {
                "norm_price": round(norm_p, 4),
                "norm_duration": round(norm_d, 4),
                "norm_transfers": round(norm_t, 4),
            }

        valid_routes.sort(
            key=lambda r: (
                r["balanced_score"],
                r["total_price"],
                r["arrival_datetime"],
                r["total_duration_minutes"],
                r["transfers"],
            )
        )

    return valid_routes[:top_n]


def calculate_recovery_cost(
    original_journey_cost: float,
    replacement_journey_cost: float,
    confirmed_refunds: float = 0.0,
    potential_refunds: float = 0.0,
    eligible_ticket_value: float | None = None,
) -> dict:
    """Calculate the financial impact and net expenses of journey recovery.

    Distinguishes prior sunk spending from new upfront cash outlay,
    and isolates guaranteed/confirmed refunds from conditional potential claims.

    Financial Formulas:
    - upfront_amount_required = replacement_journey_cost
    - net_additional_cost = replacement_journey_cost - confirmed_refunds
    - conditional_net_expense = replacement_journey_cost - (confirmed_refunds + potential_refunds)
    - total_trip_net_cost = original_journey_cost + replacement_journey_cost - confirmed_refunds
    - conditional_total_trip_cost = original_journey_cost + replacement_journey_cost - (confirmed_refunds + potential_refunds)

    Args:
        original_journey_cost: Amount already paid for the original itinerary.
        replacement_journey_cost: Cost required to purchase the replacement service(s).
        confirmed_refunds: Legally guaranteed or already processed carrier refunds (default 0.0).
        potential_refunds: Disputed or contingent refund claims under review (default 0.0).
        eligible_ticket_value: Sunk ticket value eligible for refund (defaults to original_journey_cost).

    Returns:
        dict: Complete financial audit breakdown with exact monetary rounding.

    Raises:
        ValueError: If costs/refunds are negative, non-numeric, or refunds exceed eligible ticket value.
    """
    for name, val in [
        ("original_journey_cost", original_journey_cost),
        ("replacement_journey_cost", replacement_journey_cost),
        ("confirmed_refunds", confirmed_refunds),
        ("potential_refunds", potential_refunds),
    ]:
        try:
            num = float(val)
        except (ValueError, TypeError):
            raise ValueError(f"{name} must be a valid numeric value, got: '{val}'")
        if num < 0:
            raise ValueError(f"{name} cannot be negative: {num}")

    orig_cost = float(original_journey_cost)
    rep_cost = float(replacement_journey_cost)
    conf_ref = float(confirmed_refunds)
    pot_ref = float(potential_refunds)

    if eligible_ticket_value is not None:
        try:
            elig_val = float(eligible_ticket_value)
        except (ValueError, TypeError):
            raise ValueError(
                f"eligible_ticket_value must be a valid numeric value, got: '{eligible_ticket_value}'"
            )
        if elig_val < 0:
            raise ValueError(f"eligible_ticket_value cannot be negative: {elig_val}")
    else:
        elig_val = orig_cost

    total_refunds = conf_ref + pot_ref
    if total_refunds > elig_val + 1e-6:
        raise ValueError(
            f"Total refunds ({total_refunds:.2f}) cannot exceed eligible ticket value ({elig_val:.2f})."
        )

    upfront_required = round(rep_cost, 2)
    net_additional = round(rep_cost - conf_ref, 2)
    conditional_net = round(rep_cost - (conf_ref + pot_ref), 2)
    total_net = round(orig_cost + rep_cost - conf_ref, 2)
    conditional_total = round(orig_cost + rep_cost - (conf_ref + pot_ref), 2)

    return {
        "original_journey_cost": round(orig_cost, 2),
        "replacement_journey_cost": round(rep_cost, 2),
        "confirmed_refunds": round(conf_ref, 2),
        "potential_refunds": round(pot_ref, 2),
        "upfront_amount_required": upfront_required,
        "net_additional_cost": net_additional,
        "conditional_net_expense": conditional_net,
        "total_trip_net_cost": total_net,
        "conditional_total_trip_cost": conditional_total,
    }
