"""tests/test_agent.py - Unit and Integration Tests for Phase 6 AI Travel Recovery Agent.

Covers:
1. Tool schemas and standalone execution:
   - check_connection
   - find_routes
   - rank_routes
   - search_refund_policy
2. Tool error handling and input resilience.
3. Agent configuration (system prompt, tool mapping, LLM initialization).
4. Agent loop termination boundaries (step limit enforcement).
5. Mocked LLM tool-calling execution and audit trail logging.
6. End-to-end recovery pipeline execution (disrupted vs non-disrupted journeys).
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall

import agent

# ---------------------------------------------------------------------------
# 1. Tool Execution & Error Handling Tests
# ---------------------------------------------------------------------------


def test_tool_definitions_and_map() -> None:
    """Verify all 4 required tools are registered in AGENT_TOOLS and TOOL_MAP."""
    tool_names = {t.name for t in agent.AGENT_TOOLS}
    expected_names = {
        "check_connection",
        "find_routes",
        "rank_routes",
        "search_refund_policy",
    }
    assert expected_names.issubset(tool_names)
    assert len(agent.TOOL_MAP) >= 4
    for name in expected_names:
        assert name in agent.TOOL_MAP


def test_check_connection_tool_feasible() -> None:
    """Test check_connection tool with generous layover time."""
    result_raw = agent.check_connection.invoke(
        {
            "actual_arrival_datetime": "2026-11-20T10:00:00+05:30",
            "next_service_departure_datetime": "2026-11-20T13:00:00+05:30",
            "arrival_terminal": "Indira Gandhi International Airport T3",
            "departure_terminal": "Indira Gandhi International Airport T3",
            "boarding_buffer_minutes": 45,
        }
    )
    result = json.loads(result_raw)
    assert result["is_feasible"] is True
    assert result["available_minutes"] == 180
    assert result["slack_minutes"] > 0


def test_check_connection_tool_infeasible() -> None:
    """Test check_connection tool when arrival is after onward departure."""
    result_raw = agent.check_connection.invoke(
        {
            "actual_arrival_datetime": "2026-11-20T16:00:00+05:30",
            "next_service_departure_datetime": "2026-11-20T15:30:00+05:30",
            "arrival_terminal": "Birsa Munda Airport",
            "departure_terminal": "New Delhi Railway Station",
            "boarding_buffer_minutes": 30,
        }
    )
    result = json.loads(result_raw)
    assert result["is_feasible"] is False
    assert result["slack_minutes"] < 0


def test_check_connection_tool_invalid_input() -> None:
    """Test check_connection tool with malformed datetime string."""
    result_raw = agent.check_connection.invoke(
        {
            "actual_arrival_datetime": "invalid-datetime-format",
            "next_service_departure_datetime": "2026-11-20T15:30:00+05:30",
            "arrival_terminal": "Terminal 1",
            "departure_terminal": "Terminal 2",
        }
    )
    result = json.loads(result_raw)
    assert "error" in result


def test_find_routes_tool_valid() -> None:
    """Test find_routes tool returns feasible candidate services."""
    result_raw = agent.find_routes.invoke(
        {
            "source": "Delhi",
            "destination": "Jaipur",
            "earliest_departure": "2026-11-20T06:00:00+05:30",
        }
    )
    result = json.loads(result_raw)
    assert "total_routes_found" in result
    assert result["total_routes_found"] > 0
    assert isinstance(result["routes"], list)


def test_find_routes_tool_invalid_city() -> None:
    """Test find_routes tool handles non-existent cities gracefully."""
    result_raw = agent.find_routes.invoke(
        {
            "source": "NonExistentCity",
            "destination": "Jaipur",
            "earliest_departure": "2026-11-20T06:00:00+05:30",
        }
    )
    result = json.loads(result_raw)
    assert result["total_routes_found"] == 0
    assert result["routes"] == []


def test_rank_routes_tool_success() -> None:
    """Test rank_routes tool sorts and returns top recommendations."""
    import tools

    routes = tools.find_direct_routes(
        source="Delhi",
        destination="Jaipur",
        earliest_departure="2026-11-20T06:00:00+05:30",
    )
    assert len(routes) >= 2

    result_raw = agent.rank_routes.invoke(
        {
            "routes_json": json.dumps(routes, default=str),
            "preference": "cheapest",
            "top_n": 2,
        }
    )
    result = json.loads(result_raw)
    assert "ranked_recommendations" in result
    recommendations = result["ranked_recommendations"]
    assert len(recommendations) == 2
    assert recommendations[0]["total_price"] <= recommendations[1]["total_price"]


def test_rank_routes_tool_invalid_json() -> None:
    """Test rank_routes tool handles corrupt JSON input cleanly."""
    result_raw = agent.rank_routes.invoke(
        {
            "routes_json": "{not-valid-json",
            "preference": "balanced",
        }
    )
    result = json.loads(result_raw)
    assert "error" in result


def test_search_refund_policy_tool() -> None:
    """Test search_refund_policy tool retrieves grounded policy passages."""
    result_raw = agent.search_refund_policy.invoke(
        {
            "question": "What is the refund rule when connecting train is missed due to railway delay?",
            "operator": "Indian Railways",
            "transport_mode": "Train",
            "top_k": 2,
        }
    )
    result = json.loads(result_raw)
    assert "policy_evidence" in result
    evidence = result["policy_evidence"]
    assert isinstance(evidence, list)
    assert len(evidence) > 0
    assert "source_url" in evidence[0]


def test_search_refund_policy_tool_empty_query() -> None:
    """Test search_refund_policy tool with empty query."""
    result_raw = agent.search_refund_policy.invoke({"question": ""})
    result = json.loads(result_raw)
    assert "error" in result


# ---------------------------------------------------------------------------
# 2. Agent Initialization & System Prompt Tests
# ---------------------------------------------------------------------------


def test_system_prompt_anti_hallucination() -> None:
    """Verify system prompt includes strict anti-hallucination rules."""
    prompt = agent.SYSTEM_PROMPT
    assert "RouteRescue AI" in prompt
    assert "NEVER invent schedules" in prompt
    assert "CONFIRMED refunds" in prompt
    assert "POTENTIAL refunds" in prompt


def test_get_llm_missing_key_raises_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_llm raises ValueError if GROQ_API_KEY is not set."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Groq API key is missing"):
        agent.get_llm(api_key=None)


# ---------------------------------------------------------------------------
# 3. Agent Execution Loop & Step-Limiting Tests
# ---------------------------------------------------------------------------


def test_run_agent_turn_direct_answer() -> None:
    """Test agent turn when LLM responds directly without tool calls."""
    mock_llm = MagicMock()
    mock_llm_with_tools = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm_with_tools

    # LLM returns an AIMessage with text only, no tool calls
    mock_llm_with_tools.invoke.return_value = AIMessage(
        content="I am ready to help you recover your travel journey."
    )

    history = [HumanMessage(content="Hello")]
    answer, updated_history, audit_log = agent.run_agent_turn(
        messages=history,
        llm=mock_llm,
    )

    assert "ready to help" in answer
    assert len(audit_log) == 0
    assert isinstance(updated_history[0], SystemMessage)
    assert updated_history[-1].content == answer


def test_run_agent_turn_with_tool_call() -> None:
    """Test agent turn executing a tool call and returning subsequent answer."""
    mock_llm = MagicMock()
    mock_llm_with_tools = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm_with_tools

    # First turn: LLM calls check_connection
    ai_call_msg = AIMessage(
        content="",
        tool_calls=[
            ToolCall(
                name="check_connection",
                args={
                    "actual_arrival_datetime": "2026-11-20T10:00:00+05:30",
                    "next_service_departure_datetime": "2026-11-20T14:00:00+05:30",
                    "arrival_terminal": "Birsa Munda Airport",
                    "departure_terminal": "Birsa Munda Airport",
                    "boarding_buffer_minutes": 30,
                },
                id="call_001",
            )
        ],
    )
    # Second turn: LLM synthesizes answer after receiving tool output
    ai_final_msg = AIMessage(
        content="Your connection is feasible with 240 minutes of layover time."
    )

    mock_llm_with_tools.invoke.side_effect = [ai_call_msg, ai_final_msg]

    messages = [HumanMessage(content="Can I catch my flight?")]
    answer, _updated_history, audit_log = agent.run_agent_turn(
        messages=messages,
        llm=mock_llm,
    )

    assert "240 minutes" in answer
    assert len(audit_log) == 1
    assert audit_log[0]["tool"] == "check_connection"
    assert audit_log[0]["step"] == 1


def test_run_agent_turn_enforces_max_iterations() -> None:
    """Verify agent loop terminates gracefully when max_iterations is reached."""
    mock_llm = MagicMock()
    mock_llm_with_tools = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm_with_tools

    # LLM always returns a tool call to simulate an infinite tool-calling loop
    ai_loop_msg = AIMessage(
        content="",
        tool_calls=[
            ToolCall(
                name="check_connection",
                args={
                    "actual_arrival_datetime": "2026-11-20T10:00:00+05:30",
                    "next_service_departure_datetime": "2026-11-20T14:00:00+05:30",
                    "arrival_terminal": "T1",
                    "departure_terminal": "T1",
                },
                id="infinite_call",
            )
        ],
    )
    mock_llm_with_tools.invoke.return_value = ai_loop_msg

    messages = [HumanMessage(content="Loop forever")]
    answer, _, audit_log = agent.run_agent_turn(
        messages=messages,
        llm=mock_llm,
        max_iterations=3,
    )

    assert "maximum execution step limit" in answer
    assert len(audit_log) == 3


def test_run_agent_turn_catches_llm_invocation_error() -> None:
    """Verify run_agent_turn handles LLM API errors cleanly without unhandled crash."""
    mock_llm = MagicMock()
    mock_llm_with_tools = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm_with_tools

    mock_llm_with_tools.invoke.side_effect = RuntimeError("Groq rate limit exceeded: 429")

    messages = [HumanMessage(content="Test error")]
    answer, _, audit_log = agent.run_agent_turn(
        messages=messages,
        llm=mock_llm,
    )

    assert "LLM invocation failed" in answer
    assert "429" in answer
    assert len(audit_log) == 0


# ---------------------------------------------------------------------------
# 4. Full Recovery Pipeline Tests (Pure Python / Offline Demo Mode)
# ---------------------------------------------------------------------------


def test_run_full_recovery_pipeline_flight_delay_missed_train() -> None:
    """Test full recovery pipeline with flight delay causing missed connecting train."""
    itinerary = [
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

    # FL-113 arrives 5 hours late at 16:00, missing onward train departing at 15:30
    result = agent.run_full_recovery_pipeline(
        original_itinerary=itinerary,
        actual_arrivals={"FL-113": "2026-11-20T16:00:00+05:30"},
        confirmed_refund=1100.0,
        preference="balanced",
    )

    assert result["disruption"]["is_disrupted"] is True
    assert result["disruption"]["recovery_location"] == "Delhi"
    assert len(result["disruption"]["missed_connections"]) == 1
    assert result["original_cost"] == 6200.0

    # Replacement routes ranked
    ranked = result["ranked_routes"]
    assert len(ranked) > 0
    assert ranked[0]["legs"][0]["source_city"] == "Delhi"
    assert ranked[0]["legs"][-1]["destination_city"] == "Jaipur"

    # Financial breakdown
    financials = result["financials"]
    assert financials["original_journey_cost"] == 6200.0
    assert financials["confirmed_refunds"] == 1100.0
    assert financials["upfront_amount_required"] == ranked[0]["total_price"]

    # Grounded policy evidence retrieved
    assert len(result["policy_evidence"]) > 0


def test_run_full_recovery_pipeline_no_disruption() -> None:
    """Test full recovery pipeline when all services are on time."""
    itinerary = [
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

    result = agent.run_full_recovery_pipeline(
        original_itinerary=itinerary,
        actual_arrivals=None,
    )

    assert result["disruption"]["is_disrupted"] is False
    assert len(result["ranked_routes"]) == 0
    assert result["original_cost"] == 6200.0
