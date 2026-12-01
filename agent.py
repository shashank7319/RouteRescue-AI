"""RouteRescue AI - AI Travel Recovery Agent.

Phase 6: Single-agent tool-calling implementation using LangChain and Groq.
Integrates simulated multimodal transport search, disruption detection, deterministic
route ranking, financial expense calculation, and policy RAG retrieval.

Key Architectural Responsibilities:
1. Tool Definitions:
   - check_connection: Evaluates transfer feasibility between travel legs.
   - find_routes: Searches direct and 1-stop connecting replacement routes.
   - rank_routes: Filters and ranks routes by cheapest, fastest, or balanced scores.
   - search_refund_policy: Retrieves grounded regulatory policy passages from Chroma.
2. Tool-Calling Agent Loop:
   - Uses hosted ChatGroq LLM (e.g. llama-3.3-70b-versatile or llama-3.1-8b-instant).
   - Deterministic execution limits (max_iterations) to prevent runaway loops.
   - Graceful offline fallback / demo simulation when API key is absent.
"""

from __future__ import annotations

import json
import os
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool

import rag
import tools

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_AGENT_ITERATIONS = 6

SYSTEM_PROMPT = """You are RouteRescue AI, an expert multimodal travel disruption recovery assistant.
Your mission is to help travelers who have experienced delays, cancellations, or missed connections across Flights, Trains, Buses, and Cabs.

Strict Behavioral Guidelines:
1. Grounding: Rely strictly on Python tool outputs for route availability, timings, fares, and policies.
2. Zero Hallucination: NEVER invent schedules, operators, ticket prices, or compensation amounts.
3. Financial Accuracy: Do not perform mental arithmetic. Report costs and refunds calculated by your tools.
4. Refund Certainty: Distinguish between CONFIRMED refunds (guaranteed by carrier) and POTENTIAL refunds (claims subject to review/conditions). Never promise a refund as guaranteed cash.
5. Multimodal Clarity: When recommending routes, state the transport mode icons (✈️ Flight, 🚆 Train, 🚌 Bus, 🚕 Cab), layover durations, and transfer requirements clearly.
6. Conciseness: Give clear, well-structured recovery advice with actionable next steps.
"""


# ---------------------------------------------------------------------------
# 1. LangChain Tool Definitions
# ---------------------------------------------------------------------------


@tool
def check_connection(
    actual_arrival_datetime: str,
    next_service_departure_datetime: str,
    arrival_terminal: str,
    departure_terminal: str,
    boarding_buffer_minutes: int = 45,
) -> str:
    """Determine whether a passenger can safely catch their connecting transportation service.

    Args:
        actual_arrival_datetime: ISO 8601 string of actual arrival time.
        next_service_departure_datetime: ISO 8601 string of next service departure time.
        arrival_terminal: Name of arrival terminal or station.
        departure_terminal: Name of onward departure terminal or station.
        boarding_buffer_minutes: Required buffer for security/boarding (default 45).

    Returns:
        JSON string containing connection feasibility, required time, and layover buffer.
    """
    try:
        result = tools.check_connection(
            actual_arrival_datetime=actual_arrival_datetime,
            next_service_departure_datetime=next_service_departure_datetime,
            arrival_terminal=arrival_terminal,
            departure_terminal=departure_terminal,
            boarding_buffer_minutes=boarding_buffer_minutes,
        )
        return json.dumps(result, default=str)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return json.dumps({"error": f"check_connection failed: {exc}"})


@tool
def find_routes(
    source: str,
    destination: str,
    earliest_departure: str,
    max_budget: float | None = None,
) -> str:
    """Find feasible direct and 1-stop connecting replacement routes between two cities.

    Args:
        source: Starting city name.
        destination: Destination city name.
        earliest_departure: Earliest ISO 8601 datetime passenger can depart.
        max_budget: Optional maximum budget cap in INR.

    Returns:
        JSON string containing list of feasible candidate routes with schedules and prices.
    """
    try:
        direct = tools.find_direct_routes(
            source=source,
            destination=destination,
            earliest_departure=earliest_departure,
            max_budget=max_budget,
        )
        connecting = tools.find_connecting_routes(
            source=source,
            destination=destination,
            earliest_departure=earliest_departure,
            max_budget=max_budget,
        )
        all_routes = direct + connecting
        return json.dumps(
            {
                "total_routes_found": len(all_routes),
                "direct_count": len(direct),
                "connecting_count": len(connecting),
                "routes": all_routes[:10],  # Limit payload size for LLM context
            },
            default=str,
        )
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return json.dumps({"error": f"find_routes failed: {exc}"})


@tool
def rank_routes(
    routes_json: str,
    preference: str = "balanced",
    max_budget: float | None = None,
    arrival_deadline: str | None = None,
    top_n: int = 3,
) -> str:
    """Rank candidate routes based on traveler preferences (cheapest, fastest, or balanced).

    Args:
        routes_json: JSON string representing list of route dictionaries.
        preference: Ranking criterion ('cheapest', 'fastest', or 'balanced').
        max_budget: Optional budget limit in INR.
        arrival_deadline: Optional latest acceptable arrival datetime.
        top_n: Number of top recommendations to return (default 3).

    Returns:
        JSON string containing the top-ranked route recommendations.
    """
    try:
        parsed_data = json.loads(routes_json)
        candidate_list = (
            parsed_data if isinstance(parsed_data, list) else parsed_data.get("routes", [])
        )
        ranked = tools.rank_routes(
            routes=candidate_list,
            preference=preference,
            max_budget=max_budget,
            arrival_deadline=arrival_deadline,
            top_n=top_n,
        )
        return json.dumps({"ranked_recommendations": ranked}, default=str)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        return json.dumps({"error": f"rank_routes failed: {exc}"})


@tool
def search_refund_policy(
    question: str,
    operator: str | None = None,
    transport_mode: str | None = None,
    top_k: int = 3,
) -> str:
    """Search verified cancellation and refund policies for Indian Railways, DGCA Airlines, or Buses.

    Args:
        question: Question regarding refund rules, cancellations, delays, or missed connections.
        operator: Optional operator filter ('Indian Railways', 'IndiGo', 'Air India', 'Zingbus').
        transport_mode: Optional mode filter ('Flight', 'Train', 'Bus', 'Cab').
        top_k: Number of relevant policy passages to retrieve (default 3).

    Returns:
        JSON string containing matching policy excerpts with source URLs and verified dates.
    """
    try:
        passages = rag.search_refund_policy(
            question=question,
            operator=operator,
            transport_mode=transport_mode,
            top_k=top_k,
        )
        return json.dumps({"policy_evidence": passages}, default=str)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return json.dumps({"error": f"search_refund_policy failed: {exc}"})


AGENT_TOOLS = [
    check_connection,
    find_routes,
    rank_routes,
    search_refund_policy,
]

TOOL_MAP = {t.name: t for t in AGENT_TOOLS}


# ---------------------------------------------------------------------------
# 2. LLM Initialization & Agent Runner
# ---------------------------------------------------------------------------


def get_llm(
    api_key: str | None = None,
    model_name: str | None = None,
    temperature: float = 0.1,
) -> Any:
    """Initialize ChatGroq LLM instance with tool-calling capabilities.

    Args:
        api_key: Optional Groq API key (falls back to GROQ_API_KEY environment variable).
        model_name: Optional model identifier (falls back to GROQ_MODEL or DEFAULT_GROQ_MODEL).
        temperature: Sampling temperature (default 0.1 for high determinism).

    Returns:
        ChatGroq instance.

    Raises:
        ValueError: If no API key is available in arguments or environment.
    """
    resolved_key = api_key or os.environ.get("GROQ_API_KEY")
    if not resolved_key:
        try:
            import streamlit as st

            resolved_key = st.secrets.get("GROQ_API_KEY")
        except (ImportError, AttributeError, KeyError, FileNotFoundError, PermissionError, OSError):
            resolved_key = None

    if not resolved_key or not str(resolved_key).strip():
        raise ValueError(
            "Groq API key is missing. Please set GROQ_API_KEY environment variable or provide it in the UI."
        )

    resolved_model = model_name or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL

    try:
        from langchain_groq import ChatGroq

        return ChatGroq(
            groq_api_key=resolved_key,
            model_name=resolved_model,
            temperature=temperature,
        )
    except ImportError as exc:
        raise RuntimeError(
            "langchain-groq is not installed. Run 'pip install langchain-groq'."
        ) from exc


def run_agent_turn(
    messages: list[BaseMessage],
    llm: Any = None,
    api_key: str | None = None,
    model_name: str | None = None,
    max_iterations: int = MAX_AGENT_ITERATIONS,
    step_callback: Any = None,
) -> tuple[str, list[BaseMessage], list[dict[str, Any]]]:
    """Execute one conversational agent turn with step-by-step tool invocation.

    Enforces loop boundaries, handles tool execution, catches errors gracefully,
    and returns final message text, updated conversation history, and tool audit logs.

    Args:
        messages: Conversation history list of LangChain BaseMessage objects.
        llm: Optional pre-configured LLM instance.
        api_key: Optional Groq API key if initializing LLM on the fly.
        model_name: Optional model name if initializing LLM.
        max_iterations: Maximum tool calling iterations allowed per turn.
        step_callback: Optional callable for streaming progress status updates to UI.

    Returns:
        tuple[str, list[BaseMessage], list[dict[str, Any]]]:
            (final_response_text, updated_messages, executed_tool_calls)
    """
    if llm is None:
        llm = get_llm(api_key=api_key, model_name=model_name)

    llm_with_tools = llm.bind_tools(AGENT_TOOLS)
    history = list(messages)

    # Ensure system prompt is present at start
    if not history or not isinstance(history[0], SystemMessage):
        history.insert(0, SystemMessage(content=SYSTEM_PROMPT))

    tool_audit_log: list[dict[str, Any]] = []

    for step_idx in range(max_iterations):
        if step_callback:
            step_callback(f"Step {step_idx + 1}: Thinking...")

        try:
            ai_msg: AIMessage = llm_with_tools.invoke(history)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, AttributeError) as exc:
            err_text = f"LLM invocation failed: {exc}"
            return err_text, history, tool_audit_log

        history.append(ai_msg)

        # If LLM did not request any tool calls, we have the final response
        if not ai_msg.tool_calls:
            final_content = (
                ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            )
            return final_content, history, tool_audit_log

        # Execute each requested tool call
        for tc in ai_msg.tool_calls:
            tool_name = tc.get("name")
            tool_args = tc.get("args", {})
            call_id = tc.get("id", f"call_{step_idx}")

            if step_callback:
                step_callback(f"Calling tool `{tool_name}`...")

            selected_tool = TOOL_MAP.get(tool_name)
            if selected_tool is None:
                tool_output = json.dumps({"error": f"Tool '{tool_name}' is not recognized."})
            else:
                try:
                    tool_output = selected_tool.invoke(tool_args)
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    RuntimeError,
                    OSError,
                    AttributeError,
                ) as exc:
                    tool_output = json.dumps({"error": f"Tool execution error: {exc}"})

            # Record in audit log
            tool_audit_log.append(
                {
                    "step": step_idx + 1,
                    "tool": tool_name,
                    "input": tool_args,
                    "output": tool_output,
                }
            )

            # Append ToolMessage back to conversation history
            history.append(
                ToolMessage(
                    tool_call_id=call_id,
                    name=tool_name,
                    content=str(tool_output),
                )
            )

    # If loop limit was reached without natural termination
    fallback_response = (
        "I have gathered the recovery options and policy details, but reached the maximum execution "
        "step limit. Please review the recommended routes and let me know if you would like me to refine any specifics."
    )
    return fallback_response, history, tool_audit_log


# ---------------------------------------------------------------------------
# 3. High-Level Python Recovery Workflow (Powers Both AI & Demo Mode)
# ---------------------------------------------------------------------------


def run_full_recovery_pipeline(
    original_itinerary: list[dict[str, Any]],
    actual_arrivals: dict[str, str] | None = None,
    service_statuses: dict[str, str] | None = None,
    preference: str = "balanced",
    max_budget: float | None = None,
    arrival_deadline: str | None = None,
    confirmed_refund: float = 0.0,
    potential_refund: float = 0.0,
) -> dict[str, Any]:
    """Execute complete deterministic travel recovery workflow in pure Python.

    Steps:
    1. Detect Disruption (cancellations, delays, missed connections, recovery location).
    2. Recover Remaining Journey (preserved bookings + full replacements).
    3. Rank Feasible Options (cheapest, fastest, balanced).
    4. Calculate Financial Costs (upfront, net additional, conditional).
    5. Query Refund Policies for Disrupted Leg(s) via Chroma RAG.

    Returns:
        dict[str, Any]: Complete recovery package ready for UI presentation.
    """
    # 1. Disruption Detection
    disruption = tools.detect_disruption(
        itinerary=original_itinerary,
        actual_arrivals=actual_arrivals,
        service_statuses=service_statuses,
    )

    # Calculate original total cost
    original_cost = sum(float(leg.get("price", 0.0)) for leg in original_itinerary)

    # 2. Journey Recovery
    recovered_routes = tools.recover_remaining_journey(
        itinerary=original_itinerary,
        disruption_info=disruption,
        max_budget=max_budget,
    )

    # 3. Route Ranking
    ranked_recommendations = tools.rank_routes(
        routes=recovered_routes,
        preference=preference,
        max_budget=max_budget,
        arrival_deadline=arrival_deadline,
        top_n=3,
    )

    # 4. Financial Calculations
    best_replacement_cost = (
        ranked_recommendations[0]["total_price"] if ranked_recommendations else 0.0
    )
    financials = tools.calculate_recovery_cost(
        original_journey_cost=original_cost,
        replacement_journey_cost=best_replacement_cost,
        confirmed_refunds=confirmed_refund,
        potential_refunds=potential_refund,
        eligible_ticket_value=original_cost,
    )

    # 5. RAG Policy Evidence for Disrupted Leg
    policy_evidence: list[dict[str, Any]] = []
    affected_idx = disruption.get("first_affected_leg_index")
    if affected_idx is not None and affected_idx < len(original_itinerary):
        affected_leg = original_itinerary[affected_idx]
        op = str(affected_leg.get("operator", ""))
        mode = str(affected_leg.get("transport_mode", ""))
        d_type = disruption.get("disruption_type", "disruption")

        # Normalize operator name from simulated dataset to policy knowledge base
        clean_op: str | None = None
        op_lower = op.lower()
        if "air india" in op_lower:
            clean_op = "Air India"
        elif "indigo" in op_lower:
            clean_op = "IndiGo"
        elif "railway" in op_lower or "irctc" in op_lower:
            clean_op = "Indian Railways"
        elif "zingbus" in op_lower:
            clean_op = "Zingbus"

        supported_mode = mode if mode in rag.SUPPORTED_TRANSPORT_MODES else None
        query = f"What is the cancellation and refund policy for {mode} when {d_type} occurs?"
        try:
            policy_evidence = rag.search_refund_policy(
                question=query,
                operator=clean_op,
                transport_mode=supported_mode,
                top_k=3,
            )
        except (ValueError, TypeError, KeyError, RuntimeError, OSError):
            policy_evidence = []

    return {
        "disruption": disruption,
        "ranked_routes": ranked_recommendations,
        "financials": financials,
        "policy_evidence": policy_evidence,
        "original_cost": original_cost,
    }
