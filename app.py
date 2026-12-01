"""RouteRescue AI - Modern Streamlit Travel Disruption Recovery Application.

Phase 6: AI-Powered Multimodal Recovery Platform with LangChain Tool Calling,
Local Offline Policy RAG, Deterministic Route Ranking, and Financial Cost Calculator.

Total Infrastructure Budget: Rs 0 (Local Chroma + SentenceTransformers, Groq Free Tier / 100% Offline Demo Mode).
"""

from __future__ import annotations

import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import agent
import rag

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RouteRescue AI - Travel Disruption Recovery",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Main Background & Fonts */
.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #1F2937;
}

/* Card Containers */
.route-card {
    background-color: #172033;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.route-card:hover {
    border-color: #38BDF8;
    box-shadow: 0 4px 20px rgba(56, 189, 248, 0.15);
}

.route-card-recommended {
    background-color: #132238;
    border: 2px solid #10B981;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 20px rgba(16, 185, 129, 0.2);
}

.route-card-cheapest {
    background-color: #132238;
    border: 2px solid #22D3EE;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 20px rgba(34, 211, 238, 0.2);
}

.route-card-fastest {
    background-color: #132238;
    border: 2px solid #6366F1;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.2);
}

/* Badge Styles */
.badge-rec {
    background-color: #10B981;
    color: #064E3B;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 9999px;
    text-transform: uppercase;
    display: inline-block;
}

.badge-cheap {
    background-color: #22D3EE;
    color: #083344;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 9999px;
    text-transform: uppercase;
    display: inline-block;
}

.badge-fast {
    background-color: #6366F1;
    color: #312E81;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 9999px;
    text-transform: uppercase;
    display: inline-block;
}

/* Metric Boxes */
.metric-box {
    background-color: #172033;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 16px;
    text-align: center;
}
.metric-box .label {
    font-size: 13px;
    color: #94A3B8;
    margin-bottom: 6px;
}
.metric-box .val {
    font-size: 24px;
    font-weight: 800;
    color: #F8FAFC;
}

/* Disruption Banner */
.disruption-banner {
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.15) 0%, rgba(245, 158, 11, 0.15) 100%);
    border-left: 4px solid #EF4444;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 24px;
}

/* Policy Card */
.policy-card {
    background-color: #162032;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 12px;
}

/* Custom Chips */
.tag-chip {
    background-color: #1E293B;
    border: 1px solid #334155;
    color: #CBD5E1;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    display: inline-block;
    margin-right: 6px;
}

/* Streamlit Button override */
div.stButton > button:first-child {
    background-color: #0284C7;
    color: #FFFFFF;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    transition: all 0.2s ease;
}
div.stButton > button:first-child:hover {
    background-color: #0369A1;
    box-shadow: 0 4px 14px rgba(2, 132, 199, 0.4);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pre-configured Presets for Instant 1-Click Evaluation
# ---------------------------------------------------------------------------

PRESETS = {
    "1. Flight Delay -> Missed Train (Ranchi -> Delhi -> Jaipur)": {
        "itinerary": [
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
        ],
        "actual_arrivals": {"FL-113": "2026-11-20T16:00:00+05:30"},
        "service_statuses": {},
        "confirmed_refund": 1100.0,
        "potential_refund": 0.0,
        "disruption_label": "Flight FL-113 arrived at 16:00 (5 hrs late at Delhi T3), missing Train TR-140 (15:30 departure).",
    },
    "2. Intermediate Train Cancelled (Ranchi -> Delhi -> Jaipur)": {
        "itinerary": [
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
                "status": "Cancelled",
            },
        ],
        "actual_arrivals": {"FL-113": "2026-11-20T11:00:00+05:30"},
        "service_statuses": {"TR-140": "Cancelled"},
        "confirmed_refund": 1100.0,
        "potential_refund": 0.0,
        "disruption_label": "Passenger arrived safely in Delhi, but onward Train TR-140 to Jaipur was cancelled by Indian Railways.",
    },
    "3. Train Delay -> Missed Bus (Delhi -> Jaipur -> Jodhpur)": {
        "itinerary": [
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
                "service_id": "BS-171",
                "operator": "Zingbus (Simulated)",
                "transport_mode": "Bus",
                "source_city": "Jaipur",
                "destination_city": "Jodhpur",
                "departure_terminal": "Sindhi Camp Bus Stand",
                "arrival_terminal": "Paota Bus Stand",
                "departure_datetime": "2026-11-20T21:00:00+05:30",
                "arrival_datetime": "2026-11-21T03:00:00+05:30",
                "price": 650.0,
                "status": "On Time",
            },
        ],
        "actual_arrivals": {"TR-140": "2026-11-20T22:30:00+05:30"},
        "service_statuses": {},
        "confirmed_refund": 650.0,
        "potential_refund": 0.0,
        "disruption_label": "Train TR-140 arrived late at Jaipur Junction at 22:30, missing connecting Zingbus BS-171 (21:00 departure).",
    },
    "4. Origin Flight Cancelled (Ranchi -> Delhi)": {
        "itinerary": [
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
                "status": "Cancelled",
            }
        ],
        "actual_arrivals": {},
        "service_statuses": {"FL-113": "Cancelled"},
        "confirmed_refund": 5100.0,
        "potential_refund": 0.0,
        "disruption_label": "Flight FL-113 cancelled at origin Birsa Munda Airport Ranchi before departure.",
    },
}


# ---------------------------------------------------------------------------
# Helper Functions for UI Rendering
# ---------------------------------------------------------------------------


def get_mode_icon(mode: str) -> str:
    """Return an appropriate emoji for a given transportation mode."""
    mode_lower = mode.lower()
    if "flight" in mode_lower:
        return "✈️"
    if "train" in mode_lower:
        return "🚆"
    if "bus" in mode_lower:
        return "🚌"
    if "cab" in mode_lower:
        return "🚕"
    return "🚗"


def format_duration(minutes: int) -> str:
    """Format duration in minutes into a human-readable 'Xh Ym' string."""
    hours = minutes // 60
    mins = minutes % 60
    if hours > 0 and mins > 0:
        return f"{hours}h {mins}m"
    if hours > 0:
        return f"{hours}h"
    return f"{mins}m"


def format_iso_time(iso_str: str) -> str:
    """Format ISO 8601 string to friendly time display."""
    try:
        parts = iso_str.split("T")
        if len(parts) == 2:
            date_part = parts[0]
            time_part = parts[1][:5]
            return f"{date_part} {time_part}"
    except (ValueError, TypeError, IndexError):
        pass
    return iso_str


@st.cache_resource(show_spinner="Initializing policy knowledge base...")
def get_cached_policy_collection():
    """Cache the in-memory Chroma policy vector collection across Streamlit sessions."""
    return rag.get_chroma_collection()


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

if "recovery_result" not in st.session_state:
    st.session_state.recovery_result = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        AIMessage(
            content="Hello! I am **RouteRescue AI**. If your journey has been disrupted due to delays or cancellations across flights, trains, buses, or cabs, select a scenario or describe your itinerary to recover your trip with verified refund advice."
        )
    ]

if "last_executed_preset" not in st.session_state:
    st.session_state.last_executed_preset = None


# ---------------------------------------------------------------------------
# Header & Navigation
# ---------------------------------------------------------------------------

col_logo, col_info = st.columns([1, 6])
with col_logo:
    st.markdown("<div style='font-size: 54px; margin-top: -10px;'>🛡️</div>", unsafe_allow_html=True)
with col_info:
    st.markdown(
        "<h1 style='margin: 0; font-size: 32px; font-weight: 800; color: #38BDF8;'>RouteRescue AI</h1>"
        "<p style='margin: 2px 0 10px 0; font-size: 16px; color: #94A3B8;'>When Your Journey Breaks, AI Finds Another Way.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<span class='tag-chip'>✈️ Flights</span>"
        "<span class='tag-chip'>🚆 Trains</span>"
        "<span class='tag-chip'>🚌 Buses</span>"
        "<span class='tag-chip'>🚕 Cabs</span>"
        "<span class='tag-chip'>🔒 Zero-Hallucination Guardrails</span>"
        "<span class='tag-chip'>⚡ Offline Policy RAG</span>",
        unsafe_allow_html=True,
    )

st.markdown("<hr style='border: 0; border-top: 1px solid #1E293B; margin: 16px 0 24px 0;'>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ System Settings")

    mode_choice = st.radio(
        "Execution Mode",
        options=["🚀 Demo Mode (100% Offline / Zero-Key)", "🤖 Live AI Agent (Groq Hosted LLM)"],
        index=0,
        help="Demo Mode runs completely offline without any API keys. Live AI Agent uses Groq LLM tool calling.",
    )
    is_live_mode = "Live AI Agent" in mode_choice

    api_key_input = ""
    selected_model = agent.DEFAULT_GROQ_MODEL
    if is_live_mode:
        st.markdown("#### Groq LLM Configuration")
        env_key = os.environ.get("GROQ_API_KEY", "")
        if not env_key:
            try:
                env_key = str(st.secrets.get("GROQ_API_KEY", ""))
            except (AttributeError, KeyError, FileNotFoundError):
                env_key = ""
        api_key_input = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            help="Free API key from console.groq.com. Stored safely in memory.",
        )
        selected_model = st.selectbox(
            "Groq Model",
            options=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            index=0,
        )
        if not api_key_input:
            st.warning("⚠️ Enter a Groq API key or switch back to Demo Mode.")

    st.markdown("<hr style='border-color: #1F2937;'>", unsafe_allow_html=True)
    st.markdown("### 📋 Quick Evaluation Presets")
    selected_preset_name = st.selectbox(
        "Select Scenario Preset",
        options=list(PRESETS.keys()),
        index=0,
    )

    preset_data = PRESETS[selected_preset_name]

    st.markdown("<hr style='border-color: #1F2937;'>", unsafe_allow_html=True)
    st.markdown("### 🎯 Traveler Preferences")
    ranking_preference = st.radio(
        "Optimization Strategy",
        options=["balanced", "cheapest", "fastest"],
        format_func=lambda x: {
            "balanced": "⚖️ Balanced (Recommended)",
            "cheapest": "💰 Lowest Additional Cost",
            "fastest": "⚡ Fastest Arrival Time",
        }[x],
        index=0,
    )

    max_budget_val = st.number_input(
        "Max Replacement Budget (₹)",
        min_value=0,
        value=15000,
        step=500,
        help="Optional budget cap in INR.",
    )


# ---------------------------------------------------------------------------
# Active Scenario & Disruption Overview
# ---------------------------------------------------------------------------

st.markdown("### 📍 Active Journey Itinerary")
st.markdown(
    f"<div class='disruption-banner'>"
    f"<strong style='color: #EF4444;'>DISRUPTION ALERT:</strong> {preset_data['disruption_label']}"
    f"</div>",
    unsafe_allow_html=True,
)

# Display original legs in visual sequence
leg_cols = st.columns(len(preset_data["itinerary"]))
for idx, leg in enumerate(preset_data["itinerary"]):
    with leg_cols[idx]:
        mode_icon = get_mode_icon(leg["transport_mode"])
        s_id = leg["service_id"]
        status_text = preset_data["service_statuses"].get(s_id, leg.get("status", "On Time"))
        actual_arr = preset_data["actual_arrivals"].get(s_id)

        status_color = "#10B981"
        if status_text == "Cancelled":
            status_color = "#EF4444"
        elif actual_arr or status_text == "Delayed":
            status_color = "#F59E0B"

        st.markdown(
            f"""
            <div class="route-card" style="border-top: 4px solid {status_color};">
                <div style="font-size: 13px; color: #94A3B8; font-weight: 600;">LEG {idx + 1} • {leg['transport_mode'].upper()}</div>
                <div style="font-size: 18px; font-weight: 700; color: #F8FAFC; margin: 4px 0;">
                    {mode_icon} {leg['source_city']} ➔ {leg['destination_city']}
                </div>
                <div style="font-size: 13px; color: #CBD5E1;">
                    <strong>{leg['operator']}</strong> ({s_id})
                </div>
                <div style="font-size: 12px; color: #94A3B8; margin-top: 6px;">
                    🛫 {format_iso_time(leg['departure_datetime'])}<br>
                    🛬 {format_iso_time(leg['arrival_datetime'])}
                </div>
                <div style="margin-top: 8px;">
                    <span style="font-size: 11px; padding: 2px 8px; border-radius: 4px; background-color: {status_color}22; color: {status_color}; font-weight: 700;">
                        {status_text.upper()}{f' (Arrived: {actual_arr.split("T")[1][:5]})' if actual_arr else ''}
                    </span>
                </div>
                <div style="margin-top: 8px; font-size: 13px; font-weight: 700; color: #38BDF8;">
                    ₹{leg['price']:,.0f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Recovery Engine Trigger
# ---------------------------------------------------------------------------

btn_col1, btn_col2 = st.columns([2, 5])
with btn_col1:
    trigger_recovery = st.button("⚡ Find Emergency Recovery Routes", use_container_width=True)

if trigger_recovery or st.session_state.recovery_result is None:
    with st.spinner("Analyzing disruption, searching multimodal routes, and evaluating refund policies..."):
        try:
            res = agent.run_full_recovery_pipeline(
                original_itinerary=preset_data["itinerary"],
                actual_arrivals=preset_data["actual_arrivals"],
                service_statuses=preset_data["service_statuses"],
                preference=ranking_preference,
                max_budget=float(max_budget_val) if max_budget_val > 0 else None,
                confirmed_refund=float(preset_data["confirmed_refund"]),
                potential_refund=float(preset_data["potential_refund"]),
            )
            st.session_state.recovery_result = res
            st.session_state.last_executed_preset = selected_preset_name
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            st.error(f"Recovery computation failed: {exc}")


# ---------------------------------------------------------------------------
# Display Recovery Recommendations
# ---------------------------------------------------------------------------

recovery_data = st.session_state.recovery_result

if recovery_data:
    disruption = recovery_data.get("disruption", {})
    ranked_routes = recovery_data.get("ranked_routes", [])
    financials = recovery_data.get("financials", {})
    policy_evidence = recovery_data.get("policy_evidence", [])

    st.markdown("<hr style='border-color: #1F2937;'>", unsafe_allow_html=True)
    st.markdown(
        f"### 🛡️ Recommended Recovery Options "
        f"<span style='font-size: 14px; font-weight: 400; color: #94A3B8;'>from stranded location: <strong>{disruption.get('recovery_location', 'N/A')}</strong></span>",
        unsafe_allow_html=True,
    )

    if not ranked_routes:
        st.info("No viable replacement routes found within constraints. Consider relaxing budget or departure deadline.")
    else:
        rec_cols = st.columns(min(3, len(ranked_routes)))
        badges = [
            ("badge-rec", "🏆 BEST VALUE / RECOMMENDED", "route-card-recommended"),
            ("badge-cheap", "💰 CHEAPEST OPTION", "route-card-cheapest"),
            ("badge-fast", "⚡ FASTEST ARRIVAL", "route-card-fastest"),
        ]

        for i, route in enumerate(ranked_routes[:3]):
            badge_class, badge_label, card_class = badges[i]
            with rec_cols[i]:
                # Build route legs display
                legs_html = ""
                for leg_idx, l in enumerate(route.get("legs", [])):
                    m_icon = get_mode_icon(l.get("transport_mode", ""))
                    legs_html += f"""
                    <div style="font-size: 13px; margin-bottom: 6px;">
                        <strong>{m_icon} Leg {leg_idx + 1}:</strong> {l.get('source_city')} ➔ {l.get('destination_city')}<br>
                        <span style="font-size: 12px; color: #94A3B8;">{l.get('operator')} ({l.get('service_id')})</span><br>
                        <span style="font-size: 12px; color: #CBD5E1;">🛫 {format_iso_time(str(l.get('departure_datetime')))} ➔ 🛬 {format_iso_time(str(l.get('arrival_datetime')))}</span>
                    </div>
                    """

                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div style="margin-bottom: 12px;">
                            <span class="{badge_class}">{badge_label}</span>
                        </div>
                        <div style="font-size: 24px; font-weight: 800; color: #38BDF8; margin-bottom: 4px;">
                            ₹{route['total_price']:,.0f}
                        </div>
                        <div style="font-size: 13px; color: #94A3B8; margin-bottom: 14px;">
                            ⏱️ Total Duration: <strong>{format_duration(route['total_duration_minutes'])}</strong> • 🔄 Transfers: <strong>{route['transfers']}</strong>
                        </div>
                        <hr style="border: 0; border-top: 1px solid #334155; margin: 10px 0;">
                        {legs_html}
                        <hr style="border: 0; border-top: 1px solid #334155; margin: 10px 0;">
                        <div style="font-size: 12px; color: #10B981; font-weight: 600;">
                            ✅ Final Arrival: {format_iso_time(str(route.get('arrival_datetime', '')))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # -----------------------------------------------------------------------
    # Financial Expense Calculator Metrics
    # -----------------------------------------------------------------------
    st.markdown("<hr style='border-color: #1F2937;'>", unsafe_allow_html=True)
    st.markdown("### 💵 Recovery Expense & Refund Breakdown")

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="label">Original Trip Cost</div>
                <div class="val">₹{financials.get('original_journey_cost', 0):,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="label">New Ticket Cost</div>
                <div class="val" style="color: #38BDF8;">₹{financials.get('upfront_amount_required', 0):,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="label">Confirmed Refund</div>
                <div class="val" style="color: #10B981;">₹{financials.get('confirmed_refunds', 0):,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="label">Potential Refund</div>
                <div class="val" style="color: #F59E0B;">₹{financials.get('potential_refunds', 0):,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m5:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="label">Net Added Expense</div>
                <div class="val" style="color: #F87171;">₹{financials.get('net_additional_cost', 0):,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Verified Refund Policy RAG Section
    # -----------------------------------------------------------------------
    st.markdown("<hr style='border-color: #1F2937;'>", unsafe_allow_html=True)
    st.markdown("### 📜 Verified Regulatory Refund Policies (RAG)")

    if not policy_evidence:
        st.info("No carrier policy retrieved for this disruption scenario.")
    else:
        for idx, pol in enumerate(policy_evidence):
            with st.expander(
                f"📄 {pol.get('organization', 'Regulatory Body')} — {pol.get('policy_title', 'Policy Passage')}",
                expanded=(idx == 0),
            ):
                st.markdown(
                    f"**Operator/Mode:** `{pol.get('operator', 'General')}` • `{pol.get('transport_mode', 'Multimodal')}`  \n"
                    f"**Applicable Conditions:** {pol.get('applicable_conditions', 'N/A')}  \n"
                    f"**Official Source:** [{pol.get('source_url', 'Official Regulation')}]({pol.get('source_url', '#')})  \n"
                    f"**Verified Date:** `{pol.get('date_verified', 'N/A')}`"
                )
                st.markdown("---")
                st.markdown(pol.get("content", ""))


# ---------------------------------------------------------------------------
# Interactive Conversational Travel Recovery Assistant
# ---------------------------------------------------------------------------

st.markdown("<hr style='border-color: #1F2937;'>", unsafe_allow_html=True)
st.markdown("### 💬 Conversational Travel Recovery Assistant")

# Display previous chat messages
for msg in st.session_state.chat_messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# Accept user chat query
user_query = st.chat_input("Ask a follow-up question (e.g. Can I take a cab tonight? How do I file for a railway refund?)")

if user_query:
    # Append user question
    st.session_state.chat_messages.append(HumanMessage(content=user_query))
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        if is_live_mode and api_key_input:
            # Live AI Agent Turn using Groq Tool Calling
            with st.spinner("RouteRescue Agent is reasoning and consulting tools..."):
                try:
                    response_text, updated_history, audit_trail = agent.run_agent_turn(
                        messages=st.session_state.chat_messages,
                        api_key=api_key_input,
                        model_name=selected_model,
                    )
                    st.markdown(response_text)
                    st.session_state.chat_messages.append(AIMessage(content=response_text))

                    if audit_trail:
                        with st.expander("🔍 View Agent Tool-Calling Audit Log"):
                            st.json(audit_trail)
                except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
                    err_msg = f"Agent execution encountered an error: {exc}"
                    st.error(err_msg)
                    st.session_state.chat_messages.append(AIMessage(content=err_msg))
        else:
            # Demo Mode Response: Grounded response using policy RAG & recovery computation
            with st.spinner("Consulting offline travel knowledge base..."):
                # Search relevant policy for user question
                try:
                    cached_collection = get_cached_policy_collection()
                    rag_passages = rag.search_refund_policy(
                        question=user_query,
                        top_k=2,
                        collection=cached_collection,
                    )
                except (ValueError, TypeError, KeyError, RuntimeError, OSError):
                    rag_passages = []

                resp = "Here is what I found regarding your query based on our verified records:\n\n"
                if rag_passages:
                    resp += f"**From {rag_passages[0].get('policy_title')}:**\n"
                    # Include first 300 chars of relevant chunk
                    snippet = rag_passages[0].get("content", "")[:350].strip()
                    resp += f"> \"{snippet}...\"\n\n"
                    resp += f"🔗 Source: [{rag_passages[0].get('source_url')}]({rag_passages[0].get('source_url')})\n\n"
                else:
                    resp += "Our knowledge base recommends checking with the carrier station manager directly for special accommodations.\n\n"

                if recovery_data and recovery_data.get("ranked_routes"):
                    best_route = recovery_data["ranked_routes"][0]
                    resp += (
                        f"**Current Recovery Status:** You are recovering from **{recovery_data['disruption'].get('recovery_location')}**. "
                        f"The top recommended alternative is priced at **₹{best_route.get('total_price', 0):,.0f}** "
                        f"arriving at **{format_iso_time(str(best_route.get('arrival_datetime', '')))}**."
                    )

                st.markdown(resp)
                st.session_state.chat_messages.append(AIMessage(content=resp))
