# 🛡️ RouteRescue AI

**An Agentic RAG-Powered Multimodal Travel Disruption Recovery System**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/orchestration-LangChain-1C3C3C.svg)](https://www.langchain.com/)
[![Chroma](https://img.shields.io/badge/vector_db-Chroma-orange.svg)](https://www.trychroma.com/)
[![Sentence Transformers](https://img.shields.io/badge/embeddings-all--MiniLM--L6--v2-brightgreen.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Tests: 143 Passed](https://img.shields.io/badge/tests-143%20passed-success.svg)](file:///tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

> [!IMPORTANT]
> **SIMULATION & REGULATORY DISCLOSURE:**
> - **Simulated Transport Data:** All flight schedules, train timetables, bus timings, cab tariffs, service identifiers, and booking statuses in this project are **100% SIMULATED** for software engineering, portfolio demonstration, and educational purposes. No live bookings, real-world reservations, or financial transactions are executed.
> - **Informational Refund Assessments:** All regulatory cancellation and refund calculations represent informational summaries derived from official published guidelines (DGCA CAR, Indian Railways 2015 Refund Rules, and bus operator policies). They do not constitute binding legal claims or guarantee carrier reimbursement.

---

## 📖 Real-World Problem

Connecting travel across India frequently spans disparate operators and multimodal networks—for example, booking an **IndiGo flight** into Delhi, an **Indian Railways Shatabdi** to Jaipur, and an intercity **Zingbus** onward to Jodhpur. 

When an early leg is delayed or cancelled:
1. **Siloed Operators:** Airlines do not communicate with railways; railways do not coordinate with bus fleets.
2. **Stranded Passengers:** Travelers are forced to manually scramble across multiple booking apps to figure out whether subsequent legs can still be reached.
3. **Complex Refund Policies:** Understanding what portion of an unused ticket is refundable (under DGCA CAR Section 3 or IRCTC TDR filing rules) requires reading dense legal text.
4. **Expensive Missteps:** Rushed passengers often overpay for emergency replacements without knowing if cheaper cross-modal alternatives (like a late evening luxury bus or cab) exist.

**RouteRescue AI** bridges this gap by acting as an autonomous, grounded disruption recovery copilot:
- Diagnoses exactly where the journey broke and calculates safe layover/transfer buffers.
- Synthesizes immediate multimodal replacements (Flights, Trains, Buses, Cabs).
- Deterministically ranks alternatives by budget, speed, or balanced value.
- Provides precise financial accounting of upfront new costs vs. carrier refunds.
- Employs local semantic RAG to cite verified government regulations and operator refund rules.

---

## 🚀 Key Features

- **🌐 Multimodal Route Search:** Combines direct and 1-stop connecting routes across 4 distinct travel modes: ✈️ Flights, 🚆 Trains, 🚌 Buses, and 🚕 Cabs.
- **⚡ Disruption Diagnosis & Connection Feasibility:** Evaluates actual vs. scheduled arrival times, security boarding buffers (45 mins for flights), and inter-terminal transfers (e.g., Delhi T3 Airport to New Delhi Railway Station: 90 mins).
- **🔄 Smart Itinerary Preservation:** If a 3-leg journey experiences a delay on Leg 1, the engine preserves Leg 3 if it can still be caught, re-routing only the broken middle leg.
- **⚖️ Deterministic Tri-Criterion Ranking:**
  - `🏆 Balanced`: Normalized composite scoring (Price: 0.4, Duration: 0.4, Transfers: 0.2).
  - `💰 Cheapest`: Strict minimization of replacement ticket fare.
  - `⚡ Fastest`: Minimization of final arrival timestamp.
- **💵 Financial Recovery Cost Calculator:** Strictly distinguishes between **Confirmed Refunds** (direct carrier cancellations) and **Potential Refunds** (consequential claims subject to review). Never treats unconfirmed claims as guaranteed cash.
- **📜 Verified Policy RAG:** Powered by local Sentence Transformers (`all-MiniLM-L6-v2`) and an in-memory Chroma vector collection with metadata filtering on operator and transport mode.
- **🤖 Autonomous LangChain Tool-Calling Agent:** Integrates 4 structured tools with step-limiting loop bounds (`max_iterations=6`) using hosted Groq LLMs (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`).
- **🚀 1-Click Offline Demo Mode:** Allows recruiters, interviewers, and evaluators to test all features with **zero API keys and zero cost**.

---

## 🏛️ System Architecture

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                STREAMLIT WEB FRONTEND (app.py)                         │
│  - Deep Navy Travel-Tech Theme       - Visual Disruption Pipeline    - Metric Boxes    │
│  - 1-Click Evaluation Presets        - Top 3 Recommendation Cards    - Chat Assistant  │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                    ┌───────────────────────┴────────────────────────┐
                    ▼                                                ▼
     [Mode: Live AI Agent]                               [Mode: 1-Click Demo Mode]
   LangChain Tool-Calling Agent                        Pure Python Orchestration Pipeline
         (agent.py)                                       (run_full_recovery_pipeline)
                    │                                                │
                    └───────────────────────┬────────────────────────┘
                                            │
        ┌───────────────────────────────────┼────────────────────────────────────┐
        ▼                                   ▼                                    ▼
┌───────────────────────┐       ┌───────────────────────┐            ┌───────────────────────┐
│   ROUTE SEARCH &      │       │     RANKING & COST    │            │     REFUND POLICY     │
│   RECOVERY ENGINE     │       │       CALCULATOR      │            │       RAG ENGINE      │
│      (tools.py)       │       │       (tools.py)      │            │        (rag.py)       │
├───────────────────────┤       ├───────────────────────┤            ├───────────────────────┤
│ • check_connection()  │       │ • rank_routes()       │            │ • SentenceTransformers│
│ • detect_disruption() │       │ • calculate_recovery_ │            │   all-MiniLM-L6-v2    │
│ • find_direct_routes()│       │   cost()              │            │ • Chroma Vector DB    │
│ • find_connecting()   │       │ • Upfront vs Net Cost │            │ • Metadata Filtering  │
│ • recover_journey()   │       │ • Confirmed vs Pot.   │            │ • DGCA & IRCTC Rules  │
└───────────┬───────────┘       └───────────────────────┘            └───────────┬───────────┘
            │                                                                    │
            ▼                                                                    ▼
 ┌───────────────────────┐                                            ┌───────────────────────┐
 │   data/transport.csv  │                                            │    data/policies/*.md │
 │ 126 Simulated Records │                                            │  6 Verified Documents │
 └───────────────────────┘                                            └───────────────────────┘
```

### The Four Core Application Files

1. [app.py](file:///c:/Users/shash/OneDrive/Desktop/agent%20project/app.py): Streamlit web application. Contains custom responsive CSS, state caching (`@st.cache_resource`), route visualization, and conversational chat interface.
2. [agent.py](file:///c:/Users/shash/OneDrive/Desktop/agent%20project/agent.py): LangChain agent exposing 4 structured tools, bounded reasoning loop, and high-level recovery workflow.
3. [tools.py](file:///c:/Users/shash/OneDrive/Desktop/agent%20project/tools.py): Core algorithmic transportation logic (data ingestion, route search, disruption detection, ranking, and financial formulas).
4. [rag.py](file:///c:/Users/shash/OneDrive/Desktop/agent%20project/rag.py): Semantic retrieval engine using local embeddings, chunking, and in-memory Chroma search.

---

## 🛠️ Technology Stack

| Layer | Technology | Cost | Description |
| :--- | :--- | :--- | :--- |
| **Frontend** | Streamlit (>= 1.30.0) | ₹0 / Free | Modern reactive dashboard & chat UI |
| **Orchestration** | LangChain Core (>= 0.3.0) | ₹0 / Free | Tool schemas, agent execution loop |
| **LLM Inference** | Groq API Free Tier | ₹0 / Free | Llama-3.3-70B-Versatile / Llama-3.1-8B-Instant |
| **Vector Database** | ChromaDB (>= 0.5.0) | ₹0 / Free | In-memory ephemeral vector collection |
| **Embeddings** | Sentence Transformers | ₹0 / Free | `all-MiniLM-L6-v2` (384-dim normalized) |
| **Data Engine** | Pandas (>= 2.0.0) | ₹0 / Free | Fast vectorized route filtering & validation |
| **Quality & Tests** | Pytest + Ruff | ₹0 / Free | 143 automated tests, PEP 8 linter & formatter |

**Total Infrastructure Cost: ₹0.00 / $0.00**

---

## 📂 Directory Layout

```text
agent project/
├── data/
│   ├── policies/                          # 6 verified official refund policy documents
│   │   ├── airline_cancellation_refund_policy.md
│   │   ├── airline_delay_amenities_policy.md
│   │   ├── airline_missed_connection_policy.md
│   │   ├── bus_cancellation_policy.md
│   │   ├── railway_refund_policy.md
│   │   └── state_bus_refund_policy.md
│   └── transport.csv                      # 126 simulated multimodal transport services
├── tests/
│   ├── test_data.py                       # Phase 1: Dataset schema validation (28 tests)
│   ├── test_routes.py                     # Phase 2: Route search & transfer buffers (22 tests)
│   ├── test_recovery.py                   # Phase 3: Disruption & journey recovery (26 tests)
│   ├── test_ranking.py                    # Phase 4: Ranking & cost calculator (27 tests)
│   ├── test_rag.py                        # Phase 5: RAG engine & Recall@3 (21 tests)
│   ├── test_agent.py                      # Phase 6: Agent tools & step limits (18 tests)
│   └── test_e2e.py                        # Phase 7: Complete End-to-End workflow (1 test)
├── .gitignore                             # Git ignore rules (protects secrets & caches)
├── README.md                              # Comprehensive project documentation
├── requirements.txt                       # Core dependencies
├── tools.py                               # Transport ingestion, search, recovery, ranking
├── rag.py                                 # Policy RAG, offline embeddings & Chroma search
├── agent.py                               # LangChain tool-calling agent & recovery pipeline
└── app.py                                 # Streamlit web application
```

---

## 💻 Local Installation & Execution

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13
- Git

### 1. Clone or Download Repository
```bash
git clone https://github.com/<your-username>/route-rescue-ai.git
cd route-rescue-ai
```

### 2. Create and Activate a Virtual Environment
```bash
# macOS/Linux:
python3 -m venv venv
source venv/bin/activate

# Windows (Command Prompt / PowerShell):
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Set Groq API Key
If you wish to test the live hosted LLM:
```bash
# Linux/macOS:
export GROQ_API_KEY="gsk_your_groq_api_key"

# Windows PowerShell:
$env:GROQ_API_KEY="gsk_your_groq_api_key"
```
*(If no API key is set, the application runs 100% smoothly in offline **Demo Mode**).*

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🎯 Example Simulated Journey Walkthrough

### Scenario: Flight Delay Causes Missed Connecting Train
1. **Initial Itinerary:**
   - **Leg 1:** Flight `FL-113` (Air India) from **Ranchi (IXR)** to **Delhi (DEL T3)**.  
     *Scheduled:* Dep 09:00, Arr 11:00. Fare: ₹5,100.
   - **Leg 2:** Train `TR-140` (Shatabdi Express) from **New Delhi (NDLS)** to **Jaipur (JP)**.  
     *Scheduled:* Dep 15:30, Arr 20:05. Fare: ₹1,100.
2. **The Disruption:**
   - Severe fog delays Flight `FL-113`. Actual arrival at Delhi T3 is **16:00** (5 hours late).
   - Onward train `TR-140` already departed from NDLS at 15:30.
3. **RouteRescue AI Recovery:**
   - **Diagnosis:** Detects missed connection at Delhi; isolates first affected leg as index 1 (Train).
   - **Recovery Location:** Identifies stranded location as **Delhi** with earliest departure at 16:00.
   - **Replacements Generated:**
     - Direct Flight: Delhi ➔ Jaipur (Dep 18:30, Arr 19:35, Fare: ₹3,800).
     - Direct Evening Train: Delhi ➔ Jaipur (Dep 17:45, Arr 22:30, Fare: ₹950).
     - Express Highway Cab: Delhi ➔ Jaipur (Dep 16:30, Arr 21:30, Fare: ₹2,900).
   - **Tri-Criterion Recommendations:**
     - 🏆 *AI Recommended (Balanced):* Express Highway Cab (Fastest departure without waiting, ₹2,900).
     - 💰 *Cheapest:* Evening Train (₹950).
     - ⚡ *Fastest Arrival:* Evening Flight (Arrives 19:35, ₹3,800).
   - **Financial Statement:**
     - Original Trip Cost: ₹6,200.
     - New Ticket Cost: ₹2,900.
     - Confirmed Refund (Unused Shatabdi Train): ₹1,100.
     - Net Additional Expense: ₹1,800.
   - **Verified Policy Citation:**
     - Cites *Indian Railways Passenger Cancellation and Refund Rules*: Explains that when a passenger misses a connecting train due to late arrival of a previous service on a through ticket, a full refund of the unused ticket is granted without cancellation deductions.

---

## 🖥️ User Interface Overview

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 🛡️ RouteRescue AI                                                                      │
│ When Your Journey Breaks, AI Finds Another Way.                                        │
│ [✈️ Flights] [🚆 Trains] [🚌 Buses] [🚕 Cabs] [🔒 Zero-Hallucination] [⚡ Offline RAG]    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 🚨 DISRUPTION ALERT: Flight FL-113 arrived at 16:00 (5 hrs late at Delhi T3), missing  │
│    Train TR-140 (15:30 departure). Recovery stranded location: Delhi.                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ ACTIVE JOURNEY ITINERARY                                                               │
│ ┌───────────────────────────┐      (❌ Missed)     ┌───────────────────────────┐       │
│ │ LEG 1: FLIGHT             │ ────────────────────>│ LEG 2: TRAIN              │       │
│ │ ✈️ Ranchi ➔ Delhi         │                      │ 🚆 Delhi ➔ Jaipur         │       │
│ │ Air India (FL-113)        │                      │ Shatabdi (TR-140)         │       │
│ │ 🛫 09:00 • 🛬 11:00 (16:00)│                      │ 🛫 15:30 • 🛬 20:05       │       │
│ │ 🟡 DELAYED (+300m)        │                      │ 🔴 MISSED CONNECTION      │       │
│ └───────────────────────────┘                      └───────────────────────────┘       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ RECOMMENDED RECOVERY OPTIONS FROM DELHI                                                │
│ ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐       │
│ │ 🏆 AI RECOMMENDED    │    │ 💰 BUDGET SAVER      │    │ ⚡ FASTEST ARRIVAL    │       │
│ │ ₹2,900               │    │ ₹950                 │    │ ₹3,800               │       │
│ │ 🚕 Delhi ➔ Jaipur    │    │ 🚆 Delhi ➔ Jaipur    │    │ ✈️ Delhi ➔ Jaipur    │       │
│ │ Intercity Cab        │    │ Express Train        │    │ IndiGo Flight        │       │
│ │ ⏱️ 5h 00m • 🔄 0 Tx   │    │ ⏱️ 4h 45m • 🔄 0 Tx   │    │ ⏱️ 1h 05m • 🔄 0 Tx   │       │
│ └──────────────────────┘    └──────────────────────┘    └──────────────────────┘       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ FINANCIAL EXPENSE SUMMARY                                                              │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐  │
│ │ Original     │ │ Replacement  │ │ Confirmed    │ │ Potential    │ │ Net Added    │  │
│ │ ₹6,200       │ │ ₹2,900       │ │ ₹1,100 (IR)  │ │ ₹0.00        │ │ ₹1,800       │  │
│ └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 📜 VERIFIED REGULATORY REFUND POLICIES (RAG)                                           │
│ ▼ Indian Railways — Passenger Cancellation & Refund Rules 2015                         │
│   Full refund without cancellation fee when connecting train is missed due to late      │
│   running of preceding train/connecting flight. Source: https://indianrailways.gov.in  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧪 Comprehensive Automated Testing

The repository includes a complete test harness containing **143 tests**:

```bash
python -m pytest tests/ -v
```

### Test Suite Breakdown

| Test File | Focus Area | Cases | Status |
| :--- | :--- | :---: | :---: |
| `tests/test_data.py` | Schema constraints, mandatory fields, datetime parsing, price bounds | 28 | ✅ 28 Passed |
| `tests/test_routes.py` | Direct routes, 1-stop connecting routes, terminal layover buffers | 22 | ✅ 22 Passed |
| `tests/test_recovery.py` | Flight/train/bus delay detection, missed connections, route recovery | 26 | ✅ 26 Passed |
| `tests/test_ranking.py` | Cheapest, fastest, balanced normalized scoring, financial calculations | 27 | ✅ 27 Passed |
| `tests/test_rag.py` | Frontmatter parsing, semantic chunking, Chroma indexing, 93.3% Recall@3 | 21 | ✅ 21 Passed |
| `tests/test_agent.py` | LangChain tools, loop limits, audit logs, anti-hallucination prompt | 18 | ✅ 18 Passed |
| `tests/test_e2e.py` | Full multi-modal recovery lifecycle from delay to financial output | 1 | ✅ 1 Passed |
| **Total** | | **143** | **✅ 100% Passed** |

---

## ☁️ Step-by-Step Free Cloud Deployment Guide

RouteRescue AI is ready for free public deployment on **Streamlit Community Cloud** with zero hosting expenses.

### 1. Create a GitHub Repository
1. Log in to [GitHub](https://github.com/).
2. Click **New Repository**.
3. Name it `route-rescue-ai`. Set visibility to **Public**.
4. Leave "Initialize with README" unchecked (since we already have one).
5. Click **Create repository**.

### 2. Push Your Project to GitHub
In your local project terminal:
```bash
# Initialize git if not already done:
git init

# Add all project files:
git add .

# Commit files:
git commit -m "feat: complete RouteRescue AI platform with 143 tests"

# Link to your remote GitHub repository:
git branch -M main
git remote add origin https://github.com/<your-username>/route-rescue-ai.git

# Push to GitHub:
git push -u origin main
```
*(Notice: Sensitive files like `.env`, `secrets.toml`, and caches are blocked by `.gitignore`).*

### 3. Set Up Streamlit Community Cloud
1. Visit [share.streamlit.io](https://share.streamlit.io/) and click **Sign in with GitHub**.
2. Once authenticated, click the **New app** button.

### 4. Deploy the Application
1. **Repository:** Select `<your-username>/route-rescue-ai`.
2. **Branch:** Select `main`.
3. **Main file path:** Select `app.py`.
4. **App URL (optional):** Customize your subdomain (e.g. `routerescue-ai.streamlit.app`).

### 5. Configure Secrets (Optional for Live Agent Mode)
1. In the deployment modal, expand **Advanced settings...** ➔ **Secrets**.
2. Add your free Groq API key:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   ```
3. Click **Save**.
4. Click **Deploy!**

### 6. Verify Public Deployment
- Streamlit Cloud will automatically clone your repository, install dependencies from `requirements.txt`, and launch `app.py`.
- Within 2–3 minutes, your public URL will be live at `https://<your-subdomain>.streamlit.app`.
- Test both **Demo Mode** (runs offline) and **Live AI Agent** (reads from `st.secrets`).

### 7. Diagnosing Common Cloud Deployment Issues
- **Memory Limits (1GB on Streamlit Cloud):** RouteRescue AI uses in-memory Chroma and cached `all-MiniLM-L6-v2` (80MB footprint). The entire runtime requires less than 400MB RAM.
- **SQLite Version Error:** Chroma 0.5+ requires SQLite >= 3.35. Streamlit Cloud's Debian 12 environment provides SQLite 3.40+, running cleanly out of the box.
- **PyTorch Wheel Size:** `sentence-transformers` automatically pulls CPU-only torch on Debian Linux without GPU bloat.
- **Hugging Face Hub Offline:** In `rag.py`, `HF_HUB_OFFLINE` defaults safely and downloads cached model weights seamlessly during startup.

---

## ⚠️ Known Limitations

1. **Simulated Transit Schedules:** The transportation schedule covers 126 simulated services between 10 major Indian hubs (Ranchi, Delhi, Jaipur, Jodhpur, Mumbai, Kolkata, Patna, Lucknow, etc.). It does not query live airline GDS or live IRCTC NTES APIs.
2. **Maximum Three Original Legs:** The disruption diagnostic engine is designed for journeys up to three consecutive legs.
3. **Informational Policy Assessments:** Regulatory citations represent informational summaries and should not be used as official carrier claims without direct confirmation from the airline or railway station superintendent.

---

## 🔮 Future Roadmap

- [ ] **Live Open API Connectors:** Integrate live flight tracking (FlightAware / AviationStack) and Indian Railways IRCTC PNR live status webhooks.
- [ ] **Multi-Passenger & Cabin Classes:** Support group bookings, senior citizen quotas, and dynamic airfare cabin tiering (Economy vs Premium Economy).
- [ ] **Automated TDR / Claim PDF Filing:** Auto-generate pre-filled Indian Railways TDR claim forms and DGCA Passenger Grievance complaint letters.
- [ ] **Voice Disruption Hotline:** Connect a Twilio voice pipeline using Gemini Live API or Groq Whisper for phone-based emergency travel assistance.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

Developed with ❤️ as an open-source, portfolio-grade AI engineering demonstration.
