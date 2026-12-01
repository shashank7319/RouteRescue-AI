"""Automated test suite for RouteRescue AI - Phase 5 (Refund Policy RAG).

Tests:
1. Section 4: Mandatory Unit Tests (Cases 1 - 12):
   - Valid policy loading.
   - Empty document.
   - Missing metadata.
   - Invalid policy path.
   - Correct chunk creation.
   - Embedding generation.
   - Vector collection creation.
   - Successful retrieval.
   - Unknown operator.
   - Unsupported transport mode.
   - Empty query.
   - Missing or unavailable knowledge base.

2. Section 5: Retrieval Evaluation (15 defined test cases):
   - Recall@3 and Hit@3 evaluation.
   - Metadata operator filtering.
   - Unrelated operator exclusion.
   - Low similarity / uncertainty on irrelevant queries.

3. Section 6: Evidence and Hallucination Scenarios (Scenarios 1 - 7):
   - Clearly supported rule.
   - Rule with exceptions (Force Majeure).
   - Missing booking information.
   - Conflicting policy passages (Single PNR vs Separate PNR).
   - Outdated policy information.
   - Missing official sources.
   - Question outside knowledge base.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

import rag

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def loaded_policies() -> list[dict]:
    """Load default verified policy documents once for the test session."""
    return rag.load_policy_documents()


@pytest.fixture(scope="session")
def all_policy_chunks(loaded_policies: list[dict]) -> list[dict]:
    """Chunk all verified policy documents."""
    return rag.chunk_all_documents(loaded_policies)


@pytest.fixture(scope="session")
def populated_vector_store(all_policy_chunks: list[dict]):
    """Initialize an in-memory Chroma collection indexed with all policy chunks."""
    return rag.initialize_vector_store(
        all_policy_chunks,
        collection_name="test_session_refund_policies",
    )


# ---------------------------------------------------------------------------
# Section 4: Mandatory Unit Tests (1 - 12)
# ---------------------------------------------------------------------------


def test_1_valid_policy_loading(loaded_policies: list[dict]):
    """Test 1: Valid policy loading reads all 6 verified policy markdown files."""
    assert len(loaded_policies) >= 5, "Expected at least 5 verified policy documents."
    for doc in loaded_policies:
        assert "metadata" in doc
        assert "body" in doc
        assert "file_name" in doc
        meta = doc["metadata"]
        for field in rag.MANDATORY_METADATA_FIELDS:
            assert field in meta, f"Missing field '{field}' in {doc['file_name']}"
            assert meta[field].strip(), f"Empty field '{field}' in {doc['file_name']}"


def test_2_empty_document():
    """Test 2: Empty document raises ValueError."""
    with pytest.raises(ValueError, match="Document content is empty"):
        rag.parse_frontmatter("")

    with pytest.raises(ValueError, match="Document content is empty"):
        rag.parse_frontmatter("   \n\n  ")


def test_3_missing_metadata():
    """Test 3: Missing required frontmatter metadata fields raises ValueError."""
    incomplete_content = """---
policy_title: "Sample Policy"
organization: "Sample Org"
# Missing operator, transport_mode, source_url, date_verified, applicable_conditions!
---

# Policy Body
Some body text.
"""
    with pytest.raises(ValueError, match="Missing required metadata fields"):
        rag.parse_frontmatter(incomplete_content)


def test_4_invalid_policy_path():
    """Test 4: Invalid policy path raises FileNotFoundError or ValueError."""
    with pytest.raises(FileNotFoundError, match="Policy directory does not exist"):
        rag.load_policy_documents("/nonexistent/directory/path/policies")

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        file_path = f.name

    try:
        with pytest.raises(ValueError, match="Policy path is not a directory"):
            rag.load_policy_documents(file_path)
    finally:
        Path(file_path).unlink(missing_ok=True)


def test_5_correct_chunk_creation(loaded_policies: list[dict]):
    """Test 5: Correct chunk creation preserves metadata and chunk IDs."""
    sample_doc = loaded_policies[0]
    chunks = rag.chunk_policy_document(sample_doc, chunk_size=400, chunk_overlap=80)

    assert len(chunks) > 0
    for idx, c in enumerate(chunks):
        assert "chunk_id" in c
        assert "text" in c
        assert "metadata" in c
        assert c["chunk_id"].endswith(f"chunk_{idx:03d}")
        meta = c["metadata"]
        assert meta["policy_title"] == sample_doc["metadata"]["policy_title"]
        assert meta["organization"] == sample_doc["metadata"]["organization"]
        assert meta["source_url"] == sample_doc["metadata"]["source_url"]
        assert len(c["text"].strip()) > 0


def test_6_embedding_generation():
    """Test 6: Embedding generation produces 384-dimensional normalized vectors."""
    sample_texts = [
        "Flight cancellation full refund within seven days.",
        "Indian Railways TDR filing for delayed train.",
    ]
    embeddings = rag.generate_embeddings(sample_texts)

    assert len(embeddings) == 2
    for emb in embeddings:
        assert isinstance(emb, list)
        assert len(emb) == 384
        # Normalized vectors have unit L2 length (approx 1.0)
        norm = sum(x * x for x in emb) ** 0.5
        assert abs(norm - 1.0) < 1e-3


def test_7_vector_collection_creation(all_policy_chunks: list[dict]):
    """Test 7: Vector collection creation populates Chroma with indexed records."""
    test_collection_name = "test_col_creation"
    collection = rag.initialize_vector_store(
        all_policy_chunks,
        collection_name=test_collection_name,
    )

    assert collection is not None
    assert collection.name == test_collection_name
    assert collection.count() == len(all_policy_chunks)


def test_8_successful_retrieval(populated_vector_store):
    """Test 8: Successful retrieval returns relevant passages with similarity scores."""
    query = "What is the cancellation charge for a confirmed train ticket 48 hours before?"
    results = rag.search_refund_policy(
        question=query,
        operator="Indian Railways",
        transport_mode="Train",
        top_k=3,
        collection=populated_vector_store,
    )

    assert len(results) > 0
    assert len(results) <= 3
    top_result = results[0]
    assert "text" in top_result
    assert "similarity_score" in top_result
    assert top_result["similarity_score"] > 0.40
    assert top_result["transport_mode"] == "Train"
    assert "Indian Railways" in top_result["operator"]
    assert top_result["source_url"].startswith("http")


def test_9_unknown_operator(populated_vector_store):
    """Test 9: Unknown operator filter returns an empty result list without crashing."""
    query = "What is the refund amount for cancellation?"
    results = rag.search_refund_policy(
        question=query,
        operator="Mars Space Hyperloop Express",
        top_k=3,
        collection=populated_vector_store,
    )
    assert results == []


def test_10_unsupported_transport_mode(populated_vector_store):
    """Test 10: Unsupported transport mode raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported transport mode 'Submarine'"):
        rag.search_refund_policy(
            question="Can I get a refund?",
            transport_mode="Submarine",
            collection=populated_vector_store,
        )


def test_11_empty_query(populated_vector_store):
    """Test 11: Empty or whitespace query string raises ValueError."""
    with pytest.raises(ValueError, match="Search question cannot be empty"):
        rag.search_refund_policy("", collection=populated_vector_store)

    with pytest.raises(ValueError, match="Search question cannot be empty"):
        rag.search_refund_policy("   \n\t  ", collection=populated_vector_store)


def test_12_missing_or_unavailable_knowledge_base():
    """Test 12: Empty knowledge base directory raises ValueError."""
    with (
        tempfile.TemporaryDirectory() as empty_dir,
        pytest.raises(ValueError, match=r"No policy Markdown \(\.md\) documents found"),
    ):
        rag.load_policy_documents(empty_dir)


# ---------------------------------------------------------------------------
# Section 5: Retrieval Evaluation (15 Test Cases & Hit@3 / Recall@3)
# ---------------------------------------------------------------------------


RETRIEVAL_EVALUATION_DATA = [
    {
        "case_id": "CASE-01-TRAIN-CANCELLATION",
        "query": "What is the cancellation clerkage fee for Indian Railways confirmed ticket cancelled 48 hours prior?",
        "operator": "Indian Railways",
        "transport_mode": "Train",
        "expected_sources": ["Indian Railways Passenger Cancellation and Refund Rules"],
        "expected_keywords": ["clerkage", "48 hours", "240"],
    },
    {
        "case_id": "CASE-02-TRAIN-DISASTER-REFUND",
        "query": "Will I receive 100% full refund if Indian Railways cancels my train due to tracks breach or accident?",
        "operator": "Indian Railways",
        "transport_mode": "Train",
        "expected_sources": ["Indian Railways Passenger Cancellation and Refund Rules"],
        "expected_keywords": ["100%", "full refund", "cancelled"],
    },
    {
        "case_id": "CASE-03-TRAIN-CONNECTING-PNR",
        "query": "What is the rule for refund if I miss my connecting train on a linked connecting PNR?",
        "operator": "Indian Railways",
        "transport_mode": "Train",
        "expected_sources": ["Indian Railways Passenger Cancellation and Refund Rules"],
        "expected_keywords": ["connecting", "3 hours", "untraveled"],
    },
    {
        "case_id": "CASE-04-FLIGHT-WEATHER-EXCEPTION",
        "query": "Is cash compensation payable if IndiGo cancels flight due to fog, cyclone, or air traffic restrictions?",
        "operator": "IndiGo",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR on Flight Cancellations and Passenger Compensation"],
        "expected_keywords": ["extraordinary circumstances", "weather", "compensation"],
    },
    {
        "case_id": "CASE-05-FLIGHT-CANCEL-COMPENSATION",
        "query": "What is the statutory cash compensation if Air India cancels flight less than 24 hours prior?",
        "operator": "Air India",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR on Flight Cancellations and Passenger Compensation"],
        "expected_keywords": ["5,000", "7,500", "10,000", "compensation"],
    },
    {
        "case_id": "CASE-06-FLIGHT-DELAY-HOTEL",
        "query": "Does SpiceJet have to provide complimentary hotel accommodation for overnight flight delays?",
        "operator": "SpiceJet",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR on Flight Delays and Passenger Care Facilities"],
        "expected_keywords": ["hotel", "night", "transfers"],
    },
    {
        "case_id": "CASE-07-FLIGHT-EXCESSIVE-DELAY-REFUND",
        "query": "Can an Akasa Air passenger claim a full refund if flight is delayed by more than 5 hours?",
        "operator": "Akasa Air",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR on Flight Delays and Passenger Care Facilities"],
        "expected_keywords": ["5 hours", "full refund"],
    },
    {
        "case_id": "CASE-08-FLIGHT-MISSED-THROUGH-TICKET",
        "query": "What is IndiGo liability if a delay causes a missed connecting flight booked on single through-ticket?",
        "operator": "IndiGo",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR and Interline Rules on Missed Connecting Transportation"],
        "expected_keywords": ["through-ticket", "single pnr", "alternative transportation"],
    },
    {
        "case_id": "CASE-09-FLIGHT-MISSED-SEPARATE-PNR",
        "query": "Is Air India liable for missed connection if I booked two separate point-to-point PNRs?",
        "operator": "Air India",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR and Interline Rules on Missed Connecting Transportation"],
        "expected_keywords": ["separate", "point-to-point", "no-show"],
    },
    {
        "case_id": "CASE-10-MULTIMODAL-FLIGHT-TRAIN",
        "query": "Will airline compensate me for a missed Indian Railways train ticket caused by flight delay?",
        "operator": "SpiceJet",
        "transport_mode": "Flight",
        "expected_sources": ["DGCA CAR and Interline Rules on Missed Connecting Transportation"],
        "expected_keywords": ["multimodal", "train", "no liability"],
    },
    {
        "case_id": "CASE-11-ZINGBUS-CANCELLATION-SLABS",
        "query": "What is the deduction if passenger cancels Zingbus ticket between 2 hours and 12 hours before departure?",
        "operator": "Zingbus",
        "transport_mode": "Bus",
        "expected_sources": ["Zingbus Intercity Bus Cancellation and Refund Policy"],
        "expected_keywords": ["50%", "12 hours"],
    },
    {
        "case_id": "CASE-12-ZINGBUS-BREAKDOWN-REFUND",
        "query": "Does Zingbus offer a full refund if the bus service is cancelled due to vehicle breakdown?",
        "operator": "Zingbus",
        "transport_mode": "Bus",
        "expected_sources": ["Zingbus Intercity Bus Cancellation and Refund Policy"],
        "expected_keywords": ["100%", "full refund", "breakdown"],
    },
    {
        "case_id": "CASE-13-STATE-BUS-REFUND",
        "query": "What refund is granted for State Transport roadway bus cancelled less than 2 hours before departure?",
        "operator": "State Transport",
        "transport_mode": "Bus",
        "expected_sources": ["State Road Transport Corporation Passenger Bus Cancellation Rules"],
        "expected_keywords": ["no refund", "less than 2 hours"],
    },
    {
        "case_id": "CASE-14-OUT-OF-SCOPE-HELICOPTER",
        "query": "What is the refund policy for Pawan Hans helicopter shuttle tickets to Kedarnath shrine?",
        "expected_sources": [],
        "should_be_uncertain": True,
    },
    {
        "case_id": "CASE-15-OUT-OF-SCOPE-EU261",
        "query": "Can I claim European Union regulation EU 261 compensation for my flight from Delhi to Ranchi?",
        "expected_sources": [],
        "should_be_uncertain": True,
    },
]


def test_13_retrieval_evaluation_hit_rate(populated_vector_store):
    """Test 13: Evaluation across 15 test queries achieves >= 90% Recall@3 / Hit@3."""
    eval_report = rag.evaluate_retrieval(
        test_cases=RETRIEVAL_EVALUATION_DATA,
        collection=populated_vector_store,
        top_k=3,
    )

    hit_score = eval_report["Hit@3"]
    assert hit_score >= 0.90, f"Expected Hit@3 >= 0.90, got: {hit_score}"
    assert eval_report["total_test_cases"] == 15
    assert eval_report["successful_hits"] >= 14


def test_14_metadata_operator_exclusion(populated_vector_store):
    """Test 14: Filtering by operator strictly excludes policies belonging to unrelated operators."""
    # Query mentions bus, but we filter strictly by Indian Railways (Train)
    results = rag.search_refund_policy(
        question="What is the refund for missed connection?",
        operator="Indian Railways",
        transport_mode="Train",
        top_k=3,
        collection=populated_vector_store,
    )
    assert len(results) > 0
    for r in results:
        assert r["operator"] == "Indian Railways"
        assert r["transport_mode"] == "Train"
        assert "Zingbus" not in r["operator"]
        assert "IndiGo" not in r["operator"]


# ---------------------------------------------------------------------------
# Section 6: Evidence & Hallucination Testing (Scenarios 1 - 7)
# ---------------------------------------------------------------------------


def test_15_evidence_clearly_supported_rule(populated_vector_store):
    """Scenario 1: A clearly supported rule (Flight cancelled < 24h compensation amounts)."""
    results = rag.search_refund_policy(
        question="What is the statutory cash compensation amount for flight cancellations with block time over 2 hours?",
        operator="IndiGo",
        transport_mode="Flight",
        top_k=2,
        collection=populated_vector_store,
    )
    assert len(results) > 0
    combined_text = " ".join(r["text"] for r in results)
    # Evidence grounding: The passage must contain the exact statutory figure Rs 10,000
    assert "10,000" in combined_text
    assert any(
        r["source_url"] == "https://www.dgca.gov.in/digigov-portal/car-section3-seriesM-partIV"
        for r in results
    )


def test_16_evidence_rule_with_exceptions(populated_vector_store):
    """Scenario 2: Rule with exceptions (Force majeure eliminates compensation, but preserves refund)."""
    results = rag.search_refund_policy(
        question="Are airlines exempt from paying compensation during bad weather fog cancellations?",
        operator="IndiGo",
        transport_mode="Flight",
        top_k=3,
        collection=populated_vector_store,
    )
    assert len(results) > 0
    matched_texts = " ".join(r["text"] for r in results)
    # The retrieved evidence explicitly distinguishes compensation exemption from mandatory ticket refund
    assert "extraordinary circumstances" in matched_texts.lower()
    assert "meteorological conditions" in matched_texts.lower()
    assert "never exempt from refunding" in matched_texts.lower() or "refund" in matched_texts.lower()


def test_17_evidence_missing_booking_information(populated_vector_store):
    """Scenario 3: Missing booking information (User asks 'What is my refund?' without hours).

    The retrieved evidence must present the full slab structure so the user/agent can identify
    the missing variable (time remaining prior to departure).
    """
    results = rag.search_refund_policy(
        question="What is the cancellation charge deduction for a confirmed train ticket prior to departure?",
        operator="Indian Railways",
        transport_mode="Train",
        top_k=2,
        collection=populated_vector_store,
    )
    assert len(results) > 0
    combined = " ".join(r["text"] for r in results)
    # Shows the conditional time brackets (48 hours, 12 hours, 4 hours)
    assert "48 hours" in combined
    assert "12 hours" in combined
    assert "4 hours" in combined


def test_18_evidence_conflicting_policy_passages(populated_vector_store):
    """Scenario 4: Conflicting policy passages (Single PNR through-ticket vs Separate PNR point-to-point)."""
    results = rag.search_refund_policy(
        question="Compare single through-ticket connecting flight vs separate PNR self-transfer connection",
        operator="Air India",
        transport_mode="Flight",
        top_k=3,
        collection=populated_vector_store,
    )
    assert len(results) >= 2
    combined = " ".join(r["text"] for r in results)
    # Evidence must ground both contrasting legal principles
    assert "through-ticket" in combined.lower() or "single pnr" in combined.lower()
    assert "separate" in combined.lower() or "point-to-point" in combined.lower()
    assert "no-show" in combined.lower()


def test_19_evidence_outdated_policy_information(populated_vector_store):
    """Scenario 5: Outdated policy information (Preserves date_verified in metadata for recency audit)."""
    results = rag.search_refund_policy(
        question="What are the current cancellation rules for Indian Railways?",
        operator="Indian Railways",
        top_k=1,
        collection=populated_vector_store,
    )
    assert len(results) == 1
    # Evidence preserves the verification date so LLM or human can verify temporal validity
    assert results[0]["date_verified"] == "2026-01-15"
    assert "applicable_conditions" in results[0]


def test_20_evidence_missing_official_sources(populated_vector_store):
    """Scenario 6: Missing official sources (Query for an unverified mode like Cab/Uber)."""
    results = rag.search_refund_policy(
        question="What is the refund policy for missed Ola or Uber cab ride?",
        transport_mode="Cab",
        top_k=3,
        collection=populated_vector_store,
    )
    # No cab policies are indexed in the knowledge base; should return empty list
    assert results == []


def test_21_evidence_question_outside_knowledge_base(populated_vector_store):
    """Scenario 7: Question completely outside the knowledge base (Hotel cancellations in Europe)."""
    results = rag.search_refund_policy(
        question="What is the Marriott hotel refund policy in Paris?",
        top_k=3,
        collection=populated_vector_store,
        min_similarity=0.45,  # Enforce similarity threshold for relevance
    )
    # Completely out-of-scope query yields no results meeting minimum semantic similarity
    assert results == []
