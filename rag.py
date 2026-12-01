"""RouteRescue AI - Refund Policy Retrieval-Augmented Generation (RAG) Engine.

Phase 5: Lightweight local RAG system for transportation refund and cancellation policies
covering Indian Railways, DGCA Flight Regulations (Delays, Cancellations, Missed Connections),
and Intercity Bus Operators (Zingbus, State Transport).

Key Responsibilities:
1. Policy Document Ingestion & Metadata Parsing.
2. Text Cleaning & Semantic Markdown Chunking.
3. Offline Local Embedding Generation (Sentence Transformers: all-MiniLM-L6-v2).
4. Chroma Vector Database Collection Management.
5. Metadata-Aware Similarity Search (Filtered by Operator and Transport Mode).
6. Evidence Preservation & Evaluation Metrics (Hit@3 / Recall@3).

Total Infrastructure Budget: Rs 0 (Local embeddings, zero external API keys).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

# Ensure HuggingFace works offline if network is unavailable
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

try:
    import chromadb
    from chromadb.api.models.Collection import Collection
except ImportError:
    chromadb = None  # type: ignore
    Collection = Any  # type: ignore

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore


# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent / "data" / "policies"
DEFAULT_COLLECTION_NAME = "refund_cancellation_policies"
DEFAULT_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

MANDATORY_METADATA_FIELDS = (
    "policy_title",
    "organization",
    "operator",
    "transport_mode",
    "source_url",
    "date_verified",
    "applicable_conditions",
)

SUPPORTED_TRANSPORT_MODES = {"Flight", "Train", "Bus", "Cab"}

# Global cache for the embedding model and vector collection
_CACHED_EMBEDDING_MODEL: Any = None
_CACHED_COLLECTION: Any = None


# ---------------------------------------------------------------------------
# 1. Document Loading & Metadata Parsing
# ---------------------------------------------------------------------------


def parse_frontmatter(file_content: str) -> tuple[dict[str, str], str]:
    """Parse YAML-style frontmatter from a Markdown document.

    Args:
        file_content: Raw text content of the markdown file.

    Returns:
        tuple[dict[str, str], str]: A dictionary of metadata and the remaining body text.

    Raises:
        ValueError: If frontmatter is missing, malformed, or missing required fields.
    """
    if not file_content or not file_content.strip():
        raise ValueError("Document content is empty.")

    pattern = r"^---\s*\n(.*?)\n---\s*\n(.*)$"
    match = re.match(pattern, file_content.strip(), re.DOTALL)
    if not match:
        raise ValueError(
            "Document is missing YAML frontmatter enclosed in '---' markers."
        )

    frontmatter_raw, body = match.groups()
    metadata: dict[str, str] = {}

    for line in frontmatter_raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Malformed frontmatter line (expected key: value): '{line}'")
        key, val = line.split(":", 1)
        cleaned_key = key.strip()
        cleaned_val = val.strip().strip("\"'")
        metadata[cleaned_key] = cleaned_val

    # Validate mandatory metadata fields
    missing_fields = [f for f in MANDATORY_METADATA_FIELDS if not metadata.get(f)]
    if missing_fields:
        raise ValueError(
            f"Missing required metadata fields in policy frontmatter: {missing_fields}"
        )

    # Validate transport mode
    modes = [m.strip() for m in metadata["transport_mode"].split(",")]
    for m in modes:
        if m not in SUPPORTED_TRANSPORT_MODES:
            raise ValueError(
                f"Unsupported transport mode '{m}'. Must be one of {sorted(SUPPORTED_TRANSPORT_MODES)}"
            )

    cleaned_body = clean_policy_text(body)
    if not cleaned_body:
        raise ValueError("Document body text is empty after stripping frontmatter.")

    return metadata, cleaned_body


def clean_policy_text(text: str) -> str:
    """Normalize whitespace and strip extraneous formatting from policy text.

    Args:
        text: Raw policy text.

    Returns:
        str: Cleaned and normalized text.
    """
    if not text:
        return ""
    # Normalize Windows CRLF to LF
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Replace 3 or more consecutive newlines with 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing and leading whitespace
    return text.strip()


def load_policy_documents(policy_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate all verified policy Markdown files from the knowledge base directory.

    Args:
        policy_dir: Directory path containing policy markdown files. Defaults to data/policies.

    Returns:
        list[dict[str, Any]]: List of parsed document dictionaries with metadata and body.

    Raises:
        FileNotFoundError: If the specified directory does not exist.
        ValueError: If directory is empty, contains no .md files, or documents are invalid.
    """
    target_dir = Path(policy_dir) if policy_dir is not None else DEFAULT_POLICIES_DIR

    if not target_dir.exists():
        raise FileNotFoundError(f"Policy directory does not exist: {target_dir.resolve()}")
    if not target_dir.is_dir():
        raise ValueError(f"Policy path is not a directory: {target_dir.resolve()}")

    md_files = sorted(target_dir.glob("*.md"))
    if not md_files:
        raise ValueError(f"No policy Markdown (.md) documents found in: {target_dir.resolve()}")

    documents: list[dict[str, Any]] = []

    for file_path in md_files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"Failed to read policy file '{file_path.name}': {exc}")

        metadata, body = parse_frontmatter(content)
        documents.append(
            {
                "file_name": file_path.name,
                "file_path": str(file_path.resolve()),
                "metadata": metadata,
                "body": body,
            }
        )

    return documents


# ---------------------------------------------------------------------------
# 2. Text Chunking
# ---------------------------------------------------------------------------


def chunk_policy_document(
    document: dict[str, Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split a policy document into semantically cohesive chunks preserving full metadata.

    Splits primarily along Markdown section boundaries ('## Section') and secondary
    paragraph breaks ('\n\n') so that regulatory clauses remain complete.

    Args:
        document: Document dictionary from load_policy_documents.
        chunk_size: Target maximum character length per chunk (default 500).
        chunk_overlap: Overlap in characters between adjacent chunks (default 100).

    Returns:
        list[dict[str, Any]]: List of chunk dictionaries containing text, metadata, and chunk_id.

    Raises:
        ValueError: If document structure is invalid or chunk parameters are malformed.
    """
    if not isinstance(document, dict) or "metadata" not in document or "body" not in document:
        raise ValueError("Document must be a dictionary with 'metadata' and 'body' keys.")
    if chunk_size <= 50:
        raise ValueError(f"chunk_size must be > 50 characters, got: {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be non-negative and strictly less than chunk_size ({chunk_size})."
        )

    body = document["body"]
    doc_meta = document["metadata"]
    file_stem = Path(document.get("file_name", "doc")).stem

    # First split by top-level section headers '## '
    sections = re.split(r"(^##\s+.*$)", body, flags=re.MULTILINE)

    raw_chunks: list[tuple[str, str]] = []  # (section_title, text)
    current_section = doc_meta["policy_title"]

    for part in sections:
        part = part.strip()
        if not part:
            continue
        if part.startswith("## "):
            current_section = part.replace("## ", "").strip()
        else:
            # Paragraph level splitting within section
            paragraphs = part.split("\n\n")
            current_chunk = ""
            for p in paragraphs:
                p = p.strip()
                if not p:
                    continue
                if len(current_chunk) + len(p) + 2 <= chunk_size:
                    current_chunk = f"{current_chunk}\n\n{p}" if current_chunk else p
                else:
                    if current_chunk:
                        raw_chunks.append((current_section, current_chunk))
                    # Handle oversized paragraphs by sliding window
                    if len(p) > chunk_size:
                        start = 0
                        while start < len(p):
                            end = start + chunk_size
                            raw_chunks.append((current_section, p[start:end].strip()))
                            start += chunk_size - chunk_overlap
                        current_chunk = ""
                    else:
                        current_chunk = p
            if current_chunk:
                raw_chunks.append((current_section, current_chunk))

    # Format output chunks with preserved metadata
    chunks: list[dict[str, Any]] = []
    for idx, (section_title, text) in enumerate(raw_chunks):
        if not text.strip():
            continue
        chunk_id = f"{file_stem}_chunk_{idx:03d}"
        chunk_meta = {
            "chunk_id": chunk_id,
            "section_title": section_title,
            "policy_title": doc_meta["policy_title"],
            "organization": doc_meta["organization"],
            "operator": doc_meta["operator"],
            "transport_mode": doc_meta["transport_mode"],
            "source_url": doc_meta["source_url"],
            "date_verified": doc_meta["date_verified"],
            "applicable_conditions": doc_meta["applicable_conditions"],
        }
        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": chunk_meta,
            }
        )

    return chunks


def chunk_all_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """Chunk a list of policy documents.

    Args:
        documents: List of policy documents.
        chunk_size: Target characters per chunk.
        chunk_overlap: Overlap characters.

    Returns:
        list[dict[str, Any]]: Aggregated list of all chunks across all documents.
    """
    if not isinstance(documents, list):
        raise TypeError("documents must be a list of document dictionaries.")
    all_chunks: list[dict[str, Any]] = []
    for doc in documents:
        all_chunks.extend(
            chunk_policy_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    return all_chunks


# ---------------------------------------------------------------------------
# 3. Embedding Generation
# ---------------------------------------------------------------------------


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL_NAME) -> Any:
    """Retrieve or initialize the cached SentenceTransformer embedding model.

    Loads locally without network requests using offline cached weights.

    Args:
        model_name: HuggingFace sentence-transformers model identifier.

    Returns:
        SentenceTransformer: Loaded model instance.

    Raises:
        RuntimeError: If sentence-transformers is not installed.
    """
    global _CACHED_EMBEDDING_MODEL
    if SentenceTransformer is None:
        raise RuntimeError(
            "sentence-transformers is not installed. Please install it via 'pip install sentence-transformers'."
        )

    if _CACHED_EMBEDDING_MODEL is None:
        # Enforce offline mode
        os.environ["HF_HUB_OFFLINE"] = "1"
        _CACHED_EMBEDDING_MODEL = SentenceTransformer(model_name)

    return _CACHED_EMBEDDING_MODEL


def generate_embeddings(
    texts: list[str],
    model: Any = None,
) -> list[list[float]]:
    """Generate dense vector embeddings for a list of text strings.

    Args:
        texts: List of text passages to embed.
        model: Optional SentenceTransformer model (uses get_embedding_model() if None).

    Returns:
        list[list[float]]: List of 384-dimensional normalized float vectors.

    Raises:
        ValueError: If texts list is empty or contains non-string items.
    """
    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings.")
    if not texts:
        raise ValueError("Cannot generate embeddings for an empty list of texts.")
    for idx, t in enumerate(texts):
        if not isinstance(t, str):
            raise TypeError(f"Item at index {idx} is not a string: {type(t).__name__}")
        if not t.strip():
            raise ValueError(f"Item at index {idx} is empty or whitespace.")

    active_model = model if model is not None else get_embedding_model()
    embeddings = active_model.encode(texts, normalize_embeddings=True)
    return [e.tolist() for e in embeddings]


# ---------------------------------------------------------------------------
# 4. Chroma Vector Store Initialization
# ---------------------------------------------------------------------------


def initialize_vector_store(
    chunks: list[dict[str, Any]],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persist_directory: str | Path | None = None,
    client: Any = None,
    embedding_model: Any = None,
) -> Collection:
    """Initialize a Chroma collection and index policy chunks with embeddings and metadata.

    Args:
        chunks: List of chunk dictionaries containing 'chunk_id', 'text', and 'metadata'.
        collection_name: Name of the Chroma collection.
        persist_directory: Optional disk storage directory (uses in-memory ephemeral if None).
        client: Optional pre-configured chromadb.Client instance.
        embedding_model: Optional SentenceTransformer model instance.

    Returns:
        chromadb.Collection: Populated Chroma collection ready for querying.

    Raises:
        RuntimeError: If chromadb is not installed.
        ValueError: If chunks list is empty or chunks are malformed.
    """
    if chromadb is None:
        raise RuntimeError(
            "chromadb is not installed. Please install it via 'pip install chromadb'."
        )
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list of chunk dictionaries.")
    if not chunks:
        raise ValueError("Cannot initialize vector store with an empty chunks list.")

    # Initialize client
    if client is None:
        if persist_directory is not None:
            p_dir = Path(persist_directory)
            p_dir.mkdir(parents=True, exist_ok=True)
            active_client = chromadb.PersistentClient(path=str(p_dir.resolve()))
        else:
            active_client = chromadb.Client()
    else:
        active_client = client

    # Clear existing collection if present to ensure idempotency
    existing_collections = [c.name for c in active_client.list_collections()]
    if collection_name in existing_collections:
        active_client.delete_collection(name=collection_name)

    # Use cosine distance space: distance = 1 - cosine_similarity
    collection = active_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # Generate embeddings in batch
    embeddings = generate_embeddings(documents, model=embedding_model)

    # Ingest into Chroma in batches of 100 to avoid payload limits
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        end = i + batch_size
        collection.add(
            ids=ids[i:end],
            documents=documents[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
        )

    return collection


# ---------------------------------------------------------------------------
# 5. Metadata-Aware Retrieval
# ---------------------------------------------------------------------------


def get_chroma_collection(
    policies_dir: str | Path = DEFAULT_POLICIES_DIR,
    embedding_model: Any = None,
) -> Collection:
    """Retrieve or initialize the global cached in-memory Chroma collection.

    Loads and indexes policy documents once per process to conserve memory and CPU.

    Args:
        policies_dir: Directory containing verified policy markdown files.
        embedding_model: Optional SentenceTransformer model instance.

    Returns:
        chromadb.Collection: Populated in-memory collection.
    """
    global _CACHED_COLLECTION
    if _CACHED_COLLECTION is None:
        docs = load_policy_documents(policies_dir)
        chunks = chunk_all_documents(docs)
        _CACHED_COLLECTION = initialize_vector_store(chunks, embedding_model=embedding_model)
    return _CACHED_COLLECTION


def search_refund_policy(
    question: str,
    operator: str | None = None,
    transport_mode: str | None = None,
    top_k: int = 3,
    collection: Collection | None = None,
    embedding_model: Any = None,
    min_similarity: float = 0.0,
) -> list[dict[str, Any]]:
    """Search the policy vector store using semantic similarity with metadata filtering.

    Preserves source references, converts Chroma cosine distance to similarity score
    (1 - distance), and enforces operator and transport mode constraints.

    Args:
        question: User query string regarding cancellation, delay, or refund.
        operator: Optional operator constraint (e.g., 'IndiGo', 'Indian Railways', 'Zingbus').
        transport_mode: Optional transport mode filter ('Flight', 'Train', 'Bus', 'Cab').
        top_k: Maximum number of relevant passages to retrieve (default 3).
        collection: Populated Chroma collection. If None, retrieves the cached in-memory collection.
        embedding_model: Embedding model instance.
        min_similarity: Minimum cosine similarity threshold (default 0.0).

    Returns:
        list[dict[str, Any]]: Ranked list of matching policy passages with metadata.

    Raises:
        ValueError: If question is empty or transport mode is unsupported.
    """
    if not question or not str(question).strip():
        raise ValueError("Search question cannot be empty or whitespace.")
    if top_k <= 0:
        raise ValueError(f"top_k must be strictly positive, got: {top_k}")

    # Validate transport mode if provided
    parsed_mode: str | None = None
    if transport_mode is not None:
        clean_mode = str(transport_mode).strip().capitalize()
        if clean_mode not in SUPPORTED_TRANSPORT_MODES:
            raise ValueError(
                f"Unsupported transport mode '{transport_mode}'. Allowed modes are: {sorted(SUPPORTED_TRANSPORT_MODES)}"
            )
        parsed_mode = clean_mode

    # Auto-initialize collection if not supplied (reuses cached in-memory collection)
    if collection is None:
        collection = get_chroma_collection(embedding_model=embedding_model)

    # Generate query embedding
    clean_query = str(question).strip()
    query_vector = generate_embeddings([clean_query], model=embedding_model)[0]

    # Build Chroma where filter for transport_mode if specified
    chroma_where: dict[str, Any] | None = None
    if parsed_mode is not None:
        chroma_where = {"transport_mode": parsed_mode}

    # Fetch candidate pool (retrieve 3x top_k to permit operator containment post-filtering)
    fetch_k = max(top_k * 3, 10)
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": min(fetch_k, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if chroma_where is not None:
        query_kwargs["where"] = chroma_where

    try:
        results = collection.query(**query_kwargs)
    except (ValueError, KeyError, RuntimeError, TypeError, OSError) as exc:
        raise RuntimeError(f"Chroma query execution failed: {exc}") from exc

    retrieved_docs = results.get("documents", [[]])[0]
    retrieved_metas = results.get("metadatas", [[]])[0]
    retrieved_distances = results.get("distances", [[]])[0]

    filtered_results: list[dict[str, Any]] = []

    # Clean target operator
    target_op_clean = str(operator).strip().lower() if operator is not None else None

    for doc_text, meta, dist in zip(retrieved_docs, retrieved_metas, retrieved_distances):
        # Convert cosine distance to cosine similarity: sim = 1.0 - distance
        cosine_sim = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)

        if cosine_sim < min_similarity:
            continue

        # Post-filter by operator if specified
        if target_op_clean:
            meta_operator = str(meta.get("operator", "")).lower()
            # Check if operator matches or is listed among allowed operators
            if target_op_clean not in meta_operator:
                continue

        filtered_results.append(
            {
                "chunk_id": meta.get("chunk_id"),
                "text": doc_text,
                "similarity_score": cosine_sim,
                "section_title": meta.get("section_title"),
                "policy_title": meta.get("policy_title"),
                "organization": meta.get("organization"),
                "operator": meta.get("operator"),
                "transport_mode": meta.get("transport_mode"),
                "source_url": meta.get("source_url"),
                "date_verified": meta.get("date_verified"),
                "applicable_conditions": meta.get("applicable_conditions"),
            }
        )

    # Sort descending by similarity score and truncate to top_k
    filtered_results.sort(key=lambda r: r["similarity_score"], reverse=True)
    return filtered_results[:top_k]


# ---------------------------------------------------------------------------
# 6. Retrieval Evaluation (Recall@K / Hit@K)
# ---------------------------------------------------------------------------


def evaluate_retrieval(
    test_cases: list[dict[str, Any]],
    collection: Collection,
    top_k: int = 3,
    embedding_model: Any = None,
) -> dict[str, Any]:
    """Evaluate retrieval accuracy, source preservation, and metadata compliance.

    Computes Hit@K (Recall@K) score across test cases:
    Hit = 1 if at least one expected section / keyword appears in the top-k retrieved chunks, else 0.

    Args:
        test_cases: List of evaluation test cases containing query, operator, and expected sources.
        collection: Populated Chroma collection.
        top_k: Number of retrieved results to consider (default 3).
        embedding_model: Embedding model instance.

    Returns:
        dict[str, Any]: Aggregated evaluation metrics including Hit@K, total cases, and per-case results.
    """
    if not isinstance(test_cases, list) or not test_cases:
        raise ValueError("test_cases must be a non-empty list of test case dictionaries.")

    hits = 0
    detailed_results: list[dict[str, Any]] = []

    for case in test_cases:
        query = case["query"]
        expected_sources = case.get("expected_sources", [])
        expected_keywords = case.get("expected_keywords", [])
        filter_operator = case.get("operator")
        filter_mode = case.get("transport_mode")
        should_be_uncertain = case.get("should_be_uncertain", False)

        retrieved = search_refund_policy(
            question=query,
            operator=filter_operator,
            transport_mode=filter_mode,
            top_k=top_k,
            collection=collection,
            embedding_model=embedding_model,
        )

        # Check if case was expected to be uncertain / empty
        if should_be_uncertain:
            is_hit = len(retrieved) == 0 or all(
                r["similarity_score"] < 0.55 for r in retrieved
            )
        else:
            # Check source match or keyword match in top_k
            is_hit = False
            for r in retrieved:
                r_title = r.get("policy_title", "")
                r_section = r.get("section_title", "")
                r_text = r.get("text", "")

                source_match = any(
                    src.lower() in r_title.lower() or src.lower() in r_section.lower()
                    for src in expected_sources
                )
                keyword_match = any(
                    kw.lower() in r_text.lower() for kw in expected_keywords
                )

                if source_match or keyword_match:
                    is_hit = True
                    break

        if is_hit:
            hits += 1

        detailed_results.append(
            {
                "case_id": case.get("case_id", query[:30]),
                "query": query,
                "is_hit": is_hit,
                "top_similarity": (
                    retrieved[0]["similarity_score"] if retrieved else 0.0
                ),
                "retrieved_count": len(retrieved),
                "top_section": (
                    retrieved[0]["section_title"] if retrieved else None
                ),
            }
        )

    hit_rate = round(hits / len(test_cases), 4)
    return {
        "total_test_cases": len(test_cases),
        "successful_hits": hits,
        f"Hit@{top_k}": hit_rate,
        f"Recall@{top_k}": hit_rate,
        "detailed_results": detailed_results,
    }
