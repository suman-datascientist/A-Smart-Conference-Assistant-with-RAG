"""
Test C: test_search_papers_empty_db_returns_warning
=====================================================
Verifies that search_papers() returns a graceful warning message
(not a crash) when the database has no papers in it.

Uses:
- in-memory SQLite (:memory:)  → your real .db is never touched
- unittest.mock                → no real SentenceTransformer loaded
- no Ollama, no PDFs, no files needed
"""

import sqlite3
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock


# ── Helper functions copied from your notebook ────────────────────

def init_db(db_path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS papers (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            title         TEXT,
            authors       TEXT,
            year          TEXT,
            abstract      TEXT,
            conference_id TEXT,
            publisher     TEXT,
            embedding     BLOB
        )
    """)
    conn.commit()
    return conn


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def load_all_papers(conn: sqlite3.Connection):
    cur = conn.execute(
        "SELECT id, title, authors, year, abstract, conference_id, publisher, embedding FROM papers"
    )
    rows = cur.fetchall()

    if not rows:
        return pd.DataFrame(), np.empty((0,), dtype=np.float32)

    records, vecs = [], []
    for row in rows:
        records.append({
            "id": row[0], "title": row[1], "authors": row[2],
            "year": row[3], "abstract": row[4],
            "conference_id": row[5], "publisher": row[6],
        })
        vecs.append(blob_to_embedding(row[7]))

    df = pd.DataFrame(records)
    embeddings = np.stack(vecs).astype(np.float32)
    return df, embeddings


def build_faiss_index(embeddings: np.ndarray):
    import faiss
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


def ask_ollama(prompt: str) -> str:
    import requests, re
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "qwen3:1.7b",
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        full_text = resp.json().get("response", "")
        clean = re.sub(r"<think>.*?</think>", "", full_text, flags=re.DOTALL).strip()
        clean = re.sub(r"</?think>", "", clean, flags=re.IGNORECASE).strip()
        clean = re.sub(r"^```json\s*|\s*```$", "", clean, flags=re.MULTILINE).strip()
        return clean
    except requests.exceptions.RequestException as e:
        return f"Error connecting to Ollama: {e}"


def search_papers(query, conn, embed_model, top_k=10):
    df, embeddings = load_all_papers(conn)

    if df.empty:
        return "⚠️  No papers found in the database. Please run the ingestion pipeline first.", []

    index = build_faiss_index(embeddings)
    query_vec = embed_model.encode([query]).astype(np.float32)
    distances, indices = index.search(query_vec, min(top_k, len(df)))

    results = []
    context = ""
    for rank, idx in enumerate(indices[0], start=1):
        row = df.iloc[idx]
        context += (
            f"[{rank}] Title: {row['title']}\n"
            f"    Authors: {row['authors']} ({row['year']})\n"
            f"    Abstract: {row['abstract']}\n---\n"
        )
        results.append(row.to_dict())

    prompt = f"""You are a Research Assistant. Using ONLY the abstracts below, answer the user's query.
    If the answer is not covered by the abstracts, say \"I don't know based on the available papers.\"
    Do NOT use internal reasoning tags. Provide only the final answer.

    Retrieved Papers:
    {context}

    User Query: {query}

    For each relevant paper provide: paper number, title, and a one-sentence \"Why this matches\" explanation.
    """

    llm_response = ask_ollama(prompt)
    return llm_response, results


# ── Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def empty_db():
    """Fresh in-memory DB with no papers. Closed after each test."""
    conn = init_db(":memory:")
    yield conn
    conn.close()


@pytest.fixture
def mock_embed_model():
    """
    A fake SentenceTransformer — so no model is downloaded or loaded.
    .encode() returns a dummy 384-dim float32 vector.
    """
    model = MagicMock()
    model.encode.return_value = np.random.rand(1, 384).astype(np.float32)
    return model


# ── Tests ─────────────────────────────────────────────────────────

def test_search_empty_db_returns_warning_string(empty_db, mock_embed_model):
    """
    search_papers() on an empty DB must return the warning string,
    not raise an exception.
    """
    response, results = search_papers(
        query="machine learning",
        conn=empty_db,
        embed_model=mock_embed_model,
    )

    assert "No papers found" in response, (
        f"Expected warning message, got: {response!r}"
    )


def test_search_empty_db_returns_empty_results_list(empty_db, mock_embed_model):
    """
    search_papers() on an empty DB must return an empty list for results,
    not None or a partial result.
    """
    response, results = search_papers(
        query="machine learning",
        conn=empty_db,
        embed_model=mock_embed_model,
    )

    assert isinstance(results, list), (
        f"Expected list, got {type(results)}"
    )
    assert len(results) == 0, (
        f"Expected 0 results, got {len(results)}"
    )


def test_search_empty_db_does_not_call_embed_model(empty_db, mock_embed_model):
    """
    When the DB is empty, search_papers() should return early —
    before ever calling embed_model.encode().
    This confirms the early-exit guard works correctly.
    """
    search_papers(
        query="machine learning",
        conn=empty_db,
        embed_model=mock_embed_model,
    )

    mock_embed_model.encode.assert_not_called()
