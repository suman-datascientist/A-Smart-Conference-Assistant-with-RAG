"""
Test B: test_insert_and_load_all_papers
========================================
Verifies that inserting a paper into SQLite and loading it back
returns the correct metadata and embedding — using an isolated
in-memory database (:memory:) so your real research_embeddings.db
is never touched.

No Ollama, no PDFs, no files needed.
"""

import sqlite3
import numpy as np
import pandas as pd
import pytest


# ── Helper functions copied from your notebook ────────────────────

def init_db(db_path: str = ":memory:") -> sqlite3.Connection:
    """Create (or open) the SQLite database and ensure the papers table exists."""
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


def embedding_to_blob(vec: np.ndarray) -> bytes:
    """Convert a float32 numpy vector → raw bytes for SQLite BLOB."""
    return vec.astype(np.float32).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    """Convert SQLite BLOB bytes → float32 numpy vector."""
    return np.frombuffer(blob, dtype=np.float32)


def paper_exists(conn: sqlite3.Connection, title: str) -> bool:
    """Return True if a paper with this title is already stored."""
    cur = conn.execute("SELECT 1 FROM papers WHERE title = ? LIMIT 1", (title,))
    return cur.fetchone() is not None


def insert_paper(conn: sqlite3.Connection, metadata: dict, embedding: np.ndarray):
    """Insert one paper + its embedding into the database."""
    conn.execute(
        """
        INSERT INTO papers (title, authors, year, abstract, conference_id, publisher, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            metadata.get("title", ""),
            metadata.get("authors", ""),
            metadata.get("year", ""),
            metadata.get("abstract", ""),
            metadata.get("conference_id", ""),
            metadata.get("publisher", ""),
            embedding_to_blob(embedding),
        ),
    )
    conn.commit()


def load_all_papers(conn: sqlite3.Connection):
    """
    Load every paper from the DB.

    Returns
    -------
    df         : pd.DataFrame  with metadata columns (no embedding column)
    embeddings : np.ndarray    shape (N, D) float32
    """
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


# ── Shared test data ──────────────────────────────────────────────

SAMPLE_METADATA = {
    "title":         "Deep Learning for NLP",
    "authors":       "Jane Doe, John Smith",
    "year":          "2023",
    "abstract":      "This paper explores deep learning techniques for NLP tasks.",
    "conference_id": "ACL 2023",
    "publisher":     "ACL Anthology",
}

SAMPLE_EMBEDDING = np.array([0.1, 0.5, -0.3, 0.99, 0.0], dtype=np.float32)


# ── Fixture: fresh in-memory DB per test ─────────────────────────
# Each test gets its own clean, empty database.
# Nothing is written to disk. Your real .db file is safe.

@pytest.fixture
def db():
    conn = init_db(":memory:")   # ← ':memory:' = temporary, in-RAM only
    yield conn
    conn.close()


# ── Tests ─────────────────────────────────────────────────────────

def test_insert_then_paper_exists(db):
    """
    After inserting a paper, paper_exists() must return True for that title.
    """
    assert paper_exists(db, SAMPLE_METADATA["title"]) is False  # DB starts empty

    insert_paper(db, SAMPLE_METADATA, SAMPLE_EMBEDDING)

    assert paper_exists(db, SAMPLE_METADATA["title"]) is True


def test_load_returns_correct_metadata(db):
    """
    After inserting one paper, load_all_papers() must return a DataFrame
    with exactly one row and all metadata fields matching what was inserted.
    """
    insert_paper(db, SAMPLE_METADATA, SAMPLE_EMBEDDING)

    df, _ = load_all_papers(db)

    assert len(df) == 1, f"Expected 1 row, got {len(df)}"

    assert df.iloc[0]["title"]         == SAMPLE_METADATA["title"]
    assert df.iloc[0]["authors"]       == SAMPLE_METADATA["authors"]
    assert df.iloc[0]["year"]          == SAMPLE_METADATA["year"]
    assert df.iloc[0]["abstract"]      == SAMPLE_METADATA["abstract"]
    assert df.iloc[0]["conference_id"] == SAMPLE_METADATA["conference_id"]
    assert df.iloc[0]["publisher"]     == SAMPLE_METADATA["publisher"]


def test_load_returns_correct_embedding(db):
    """
    After inserting one paper, load_all_papers() must return an embedding
    array that exactly matches the original vector (shape and values).
    """
    insert_paper(db, SAMPLE_METADATA, SAMPLE_EMBEDDING)

    _, embeddings = load_all_papers(db)

    assert embeddings.shape == (1, len(SAMPLE_EMBEDDING)), (
        f"Expected shape (1, {len(SAMPLE_EMBEDDING)}), got {embeddings.shape}"
    )
    np.testing.assert_array_equal(embeddings[0], SAMPLE_EMBEDDING)


def test_load_empty_db_returns_empty(db):
    """
    load_all_papers() on an empty DB must return an empty DataFrame
    and an empty array — not raise an error.
    """
    df, embeddings = load_all_papers(db)

    assert df.empty,             "Expected empty DataFrame for empty DB"
    assert embeddings.size == 0, "Expected empty array for empty DB"
