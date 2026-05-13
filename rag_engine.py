"""
rag_engine.py
=============
Bridge module imported by admin-app.py.

Wraps rag_with_sqlite.py's core functions and exposes the exact
API that admin-app.py expects:

    get_rag_answer(query, top_k, filters)   -> {"answer": str, "papers": list[dict]}
    update_paper_embedding(paper_id, abstract) -> None
    preload_rag_models()                    -> None
    extract_metadata_from_text(text, fname) -> dict
    clean_extracted_text(text)              -> str
    invalidate_search_cache()               -> None
    extract_text_from_pdf_best(filepath)    -> str
"""

import os
import re
import json
import sqlite3
import threading

import numpy as np
import pandas as pd
import requests

# ── shared config (mirrors rag_with_sqlite.py) ───────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(BASE_DIR, "research_embeddings.db")
MODEL_NAME  = "qwen3:1.7b"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# ── module-level singletons ───────────────────────────────────────────────────
_embed_model = None          # SentenceTransformer, loaded once
_model_lock  = threading.Lock()

# simple in-memory cache: invalidated on delete
_search_cache: dict = {}
_cache_lock = threading.Lock()


# ===========================================================================
# Internal helpers
# ===========================================================================

def _get_embed_model():
    """Return the cached SentenceTransformer, loading it on first call."""
    global _embed_model
    if _embed_model is None:
        with _model_lock:
            if _embed_model is None:          # double-checked locking
                from sentence_transformers import SentenceTransformer
                _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_db_connection() -> sqlite3.Connection:
    """Open research_embeddings.db with WAL mode and named row access."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _embedding_to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _ask_ollama(prompt: str, force_json: bool = False) -> str:
    """Call Ollama and return the cleaned text response.
    
    Parameters
    ----------
    prompt     : str   The prompt to send.
    force_json : bool  Set True only when expecting a JSON response
                       (e.g. metadata extraction). Never use for RAG answers.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    if force_json:
        payload["format"] = "json"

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


def _load_papers_with_embeddings():
    """
    Load all papers + embeddings from DB.
    Returns (df, embeddings_np) where df rows correspond to embeddings rows.
    Papers with NULL embeddings are excluded from the FAISS search.
    """
    conn = _get_db_connection()
    rows = conn.execute(
        "SELECT id, title, authors, year, abstract, conference_id, publisher, paper_url, embedding "
        "FROM papers"
    ).fetchall()
    conn.close()

    if not rows:
        return pd.DataFrame(), np.empty((0,), dtype=np.float32)

    records, vecs = [], []
    for row in rows:
        if row["embedding"] is None:
            continue
        records.append({
            "id":            row["id"],
            "title":         row["title"],
            "authors":       row["authors"],
            "year":          row["year"],
            "abstract":      row["abstract"],
            "conference_id": row["conference_id"],
            "publisher":     row["publisher"],
            "paper_url":     row["paper_url"] if row["paper_url"] else "",
        })
        vecs.append(_blob_to_embedding(row["embedding"]))

    if not records:
        return pd.DataFrame(), np.empty((0,), dtype=np.float32)

    df = pd.DataFrame(records)
    embeddings = np.stack(vecs).astype(np.float32)
    return df, embeddings


def _build_faiss_index(embeddings: np.ndarray):
    import faiss
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def _apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    Apply optional metadata filters (title, authors, year, conference_id)
    to the results DataFrame. Each filter is a substring match (case-insensitive).
    """
    if not filters:
        return df

    mask = pd.Series([True] * len(df), index=df.index)

    for field in ("title", "authors", "year", "conference_id"):
        val = (filters.get(field) or "").strip()
        if val:
            mask &= df[field].str.contains(val, case=False, na=False)

    return df[mask]


# ===========================================================================
# Public API consumed by admin-app.py
# ===========================================================================

def preload_rag_models() -> None:
    """
    Warm up the SentenceTransformer at startup so the first user query
    is not slow. Call this once from __main__ before app.run().
    """
    print("⏳ Pre-loading embedding model …")
    _get_embed_model()
    print("✅ Embedding model ready.")


def invalidate_search_cache() -> None:
    """
    Clear the in-memory search cache.
    Must be called after any paper is deleted so stale results
    are not served to users.
    """
    with _cache_lock:
        _search_cache.clear()


def clean_extracted_text(text: str) -> str:
    """
    Normalise raw extracted text before sending it to the LLM:
      - collapse runs of whitespace / blank lines
      - strip leading/trailing whitespace
    """
    if not text:
        return ""
    # Collapse 3+ consecutive newlines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse inline multiple spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_text_from_pdf_best(filepath: str) -> str:
    """
    Extract text from a PDF using the best available method:
      1. pdfplumber  (fast, text-layer PDFs)
      2. pytesseract OCR via pdf2image (scanned PDFs)
    Returns cleaned plain text, or "" on failure.
    """
    # ── Method 1: pdfplumber ──────────────────────────────────────
    try:
        import pdfplumber
        pages_text = []
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
        if pages_text:
            return clean_extracted_text("\n".join(pages_text))
    except Exception as e:
        print(f"pdfplumber failed ({e}), falling back to OCR …")

    # ── Method 2: Tesseract OCR ───────────────────────────────────
    try:
        import pytesseract
        from pdf2image import convert_from_path

        pages = convert_from_path(filepath, dpi=300)
        ocr_text = "\n".join(pytesseract.image_to_string(p) for p in pages)
        return clean_extracted_text(ocr_text)
    except Exception as e:
        print(f"OCR fallback also failed: {e}")
        return ""


def extract_metadata_from_text(full_text: str, filename: str = "") -> dict:
    """
    Ask the LLM to extract structured metadata from raw paper text.

    Parameters
    ----------
    full_text : str   Full (or truncated) text of the paper.
    filename  : str   Original filename — used as a hint in the prompt.

    Returns
    -------
    dict with keys: title, authors, year, abstract, conference_id, publisher
    All values are strings; missing fields default to "".
    """
    snippet = full_text[:5000]

    prompt = f"""You are a metadata extraction assistant. Extract information from the research paper text below.
You MUST respond with a single JSON object. Every field is required — do NOT leave any field empty or null.
If a value cannot be found, make your best guess from context.
Filename hint: {filename}

Required JSON format:
{{"title":"full paper title here","authors":"author names here","year":"publication year here","abstract":"full abstract text here","conference_id":"conference or journal name here","publisher":"publisher name here"}}

Research paper text:
{snippet}

Respond with ONLY the JSON object. No explanation. No markdown. No blank fields."""

    raw = _ask_ollama(prompt, force_json=True)

    # Parse: prefer the largest JSON object found in the response
    matches = list(re.finditer(r"\{.*?\}", raw, re.DOTALL))
    if matches:
        json_str = max(matches, key=lambda m: len(m.group())).group()
    else:
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start == -1 or end == 0:
            print(f"⚠️  No JSON found in LLM response for {filename}: {raw[:200]}")
            return {k: "" for k in ("title", "authors", "year", "abstract", "conference_id", "publisher")}
        json_str = raw[start:end]

    try:
        metadata = json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"⚠️  JSON decode error for {filename}: {e} | raw: {raw[:200]}")
        return {k: "" for k in ("title", "authors", "year", "abstract", "conference_id", "publisher")}

    # Normalise — ensure all expected keys exist as strings
    for key in ("title", "authors", "year", "abstract", "conference_id", "publisher"):
        metadata[key] = str(metadata.get(key, "") or "").strip()

    return metadata


def update_paper_embedding(paper_id: int, abstract: str) -> None:
    """
    (Re-)generate and store the embedding for a single paper by its DB id.
    Called after INSERT or UPDATE so the FAISS index stays current.

    Embeds a combined string of title + authors + conference + abstract
    so that searches on any metadata field (not just abstract) work correctly.

    Parameters
    ----------
    paper_id : int   Primary key of the paper in research_embeddings.db.
    abstract : str   Abstract text to embed (also fetches other fields from DB).
    """
    # Fetch full metadata so the embedding covers all searchable fields
    conn = _get_db_connection()
    row = conn.execute(
        "SELECT title, authors, conference_id, abstract FROM papers WHERE id = ?",
        (paper_id,)
    ).fetchone()

    if row:
        text_to_embed = (
            f"Title: {row['title']}. "
            f"Authors: {row['authors']}. "
            f"Conference: {row['conference_id']}. "
            f"Abstract: {row['abstract']}"
        )
    else:
        text_to_embed = abstract  # fallback

    model = _get_embed_model()
    vec   = model.encode(text_to_embed).astype(np.float32)
    blob  = _embedding_to_blob(vec)

    conn.execute("UPDATE papers SET embedding = ? WHERE id = ?", (blob, paper_id))
    conn.commit()
    conn.close()

    # Invalidate cache so next search picks up the new vector
    invalidate_search_cache()


def get_rag_answer(query: str, top_k: int = 10, filters: dict = None) -> dict:
    """
    Full RAG query pipeline:
      1. Load all papers + embeddings from SQLite.
      2. Apply optional metadata filters (title, authors, year, conference_id).
      3. Build a FAISS index from the filtered set.
      4. Embed the query and retrieve top_k nearest neighbours.
      5. Ask the LLM to synthesise a grounded answer.

    Parameters
    ----------
    query   : str   Natural-language question from the user.
    top_k   : int   Maximum number of papers to retrieve (default 10).
    filters : dict  Optional keys: title, authors, year, conference_id.
                    Each is a case-insensitive substring match.

    Returns
    -------
    {"answer": str, "papers": list[dict]}
    """
    filters = filters or {}

    # ── Cache key ─────────────────────────────────────────────────
    cache_key = f"{query}|{top_k}|{sorted(filters.items())}"
    with _cache_lock:
        if cache_key in _search_cache:
            return _search_cache[cache_key]

    # ── Load data ─────────────────────────────────────────────────
    df, embeddings = _load_papers_with_embeddings()

    if df.empty:
        result = {
            "answer": "⚠️  No papers found in the database. Please run the ingestion pipeline first.",
            "papers": []
        }
        return result

    # ── Apply metadata filters ────────────────────────────────────
    df_filtered = _apply_filters(df, filters)

    if df_filtered.empty:
        result = {
            "answer": "⚠️  No papers matched your filters. Try broadening your search criteria.",
            "papers": []
        }
        return result

    # Align embeddings to the filtered df rows
    filtered_indices = df_filtered.index.tolist()
    embeddings_filtered = embeddings[filtered_indices]

    # ── FAISS search ──────────────────────────────────────────────
    import faiss  # imported here so module loads even without faiss installed
    index = _build_faiss_index(embeddings_filtered)

    model     = _get_embed_model()
    query_vec = model.encode([query]).astype(np.float32)
    k         = min(top_k, len(df_filtered))
    distances, faiss_indices = index.search(query_vec, k)

    # ── Similarity threshold filter ──────────────────────────────
    # FAISS returns L2 distances: lower = more similar.
    # Papers whose distance exceeds the threshold are unrelated and
    # are dropped so Ollama never sees them.
    SIMILARITY_THRESHOLD = 1.7  # tune: lower = stricter, higher = looser

    results = []
    context = ""
    rank = 1
    for fi, dist in zip(faiss_indices[0], distances[0]):
        if dist > SIMILARITY_THRESHOLD:
            continue                        # too dissimilar — skip
        row = df_filtered.iloc[fi]
        context += (
            f"[{rank}] Title: {row['title']}\n"
            f"    Authors: {row['authors']} ({row['year']})\n"
            f"    Abstract: {row['abstract']}\n---\n"
        )
        results.append(dict(row))
        rank += 1

    # ── No relevant papers found ──────────────────────────────────
    if not results:
        result = {
            "answer": "I don't know based on the available papers.",
            "papers": []
        }
        with _cache_lock:
            _search_cache[cache_key] = result
        return result

    # ── RAG prompt ────────────────────────────────────────────────
    prompt = f"""You are a Research Assistant. Using ONLY the abstracts below, answer the user's query.
If the answer is not covered by the abstracts, say "I don't know based on the available papers."
Do NOT use internal reasoning tags. Provide only the final answer.

Retrieved Papers:
{context}

User Query: {query}

For each relevant paper provide: paper number, title, and a one-sentence "Why this matches" explanation.
"""

    answer = _ask_ollama(prompt)

    result = {"answer": answer, "papers": results}

    # ── Cache and return ──────────────────────────────────────────
    with _cache_lock:
        _search_cache[cache_key] = result

    return result
