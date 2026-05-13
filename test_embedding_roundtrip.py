"""
Test A: test_embedding_roundtrip
=================================
Verifies that converting a numpy float32 vector to a SQLite BLOB
and back produces the exact same values (no data corruption or
precision loss during serialization).

No database, no files, no Ollama needed.
"""

import numpy as np
import pytest

# ── Copy the two helper functions from your notebook ──────────────
# (You can also import them once your notebook is saved as .py)

def embedding_to_blob(vec: np.ndarray) -> bytes:
    """Convert a float32 numpy vector → raw bytes for SQLite BLOB."""
    return vec.astype(np.float32).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    """Convert SQLite BLOB bytes → float32 numpy vector."""
    return np.frombuffer(blob, dtype=np.float32)


# ── Tests ──────────────────────────────────────────────────────────

def test_embedding_roundtrip_values():
    """
    Round-trip: float32 array → bytes → float32 array.
    All values must be exactly identical (no precision loss).
    """
    original = np.array([0.1, 0.5, -0.3, 0.99, 0.0], dtype=np.float32)

    blob      = embedding_to_blob(original)
    recovered = blob_to_embedding(blob)

    np.testing.assert_array_equal(original, recovered)


def test_embedding_roundtrip_shape():
    """
    The recovered array must have the same length as the original.
    Catches off-by-one errors or accidental truncation.
    """
    original  = np.random.rand(384).astype(np.float32)   # typical MiniLM size
    blob      = embedding_to_blob(original)
    recovered = blob_to_embedding(blob)

    assert recovered.shape == original.shape, (
        f"Shape mismatch: expected {original.shape}, got {recovered.shape}"
    )


def test_embedding_roundtrip_dtype():
    """
    The recovered array must stay float32, not silently upcast to float64.
    """
    original  = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    blob      = embedding_to_blob(original)
    recovered = blob_to_embedding(blob)

    assert recovered.dtype == np.float32, (
        f"Dtype mismatch: expected float32, got {recovered.dtype}"
    )
