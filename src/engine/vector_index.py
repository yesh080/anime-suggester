"""Exact cosine vector index backed by FAISS when available, or NumPy fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:
    faiss = None  # type: ignore
    HAS_FAISS = False


class VectorIndex(Protocol):
    ntotal: int
    d: int

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...
    def reconstruct(self, idx: int, out: np.ndarray | None = None) -> np.ndarray: ...


class NumpyFlatIPIndex:
    """Exact inner-product (cosine on L2-normalized vectors) index using NumPy."""

    def __init__(self, embeddings: np.ndarray) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._vectors = (arr / norms).astype(np.float32)
        self.ntotal = int(self._vectors.shape[0])
        self.d = int(self._vectors.shape[1])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        q_norms = np.linalg.norm(q, axis=1, keepdims=True)
        q_norms = np.where(q_norms == 0, 1.0, q_norms)
        q = q / q_norms

        sims = q @ self._vectors.T  # shape: (batch, ntotal)
        top_k = min(max(int(k), 1), self.ntotal)
        idx = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
        top_scores = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-top_scores, axis=1)
        sorted_idx = np.take_along_axis(idx, order, axis=1)
        sorted_scores = np.take_along_axis(top_scores, order, axis=1)
        return sorted_scores.astype(np.float32), sorted_idx.astype(np.int64)

    def reconstruct(self, idx: int, out: np.ndarray | None = None) -> np.ndarray:
        vec = self._vectors[int(idx)]
        if out is not None:
            out[...] = vec
            return out
        return vec.copy()


def build_index_from_vectors(embeddings: np.ndarray) -> VectorIndex:
    """Create a normalized FAISS IndexFlatIP if available, else NumpyFlatIPIndex."""
    arr = np.asarray(embeddings, dtype=np.float32).copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    arr /= norms

    if HAS_FAISS and faiss is not None:
        index = faiss.IndexFlatIP(arr.shape[1])
        index.add(arr)
        return index
    return NumpyFlatIPIndex(arr)


def load_vector_index(
    faiss_path: Path,
    embeddings_path: Path,
) -> VectorIndex:
    """Load FAISS index when available and present; otherwise load NumPy embeddings."""
    if HAS_FAISS and faiss is not None and faiss_path.exists():
        return faiss.read_index(str(faiss_path))
    if embeddings_path.exists():
        return NumpyFlatIPIndex(np.load(str(embeddings_path)))
    raise FileNotFoundError(
        f"Vector index not found ({faiss_path} or {embeddings_path}). "
        "Run: python -m src.engine.indexer"
    )
