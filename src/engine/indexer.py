"""Phase 3: Encode anime corpus into normalized embeddings and save vector index."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import (
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    PARQUET_PATH,
)
from src.engine.text_builder import build_corpus
from src.engine.vector_index import HAS_FAISS, VectorIndex, build_index_from_vectors, faiss


def build_faiss_index(
    parquet_path: Path = PARQUET_PATH,
    index_path: Path = FAISS_INDEX_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 64,
) -> VectorIndex:
    """Encode anime text descriptions and save embeddings + FAISS index (when available)."""
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {parquet_path}. Run: python -m src.data_pipeline.fetch_anilist"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path).reset_index(drop=True)
    corpus = build_corpus(df)

    print(f"Loading embedding model '{model_name}' (local, free)...")
    model = SentenceTransformer(model_name)

    print(f"Encoding {len(corpus)} anime entries...")
    embeddings = model.encode(
        corpus,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    np.save(str(embeddings_path), embeddings)
    print(f"Saved normalized embeddings ({embeddings.shape}) to {embeddings_path}")

    index = build_index_from_vectors(embeddings)
    if HAS_FAISS and faiss is not None:
        faiss.write_index(index, str(index_path))
        print(f"Saved FAISS index ({index.ntotal} vectors, dim={index.d}) to {index_path}")
    else:
        print(
            "FAISS native DLL unavailable in this environment; "
            f"using exact-cosine NumPy index backed by {embeddings_path}."
        )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build semantic vector index for anime dataset.")
    parser.add_argument("--model", default=EMBEDDING_MODEL_NAME, help="SentenceTransformer model name")
    parser.add_argument("--batch-size", type=int, default=64, help="Encoding batch size")
    args = parser.parse_args()

    build_faiss_index(model_name=args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
