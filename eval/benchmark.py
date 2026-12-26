"""Phase 4: Offline benchmark comparing TF-IDF baseline vs. Hybrid AI recommender."""

from __future__ import annotations

import pandas as pd

from src.config import EMBEDDINGS_PATH, FAISS_INDEX_PATH, PARQUET_PATH
from src.engine.baseline import TfidfBaselineRecommender
from src.engine.recommender import HybridAnimeRecommender

# Curated ground-truth expectations (source title -> acceptable similar anime titles)
BENCHMARK_CASES: dict[str, list[str]] = {
    "Death Note": [
        "Code Geass: Lelouch of the Rebellion",
        "Monster",
        "PSYCHO-PASS",
        "Erased",
        "Tomodachi Game",
    ],
    "Cowboy Bebop": [
        "Samurai Champloo",
        "Trigun",
        "Black Lagoon",
        "Space Dandy",
        "Outlaw Star",
    ],
    "Attack on Titan": [
        "Vinland Saga",
        "Kabaneri of the Iron Fortress",
        "The Promised Neverland",
        "86 EIGHTY-SIX",
        "Code Geass: Lelouch of the Rebellion",
    ],
    "Fullmetal Alchemist: Brotherhood": [
        "Hunter x Hunter (2011)",
        "Attack on Titan",
        "D.Gray-man",
        "Blue Exorcist",
        "Magi: The Labyrinth of Magic",
    ],
    "Steins;Gate": [
        "Erased",
        "Re:ZERO -Starting Life in Another World-",
        "The Melancholy of Haruhi Suzumiya",
        "Link Click",
        "Summer Time Rendering",
    ],
}


def evaluate_model(name: str, recommend_fn, top_k: int = 10) -> tuple[float, float]:
    """Compute mean Hit@K and Precision@K across benchmark queries."""
    hits = 0
    precision_sum = 0.0
    evaluated = 0

    for source, expected in BENCHMARK_CASES.items():
        expected_norm = {e.casefold() for e in expected}
        try:
            output = recommend_fn(source, top_k)
        except ValueError:
            print(f"  [skip] '{source}' not found in dataset")
            continue

        evaluated += 1
        rec_titles = [r["title"].casefold() for r in output["results"]]
        matched_count = sum(
            1
            for rec in rec_titles
            if any(exp in rec or rec in exp for exp in expected_norm)
        )
        if matched_count > 0:
            hits += 1
        precision_sum += matched_count / top_k

        print(f"  [{name}] {source:<34} -> {matched_count}/{len(expected)} expected in top {top_k}")

    hit_rate = (hits / evaluated) if evaluated else 0.0
    precision = (precision_sum / evaluated) if evaluated else 0.0
    return hit_rate, precision


def main() -> None:
    if not PARQUET_PATH.exists():
        raise SystemExit(
            f"Dataset not found at {PARQUET_PATH}. Run: uv run python -m src.data_pipeline.fetch_anilist"
        )

    df = pd.read_parquet(PARQUET_PATH)
    tfidf = TfidfBaselineRecommender(df)

    print("\n=== TF-IDF Baseline (Phase 2) ===")
    tfidf_hit, tfidf_prec = evaluate_model(
        "TF-IDF",
        lambda title, k: tfidf.recommend(title, top_k=k, exclude_same_franchise=True),
    )

    hybrid_hit = None
    hybrid_prec = None
    if FAISS_INDEX_PATH.exists() or EMBEDDINGS_PATH.exists():
        hybrid = HybridAnimeRecommender.from_artifacts(PARQUET_PATH, FAISS_INDEX_PATH)
        print("\n=== Hybrid AI (FAISS + Tags + Genres, Phase 3) ===")
        hybrid_hit, hybrid_prec = evaluate_model(
            "Hybrid",
            lambda title, k: hybrid.recommend(title, top_k=k, exclude_same_franchise=True),
        )
    else:
        print(
            f"\n[info] FAISS index not found at {FAISS_INDEX_PATH}. "
            "Run `uv run python -m src.engine.indexer` to benchmark Hybrid AI."
        )

    print("\n=== Summary ===")
    print(f"{'Model':<22} | {'Hit@10':>8} | {'Precision@10':>12}")
    print("-" * 49)
    print(f"{'TF-IDF Baseline':<22} | {tfidf_hit:>8.2%} | {tfidf_prec:>12.2%}")
    if hybrid_hit is not None and hybrid_prec is not None:
        print(f"{'Hybrid AI (FAISS)':<22} | {hybrid_hit:>8.2%} | {hybrid_prec:>12.2%}")


if __name__ == "__main__":
    main()
