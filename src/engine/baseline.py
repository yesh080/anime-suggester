"""Phase 2 TF-IDF + cosine similarity baseline recommender."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.config import PARQUET_PATH
from src.engine.matcher import AnimeMatcher
from src.engine.text_builder import as_str_list, build_corpus


class TfidfBaselineRecommender:
    """Fast lexical baseline for comparing against dense AI embeddings."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.matcher = AnimeMatcher(self.df)
        self.corpus = build_corpus(self.df)
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20_000,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    def recommend(
        self,
        title: str,
        top_k: int = 10,
        exclude_same_franchise: bool = True,
        min_score: int = 0,
    ) -> dict[str, Any]:
        """Return top-k TF-IDF similar anime for a given title."""
        match = self.matcher.match(title)
        if match is None:
            raise ValueError(f"Could not find an anime matching '{title}'.")

        src_idx = match.row_index
        src_row = self.df.iloc[src_idx]
        src_franchise = src_row.get("franchise_id", src_row["id"])

        sims = linear_kernel(self.tfidf_matrix[src_idx : src_idx + 1], self.tfidf_matrix).ravel()
        ranked_indices = np.argsort(-sims)

        recs: list[dict[str, Any]] = []
        for idx in ranked_indices:
            if idx == src_idx:
                continue
            cand = self.df.iloc[int(idx)]
            if exclude_same_franchise and cand.get("franchise_id", cand["id"]) == src_franchise:
                continue
            if int(cand.get("average_score") or 0) < min_score:
                continue

            recs.append(
                {
                    "id": int(cand["id"]),
                    "title": str(cand["title"]),
                    "score": float(np.clip(sims[idx], 0.0, 1.0)),
                    "average_score": int(cand.get("average_score") or 0),
                    "format": str(cand.get("format") or "UNKNOWN"),
                    "episodes": int(cand.get("episodes") or 0),
                    "genres": as_str_list(cand.get("genres")),
                }
            )
            if len(recs) >= top_k:
                break

        return {
            "query": title,
            "matched_title": match.title,
            "matched_id": match.anime_id,
            "match_confidence": round(match.score, 2),
            "results": recs,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TF-IDF baseline anime recommender.")
    parser.add_argument("title", help="Anime title to query")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results to display")
    parser.add_argument(
        "--include-franchise",
        action="store_true",
        help="Include sequels/spinoffs from the same franchise",
    )
    args = parser.parse_args()

    if not PARQUET_PATH.exists():
        raise SystemExit(
            f"Dataset not found at {PARQUET_PATH}. Run: uv run python -m src.data_pipeline.fetch_anilist"
        )

    df = pd.read_parquet(PARQUET_PATH)
    engine = TfidfBaselineRecommender(df)
    output = engine.recommend(
        args.title,
        top_k=args.top_k,
        exclude_same_franchise=not args.include_franchise,
    )

    print(f"\nQuery: {output['query']} -> Matched: {output['matched_title']} ({output['match_confidence']}%)")
    print("-" * 72)
    for rank, item in enumerate(output["results"], start=1):
        genres = ", ".join(item["genres"][:3])
        print(
            f"{rank:2d}. {item['title']:<42} | sim={item['score']:.3f} | "
            f"{item['format']:<5} | {genres}"
        )


if __name__ == "__main__":
    main()
