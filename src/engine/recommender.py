"""Phase 3: Hybrid semantic + tag + genre anime recommender powered by FAISS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CANDIDATE_POOL_SIZE,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    GENRE_WEIGHT,
    PARQUET_PATH,
    SEMANTIC_WEIGHT,
    TAG_WEIGHT,
)
from src.engine.matcher import AnimeMatcher
from src.engine.text_builder import as_str_list, parse_tags
from src.engine.vector_index import VectorIndex, load_vector_index


def compute_genre_jaccard(genres_a: list[str], genres_b: list[str]) -> tuple[float, list[str]]:
    """Compute Jaccard similarity over two anime's genre sets."""
    set_a = set(genres_a)
    set_b = set(genres_b)
    if not set_a and not set_b:
        return 0.0, []
    shared = sorted(set_a & set_b)
    union_size = len(set_a | set_b)
    return (len(shared) / union_size) if union_size else 0.0, shared


def compute_weighted_tag_overlap(
    tags_a: dict[str, float],
    tags_b: dict[str, float],
    max_shared: int = 6,
) -> tuple[float, list[str]]:
    """Weighted Jaccard overlap using AniList tag rank percentages [0..100]."""
    if not tags_a or not tags_b:
        return 0.0, []

    all_keys = set(tags_a) | set(tags_b)
    numerator = 0.0
    denominator = 0.0
    shared_scores: list[tuple[str, float]] = []

    for tag in all_keys:
        wa = tags_a.get(tag, 0.0)
        wb = tags_b.get(tag, 0.0)
        lo = min(wa, wb)
        hi = max(wa, wb)
        numerator += lo
        denominator += hi
        if wa > 0.0 and wb > 0.0:
            shared_scores.append((tag, lo))

    shared_scores.sort(key=lambda pair: pair[1], reverse=True)
    shared_names = [name for name, _ in shared_scores[:max_shared]]
    score = (numerator / denominator) if denominator > 0.0 else 0.0
    return float(np.clip(score, 0.0, 1.0)), shared_names


class HybridAnimeRecommender:
    """Retrieves candidates via FAISS and re-ranks with a hybrid similarity score."""

    def __init__(
        self,
        df: pd.DataFrame,
        index: VectorIndex,
        semantic_weight: float = SEMANTIC_WEIGHT,
        tag_weight: float = TAG_WEIGHT,
        genre_weight: float = GENRE_WEIGHT,
        candidate_pool_size: int = CANDIDATE_POOL_SIZE,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.index = index
        self.semantic_weight = semantic_weight
        self.tag_weight = tag_weight
        self.genre_weight = genre_weight
        self.candidate_pool_size = candidate_pool_size
        self.matcher = AnimeMatcher(self.df)

        # Precompute genre lists and normalized tag weight maps for fast re-ranking
        self._genres: list[list[str]] = [as_str_list(g) for g in self.df["genres"]]
        self._tags: list[dict[str, float]] = []
        for raw in self.df["tags_json"] if "tags_json" in self.df.columns else [[] for _ in range(len(self.df))]:
            parsed = parse_tags(raw)
            self._tags.append(
                {
                    str(t["name"]).strip(): float(t.get("rank", 0)) / 100.0
                    for t in parsed
                    if t.get("name") and float(t.get("rank", 0)) > 0
                }
            )

    @classmethod
    def from_artifacts(
        cls,
        parquet_path: Path = PARQUET_PATH,
        index_path: Path = FAISS_INDEX_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
    ) -> "HybridAnimeRecommender":
        """Load dataset and vector index (FAISS or NumPy fallback) from disk."""
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {parquet_path}. Run: python -m src.data_pipeline.fetch_anilist"
            )
        df = pd.read_parquet(parquet_path)
        index = load_vector_index(index_path, embeddings_path)
        return cls(df=df, index=index)

    def _get_row_vector(self, row_idx: int) -> np.ndarray:
        vec = np.zeros((1, self.index.d), dtype=np.float32)
        self.index.reconstruct(row_idx, vec[0])
        return vec

    def search_titles(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Autocomplete fuzzy title search."""
        matches = self.matcher.search(query, limit=limit)
        out: list[dict[str, Any]] = []
        for m in matches:
            row = self.df.iloc[m.row_index]
            out.append(
                {
                    "id": m.anime_id,
                    "title": m.title,
                    "matched_alias": m.matched_alias,
                    "confidence": round(m.score, 1),
                    "format": str(row.get("format") or "UNKNOWN"),
                    "season_year": int(row.get("season_year") or 0),
                    "average_score": int(row.get("average_score") or 0),
                }
            )
        return out

    def recommend(
        self,
        title: str,
        top_k: int = 10,
        exclude_same_franchise: bool = True,
        min_score: int = 0,
        genres: list[str] | None = None,
        formats: list[str] | None = None,
        max_episodes: int | None = None,
    ) -> dict[str, Any]:
        """Return ranked hybrid recommendations with full score breakdowns."""
        match = self.matcher.match(title)
        if match is None:
            raise ValueError(f"Could not find an anime matching '{title}'.")

        src_idx = match.row_index
        src_row = self.df.iloc[src_idx]
        src_franchise = src_row.get("franchise_id", src_row["id"])
        src_genres = self._genres[src_idx]
        src_tags = self._tags[src_idx]

        # Retrieve a wide candidate pool from FAISS (exact cosine via IndexFlatIP)
        pool_k = min(max(self.candidate_pool_size, top_k * 5), self.index.ntotal)
        query_vec = self._get_row_vector(src_idx)
        scores, indices = self.index.search(query_vec, pool_k)

        genre_filter = {g.strip().casefold() for g in (genres or []) if g.strip()}
        format_filter = {f.strip().upper() for f in (formats or []) if f.strip()}

        candidates: list[dict[str, Any]] = []
        for raw_sim, cand_idx_raw in zip(scores[0], indices[0]):
            cand_idx = int(cand_idx_raw)
            if cand_idx < 0 or cand_idx == src_idx:
                continue

            cand = self.df.iloc[cand_idx]
            if exclude_same_franchise and cand.get("franchise_id", cand["id"]) == src_franchise:
                continue

            avg_score = int(cand.get("average_score") or 0)
            if avg_score < min_score:
                continue

            fmt = str(cand.get("format") or "UNKNOWN").upper()
            if format_filter and fmt not in format_filter:
                continue

            episodes = int(cand.get("episodes") or 0)
            if max_episodes is not None and max_episodes > 0 and episodes > max_episodes:
                continue

            cand_genres = self._genres[cand_idx]
            if genre_filter and not (genre_filter & {g.casefold() for g in cand_genres}):
                continue

            semantic_score = float(np.clip((float(raw_sim) + 1.0) / 2.0 if raw_sim < 0 else float(raw_sim), 0.0, 1.0))
            genre_score, shared_genres = compute_genre_jaccard(src_genres, cand_genres)
            tag_score, shared_tags = compute_weighted_tag_overlap(src_tags, self._tags[cand_idx])

            final_score = float(
                np.clip(
                    self.semantic_weight * semantic_score
                    + self.tag_weight * tag_score
                    + self.genre_weight * genre_score,
                    0.0,
                    1.0,
                )
            )

            candidates.append(
                {
                    "id": int(cand["id"]),
                    "title": str(cand["title"]),
                    "title_romaji": str(cand.get("title_romaji") or ""),
                    "format": fmt,
                    "episodes": episodes,
                    "average_score": avg_score,
                    "season_year": int(cand.get("season_year") or 0),
                    "cover_image": str(cand.get("cover_image") or ""),
                    "site_url": str(cand.get("site_url") or ""),
                    "synopsis": str(cand.get("synopsis") or ""),
                    "genres": cand_genres,
                    "score": round(final_score, 4),
                    "semantic_score": round(semantic_score, 4),
                    "tag_score": round(tag_score, 4),
                    "genre_score": round(genre_score, 4),
                    "shared_genres": shared_genres,
                    "shared_tags": shared_tags,
                }
            )

        candidates.sort(key=lambda item: item["score"], reverse=True)
        return {
            "query": title,
            "matched": {
                "id": match.anime_id,
                "title": match.title,
                "matched_alias": match.matched_alias,
                "confidence": round(match.score, 1),
                "genres": src_genres,
                "format": str(src_row.get("format") or "UNKNOWN"),
                "average_score": int(src_row.get("average_score") or 0),
                "cover_image": str(src_row.get("cover_image") or ""),
                "site_url": str(src_row.get("site_url") or ""),
            },
            "results": candidates[:top_k],
        }
