"""Phase 5: FastAPI backend serving fuzzy search and hybrid recommendations."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.config import FAISS_INDEX_PATH, LLM_PROVIDER, PARQUET_PATH
from src.engine.explainer import AnimeExplainer
from src.engine.recommender import HybridAnimeRecommender

app = FastAPI(
    title="Anime Suggester API",
    version="0.1.0",
    description="Hybrid AI anime recommendations powered by AniList, Sentence Transformers, and FAISS.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _load_recommender() -> HybridAnimeRecommender:
    return HybridAnimeRecommender.from_artifacts(PARQUET_PATH, FAISS_INDEX_PATH)


@lru_cache(maxsize=1)
def _load_explainer() -> AnimeExplainer:
    return AnimeExplainer(provider=LLM_PROVIDER)


def get_recommender() -> HybridAnimeRecommender:
    try:
        return _load_recommender()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def get_explainer() -> AnimeExplainer:
    return _load_explainer()


@app.get("/health")
def health(recommender: HybridAnimeRecommender = Depends(get_recommender)) -> dict[str, Any]:
    """Return index readiness and dataset size."""
    return {
        "status": "ok",
        "anime_count": len(recommender.df),
        "index_vectors": int(recommender.index.ntotal),
        "llm_provider": LLM_PROVIDER,
    }


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, description="Anime title query"),
    limit: int = Query(8, ge=1, le=25),
    recommender: HybridAnimeRecommender = Depends(get_recommender),
) -> dict[str, Any]:
    """Fuzzy autocomplete over English, Romaji, native titles, and synonyms."""
    matches = recommender.search_titles(query=q, limit=limit)
    return {"query": q, "results": matches}


@app.get("/recommend")
def recommend(
    title: str = Query(..., min_length=1, description="Source anime title"),
    top_k: int = Query(10, ge=1, le=30),
    exclude_franchise: bool = Query(True, description="Exclude sequels/spinoffs in same franchise"),
    min_score: int = Query(0, ge=0, le=100),
    genres: str = Query("", description="Comma-separated genre filter"),
    formats: str = Query("", description="Comma-separated format filter (TV,MOVIE,OVA,ONA,SPECIAL)"),
    max_episodes: int | None = Query(None, ge=1),
    recommender: HybridAnimeRecommender = Depends(get_recommender),
    explainer: AnimeExplainer = Depends(get_explainer),
) -> dict[str, Any]:
    """Return ranked hybrid recommendations with score breakdowns and explanations."""
    genre_list = [g.strip() for g in genres.split(",") if g.strip()] or None
    format_list = [f.strip().upper() for f in formats.split(",") if f.strip()] or None

    try:
        payload = recommender.recommend(
            title=title,
            top_k=top_k,
            exclude_same_franchise=exclude_franchise,
            min_score=min_score,
            genres=genre_list,
            formats=format_list,
            max_episodes=max_episodes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    source = payload["matched"]
    for item in payload["results"]:
        item["explanation"] = explainer.explain(
            source_id=source["id"],
            source_title=source["title"],
            candidate=item,
        )

    return payload
