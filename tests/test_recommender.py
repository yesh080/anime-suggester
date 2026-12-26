"""Unit tests for the hybrid recommender and scoring utilities."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.engine.recommender import (
    HybridAnimeRecommender,
    compute_genre_jaccard,
    compute_weighted_tag_overlap,
)
from src.engine.vector_index import build_index_from_vectors


def _make_engine() -> HybridAnimeRecommender:
    df = pd.DataFrame(
        [
            {
                "id": 1,
                "franchise_id": 1,
                "title": "Death Note",
                "title_english": "Death Note",
                "title_romaji": "DEATH NOTE",
                "title_native": "",
                "synonyms": [],
                "synopsis": "A student finds a notebook that kills people.",
                "format": "TV",
                "episodes": 37,
                "average_score": 84,
                "season_year": 2006,
                "genres": ["Mystery", "Psychological", "Thriller"],
                "tags_json": json.dumps([{"name": "Mind Games", "rank": 95}, {"name": "Crime", "rank": 80}]),
                "cover_image": "",
                "site_url": "",
            },
            {
                "id": 2,
                "franchise_id": 1,  # Same franchise as Death Note
                "title": "Death Note Relight",
                "title_english": "Death Note Relight",
                "title_romaji": "Death Note Relight",
                "title_native": "",
                "synonyms": [],
                "synopsis": "Summary film of Death Note.",
                "format": "MOVIE",
                "episodes": 1,
                "average_score": 76,
                "season_year": 2007,
                "genres": ["Mystery", "Psychological", "Thriller"],
                "tags_json": json.dumps([{"name": "Mind Games", "rank": 92}, {"name": "Crime", "rank": 78}]),
                "cover_image": "",
                "site_url": "",
            },
            {
                "id": 3,
                "franchise_id": 3,
                "title": "Code Geass",
                "title_english": "Code Geass",
                "title_romaji": "Code Geass",
                "title_native": "",
                "synonyms": [],
                "synopsis": "A exiled prince gains power to overthrow an empire.",
                "format": "TV",
                "episodes": 25,
                "average_score": 85,
                "season_year": 2006,
                "genres": ["Action", "Psychological", "Thriller"],
                "tags_json": json.dumps([{"name": "Mind Games", "rank": 90}, {"name": "Rebellion", "rank": 85}]),
                "cover_image": "",
                "site_url": "",
            },
            {
                "id": 4,
                "franchise_id": 4,
                "title": "Slice Show",
                "title_english": "Slice Show",
                "title_romaji": "Slice Show",
                "title_native": "",
                "synonyms": [],
                "synopsis": "Relaxing tea time after school.",
                "format": "OVA",
                "episodes": 6,
                "average_score": 68,
                "season_year": 2015,
                "genres": ["Slice of Life", "Comedy"],
                "tags_json": json.dumps([{"name": "School", "rank": 90}]),
                "cover_image": "",
                "site_url": "",
            },
        ]
    )

    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.05, 0.0],
            [0.85, 0.25, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    index = build_index_from_vectors(vecs)
    return HybridAnimeRecommender(df=df, index=index)


def test_scoring_helpers_bounds() -> None:
    g_score, shared_g = compute_genre_jaccard(["Action", "Drama"], ["Drama", "Sci-Fi"])
    assert 0.0 <= g_score <= 1.0
    assert shared_g == ["Drama"]

    t_score, shared_t = compute_weighted_tag_overlap(
        {"Mind Games": 0.9, "Crime": 0.7},
        {"Mind Games": 0.8, "Rebellion": 0.6},
    )
    assert 0.0 <= t_score <= 1.0
    assert shared_t == ["Mind Games"]


def test_franchise_exclusion() -> None:
    engine = _make_engine()
    res_excluded = engine.recommend("Death Note", top_k=5, exclude_same_franchise=True)
    titles_excluded = [r["title"] for r in res_excluded["results"]]
    assert "Death Note Relight" not in titles_excluded
    assert titles_excluded[0] == "Code Geass"

    res_included = engine.recommend("Death Note", top_k=5, exclude_same_franchise=False)
    titles_included = [r["title"] for r in res_included["results"]]
    assert "Death Note Relight" in titles_included


def test_score_bounds_and_filters() -> None:
    engine = _make_engine()
    res = engine.recommend(
        "Death Note",
        top_k=5,
        exclude_same_franchise=True,
        min_score=80,
        formats=["TV"],
        max_episodes=30,
    )
    assert len(res["results"]) == 1
    item = res["results"][0]
    assert item["title"] == "Code Geass"
    for key in ("score", "semantic_score", "tag_score", "genre_score"):
        assert 0.0 <= item[key] <= 1.0
