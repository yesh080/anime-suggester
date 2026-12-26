"""Unit tests for fuzzy title matching."""

from __future__ import annotations

import pandas as pd

from src.engine.matcher import AnimeMatcher


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": 1,
                "title": "Attack on Titan",
                "title_english": "Attack on Titan",
                "title_romaji": "Shingeki no Kyojin",
                "title_native": "進撃の巨人",
                "synonyms": ["AoT", "Attack of Titan"],
            },
            {
                "id": 2,
                "title": "Death Note",
                "title_english": "Death Note",
                "title_romaji": "DEATH NOTE",
                "title_native": "デスノート",
                "synonyms": ["DN"],
            },
            {
                "id": 3,
                "title": "Cowboy Bebop",
                "title_english": "Cowboy Bebop",
                "title_romaji": "Cowboy Bebop",
                "title_native": "カウボーイビバップ",
                "synonyms": [],
            },
        ]
    )


def test_exact_english_and_romaji_match() -> None:
    matcher = AnimeMatcher(_sample_df())
    assert matcher.match("Attack on Titan").anime_id == 1
    assert matcher.match("Shingeki no Kyojin").anime_id == 1


def test_synonym_and_typo_match() -> None:
    matcher = AnimeMatcher(_sample_df())
    assert matcher.match("AoT").anime_id == 1
    assert matcher.match("Deth Noot").anime_id == 2
    assert matcher.match("Cowby Bebp").anime_id == 3


def test_search_returns_unique_entries() -> None:
    matcher = AnimeMatcher(_sample_df())
    results = matcher.search("attack", limit=5)
    ids = [r.anime_id for r in results]
    assert len(ids) == len(set(ids))
    assert ids[0] == 1
