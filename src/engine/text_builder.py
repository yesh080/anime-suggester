"""Structured text construction helpers for TF-IDF and dense embeddings."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def parse_tags(tags_value: Any) -> list[dict[str, Any]]:
    """Safely parse tags stored as JSON string or list of dicts."""
    if isinstance(tags_value, list):
        return tags_value
    if isinstance(tags_value, str) and tags_value.strip():
        try:
            parsed = json.loads(tags_value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            return []
    return []


def as_str_list(value: Any) -> list[str]:
    """Convert list/ndarray/tuple values into a clean list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    try:
        return [str(item).strip() for item in value if item is not None and str(item).strip()]
    except TypeError:
        return []


def build_anime_text(row: pd.Series | dict[str, Any], max_tags: int = 15) -> str:
    """Combine title, genres, top ranked tags, and synopsis into one structured string."""
    title = str(row.get("title") or "").strip()
    genres = as_str_list(row.get("genres"))
    tags = parse_tags(row.get("tags_json", row.get("tags")))
    tag_names = [
        str(t["name"]).strip()
        for t in sorted(tags, key=lambda x: float(x.get("rank", 0)), reverse=True)[:max_tags]
        if t.get("name")
    ]
    synopsis = str(row.get("synopsis") or "").strip()

    parts: list[str] = []
    if title:
        parts.append(f"Title: {title}")
    if genres:
        parts.append(f"Genres: {', '.join(genres)}")
    if tag_names:
        parts.append(f"Themes: {', '.join(tag_names)}")
    if synopsis:
        parts.append(f"Synopsis: {synopsis}")
    return "\n".join(parts)


def build_corpus(df: pd.DataFrame, max_tags: int = 15) -> list[str]:
    """Build text strings for all rows in a DataFrame."""
    return [build_anime_text(row, max_tags=max_tags) for _, row in df.iterrows()]
