"""Fuzzy title matching across English, Romaji, native titles, and synonyms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from rapidfuzz import fuzz, process

from src.engine.text_builder import as_str_list


@dataclass(frozen=True)
class MatchResult:
    """Resolved anime title match."""

    row_index: int
    anime_id: int
    title: str
    matched_alias: str
    score: float


class AnimeMatcher:
    """Fast fuzzy lookup over all known title variants for every anime."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self._alias_to_idx: dict[str, int] = {}
        self._alias_display: dict[str, str] = {}
        self._choices: list[str] = []

        for idx, row in self.df.iterrows():
            candidates = [
                str(row.get("title") or "").strip(),
                str(row.get("title_english") or "").strip(),
                str(row.get("title_romaji") or "").strip(),
                str(row.get("title_native") or "").strip(),
                *as_str_list(row.get("synonyms")),
            ]
            for alias in candidates:
                if not alias:
                    continue
                norm = alias.casefold()
                if norm not in self._alias_to_idx:
                    self._alias_to_idx[norm] = int(idx)
                    self._alias_display[norm] = alias
                    self._choices.append(norm)

    def _build_result(self, norm_alias: str, score: float) -> MatchResult:
        row_idx = self._alias_to_idx[norm_alias]
        row = self.df.iloc[row_idx]
        return MatchResult(
            row_index=row_idx,
            anime_id=int(row["id"]),
            title=str(row["title"]),
            matched_alias=self._alias_display[norm_alias],
            score=float(score),
        )

    def search(self, query: str, limit: int = 8, score_cutoff: float = 45.0) -> list[MatchResult]:
        """Return up to `limit` unique anime matches ordered by fuzzy score."""
        cleaned = (query or "").strip().casefold()
        if not cleaned or not self._choices:
            return []

        raw_matches = process.extract(
            cleaned,
            self._choices,
            scorer=fuzz.WRatio,
            limit=max(limit * 4, 20),
            score_cutoff=score_cutoff,
        )

        # Exact normalized alias always ranks first
        results: list[MatchResult] = []
        seen_indices: set[int] = set()

        if cleaned in self._alias_to_idx:
            exact = self._build_result(cleaned, 100.0)
            results.append(exact)
            seen_indices.add(exact.row_index)

        for norm_alias, score, _ in raw_matches:
            row_idx = self._alias_to_idx[norm_alias]
            if row_idx in seen_indices:
                continue
            seen_indices.add(row_idx)
            results.append(self._build_result(norm_alias, score))
            if len(results) >= limit:
                break

        return results

    def match(self, query: str, score_cutoff: float = 55.0) -> MatchResult | None:
        """Resolve a query string to the best matching anime, or None if too weak."""
        hits = self.search(query, limit=1, score_cutoff=score_cutoff)
        return hits[0] if hits else None

    def get_row(self, query: str, score_cutoff: float = 55.0) -> dict[str, Any] | None:
        """Convenience helper returning the matched anime row as a dict."""
        result = self.match(query, score_cutoff=score_cutoff)
        if result is None:
            return None
        return self.df.iloc[result.row_index].to_dict()
