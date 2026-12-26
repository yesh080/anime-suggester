"""Fetch, clean, and save anime metadata from the free AniList GraphQL API."""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from typing import Any

import pandas as pd
import requests

from src.config import (
    ANILIST_API_URL,
    ANILIST_PER_PAGE,
    ANILIST_RELATION_TYPES,
    ANILIST_TOP_N,
    DATA_DIR,
    PARQUET_PATH,
    RAW_JSON_PATH,
)

ANILIST_QUERY = """
query ($page: Int, $perPage: Int) {
  Page(page: $page, perPage: $perPage) {
    pageInfo {
      currentPage
      hasNextPage
    }
    media(type: ANIME, sort: POPULARITY_DESC) {
      id
      title {
        romaji
        english
        native
      }
      synonyms
      description(asHtml: false)
      format
      episodes
      averageScore
      popularity
      seasonYear
      status
      genres
      tags {
        name
        rank
        isMediaSpoiler
      }
      coverImage {
        large
      }
      siteUrl
      relations {
        edges {
          relationType
          node {
            id
            type
          }
        }
      }
    }
  }
}
"""

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_description(raw: str | None) -> str:
    """Remove HTML tags, decode entities, and normalize whitespace."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("(Source:", " (Source:")
    text = re.sub(r"\(Source:[^)]*\)", "", text, flags=re.IGNORECASE)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _post_with_retry(
    session: requests.Session,
    query: str,
    variables: dict[str, Any],
    max_retries: int = 6,
) -> dict[str, Any]:
    """Send a GraphQL request with retry/backoff for HTTP 429 and transient errors."""
    for attempt in range(max_retries):
        try:
            response = session.post(
                ANILIST_API_URL,
                json={"query": query, "variables": variables},
                timeout=30,
            )
        except requests.RequestException as exc:
            wait = min(2 ** attempt, 30)
            print(f"[retry {attempt + 1}/{max_retries}] Network error: {exc}. Sleeping {wait}s...")
            time.sleep(wait)
            continue

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            wait = int(retry_after) + 1 if retry_after and retry_after.isdigit() else min(15 * (attempt + 1), 90)
            print(f"[rate limit 429] Sleeping {wait}s before retry...")
            time.sleep(wait)
            continue

        if 500 <= response.status_code < 600:
            wait = min(2 ** attempt * 2, 30)
            print(f"[HTTP {response.status_code}] Sleeping {wait}s before retry...")
            time.sleep(wait)
            continue

        response.raise_for_status()
        payload = response.json()
        if "errors" in payload:
            raise RuntimeError(f"AniList GraphQL errors: {payload['errors']}")
        return payload

    raise RuntimeError("Exceeded maximum retries while fetching from AniList API.")


def fetch_raw_media(top_n: int = ANILIST_TOP_N, per_page: int = ANILIST_PER_PAGE) -> list[dict[str, Any]]:
    """Fetch paginated anime entries sorted by popularity."""
    results: list[dict[str, Any]] = []
    page = 1
    session = requests.Session()
    session.headers.update({"Content-Type": "application/json", "Accept": "application/json"})

    while len(results) < top_n:
        payload = _post_with_retry(
            session,
            ANILIST_QUERY,
            {"page": page, "perPage": per_page},
        )
        page_data = payload["data"]["Page"]
        media_list = page_data.get("media") or []
        if not media_list:
            break

        results.extend(media_list)
        print(f"Fetched page {page} ({len(results)}/{top_n} anime)")

        if not page_data["pageInfo"].get("hasNextPage"):
            break

        page += 1
        # Respect AniList public rate limit gently (~30-90 req/min depending on window)
        time.sleep(0.7)

    return results[:top_n]


class _UnionFind:
    """Disjoint set structure to group anime into franchises."""

    def __init__(self, ids: list[int]) -> None:
        self.parent = {item: item for item in ids}

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def normalize_records(raw_media: list[dict[str, Any]]) -> pd.DataFrame:
    """Clean raw AniList records and compute connected franchise IDs."""
    records: list[dict[str, Any]] = []
    all_ids: list[int] = []
    id_set: set[int] = set()

    for item in raw_media:
        anime_id = int(item["id"])
        if anime_id in id_set:
            continue
        id_set.add(anime_id)
        all_ids.append(anime_id)

        title = item.get("title") or {}
        romaji = (title.get("romaji") or "").strip()
        english = (title.get("english") or "").strip()
        native = (title.get("native") or "").strip()
        display_title = english or romaji or native or f"Anime #{anime_id}"

        tags = [
            {"name": tag["name"], "rank": int(tag.get("rank") or 0)}
            for tag in (item.get("tags") or [])
            if not tag.get("isMediaSpoiler") and tag.get("name")
        ]
        tags.sort(key=lambda t: t["rank"], reverse=True)

        related_ids: list[int] = []
        for edge in ((item.get("relations") or {}).get("edges") or []):
            rel_type = edge.get("relationType")
            node = edge.get("node") or {}
            if (
                rel_type in ANILIST_RELATION_TYPES
                and node.get("type") == "ANIME"
                and node.get("id") is not None
            ):
                related_ids.append(int(node["id"]))

        records.append(
            {
                "id": anime_id,
                "title": display_title,
                "title_english": english,
                "title_romaji": romaji,
                "title_native": native,
                "synonyms": [s.strip() for s in (item.get("synonyms") or []) if s and s.strip()],
                "synopsis": clean_description(item.get("description")),
                "format": item.get("format") or "UNKNOWN",
                "episodes": int(item["episodes"]) if item.get("episodes") is not None else 0,
                "average_score": int(item["averageScore"]) if item.get("averageScore") is not None else 0,
                "popularity": int(item["popularity"]) if item.get("popularity") is not None else 0,
                "season_year": int(item["seasonYear"]) if item.get("seasonYear") is not None else 0,
                "status": item.get("status") or "",
                "genres": [g for g in (item.get("genres") or []) if g],
                "tags_json": json.dumps(tags, ensure_ascii=False),
                "cover_image": (item.get("coverImage") or {}).get("large") or "",
                "site_url": item.get("siteUrl") or "",
                "related_ids": sorted(set(related_ids)),
            }
        )

    # Compute franchise groups for all fetched anime
    uf = _UnionFind(all_ids)
    for rec in records:
        for rel_id in rec["related_ids"]:
            if rel_id in id_set:
                uf.union(rec["id"], rel_id)

    for rec in records:
        rec["franchise_id"] = uf.find(rec["id"])

    return pd.DataFrame(records)


def run_pipeline(top_n: int = ANILIST_TOP_N) -> pd.DataFrame:
    """Execute full AniList fetch -> clean -> save pipeline."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_media = fetch_raw_media(top_n=top_n)

    RAW_JSON_PATH.write_text(json.dumps(raw_media, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved raw JSON to {RAW_JSON_PATH}")

    df = normalize_records(raw_media)
    df.to_parquet(PARQUET_PATH, index=False)
    print(f"Saved {len(df)} cleaned anime rows to {PARQUET_PATH}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch anime data from AniList GraphQL API.")
    parser.add_argument(
        "--top-n",
        type=int,
        default=ANILIST_TOP_N,
        help=f"Number of top popular anime to fetch (default: {ANILIST_TOP_N})",
    )
    args = parser.parse_args()
    run_pipeline(top_n=args.top_n)


if __name__ == "__main__":
    main()
