"""Centralized configuration for paths, models, and scoring weights."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_JSON_PATH = DATA_DIR / "anime_raw.json"
PARQUET_PATH = DATA_DIR / "anime.parquet"
FAISS_INDEX_PATH = DATA_DIR / "anime_index.faiss"
EMBEDDINGS_PATH = DATA_DIR / "anime_embeddings.npy"
EXPLAINER_CACHE_PATH = DATA_DIR / "explainer_cache.json"

# AniList Data Pipeline
ANILIST_API_URL = "https://graphql.anilist.co"
ANILIST_TOP_N = int(os.getenv("ANILIST_TOP_N", "2000"))
ANILIST_PER_PAGE = 50
ANILIST_RELATION_TYPES = frozenset(
    {"PREQUEL", "SEQUEL", "PARENT", "SIDE_STORY", "SUMMARY"}
)

# Embedding & Indexing
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CANDIDATE_POOL_SIZE = 100

# Hybrid Scoring Weights (sum to 1.0)
SEMANTIC_WEIGHT = 0.65
TAG_WEIGHT = 0.25
GENRE_WEIGHT = 0.10

# Optional LLM Explainer
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
