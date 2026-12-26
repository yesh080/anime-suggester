# Anime Suggester

A phase-wise hybrid AI anime recommender built with **AniList GraphQL data**, **TF-IDF baseline**, **Sentence Transformers + FAISS**, **FastAPI**, **Streamlit**, and optional **LLM explanations**.

## API Keys Required?

**No API key is required** to run Phases 1–5 or the default rule-based explainer in Phase 6.

- **AniList GraphQL API** (`https://graphql.anilist.co`): Free, no API key required for public anime metadata.
- **Embeddings** (`all-MiniLM-L6-v2` via `sentence-transformers` + `faiss-cpu`): Runs 100% locally and free.
- **Optional LLM explanations (Phase 6):**
  - **Gemini (Recommended Free Tier):** Get a free key at [Google AI Studio](https://aistudio.google.com/apikey), set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env`.
  - **Ollama (100% Free Local):** Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, and set `LLM_PROVIDER=ollama`.
  - **OpenAI (Optional):** Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...` in `.env`.

## Quick Start

```bash
# 1. Install dependencies (Python 3.12+ managed by uv)
uv sync --extra dev

# Optional: install LLM SDKs for Gemini / OpenAI explanations
# uv sync --extra dev --extra llm

# 2. Fetch anime dataset from AniList (default: top 2,000 anime)
uv run python -m src.data_pipeline.fetch_anilist

# 3. Run TF-IDF baseline CLI (Phase 2)
uv run python -m src.engine.baseline "Death Note"

# 4. Build FAISS semantic embedding index (Phase 3)
uv run python -m src.engine.indexer

# 5. Run offline evaluation benchmark & unit tests (Phase 4)
uv run python eval/benchmark.py
uv run pytest -v

# 6. Start the FastAPI backend (Phase 5)
uv run uvicorn src.api.main:app --reload

# 7. Start the Streamlit UI (in a second terminal)
uv run streamlit run app.py
```

## Architecture

```text
AniList GraphQL API (free, no key)
        │
        ▼
data/anime.parquet  ──► TF-IDF Baseline (Phase 2)
        │
        ▼
SentenceTransformer ("all-MiniLM-L6-v2") + FAISS IndexFlatIP (Phase 3)
        │
        ▼
Hybrid Scorer: 0.65 * semantic + 0.25 * tag_overlap + 0.10 * genre_jaccard
        │
        ├──► eval/benchmark.py  (Hit@10, Precision@10)
        ├──► src/engine/explainer.py (Rule-based | Gemini | OpenAI | Ollama + JSON cache)
        ├──► FastAPI (src/api/main.py)
        └──► Streamlit UI (app.py)
```
