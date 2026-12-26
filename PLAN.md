# Anime Suggester — Phase-Wise Project Plan

**Project folder:** `c:\Users\yesh\Desktop\gemini\anime-suggester`
**Environment:** Python (managed via `uv 0.13.13`), optional Node.js (`v26.15.1`) for a later React upgrade.

This plan is structured into **6 progressive phases** so you get a working app quickly while building real AI engineering skills at every step.

---

## Phase Overview

```mermaid
flowchart LR
    P1["Phase 1: Setup & Data"] --> P2["Phase 2: Baseline (TF-IDF)"]
    P2 --> P3["Phase 3: AI Embeddings & FAISS"]
    P3 --> P4["Phase 4: Evaluation & Tuning"]
    P4 --> P5["Phase 5: API & UI"]
    P5 --> P6["Phase 6: LLM Explainer & Polish"]
```

| Phase | Focus | AI Skill You Build | Exit Criteria |
| --- | --- | --- | --- |
| **Phase 1** | Setup & Data Pipeline | Data ingestion, API pagination, cleaning, relation graphs | `data/anime.parquet` with clean metadata |
| **Phase 2** | Baseline Recommender | Classic NLP (TF-IDF + cosine similarity + fuzzy matching) | Working CLI returning top 10 similar anime |
| **Phase 3** | AI Semantic Search | Dense embeddings, vector indexing (FAISS), hybrid ranking | `data/anime_index.faiss` + hybrid scorer |
| **Phase 4** | Evaluation & Tuning | Offline eval metrics (`Hit@10`, `Precision@10`), weight tuning | Benchmark script prints repeatable scores |
| **Phase 5** | Backend API & UI | Serving AI models via FastAPI + Streamlit web UI | Search, filters, posters & breakdowns work in browser |
| **Phase 6** | LLM Explainer & Upgrade | Prompt engineering, structured output, caching, optional React UI | "Why you'll like it" explanations + optional upgrade |

---

## Phase 1: Project Setup & Data Pipeline
**Goal:** Initialize the project environment and collect a clean, rich anime dataset.

**Tasks:**
- Initialize `pyproject.toml` using `uv` (Python 3.12+) and create `.gitignore`, `.env.example`, and `README.md`.
- Create `src/config.py` with centralized paths, model constants, and scoring weights.
- Build `src/data_pipeline/fetch_anilist.py`:
  - Fetch paginated data from the free **AniList GraphQL API** (`https://graphql.anilist.co`), sorted by popularity (default: top 2,000 anime; configurable up to 5,000).
  - Handle rate limits with retry/backoff on HTTP `429`.
  - Clean HTML tags from synopses and filter out spoiler tags (`isMediaSpoiler`).
  - Save relation links (`PREQUEL`, `SEQUEL`, `PARENT`, `SIDE_STORY`, `SUMMARY`) to compute franchise groups for sequel filtering.
  - Output `data/anime_raw.json` and `data/anime.parquet`.

**Done when:** `uv run python -m src.data_pipeline.fetch_anilist` completes and produces a clean `data/anime.parquet`.

---

## Phase 2: Fuzzy Search & Baseline Recommender (Classic ML)
**Goal:** Build a fast, working non-LLM baseline so you can compare it later against AI embeddings.

**Tasks:**
- Build `src/engine/matcher.py`:
  - Map English, Romaji, native titles, and synonyms.
  - Use `rapidfuzz` so typos and alternate names resolve cleanly (e.g., *Shingeki no Kyojin* ↔ *Attack on Titan*).
- Build `src/engine/text_builder.py`:
  - Combine `genres + top tags + synopsis` into a structured text string per anime.
- Create a simple TF-IDF + cosine similarity baseline (`scikit-learn`).
- Add sequel/same-franchise filtering so recommendations suggest *new* shows.

**Done when:** You can query an anime title from the terminal and get top 10 similar anime with sequels excluded.

---

## Phase 3: AI Semantic Embeddings & Hybrid Search
**Goal:** Upgrade retrieval to understand *vibe, pacing, and plot* even when keywords differ.

**Tasks:**
- Build `src/engine/indexer.py`:
  - Encode each anime using `SentenceTransformer("all-MiniLM-L6-v2")` (100% free, local).
  - L2-normalize vectors and index them in `faiss.IndexFlatIP` (exact cosine similarity).
  - Save `data/anime_index.faiss`.
- Build `src/engine/recommender.py`:
  - Retrieve top 100 semantic candidates from FAISS.
  - Compute weighted **tag overlap score** (using AniList tag rank %) and **genre Jaccard score**.
  - Combine into a hybrid score:
    `final_score = 0.65 * semantic + 0.25 * tag + 0.10 * genre`
  - Support filters: `exclude_same_franchise`, `min_score`, `genres`, `formats` (TV/Movie/OVA), `max_episodes`.
  - Return full score breakdowns (`semantic_score`, `tag_score`, `genre_score`, `shared_genres`, `shared_tags`).

**Done when:** Hybrid recommender noticeably beats the TF-IDF baseline on plot/vibe similarity.

---

## Phase 4: Evaluation & Testing
**Goal:** Measure recommendation quality objectively instead of guessing.

**Tasks:**
- Create `eval/benchmark.py` with curated expected-match pairs (e.g., *Death Note* → *Code Geass / Monster / Psycho-Pass*; *Cowboy Bebop* → *Samurai Champloo / Trigun*; *Attack on Titan* → *Vinland Saga*).
- Report `Hit@10` / `Precision@10` for both **TF-IDF baseline** and **Hybrid AI** so you can see the improvement and tune weights.
- Write unit tests in `tests/`:
  - `test_matcher.py` (typos, aliases, English vs. romaji)
  - `test_recommender.py` (franchise exclusion, score bounds `[0, 1]`, filters)

**Done when:** `uv run pytest -v` passes and `uv run python eval/benchmark.py` prints a clean comparison table.

---

## Phase 5: FastAPI Backend & Streamlit UI
**Goal:** Turn the engine into a usable web app with a clean API.

**Tasks:**
- Build `src/api/main.py` (`FastAPI`):
  - `GET /health` — index status & anime count
  - `GET /search?q=<query>&limit=8` — fuzzy autocomplete
  - `GET /recommend?title=<name>&top_k=10&exclude_franchise=true&min_score=0` — ranked matches + breakdowns
- Add `tests/test_api.py` to verify endpoints with a lightweight fixture.
- Build `app.py` (`Streamlit` MVP):
  - Search input with suggestions
  - Sidebar filters (exclude sequels, format, min score, result count)
  - Poster cards showing match %, score breakdown, shared genres/tags, and explanation text.

**Done when:** Searching and filtering in the browser works smoothly with zero crashes.

---

## Phase 6: LLM Explainer, Caching & Portfolio Polish
**Goal:** Add GenAI value where it actually helps and polish for your portfolio.

**Tasks:**
- Build `src/engine/explainer.py`:
  - **Default (no API key):** Rule-based explanation listing top shared genres and themes.
  - **Optional LLM mode:** Plug in Gemini / OpenAI / Ollama via `.env` to generate a concise 1–2 sentence explanation of *why* the two anime feel similar.
  - Cache explanations locally in `data/explainer_cache.json` to avoid duplicate cost/latency.
- Add optional LLM reranking on the top 15 candidates (compare before/after with `eval/benchmark.py`).
- *(Optional upgrade)* Replace or pair Streamlit with a **React/Vite** frontend using the existing FastAPI backend.
- Update `README.md` with setup instructions, architecture diagram, screenshots, and benchmark results.

**Done when:** Explanations render cleanly (cached), docs are complete, and the repo is portfolio-ready.

---

## Target Folder Structure

```text
c:\Users\yesh\Desktop\gemini\anime-suggester\
├── PLAN.md                     # This phase-wise roadmap
├── pyproject.toml              # uv-managed dependencies
├── .gitignore
├── .env.example                # Optional LLM key template
├── README.md
├── data/                       # Local generated artifacts (gitignored)
│   ├── anime_raw.json
│   ├── anime.parquet
│   ├── anime_index.faiss
│   └── explainer_cache.json
├── src/
│   ├── config.py
│   ├── data_pipeline/
│   │   └── fetch_anilist.py
│   ├── engine/
│   │   ├── text_builder.py
│   │   ├── indexer.py
│   │   ├── matcher.py
│   │   ├── recommender.py
│   │   └── explainer.py
│   └── api/
│       └── main.py
├── app.py                      # Streamlit UI (Phase 5)
├── eval/
│   └── benchmark.py            # Offline evaluation (Phase 4)
└── tests/
    ├── test_matcher.py
    ├── test_recommender.py
    └── test_api.py
```
