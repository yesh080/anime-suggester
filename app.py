"""Anime Suggester — Modern airy AI dashboard UI (Streamlit)."""

from __future__ import annotations

import json
import streamlit as st

from src.config import EMBEDDINGS_PATH, FAISS_INDEX_PATH, LLM_PROVIDER, PARQUET_PATH
from src.engine.explainer import AnimeExplainer
from src.engine.recommender import HybridAnimeRecommender

st.set_page_config(
    page_title="AniPlot AI — Anime Suggester",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS inspired by the clean, airy light-mode AI workspace design
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-main: #f8fafd;
    --bg-card: #ffffff;
    --border-soft: rgba(15, 23, 42, 0.08);
    --text-primary: #0f172a;
    --text-secondary: #64748b;
    --accent-blue: #2563eb;
    --accent-cyan: #38bdf8;
    --shadow-soft: 0 10px 30px -12px rgba(15, 23, 42, 0.09);
    --shadow-card: 0 4px 18px -6px rgba(15, 23, 42, 0.07);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Main workspace soft pastel ambient backdrop */
.stApp {
    background:
        radial-gradient(circle at 75% 88%, rgba(254, 215, 170, 0.35) 0%, transparent 42%),
        radial-gradient(circle at 20% 85%, rgba(219, 234, 254, 0.45) 0%, transparent 45%),
        radial-gradient(circle at 82% 15%, rgba(233, 213, 255, 0.28) 0%, transparent 40%),
        #fbfcff;
    color: var(--text-primary);
}

/* Hide default Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
}

/* Reduce top padding cleanly */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1120px !important;
}

/* Clean airy left sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid var(--border-soft) !important;
    box-shadow: 2px 0 18px rgba(15, 23, 42, 0.03);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
}

/* Brand header inside sidebar */
.brand-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 2px 14px 2px;
}
.brand-orb {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #93c5fd 0%, #2563eb 70%, #1d4ed8 100%);
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 14px;
    font-weight: 700;
}
.brand-name {
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--text-primary);
    letter-spacing: -0.02em;
}
.sidebar-section-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin: 14px 0 6px 2px;
}

/* Sidebar buttons (nav & history items) */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    justify-content: flex-start !important;
    text-align: left !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    color: #475569 !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.42rem 0.65rem !important;
    transition: all 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #f1f5f9 !important;
    color: #0f172a !important;
}

/* Sidebar status card (inspired by bottom promo card in mockup) */
.engine-card {
    background: linear-gradient(180deg, #eff6ff 0%, #f5f3ff 100%);
    border: 1px solid rgba(37, 99, 235, 0.14);
    border-radius: 16px;
    padding: 14px 14px 12px 14px;
    margin-top: 12px;
    text-align: center;
}
.engine-card-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 4px;
}
.engine-card-sub {
    font-size: 0.76rem;
    color: #64748b;
    line-height: 1.4;
    margin-bottom: 10px;
}
.engine-pill {
    display: inline-block;
    width: 100%;
    padding: 6px 12px;
    border-radius: 10px;
    background: linear-gradient(90deg, #2563eb 0%, #4f46e5 100%);
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
}

/* Top bar pills */
.model-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #0f172a;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.model-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #2563eb;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16);
}

/* Hero section */
.hero-wrap {
    text-align: center;
    padding: 2.2rem 1rem 1.4rem 1rem;
}
.hero-orb {
    width: 64px;
    height: 64px;
    margin: 0 auto 14px auto;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 28%, #bae6fd 0%, #3b82f6 58%, #1d4ed8 100%);
    box-shadow:
        0 0 0 10px rgba(59, 130, 246, 0.10),
        0 14px 32px -6px rgba(37, 99, 235, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
}
.hero-orb-eyes {
    display: flex;
    gap: 11px;
    margin-top: 2px;
}
.hero-orb-eye {
    width: 7px;
    height: 9px;
    border-radius: 99px;
    background: #ffffff;
    box-shadow: 0 0 8px rgba(255, 255, 255, 0.9);
}
.hero-eyebrow {
    font-size: 1.35rem;
    font-weight: 600;
    background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 55%, #6366f1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
    margin-bottom: 4px;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.03em;
    margin-bottom: 0.4rem;
}
.hero-sub {
    font-size: 0.95rem;
    color: var(--text-secondary);
    max-width: 540px;
    margin: 0 auto;
}

/* Pastel suggestion cards (matching the 4 colored glow tiles in the reference) */
.tile-mint {
    background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
    border: 1px solid rgba(22, 163, 74, 0.15);
}
.tile-blue {
    background: linear-gradient(135deg, #f0f9ff 0%, #dbeafe 100%);
    border: 1px solid rgba(37, 99, 235, 0.15);
}
.tile-lavender {
    background: linear-gradient(135deg, #faf5ff 0%, #ede9fe 100%);
    border: 1px solid rgba(124, 58, 237, 0.15);
}
.tile-peach {
    background: linear-gradient(135deg, #fff7ed 0%, #ffedd5 100%);
    border: 1px solid rgba(234, 88, 12, 0.15);
}
.suggest-card {
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 8px;
    box-shadow: var(--shadow-card);
    min-height: 92px;
}
.suggest-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 4px;
}
.suggest-desc {
    font-size: 0.79rem;
    color: #475569;
    line-height: 1.4;
}

/* Floating composer container */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.92) !important;
    border: 1px solid rgba(15, 23, 42, 0.08) !important;
    border-radius: 20px !important;
    box-shadow: var(--shadow-soft) !important;
    backdrop-filter: blur(12px);
}

/* Text inputs styled softly inside composer */
div[data-testid="stTextInput"] input {
    background: #f8fafc !important;
    border: 1px solid rgba(15, 23, 42, 0.08) !important;
    border-radius: 12px !important;
    padding: 0.65rem 0.9rem !important;
    font-size: 0.95rem !important;
    color: #0f172a !important;
    box-shadow: none !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #3b82f6 !important;
    background: #ffffff !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.12) !important;
}

/* Primary action button (dark pill or blue pill) */
button[kind="primary"] {
    background: #0f172a !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.45rem 1.1rem !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.16) !important;
}
button[kind="primary"]:hover {
    background: #1e293b !important;
}

/* Recommendation result card styling */
.match-badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    background: linear-gradient(90deg, #dbeafe 0%, #ede9fe 100%);
    color: #1d4ed8;
    font-size: 0.78rem;
    font-weight: 700;
    margin-left: 8px;
}
.meta-chip {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    background: #f1f5f9;
    color: #475569;
    font-size: 0.74rem;
    font-weight: 500;
    margin-right: 5px;
    margin-bottom: 4px;
}
.tag-chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    background: #eff6ff;
    color: #2563eb;
    font-size: 0.72rem;
    font-weight: 500;
    margin-right: 4px;
    margin-top: 4px;
}
.score-bar-row {
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin-top: 8px;
    font-size: 0.76rem;
    color: #64748b;
}
.score-bar-wrap {
    min-width: 110px;
}
.score-bar-track {
    width: 100%;
    height: 5px;
    border-radius: 99px;
    background: #e2e8f0;
    overflow: hidden;
    margin-top: 3px;
}
.score-bar-fill-sem { height: 100%; background: linear-gradient(90deg, #3b82f6, #6366f1); border-radius: 99px; }
.score-bar-fill-tag { height: 100%; background: linear-gradient(90deg, #10b981, #34d399); border-radius: 99px; }
.score-bar-fill-gen { height: 100%; background: linear-gradient(90deg, #f59e0b, #fb923c); border-radius: 99px; }
.matched-banner {
    display: flex;
    align-items: center;
    gap: 14px;
    background: linear-gradient(135deg, #ffffff 0%, #eff6ff 100%);
    border: 1px solid rgba(37, 99, 235, 0.14);
    border-radius: 18px;
    padding: 14px 18px;
    margin: 14px 0 18px 0;
    box-shadow: var(--shadow-card);
}
.anilist-link {
    display: inline-block;
    margin-top: 8px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #2563eb !important;
    text-decoration: none;
}
.anilist-link:hover { text-decoration: underline; }
</style>
"""

QUICK_PROMPTS = [
    {
        "title": "Mind Games",
        "desc": "Smart psychological cat-and-mouse thrillers like Death Note.",
        "query": "Death Note",
        "class": "tile-mint",
        "icon": "🧠",
    },
    {
        "title": "Space Western",
        "desc": "Stylish bounty hunters & jazz vibes like Cowboy Bebop.",
        "query": "Cowboy Bebop",
        "class": "tile-blue",
        "icon": "🚀",
    },
    {
        "title": "Dark Action",
        "desc": "High-stakes survival & intense twists like Attack on Titan.",
        "query": "Attack on Titan",
        "class": "tile-lavender",
        "icon": "⚔️",
    },
    {
        "title": "Time Loop",
        "desc": "Emotional sci-fi mysteries & plot twists like Steins;Gate.",
        "query": "Steins;Gate",
        "class": "tile-peach",
        "icon": "⏳",
    },
]


@st.cache_resource
def load_engine() -> HybridAnimeRecommender:
    return HybridAnimeRecommender.from_artifacts(PARQUET_PATH, FAISS_INDEX_PATH)


@st.cache_resource
def load_explainer() -> AnimeExplainer:
    return AnimeExplainer(provider=LLM_PROVIDER)


def _init_state() -> None:
    st.session_state.setdefault("active_query", "")
    st.session_state.setdefault("history", ["Death Note", "Cowboy Bebop", "Steins;Gate"])
    st.session_state.setdefault("query_input", "")


def _set_query(title: str, sync_input: bool = True) -> None:
    st.session_state["active_query"] = title
    if sync_input:
        st.session_state["query_input"] = title
    history: list[str] = st.session_state["history"]
    if title in history:
        history.remove(title)
    history.insert(0, title)
    st.session_state["history"] = history[:8]


def _reset_search() -> None:
    st.session_state["active_query"] = ""
    st.session_state["query_input"] = ""


def _render_result_card(rank: int, item: dict, explanation: str) -> None:
    match_pct = int(round(item["score"] * 100))
    sem_pct = int(round(item["semantic_score"] * 100))
    tag_pct = int(round(item["tag_score"] * 100))
    gen_pct = int(round(item["genre_score"] * 100))

    with st.container(border=True):
        col_img, col_body = st.columns([1.05, 5.2], gap="medium")
        with col_img:
            if item.get("cover_image"):
                st.image(item["cover_image"], width=128)
        with col_body:
            st.markdown(
                f"<div style='font-size:1.1rem;font-weight:700;color:#0f172a;margin-bottom:4px;'>"
                f"{rank}. {item['title']}"
                f"<span class='match-badge'>{match_pct}% match</span></div>",
                unsafe_allow_html=True,
            )

            chips = [
                f"<span class='meta-chip'>{item['format']}</span>",
                f"<span class='meta-chip'>{item['episodes']} ep</span>" if item["episodes"] else "",
                f"<span class='meta-chip'>★ {item['average_score']}/100</span>" if item["average_score"] else "",
                f"<span class='meta-chip'>{item['season_year']}</span>" if item.get("season_year") else "",
            ]
            st.markdown("".join(chips), unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:0.9rem;color:#334155;margin:6px 0 4px 0;line-height:1.5;'>"
                f"{explanation}</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="score-bar-row">
                    <div class="score-bar-wrap">Semantic <b>{item['semantic_score']:.2f}</b>
                        <div class="score-bar-track"><div class="score-bar-fill-sem" style="width:{sem_pct}%"></div></div>
                    </div>
                    <div class="score-bar-wrap">Tags <b>{item['tag_score']:.2f}</b>
                        <div class="score-bar-track"><div class="score-bar-fill-tag" style="width:{tag_pct}%"></div></div>
                    </div>
                    <div class="score-bar-wrap">Genres <b>{item['genre_score']:.2f}</b>
                        <div class="score-bar-track"><div class="score-bar-fill-gen" style="width:{gen_pct}%"></div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            shared = item.get("shared_genres", [])[:3] + item.get("shared_tags", [])[:4]
            if shared:
                tag_html = "".join(f"<span class='tag-chip'>{t}</span>" for t in shared)
                st.markdown(f"<div style='margin-top:6px;'>{tag_html}</div>", unsafe_allow_html=True)

            if item.get("site_url"):
                st.markdown(
                    f"<a class='anilist-link' href='{item['site_url']}' target='_blank'>View on AniList ↗</a>",
                    unsafe_allow_html=True,
                )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()

    if not PARQUET_PATH.exists() or (
        not FAISS_INDEX_PATH.exists() and not EMBEDDINGS_PATH.exists()
    ):
        st.warning("Dataset or vector index not built yet. Run these commands first:")
        st.code(
            "uv run python -m src.data_pipeline.fetch_anilist\n"
            "uv run python -m src.engine.indexer",
            language="bash",
        )
        return

    engine = load_engine()
    explainer = load_explainer()
    all_genres = sorted({g for sublist in engine._genres for g in sublist if g})

    # -----------------------------------------------------------------------
    # Left Sidebar (matching the clean white rail in the mockup)
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-row">
                <div class="brand-orb">✦</div>
                <div class="brand-name">AniPlot AI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("⌂  Home", key="nav_home", use_container_width=True):
            _reset_search()
            st.rerun()

        st.markdown("<div class='sidebar-section-label'>Today</div>", unsafe_allow_html=True)
        for idx, hist_title in enumerate(st.session_state["history"]):
            if st.button(f"✦  {hist_title}", key=f"hist_{idx}_{hist_title}", use_container_width=True):
                _set_query(hist_title)
                st.rerun()

        st.markdown("<div class='sidebar-section-label'>Filters</div>", unsafe_allow_html=True)
        with st.expander("Refine recommendations", expanded=False):
            exclude_franchise = st.checkbox("Exclude sequels / franchise", value=True)
            top_k = st.slider("Results count", min_value=5, max_value=20, value=10)
            min_score = st.slider("Minimum AniList score", min_value=0, max_value=95, value=0, step=5)
            selected_formats = st.multiselect(
                "Formats",
                options=["TV", "MOVIE", "OVA", "ONA", "SPECIAL"],
                default=[],
            )
            selected_genres = st.multiselect(
                "Must include genre",
                options=all_genres,
                default=[],
            )
            max_ep_enabled = st.checkbox("Limit max episodes", value=False)
            max_episodes = (
                st.number_input("Max episodes", min_value=1, max_value=500, value=26)
                if max_ep_enabled
                else None
            )

        provider_label = "Rule-based (Free)" if LLM_PROVIDER == "none" else LLM_PROVIDER.upper()
        st.markdown(
            f"""
            <div class="engine-card">
                <div class="engine-card-title">Hybrid AI Engine</div>
                <div class="engine-card-sub">
                    {len(engine.df):,} anime indexed locally<br>
                    Explainer: <b>{provider_label}</b>
                </div>
                <div class="engine-pill">all-MiniLM-L6-v2 · Ready</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Top Header Bar
    # -----------------------------------------------------------------------
    top_left, top_spacer, top_new, top_export = st.columns([3.2, 4.2, 1.35, 1.25])
    with top_left:
        st.markdown(
            "<div class='model-pill'><span class='model-dot'></span>AniPlot Hybrid v1.0 ▾</div>",
            unsafe_allow_html=True,
        )
    with top_new:
        if st.button("New Search  +", type="primary", use_container_width=True):
            _reset_search()
            st.rerun()

    # Keep export payload placeholder (populated if recommendations exist)
    export_placeholder = top_export.empty()

    # -----------------------------------------------------------------------
    # Hero Welcome (shown cleanly when idle)
    # -----------------------------------------------------------------------
    active_query = st.session_state["active_query"].strip()
    if not active_query:
        st.markdown(
            """
            <div class="hero-wrap">
                <div class="hero-orb">
                    <div class="hero-orb-eyes">
                        <div class="hero-orb-eye"></div>
                        <div class="hero-orb-eye"></div>
                    </div>
                </div>
                <div class="hero-eyebrow">Welcome to AniPlot AI</div>
                <div class="hero-title">What Anime Are You Looking For?</div>
                <div class="hero-sub">
                    Search any title in English, Romaji, or by nickname to discover shows with the same vibe, plot, and themes.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4 Pastel Quick-Prompt Cards (like the mockup)
        card_cols = st.columns(4, gap="medium")
        for col, card in zip(card_cols, QUICK_PROMPTS):
            with col:
                st.markdown(
                    f"""
                    <div class="suggest-card {card['class']}">
                        <div class="suggest-title">{card['icon']}  {card['title']}</div>
                        <div class="suggest-desc">{card['desc']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Try {card['query']} →", key=f"quick_{card['query']}", use_container_width=True):
                    _set_query(card["query"])
                    st.rerun()

        st.write("")

    # -----------------------------------------------------------------------
    # Floating Search Composer Card
    # -----------------------------------------------------------------------
    with st.container(border=True):
        q_col, btn_col = st.columns([6.2, 1.3], vertical_alignment="center")
        with q_col:
            typed_query = st.text_input(
                "Search anime",
                key="query_input",
                placeholder="Type an anime title (e.g., Death Note, Shingeki no Kyojin, Cowboy Bebop)...",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.button("Discover  ➤", type="primary", use_container_width=True)

        chip_c1, chip_c2, chip_c3 = st.columns([2, 2, 3])
        with chip_c1:
            st.caption("✓ Semantic + Tags + Genres")
        with chip_c2:
            st.caption(f"✓ Sequels {'excluded' if exclude_franchise else 'included'}")
        with chip_c3:
            st.caption(f"✓ Top {top_k} · Min score {min_score}+")

        if submitted and typed_query.strip():
            _set_query(typed_query.strip(), sync_input=False)
            st.rerun()
        elif typed_query.strip() and typed_query.strip() != active_query:
            _set_query(typed_query.strip(), sync_input=False)
            st.rerun()

    # -----------------------------------------------------------------------
    # Results Section
    # -----------------------------------------------------------------------
    active_query = st.session_state["active_query"].strip()
    if not active_query:
        return

    suggestions = engine.search_titles(active_query, limit=6)
    if not suggestions:
        st.error(f"No anime found matching '{active_query}'. Try a different spelling.")
        return

    options = [
        (
            f"{s['title']} ({s['format']}, {s['season_year']})"
            if s["season_year"]
            else f"{s['title']} ({s['format']})"
        )
        for s in suggestions
    ]

    if len(options) > 1:
        selected_idx = st.selectbox(
            "Did you mean",
            options=range(len(options)),
            format_func=lambda i: options[i],
            label_visibility="visible",
        )
    else:
        selected_idx = 0

    chosen_title = suggestions[selected_idx]["title"]
    result = engine.recommend(
        title=chosen_title,
        top_k=top_k,
        exclude_same_franchise=exclude_franchise,
        min_score=min_score,
        genres=selected_genres or None,
        formats=selected_formats or None,
        max_episodes=int(max_episodes) if max_episodes is not None else None,
    )

    matched = result["matched"]
    recs = result["results"]

    # Populate Export button in top header now that we have results
    export_payload = json.dumps(result, ensure_ascii=False, indent=2)
    export_placeholder.download_button(
        "Export JSON",
        data=export_payload,
        file_name=f"{matched['title'].lower().replace(' ', '_')}_recommendations.json",
        mime="application/json",
        use_container_width=True,
    )

    genres_text = " · ".join(matched.get("genres") or [])
    cover_html = (
        f"<img src='{matched['cover_image']}' style='width:54px;height:76px;border-radius:10px;object-fit:cover;' />"
        if matched.get("cover_image")
        else ""
    )
    st.markdown(
        f"""
        <div class="matched-banner">
            {cover_html}
            <div>
                <div style="font-size:0.78rem;color:#2563eb;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">
                    Because you liked
                </div>
                <div style="font-size:1.25rem;font-weight:700;color:#0f172a;">{matched['title']}</div>
                <div style="font-size:0.82rem;color:#64748b;">{genres_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not recs:
        st.warning("No matches passed your filters. Try relaxing the sidebar filters.")
        return

    for rank, item in enumerate(recs, start=1):
        explanation = explainer.explain(
            source_id=matched["id"],
            source_title=matched["title"],
            candidate=item,
        )
        _render_result_card(rank, item, explanation)


if __name__ == "__main__":
    main()
