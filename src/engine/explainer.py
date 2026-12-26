"""Phase 6: Rule-based + optional LLM explanations with local JSON caching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from src.config import (
    DATA_DIR,
    EXPLAINER_CACHE_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)


def rule_based_explanation(
    source_title: str,
    candidate_title: str,
    shared_genres: list[str],
    shared_tags: list[str],
) -> str:
    """Zero-cost fallback explanation requiring no API key."""
    parts: list[str] = []
    if shared_genres:
        parts.append(f"genres ({', '.join(shared_genres[:3])})")
    if shared_tags:
        parts.append(f"themes ({', '.join(shared_tags[:3])})")

    if parts:
        return (
            f"If you enjoyed {source_title}, {candidate_title} shares strong "
            f"{' and '.join(parts)}."
        )
    return (
        f"{candidate_title} matches the overall tone, pacing, and story vibe of {source_title}."
    )


class AnimeExplainer:
    """Generates and caches 'Why you'll like it' explanations."""

    def __init__(
        self,
        provider: str = LLM_PROVIDER,
        cache_path: Path = EXPLAINER_CACHE_PATH,
    ) -> None:
        self.provider = (provider or "none").strip().lower()
        self.cache_path = cache_path
        self._cache: dict[str, str] = self._load_cache()

    def _load_cache(self) -> dict[str, str]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _build_prompt(
        self,
        source_title: str,
        candidate_title: str,
        shared_genres: list[str],
        shared_tags: list[str],
        candidate_synopsis: str = "",
    ) -> str:
        snippet = candidate_synopsis[:300].strip()
        return (
            "You are a concise anime recommender.\n"
            f"In 1-2 short sentences, explain why someone who loved '{source_title}' "
            f"will also enjoy '{candidate_title}'.\n"
            f"Shared genres: {', '.join(shared_genres) or 'similar mood'}.\n"
            f"Shared themes/tags: {', '.join(shared_tags) or 'similar tone'}.\n"
            f"Candidate synopsis excerpt: {snippet}\n"
            "Do not use spoilers or bullet points."
        )

    def _call_gemini(self, prompt: str) -> str | None:
        if not GEMINI_API_KEY:
            return None
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=GEMINI_API_KEY)
            response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            text = getattr(response, "text", None)
            return text.strip() if text else None
        except Exception:
            return None

    def _call_openai(self, prompt: str) -> str | None:
        if not OPENAI_API_KEY:
            return None
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100,
                temperature=0.5,
            )
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception:
            return None

    def _call_ollama(self, prompt: str) -> str | None:
        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=20,
            )
            response.raise_for_status()
            text = response.json().get("response", "")
            return text.strip() if text else None
        except Exception:
            return None

    def explain(
        self,
        source_id: int,
        source_title: str,
        candidate: dict[str, Any],
    ) -> str:
        """Return a cached or freshly generated explanation."""
        cand_id = int(candidate["id"])
        cache_key = f"{self.provider}:{source_id}->{cand_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        shared_genres = list(candidate.get("shared_genres") or [])
        shared_tags = list(candidate.get("shared_tags") or [])
        cand_title = str(candidate.get("title") or "")
        cand_synopsis = str(candidate.get("synopsis") or "")

        explanation: str | None = None
        if self.provider != "none":
            prompt = self._build_prompt(
                source_title=source_title,
                candidate_title=cand_title,
                shared_genres=shared_genres,
                shared_tags=shared_tags,
                candidate_synopsis=cand_synopsis,
            )
            if self.provider == "gemini":
                explanation = self._call_gemini(prompt)
            elif self.provider == "openai":
                explanation = self._call_openai(prompt)
            elif self.provider == "ollama":
                explanation = self._call_ollama(prompt)

        if not explanation:
            explanation = rule_based_explanation(
                source_title=source_title,
                candidate_title=cand_title,
                shared_genres=shared_genres,
                shared_tags=shared_tags,
            )

        self._cache[cache_key] = explanation
        self._save_cache()
        return explanation
