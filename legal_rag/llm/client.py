"""Client LLM isole et remplacable (Gemini par defaut avec fallback)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

from dotenv import load_dotenv

from legal_rag.config import PROJECT_ROOT, get_settings

FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
DEFAULT_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)


class LLMError(RuntimeError):
    """Erreur lors de l'appel ou du parsing de la reponse LLM."""


class LLMClient(Protocol):
    """Interface minimale que tout fournisseur LLM doit respecter."""

    def generate(self, prompt: str) -> str:
        ...

    def generate_json(self, prompt: str) -> dict[str, Any]:
        ...


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Extrait un dictionnaire JSON depuis une reponse texte du LLM."""
    cleaned = FENCE_PATTERN.sub("", (raw_text or "").strip()).strip()
    if not cleaned:
        raise LLMError("Reponse LLM vide.")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Reponse LLM non valide en JSON : {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMError("La reponse JSON du LLM doit etre un objet.")
    return parsed


class GeminiClient:
    """Implementation Gemini basee sur le SDK google-genai."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        client: Any = None,
        load_env: bool = True,
        fallback_models: tuple[str, ...] | None = None,
    ) -> None:
        if model is not None:
            self.model = model
        else:
            env_map = None if load_env else os.environ
            self.model = get_settings(env=env_map).llm_model
        self._explicit_api_key = api_key
        self._load_env = load_env
        self._client = client
        if fallback_models is not None:
            self.fallback_models = fallback_models
        else:
            self.fallback_models = () if client is not None else DEFAULT_FALLBACK_MODELS

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            key = self._explicit_api_key.strip()
        else:
            if self._load_env:
                load_dotenv(PROJECT_ROOT / ".env")
            key = os.getenv("GEMINI_API_KEY", "").strip()

        if not key:
            raise LLMError(
                "Cle GEMINI_API_KEY manquante. Ajoute-la dans ton fichier .env."
            )
        return key

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = self._resolve_api_key()
            from google import genai

            self._client = genai.Client(api_key=api_key)
        return self._client

    def _candidate_models(self) -> list[str]:
        seen: list[str] = []
        for name in (self.model, *self.fallback_models):
            if name and name not in seen:
                seen.append(name)
        return seen

    def generate(self, prompt: str) -> str:
        """Envoie un prompt texte avec fallback automatique si un modele echoue."""
        if not prompt or not prompt.strip():
            raise LLMError("Le prompt ne peut pas etre vide.")

        client = self._get_client()
        last_exc: Exception | None = None
        for model_name in self._candidate_models():
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return (getattr(response, "text", None) or "").strip()
            except Exception as exc:
                last_exc = exc

        raise LLMError(f"Echec de l'appel Gemini : {type(last_exc).__name__}") from last_exc

    def generate_json(self, prompt: str) -> dict[str, Any]:
        """Envoie un prompt et parse la reponse en dictionnaire JSON."""
        raw = self.generate(prompt)
        return parse_json_response(raw)