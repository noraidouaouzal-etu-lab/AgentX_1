"""Client LLM isole et remplacable (Gemini par defaut avec fallback)."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Protocol

from dotenv import load_dotenv

from legal_rag.config import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

DEFAULT_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)


class LLMError(RuntimeError):
    """Erreur lors de l'appel ou du parsing de la reponse LLM."""

class LLMQuotaExceededError(LLMError):
    """Erreur specifique lorsque le quota du fournisseur LLM est depasse."""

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
        raise LLMError(
            f"Reponse LLM non valide en JSON : {exc}"
        ) from exc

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
            self.fallback_models = (
                () if client is not None else DEFAULT_FALLBACK_MODELS
            )

    def _resolve_api_key(self) -> str:
        """Recupere la cle API Gemini depuis les parametres ou .env."""

        if self._explicit_api_key is not None:
            key = self._explicit_api_key.strip()
        else:
            if self._load_env:
                load_dotenv(PROJECT_ROOT / ".env")

            key = os.getenv("GEMINI_API_KEY", "").strip()

        if not key:
            raise LLMError(
                "Cle GEMINI_API_KEY manquante. "
                "Ajoute-la dans ton fichier .env."
            )

        return key

    def _get_client(self) -> Any:
        """Initialise le client Gemini avec un timeout limite."""

        if self._client is None:
            api_key = self._resolve_api_key()

            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=30_000,
                ),
            )

        return self._client

    def _candidate_models(self) -> list[str]:
        """Retourne les modeles candidats sans doublons."""

        seen: list[str] = []

        for name in (self.model, *self.fallback_models):
            if name and name not in seen:
                seen.append(name)

        return seen

    @staticmethod
    def _is_quota_error(exc: Exception) -> bool:
        """Detecte une erreur de quota Gemini."""

        error_text = str(exc).upper()

        status_code = (
            getattr(exc, "code", None)
            or getattr(exc, "status_code", None)
        )

        return (
            status_code == 429
            or str(status_code) == "429"
            or "RESOURCE_EXHAUSTED" in error_text
            or "QUOTA EXCEEDED" in error_text
            or "GEMINI_QUOTA_EXCEEDED" in error_text
        )

    def generate(self, prompt: str) -> str:
        """Envoie un prompt texte avec fallback automatique."""

        if not prompt or not prompt.strip():
            raise LLMError("Le prompt ne peut pas etre vide.")

        client = self._get_client()
        last_exc: Exception | None = None

        for model_name in self._candidate_models():
            start_time = time.monotonic()

            try:
                logger.info(
                    "Gemini request started | model=%s",
                    model_name,
                )

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )

                elapsed = time.monotonic() - start_time

                logger.info(
                    "Gemini request succeeded | model=%s | elapsed=%.2fs",
                    model_name,
                    elapsed,
                )

                text = (
                    getattr(response, "text", None) or ""
                ).strip()

                if not text:
                    raise LLMError(
                        f"Le modele {model_name} a retourne une reponse vide."
                    )

                return text

            except Exception as exc:
                last_exc = exc
                elapsed = time.monotonic() - start_time

                status_code = (
                    getattr(exc, "code", None)
                    or getattr(exc, "status_code", None)
                )

                logger.warning(
                    "Gemini request failed | model=%s | elapsed=%.2fs "
                    "| error=%s | details=%s | status_code=%s",
                    model_name,
                    elapsed,
                    type(exc).__name__,
                    str(exc)[:1500],
                    status_code,
                )

                if self._is_quota_error(exc):
                    logger.error(
                        "Gemini quota exceeded. Fallback stopped."
                    )

                    raise LLMQuotaExceededError(
                        "GEMINI_QUOTA_EXCEEDED: quota Gemini depassee. "
                        "Aucun modele de fallback ne sera tente. "
                        "Attends le renouvellement de la quota ou utilise "
                        "un projet Google disposant de quota."
                    ) from exc

        if last_exc is None:
            raise LLMError("Aucun modele Gemini disponible.")

        raise LLMError(
            f"Echec de l'appel Gemini : {type(last_exc).__name__}"
        ) from last_exc

    def generate_json(self, prompt: str) -> dict[str, Any]:
        """Envoie un prompt et parse la reponse en dictionnaire."""

        raw = self.generate(prompt)

        return parse_json_response(raw)