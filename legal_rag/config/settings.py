"""Configuration centrale du Legal RAG. Aucun secret ici."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_LLM_MODEL = "gemini-3.5-flash"
DEFAULT_TOP_K = 3
# Seuil provisoire issu du prototype sur 6 articles fictifs : a recalibrer.
DEFAULT_MIN_SCORE = 0.45
DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

class ConfigError(ValueError):
    """Valeur de configuration invalide."""


@dataclass(frozen=True)
class Settings:
    project_root: Path
    kb_dir: Path
    chroma_dir: Path
    collection_name: str
    embedding_model: str
    llm_model: str
    llm_provider: str
    openrouter_model: str
    top_k: int
    min_score: float


def get_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Construit la configuration.

    Sans argument, lit le fichier .env puis les variables d'environnement.
    Les tests passent un dictionnaire pour ne dependre de rien.
    """
    if env is None:
        load_dotenv(PROJECT_ROOT / ".env")
        env = os.environ

    try:
        top_k = int(env.get("LEGAL_RAG_TOP_K", DEFAULT_TOP_K))
        min_score = float(env.get("LEGAL_RAG_MIN_SCORE", DEFAULT_MIN_SCORE))
    except ValueError as exc:
        raise ConfigError(
            "LEGAL_RAG_TOP_K doit etre un entier et LEGAL_RAG_MIN_SCORE un nombre."
        ) from exc

    if top_k < 1:
       raise ConfigError("LEGAL_RAG_TOP_K doit etre superieur ou egal a 1.")

    if not 0 <= min_score <= 1:
       raise ConfigError("LEGAL_RAG_MIN_SCORE doit etre compris entre 0 et 1.")
    llm_provider = env.get("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    if llm_provider not in {"gemini", "openrouter", "cloudflare"}:
        raise ConfigError("LLM_PROVIDER doit etre 'gemini', 'openrouter' ou 'cloudflare'.")
    return Settings(
        project_root=PROJECT_ROOT,
        kb_dir=PROJECT_ROOT / "data" / "legal_kb",
        chroma_dir=PROJECT_ROOT / "chroma_db",
        collection_name="legal_kb",
        embedding_model=env.get(
            "LEGAL_RAG_EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL,
        ),
        llm_model=env.get("GEMINI_MODEL", DEFAULT_LLM_MODEL),
        llm_provider=llm_provider,
        openrouter_model=env.get(
            "OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL
        ).strip(),
        top_k=top_k,
        min_score=min_score,
    )
