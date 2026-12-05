"""Recherche semantique dans la base juridique ChromaDB."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from legal_rag.config import get_settings
from legal_rag.indexer import Embedder, SentenceTransformerEmbedder
from legal_rag.schemas import RetrievedSource


def _build_where_filter(
    *,
    language: str | None = None,
    jurisdiction: str | None = None,
    source_type: str | None = None,
) -> dict[str, Any] | None:
    """Construit un filtre ChromaDB valide si au moins un critere est fourni."""
    clauses: list[dict[str, str]] = []
    if language and language != "unknown":
        clauses.append({"language": language})
    if jurisdiction and jurisdiction != "unknown":
        clauses.append({"jurisdiction": jurisdiction})
    if source_type and source_type != "unknown":
        clauses.append({"source_type": source_type})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class LegalRetriever:
    """Retrouve les passages juridiques pertinents pour une requete."""

    def __init__(
        self,
        chroma_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedder: Embedder | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        client: Any = None,
    ) -> None:
        settings = get_settings()
        self.chroma_dir = Path(chroma_dir) if chroma_dir is not None else settings.chroma_dir
        self.collection_name = collection_name or settings.collection_name
        self.embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
        self.top_k = top_k if top_k is not None else settings.top_k
        self.min_score = min_score if min_score is not None else settings.min_score
        self._client = client or chromadb.PersistentClient(path=str(self.chroma_dir))

    def _get_collection(self) -> Any | None:
        try:
            return self._client.get_collection(name=self.collection_name)
        except Exception:
            return None

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        language: str | None = None,
        jurisdiction: str | None = None,
        source_type: str | None = None,
    ) -> list[RetrievedSource]:
        """Retourne les sources pertinentes depassant le seuil min_score."""
        if not query or not query.strip():
            return []

        collection = self._get_collection()
        if collection is None:
            return []

        total = int(collection.count())
        if total == 0:
            return []

        k = min(top_k if top_k is not None else self.top_k, total)
        threshold = min_score if min_score is not None else self.min_score

        query_embedding = self.embedder.encode([query])
        where = _build_where_filter(
            language=language,
            jurisdiction=jurisdiction,
            source_type=source_type,
        )

        kwargs: dict[str, Any] = {
            "query_embeddings": query_embedding,
            "n_results": k,
        }
        if where is not None:
            kwargs["where"] = where

        res = collection.query(**kwargs)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        sources: list[RetrievedSource] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)

            if score < threshold:
                continue

            sources.append(
                RetrievedSource(
                    source_id=str(meta.get("source_id", "unknown")),
                    title=str(meta.get("title", "Source juridique")),
                    location=str(meta.get("location", "")),
                    passage=str(doc),
                    score=score,
                    source_type=str(meta.get("source_type", "unknown")),
                )
            )

        sources.sort(key=lambda s: s.score, reverse=True)
        return sources