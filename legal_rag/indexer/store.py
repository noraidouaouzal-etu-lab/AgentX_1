"""Indexation vectorielle des morceaux juridiques dans ChromaDB."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import chromadb

from legal_rag.config import get_settings
from legal_rag.ingestion import LegalChunk


class Embedder(Protocol):
    """Interface minimale d'un modele d'embedding."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        ...


class SentenceTransformerEmbedder:
    """Wrapper paresseux autour de SentenceTransformer."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return model.encode(texts, normalize_embeddings=True).tolist()


class ChromaIndexer:
    """Gere le stockage et la mise a jour des vecteurs dans ChromaDB."""

    def __init__(
        self,
        chroma_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedder: Embedder | None = None,
        client: Any = None,
    ) -> None:
        settings = get_settings()
        self.chroma_dir = Path(chroma_dir) if chroma_dir is not None else settings.chroma_dir
        self.collection_name = collection_name or settings.collection_name
        self.embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
        self._client = client or chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def clear(self) -> None:
        """Supprime et recree la collection."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def count(self) -> int:
        """Retourne le nombre de morceaux stockes."""
        return int(self._collection.count())

    def index_chunks(self, chunks: list[LegalChunk], *, reset: bool = False) -> int:
        """Vectorise et stocke une liste de LegalChunk dans ChromaDB."""
        if reset:
            self.clear()

        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source_id": c.source_id,
                "title": c.title,
                "location": c.location,
                "source_type": c.source_type,
                "language": c.language,
                "jurisdiction": c.jurisdiction,
                "page": c.page if c.page is not None else -1,
            }
            for c in chunks
        ]
        embeddings = self.embedder.encode(documents)

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)