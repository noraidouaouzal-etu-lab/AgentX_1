from legal_rag.indexer import ChromaIndexer
from legal_rag.ingestion import LegalChunk


class FakeEmbedder:
    """Embedder deterministe et instantane pour les tests unitaires."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            t = text.lower()
            v = [
                float(t.count("loyer") + 1),
                float(t.count("resilier") + 1),
                float(t.count("garantie") + 1),
                float(len(t) % 10 + 1),
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


def make_chunk(chunk_id: str, text: str, page: int | None = 1) -> LegalChunk:
    return LegalChunk(
        chunk_id=chunk_id,
        source_id="loi_test",
        title="Loi de test",
        location=f"Article {chunk_id}",
        text=text,
        source_type="legal_text",
        language="fr",
        jurisdiction="MA",
        page=page,
    )


def test_index_chunks_et_count(tmp_path):
    indexer = ChromaIndexer(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=FakeEmbedder(),
    )
    chunks = [
        make_chunk("1", "Article 1 : Le loyer est payable chaque mois."),
        make_chunk("2", "Article 2 : Le bailleur peut resilier le contrat.", page=None),
    ]
    added = indexer.index_chunks(chunks)
    assert added == 2
    assert indexer.count() == 2


def test_index_chunks_idempotent_upsert(tmp_path):
    indexer = ChromaIndexer(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=FakeEmbedder(),
    )
    chunk = make_chunk("1", "Article 1 : Depot de garantie de deux mois.")
    indexer.index_chunks([chunk])
    indexer.index_chunks([chunk])
    assert indexer.count() == 1


def test_index_chunks_reset_remplace_contenu(tmp_path):
    indexer = ChromaIndexer(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=FakeEmbedder(),
    )
    indexer.index_chunks([
        make_chunk("1", "Ancien article un."),
        make_chunk("2", "Ancien article deux."),
    ])
    assert indexer.count() == 2

    indexer.index_chunks([make_chunk("3", "Nouvel article unique.")], reset=True)
    assert indexer.count() == 1


def test_index_chunks_liste_vide(tmp_path):
    indexer = ChromaIndexer(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=FakeEmbedder(),
    )
    assert indexer.index_chunks([]) == 0
    assert indexer.count() == 0