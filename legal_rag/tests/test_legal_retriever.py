from legal_rag.indexer import ChromaIndexer
from legal_rag.ingestion import LegalChunk
from legal_rag.retriever import LegalRetriever


class FakeEmbedder:
    """Embedder deterministe pour tester le classement et les filtres."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            t = text.lower()
            v = [
                float(t.count("loyer") * 5 + 1),
                float(t.count("resiliation") * 5 + t.count("resilier") * 5 + 1),
                float(t.count("confidentialite") * 5 + 1),
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


def _seed_db(tmp_path):
    embedder = FakeEmbedder()
    indexer = ChromaIndexer(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=embedder,
    )
    indexer.index_chunks([
        LegalChunk(
            chunk_id="c1",
            source_id="code_bail",
            title="Loi sur le bail",
            location="Article 2",
            text="Le locataire doit payer le loyer chaque mois.",
            source_type="legal_text",
            language="fr",
            jurisdiction="MA",
            page=1,
        ),
        LegalChunk(
            chunk_id="c2",
            source_id="code_bail",
            title="Loi sur le bail",
            location="Article 4",
            text="La resiliation intervient apres mise en demeure.",
            source_type="legal_text",
            language="fr",
            jurisdiction="MA",
            page=2,
        ),
        LegalChunk(
            chunk_id="c3",
            source_id="cuad_sample",
            title="CUAD NDA",
            location="Clause 1",
            text="Confidentialite et obligation de non-divulgation.",
            source_type="benchmark_dataset",
            language="en",
            jurisdiction="US",
            page=1,
        ),
    ])
    return LegalRetriever(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=embedder,
        top_k=3,
        min_score=0.0,
    )


def test_retrieve_retourne_meilleur_passage_en_tete(tmp_path):
    retriever = _seed_db(tmp_path)
    results = retriever.retrieve("retard de paiement du loyer")
    assert len(results) >= 1
    assert results[0].location == "Article 2"
    assert 0.0 <= results[0].score <= 1.0
    assert results[0].source_type == "legal_text"


def test_retrieve_filtre_par_seuil_strict(tmp_path):
    retriever = _seed_db(tmp_path)
    results = retriever.retrieve("sujet completement absent", min_score=0.9999)
    assert results == []


def test_retrieve_base_vide_ou_absente(tmp_path):
    retriever = LegalRetriever(
        chroma_dir=tmp_path / "chroma_vide",
        collection_name="inexistante",
        embedder=FakeEmbedder(),
    )
    assert retriever.retrieve("loyer") == []


def test_retrieve_requete_vide(tmp_path):
    retriever = _seed_db(tmp_path)
    assert retriever.retrieve("   ") == []


def test_retrieve_filtre_langue_et_source_type(tmp_path):
    retriever = _seed_db(tmp_path)
    results = retriever.retrieve(
        "confidentialite",
        language="fr",
        source_type="legal_text",
    )
    assert len(results) >= 1
    assert all(r.source_type == "legal_text" for r in results)