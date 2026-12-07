
import json

from legal_rag import LegalRAGPipeline, analyser_clause
from legal_rag.drafting_agent import LegalDraftingAgent
from legal_rag.indexer import ChromaIndexer
from legal_rag.ingestion import LegalChunk
from legal_rag.llm import LLMError
from legal_rag.research_agent import (
    LegalResearchAgent,
    ResearchResult,
    RelevanceAssessment,
)
from legal_rag.retriever import LegalRetriever
from legal_rag.schemas import ClauseInput, RetrievedSource


class FakeLLM:
    def __init__(self, payload: dict | None = None, fail: bool = False) -> None:
        self.payload = payload or {}
        self.fail = fail
        self.called = False

    def generate(self, prompt: str) -> str:
        self.called = True
        return json.dumps(self.payload)

    def generate_json(self, prompt: str) -> dict:
        self.called = True
        if self.fail:
            raise LLMError("Timeout simule")
        return dict(self.payload)


class FakeEmbedder:
    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []

        for text in texts:
            t = text.lower()
            v = [
                float(t.count("termination") * 5 + t.count("resiliation") * 5 + 1),
                float(t.count("notice") * 5 + t.count("preavis") * 5 + 1),
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])

        return vectors


class FakeRelevanceEvaluator:
    def evaluate(self, clause, source):
        return RelevanceAssessment(
            relevance="directly_relevant",
            evidence=source.passage,
            reason="Source is relevant to the clause.",
        )


CLAUSE_NORA = {
    "contract_id": "contract_001",
    "clause_id": "clause_001",
    "title": "Termination Clause",
    "clause_type": "termination",
    "page": 4,
    "page_end": 4,
    "text": "Either party may terminate this agreement immediately without notice.",
    "risk_level": "HIGH",
    "reason": "Resiliation immediate sans preavis",
    "risk_indicators": ["ambiguous_wording", "unbalanced_obligation"],
    "language": "en",
    "jurisdiction": "unknown",
}


def test_drafting_sans_sources_n_appelle_pas_llm():
    llm = FakeLLM()
    agent = LegalDraftingAgent(llm_client=llm)
    clause = ClauseInput.from_dict(CLAUSE_NORA)

    research = ResearchResult(
        query="Termination Clause",
        sources=[],
        limitations=["Aucune source pertinente."],
    )

    res = agent.draft(clause, research)

    assert not llm.called
    assert res.status == "insufficient_sources"
    assert res.retrieved_sources == []
    assert res.limitations == ["Aucune source pertinente."]


def test_drafting_avec_sources_retourne_ok_et_fusionne_limites():
    llm = FakeLLM(
        payload={
            "explanation": "Selon Article 5, un preavis de 30 days est requis.",
            "suggested_revision": "Either party may terminate with 30 days written notice.",
            "changes_explanation": "Ajout d'un delai de preavis explicite.",
            "limitations": ["Verification locale recommandee."],
        }
    )

    agent = LegalDraftingAgent(llm_client=llm)
    clause = ClauseInput.from_dict(CLAUSE_NORA)

    source = RetrievedSource(
        source_id="cuad_1",
        title="CUAD Sample",
        location="Article 5",
        passage="Notice of termination must be given with 30 days written notice.",
        score=0.89,
        source_type="benchmark_dataset",
    )

    research = ResearchResult(
        query="Termination Clause",
        sources=[source],
        limitations=["Source issue d'un benchmark."],
    )

    res = agent.draft(clause, research)

    assert llm.called
    assert res.status == "ok"
    assert "Article 5" in res.explanation
    assert len(res.limitations) == 2


def test_drafting_erreur_llm_gere_proprement():
    llm = FakeLLM(fail=True)
    agent = LegalDraftingAgent(llm_client=llm)
    clause = ClauseInput.from_dict(CLAUSE_NORA)

    source = RetrievedSource(
        source_id="loi_1",
        title="Code",
        location="Article 1",
        passage="Texte juridique.",
        score=0.85,
        source_type="legal_text",
    )

    res = agent.draft(
        clause,
        ResearchResult(query="q", sources=[source], limitations=[]),
    )

    assert res.status == "insufficient_sources"
    assert res.retrieved_sources == []
    assert any("Timeout simule" in limitation for limitation in res.limitations)


def test_analyser_clause_bout_en_bout_avec_chromadb(tmp_path):
    embedder = FakeEmbedder()

    indexer = ChromaIndexer(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=embedder,
    )

    indexer.index_chunks([
        LegalChunk(
            chunk_id="c1",
            source_id="loi_bail",
            title="Loi sur le bail",
            location="Article 5",
            text="Termination requires a notice period of three months.",
            source_type="legal_text",
            language="en",
            jurisdiction="unknown",
            page=3,
        )
    ])

    retriever = LegalRetriever(
        chroma_dir=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=embedder,
        min_score=0.5,
    )

    pipeline = LegalRAGPipeline(
        research_agent=LegalResearchAgent(
            retriever=retriever,
            relevance_evaluator=FakeRelevanceEvaluator(),
        ),
        drafting_agent=LegalDraftingAgent(
            llm_client=FakeLLM(
                payload={
                    "explanation": "Article 5 impose un preavis.",
                    "suggested_revision": (
                        "Either party may terminate with 3 months notice."
                    ),
                    "changes_explanation": "Ajout d'un preavis de 3 mois.",
                    "limitations": [],
                }
            )
        ),
    )

    output = analyser_clause(CLAUSE_NORA, pipeline=pipeline)
    json.dumps(output)

    assert output["contract_id"] == "contract_001"
    assert output["clause_id"] == "clause_001"
    assert output["status"] == "ok"
    assert len(output["retrieved_sources"]) == 1
    assert output["retrieved_sources"][0]["location"] == "Article 5"
    assert "avis juridique" in output["disclaimer"]
